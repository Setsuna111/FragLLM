"""Offline CPU contracts. Uses local tokenizer/Swiss-Prot data and tiny random weights only."""
import inspect
import itertools
import json
import math
import os
from pathlib import Path
import pickle
from types import SimpleNamespace
import sys

import pytest
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models
from transformers import AutoTokenizer, PreTrainedTokenizerFast, Qwen3_5ForCausalLM, Qwen3_5TextConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from dataset.swissprot_v2_dataset import (
    DATA, QWEN, SPECIAL_TOKENS, REJECTION, SwissProtV2Dataset, SwissProtV2Collator, bind_tokens,
    choose_window, jitter, task_rows, json_lines, weighted_sampler, weight_for, encode,
    LengthBucketSampler, compact, compute_sample_weights, _sampling_weights)
from models.esm_feature_store import ESMFeatureStore, ESMFeatureStoreWriter
from models.hierarchical_fragment_adapter import (HierarchicalFragmentAdapter, normalize_spans,
                                                  SpanAwareBlockCompressor, BlockCompressor,
                                                  GlobalTopKSelector, RelativePositionEncoder,
                                                  AttentionLayer, CrossAttentionLayer,
                                                  PreNormAttentionLayer, PreNormCrossAttentionLayer,
                                                  FRAGMENT_ADAPTER_ARCHS, PRENORM_OUT_NORM_INIT)
from models.protein_qwen35 import (ProteinQwen35ForCausalLM, ProteinQwen35Config, text_config,
                                   PartialTrainableEmbedding, PartialTrainableLMHead,
                                   ModalityAdapterV2)
from model_grounding_segformer.protein_sam_v2 import ProteinSAMV2, QKAttention, decode_masks_to_spans, mask_losses
from scripts.extract_esm2_3b_features import extract_sequence, window_starts, ESM
from scripts.train_fragllm_v2 import (configure_stage, optimizer_groups, restore_trainables,
                                      save_trainables, FragTrainer, TrainingArguments,
                                      compute_eval_save_steps, compute_eval_and_save_steps,
                                      resolve_resume_checkpoint, resolve_fragment_adapter_arch,
                                      distributed_world_size, write_stage_summary, audit_stage1)
from scripts.precompute_qwen_stage0_prompts import prompt_key, prompt_ids, precompute
from scripts.train_stage0_proteinsam_v2 import (Stage0Dataset, collate, update, evaluate, lr_factor,
                                                build_stage0_optimizer, combined_f1, save_resume_checkpoint,
                                                load_resume_checkpoint)
from scripts.merge_lora_v2 import merge_model, export_merged


@pytest.fixture(autouse=True)
def cpu_reference(monkeypatch):
    # Transformers 5.24.1 can dispatch CPU tensors to installed CUDA kernels.
    # Use its PyTorch reference paths for both DeltaNet and causal convolution.
    import transformers.models.qwen3_5.modeling_qwen3_5 as mod
    def reference(op):
        fn = inspect.unwrap(op)
        names = inspect.signature(fn).parameters
        return lambda *a, **kw: fn(*a, **{k: v for k, v in kw.items() if k in names})
    for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule",
                 "causal_conv1d_fn", "causal_conv1d_update"):
        monkeypatch.setattr(mod, name, reference(getattr(mod, name)))
    torch.manual_seed(7)
    torch.set_num_threads(2)


@pytest.fixture(scope="module")
def tok():
    t = AutoTokenizer.from_pretrained(QWEN, local_files_only=True)
    n = text_config(QWEN)["vocab_size"]
    assert len(t) <= n
    assert bind_tokens(t, n) == list(range(n, n + 5))
    return t


def tiny_tok():
    vocab = {str(i): i for i in range(48)}
    t = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="2")),
                               pad_token="0", eos_token="1", unk_token="2")
    t.chat_template = "{{ messages[0]['content'] }}"
    return t


def cfg(arch="default"):
    return ProteinQwen35Config(
        fragment_adapter_arch=arch,
        vocab_size=48, hidden_size=32, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        intermediate_size=64, num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
        pad_token_id=0, eos_token_id=1, rope_parameters=dict(rope_type="default", rope_theta=10000.,
        mrope_section=[1, 1, 2], partial_rotary_factor=1.), esm_dim=16, adapter_dim=24, sam_intermediate=32)


def tiny(arch="default"):
    m = ProteinQwen35ForCausalLM(cfg(arch))
    t = tiny_tok()
    m.bind_special_tokens(t)
    return m, t


def batch():
    ids = torch.tensor([[48, 48, 48, 48, 49, 49, 49, 49, 9, 1],
                        [48, 48, 51, 7, 50, 52, 51, 50, 52, 1]])
    y = ids.clone()
    y[0, :8], y[1, :2] = -100, -100
    return dict(input_ids=ids, labels=y, attention_mask=torch.ones_like(ids),
                protein_features=torch.randn(2, 4, 16), position_refs=[[(0, 1), (3, 4)], None],
                protein_attention_mask=torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]]),
                target_masks=[[], [torch.tensor([1, 0]), torch.tensor([0, 1])]])


def mock_checkpoint(root, omit=None):
    c = cfg()
    m = Qwen3_5ForCausalLM(c)
    (root / "config.json").write_text(json.dumps({"text_config": c.to_dict()}))
    weights = {k.replace("model.", "model.language_model."): v for k, v in m.state_dict().items() if k != omit}
    weights.update({"model.visual.dummy": torch.zeros(2), "mtp.fake": torch.ones(2)})
    save_file(weights, root / "model.safetensors")
    return m


def test_store_resume_and_pread(tmp_path, monkeypatch):
    x = torch.arange(30).reshape(10, 3).bfloat16()
    with ESMFeatureStoreWriter(tmp_path, 3, max_shard_bytes=65) as out:
        out.add("a", x)
    with ESMFeatureStoreWriter(tmp_path, 3, max_shard_bytes=65) as out:
        assert "a" in out.records
        out.write("b", x)
    store = ESMFeatureStore(tmp_path)
    assert store.records["b"]["shard"] == 1
    calls = []
    pread = os.pread
    def record(fd, size, off):
        calls.append((size, off))
        return pread(fd, size, off)
    monkeypatch.setattr(os, "pread", record)
    assert torch.equal(store.get("a", 3, 7), x[3:7])
    assert calls == [(24, 18)]
    assert not pickle.loads(pickle.dumps(store))._fds
    store._pid = -1
    assert torch.equal(store.get("b"), x) and store._pid == os.getpid()
    assert store.get("a", 1, 1).shape == (0, 3)
    with pytest.raises(IndexError):
        store.get("a", -1)
    with pytest.raises(ValueError):
        ESMFeatureStoreWriter(tmp_path, 4)


def test_store_multirank_workers(tmp_path):
    for rank in (1, 0):
        with ESMFeatureStoreWriter(tmp_path, 2, shard_rank=rank, num_shards=2) as w:
            w.write(str(rank), torch.full((3, 2), rank))
    store = ESMFeatureStore(tmp_path)
    assert store.get("0").sum() == 0
    loader = torch.utils.data.DataLoader(["1", "0"], batch_size=None, collate_fn=store.get, num_workers=2)
    assert [int(x.sum()) for x in loader] == [6, 0]


def test_v2_relative_path_and_env_overrides(monkeypatch, tmp_path):
    from dataset import swissprot_v2_dataset as paths
    from scripts import extract_esm2_3b_features as esm, precompute_qwen_stage0_prompts as prompts

    # Check import-time aliases even when the test process was launched with overrides.
    assert (DATA, QWEN, ESM) == (paths.default_data_dir(), paths.default_qwen_path(),
                               paths.default_esm_path())
    for key in ("DATA_DIR", "PRETRAINED_DIR", "QWEN_PATH", "ESM_PATH", "CACHE_DIR"):
        monkeypatch.delenv("FRAGLLM_" + key, raising=False)
    pretrained = REPO_ROOT.parent / "pretrained_model"
    assert paths.default_data_dir() == REPO_ROOT / "data_v2_swissprot/05_tasks"
    assert paths.default_pretrained_dir() == pretrained
    assert paths.default_qwen_path() == pretrained / "Qwen3.5-9B"
    assert paths.default_esm_path() == pretrained / "esm2_t36_3B_UR50D"
    assert paths.default_cache_dir() == REPO_ROOT.parent / "cache"
    monkeypatch.setenv("FRAGLLM_PRETRAINED_DIR", str(tmp_path))
    assert paths.default_qwen_path() == tmp_path / "Qwen3.5-9B"
    assert paths.default_esm_path() == tmp_path / "esm2_t36_3B_UR50D"
    for key in ("DATA_DIR", "QWEN_PATH", "ESM_PATH", "CACHE_DIR"):
        monkeypatch.setenv("FRAGLLM_" + key, str(tmp_path / key))
    assert paths.default_cache_dir() == tmp_path / "CACHE_DIR"
    assert paths.default_data_dir() == tmp_path / "DATA_DIR"
    assert paths.default_esm_path() == tmp_path / "ESM_PATH"
    assert paths.default_qwen_path() == tmp_path / "QWEN_PATH"
    for fn in (esm.extract, esm.extract_sequence):
        assert inspect.signature(fn).parameters["window_size"].default == 2048
    calls = []
    monkeypatch.setattr(sys, "argv", ["extract", "--output-dir", str(tmp_path)])
    monkeypatch.setattr(esm, "sequences", lambda path: [path])
    monkeypatch.setattr(esm, "extract", lambda rows, out, model, width, *args:
                        calls.append((next(rows), model, width)))
    esm.main()
    assert calls.pop() == (tmp_path / "DATA_DIR", tmp_path / "ESM_PATH", 2048)
    monkeypatch.setattr(prompts, "source_rows", lambda path: [path])
    monkeypatch.setattr(prompts, "precompute", lambda rows, out, model, *a, **kw:
                        calls.append((rows[0], model)))
    prompts.main()
    assert calls.pop() == (tmp_path / "DATA_DIR", tmp_path / "QWEN_PATH")


@pytest.mark.parametrize("world", [1, 3, 4])
def test_esm_shards_resume_one_writer(tmp_path, monkeypatch, world):
    from transformers import EsmModel
    from scripts import extract_esm2_3b_features as esm

    stub = torch.nn.Identity()
    stub.config = SimpleNamespace(hidden_size=8)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: None)
    monkeypatch.setattr(EsmModel, "from_pretrained", lambda *a, **kw: stub)
    rows = [dict(uid=str(i), sequence=str(i), length=2) for i in range(17)]
    seen = []

    def extract(seq, tokenizer, model, window):
        if seq == str(2 * world):
            raise InterruptedError
        seen.append(seq)
        return torch.full((2, 8), int(seq))

    monkeypatch.setattr(esm, "extract_sequence", extract)
    with pytest.raises(InterruptedError):
        esm.extract(rows, tmp_path, "stub", rank=0, world=world, device="cpu")
    for rank in range(1, world):
        esm.extract(rows, tmp_path, "stub", rank=rank, world=world, device="cpu")
    index = tmp_path / "index.json"
    assert not index.exists() or not json.loads(index.read_text())["complete"]
    monkeypatch.setattr(esm, "extract_sequence",
                        lambda seq, *a: seen.append(seq) or torch.full((2, 8), int(seq)))
    esm.extract(rows, tmp_path, "stub", rank=0, world=world, device="cpu")
    store = ESMFeatureStore(tmp_path)
    assert store.index["complete"] and store.index["num_shards"] == world
    assert store.index["window_size"] == 2048
    assert sorted(map(int, seen)) == list(range(len(rows)))
    for i in range(len(rows)):
        assert store.records[str(i)]["shard"] % world == i % world
        assert (store.get(str(i)) == i).all()


def test_esm_alignment_and_feathering():
    tokenizer = AutoTokenizer.from_pretrained(ESM, local_files_only=True)
    class Fake:
        device = "cpu"
        calls = []
        def __call__(self, input_ids, **kw):
            self.calls.append(input_ids.size(1))
            positions = torch.arange(input_ids.size(1)).expand_as(input_ids)
            return SimpleNamespace(last_hidden_state=torch.stack((input_ids, positions), -1).float())
    m = Fake()
    seq = "ACDEFGHIKLMNPQ"
    assert window_starts(14, 8) == [0, 4, 6]
    short = extract_sequence(seq[:8], tokenizer, m, 8)
    assert m.calls == [10] and short.shape == (8, 2)
    x = extract_sequence(seq, tokenizer, m, 8)
    assert m.calls == [10]*4 and x.dtype == torch.bfloat16
    assert x[:, 0].tolist() == tokenizer(seq, add_special_tokens=False)["input_ids"]
    assert x[0, 1] == 1 and x[-1, 1] == 8
    assert float(x[4, 1]) == pytest.approx((5 + .05) / 1.05, abs=.02)


def test_topology_and_legacy():
    m = HierarchicalFragmentAdapter(16, 32, 4, 4, 2, 0).eval()
    x = torch.randn(50, 16)
    ref = [(12, 14), (0, 2), (1, 3), (12, 14)]
    spans, mask, pos = normalize_spans(ref, 50, x.device)
    assert spans == [(0, 3), (12, 14)] and pos.tolist() == [0, 1, 2, 12, 13]
    torch.testing.assert_close(m(x, ref), m(x, mask))
    torch.testing.assert_close(m(x, (2, 8)), m(x, [(2, 8)]))
    for r in ([], (70, 80), (0, 50), torch.zeros(50, dtype=torch.bool)):
        assert torch.isfinite(m(x, r)).all()
    c = SpanAwareBlockCompressor(16, 4, 8)
    p = torch.arange(50)
    for a, b in zip(c(x, p), BlockCompressor.forward(c, x, p)):
        torch.testing.assert_close(a, b)
    _, a, b = c(x[pos], pos)
    assert all(e <= 3 or s >= 12 for s, e in zip(a, b))
    assert len(c(x[:1], p[:1])[0]) == 1
    _, a, b = c(x[:10], torch.tensor([0, 2, 5, 9, 14, 20, 27, 35, 44, 54]))
    assert len(a) == 8 and int(b[0]) == 6


def test_default_fragment_adapter_legacy_export(tmp_path):
    assert FRAGMENT_ADAPTER_ARCHS == ("default", "prenorm_qknorm")
    model, tok = tiny()
    save_trainables(model, tok, tmp_path)
    path = tmp_path / "config.json"
    legacy = json.loads(path.read_text())
    legacy.pop("fragment_adapter_arch", None)
    path.write_text(json.dumps(legacy))
    config = ProteinQwen35Config.from_pretrained(tmp_path, local_files_only=True)
    assert config.fragment_adapter_arch == "default"
    restored = ProteinQwen35ForCausalLM(config)
    restored.bind_special_tokens(tok)
    restore_trainables(restored, tmp_path)
    adapter = restored.fragment_adapter
    assert isinstance(adapter.cross_attention, CrossAttentionLayer)
    assert isinstance(adapter.self_attention_layers[0], AttentionLayer)
    assert adapter.cross_attention.ffn.ffn[1].out_features == 8
    assert (adapter.out_layer_norm.weight == 1.).all()
    # Pin the pre-switch export keys independently of the current adapter constructor.
    expected = {"latents", "output_proj.weight", "global_selector.query_proj.weight",
                "global_selector.key_proj.weight"}
    for table in ("rel_start_emb", "rel_end_emb", "distance_emb", "length_emb", "fg_size_emb",
                  "span_width_emb", "gap_emb", "num_segs_emb", "ratio_emb", "abs_ratio_emb",
                  "direction_emb", "overlap_emb", "type_emb", "position_score_bias", "direction_score_bias"):
        expected.add(f"position_encoder.{table}.weight")
    for field in ("weight", "bias"):
        for norm in ("latent_layer_norm", "out_layer_norm"):
            expected.add(f"{norm}.{field}")
        for compressor in ("fragment_compressor", "global_compressor"):
            expected.update(f"{compressor}.{part}.{field}" for part in ("score", "out_norm"))
        for block in ("cross_attention", "self_attention_layers.0"):
            expected.add(f"{block}.attn.in_proj_{field}")
            for part in ("attn.out_proj", "ffn.ffn.0", "ffn.ffn.1", "ffn.ffn.3", "output_layer_norm"):
                expected.add(f"{block}.{part}.{field}")
    assert adapter.state_dict().keys() == expected
    original = torch.load(tmp_path / "non_lora_trainables.pt", weights_only=True)
    actual = restored.extract_non_lora_state_dict()
    assert original.keys() == actual.keys()
    assert all(torch.equal(actual[k], v) for k, v in original.items())
    with pytest.raises(ValueError, match="fragment_adapter_arch"):
        ProteinQwen35Config(fragment_adapter_arch="unknown")
    with pytest.raises(ValueError, match="fragment_adapter_arch"):
        HierarchicalFragmentAdapter(16, 32, 4, 8, 2, .1, arch="unknown")


def test_prenorm_residuals_and_model_initialization():
    model, _ = tiny("prenorm_qknorm")
    model.eval()
    adapter = model.fragment_adapter
    assert PRENORM_OUT_NORM_INIT == .0135
    assert (adapter.out_layer_norm.weight == PRENORM_OUT_NORM_INIT).all()
    assert not adapter.out_layer_norm.bias.count_nonzero()
    x, memory = torch.randn(4, 16), torch.randn(9, 16)
    torch.testing.assert_close(model.modality_adapter(x).norm(dim=-1), torch.ones(4))
    cross, layer = adapter.cross_attention, adapter.self_attention_layers[0]
    assert isinstance(cross, PreNormCrossAttentionLayer) and isinstance(layer, PreNormAttentionLayer)
    for block in (cross, layer):
        assert isinstance(block.attn, QKAttention)
        assert block.ffn.ffn[1].out_features == 16
    q, kv = cross.norm_q(x)[None], cross.norm_kv(memory)[None]
    residual = x + cross.attn(q, kv, kv)[0]
    torch.testing.assert_close(cross(x, memory), residual + cross.ffn(residual))
    h = layer.norm(x)[None]
    residual = x + layer.attn(h, h, h)[0]
    torch.testing.assert_close(layer(x), residual + layer.ffn(residual))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_prenorm_region_scale_and_all_gradients(dtype):
    adapter = HierarchicalFragmentAdapter(32, 4096, 4, 8, 2, .1, arch="prenorm_qknorm")
    assert (adapter.out_layer_norm.weight == .0135).all()
    assert not adapter.out_layer_norm.bias.count_nonzero()
    out = adapter.to(dtype)(torch.randn(96, 32, dtype=dtype), [(3, 14), (35, 51)])
    assert out.shape == (4, 4096) and torch.isfinite(out).all()
    norms = out.float().norm(dim=-1)
    assert ((norms >= .84) & (norms <= .89)).all()
    (out.float() * torch.randn(out.shape)).sum().backward()
    for name, param in adapter.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name


def test_background_exclusion_and_selector_gradients():
    m = HierarchicalFragmentAdapter(16, 32, 4, 4, 2, 0, global_block_size=5)
    x = torch.randn(20, 16)
    _, mask, pos = normalize_spans([(5, 9), (12, 13)], 20, x.device)
    selector = m.global_selector
    bg, a, b, ratio = selector.background(x, mask, m.global_compressor)
    changed = x.clone()
    changed[mask] = 1e4
    torch.testing.assert_close(selector.background(changed, mask, m.global_compressor)[0], bg)
    _, bias = m.position_encoder.global_context(a, b, pos, ratio, 20)
    assert len(selector(x.mean(0), bg, ratio, bias)) == 3
    assert len(selector(x.mean(0), bg, torch.ones_like(ratio), bias)) == 0
    m(x, mask)[0, 0].backward()
    for mod in (selector.query_proj, selector.key_proj, m.position_encoder.position_score_bias,
                m.position_encoder.direction_score_bias):
        assert mod.weight.grad.abs().sum() > 0


def test_selector_gradients_after_adamw():
    # A shared component across high-dimensional blocks makes the first AdamW
    # update align their projected keys with the query. Test the *next* backward.
    d = 2560
    selector = GlobalTopKSelector(d, topk=3)
    pe = RelativePositionEncoder(d)
    parts = (selector.query_proj, selector.key_proj, pe.position_score_bias, pe.direction_score_bias)
    opt = torch.optim.AdamW([m.weight for m in parts], lr=5e-5, weight_decay=0.)
    summary = 2 * torch.randn(d)
    tokens = 2 * torch.randn(d) + .2 * torch.randn(4, d)
    overlap = torch.tensor([0., .2, .8, .1])
    starts = torch.arange(4) * 32
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        _, bias = pe.global_context(starts, starts + 32, torch.tensor([41, 76, 99]), overlap, 128)
        selected = selector(summary, tokens, overlap, bias)
        assert selected.shape == (3, d)
        selected.square().mean().backward()
        for mod in parts:
            grad = mod.weight.grad
            assert grad is not None and torch.isfinite(grad).all() and grad.abs().max() > 0, step
        opt.step()


def test_grad_checks_identifies_failed_module():
    from scripts.smoke_test_v2_gpu import grad_checks
    model, _ = tiny()
    configure_stage(model, 1)
    model(**batch()).loss.backward()
    grad_checks(model)
    weight = model.fragment_adapter.global_selector.key_proj.weight
    weight.grad.zero_()
    with pytest.raises(AssertionError, match=r"fragment_adapter\.global_selector\.key_proj"):
        grad_checks(model)
    weight.grad = None
    with pytest.raises(AssertionError, match=r"fragment_adapter\.global_selector\.key_proj"):
        grad_checks(model)


def test_modality_adapter_v2_structure_and_norm():
    adapter = ModalityAdapterV2().eval()
    assert [type(layer) for layer in adapter] == [
        torch.nn.Linear, torch.nn.GELU, torch.nn.Dropout, torch.nn.Linear]
    assert (adapter[0].in_features, adapter[0].out_features) == (2560, 2048)
    assert (adapter[3].in_features, adapter[3].out_features) == (2048, 4096)
    assert adapter[2].p == ProteinQwen35Config().adapter_dropout == .1
    assert list(adapter.state_dict()) == ["0.weight", "0.bias", "3.weight", "3.bias"]
    assert sum(p.numel() for p in adapter.parameters()) == 13_637_632
    with torch.no_grad():
        out = adapter(torch.randn(4, 2560))
    assert (out.norm(dim=-1) - 1.).abs().max() < 1e-5
    assert (out < 0).any(dim=-1).all() and (out > 0).any(dim=-1).all()


@torch.no_grad()
def test_sam_null_points_match_legacy_logits():
    sam = ProteinSAMV2(16, 32, intermediate_size=32).eval()
    x, p = torch.randn(3, 9, 16), torch.randn(3, 2, 32)
    valid = torch.arange(9) < torch.tensor([9, 3, 6])[:, None]
    plain = sam(x, valid, p, point_positions=None)["mask_logits"]
    null = sam(x, valid, p, point_positions=torch.full((3,), -1))["mask_logits"]
    mixed = sam(x, valid, p, point_positions=torch.tensor([-1, 2, -7]))["mask_logits"]
    assert torch.equal(plain, null)
    assert torch.equal(plain[[0, 2]], mixed[[0, 2]])
    assert (plain[1] - mixed[1]).abs().max() > 1e-4


def test_sam_point_sensitivity_and_gradients():
    sam = ProteinSAMV2(16, 32, intermediate_size=32).eval()
    x, p = torch.randn(2, 12, 16), torch.randn(2, 32)
    valid = torch.ones(2, 12, dtype=torch.bool)
    y = torch.zeros_like(valid)
    y[:, 3:5] = True
    a = sam(x, valid, p, y, point_positions=torch.tensor([0, 1]))
    b = sam(x, valid, p, point_positions=torch.tensor([9, 11]))
    assert (a["mask_logits"] - b["mask_logits"]).abs().max() > 1e-4
    a["loss"].backward()
    for module in (sam.prompt_proj, sam.decoder):
        grads = [w.grad for w in module.parameters() if w.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert any(g.abs().max() > 0 for g in grads)
    for bad in (torch.tensor(2), torch.tensor([0]), torch.zeros(2, 1), [0, 1],
                torch.zeros(2, dtype=torch.bool), torch.zeros(2, dtype=torch.complex64)):
        with pytest.raises(ValueError, match="point_positions"):
            sam(x, valid, p, point_positions=bad)


@torch.no_grad()
def test_sam_clamps_points_per_row_and_handles_empty_sequences():
    sam = ProteinSAMV2(16, 32, intermediate_size=32).eval()
    x, p = torch.randn(3, 7, 16), torch.randn(3, 32)
    lengths = torch.tensor([7, 2, 0])
    valid = torch.arange(7) < lengths[:, None]
    huge = torch.full((3,), 10**12)
    result = sam(x, valid, p, valid, point_positions=huge)
    last = sam(x, valid, p, point_positions=lengths - 1)
    assert torch.equal(result["mask_logits"], last["mask_logits"])
    assert torch.isfinite(result["mask_logits"]).all() and torch.isfinite(result["loss"])
    assert not result["mask_probs"][~valid].any()
    x[~valid] = float("nan")
    padded = sam(x, valid, p, point_positions=huge)
    assert torch.equal(padded["mask_logits"], result["mask_logits"])
    empty = sam(x[:, :0], valid[:, :0], p, valid[:, :0], point_positions=huge)
    assert empty["mask_logits"].shape == (3, 0) and empty["loss"] == 0


def test_sam_padding_empty_and_roundtrip(tmp_path):
    sam = ProteinSAMV2(16, 32, intermediate_size=32).eval()
    x, p = torch.randn(3, 5, 16), torch.randn(3, 32)
    valid = torch.tensor([[1]*5, [1, 1, 0, 0, 0], [0]*5]).bool()
    y = torch.ones_like(valid)
    out = sam(x, valid, p, y)
    x[~valid] = 1000
    again = sam(x, valid, p[:, None], y & valid)
    assert torch.isfinite(out["loss"])
    torch.testing.assert_close(out["loss"], again["loss"])
    torch.testing.assert_close(out["mask_logits"], again["mask_logits"])
    assert out["mask_probs"][~valid].sum() == 0
    assert sam(x, valid, p, y & False)["loss"] == 0
    path = tmp_path / "sam.pt"
    sam.save_model(path)
    restored = ProteinSAMV2.load_model(path).eval()
    torch.testing.assert_close(restored(x, valid, p)["mask_logits"], out["mask_logits"])
    with torch.no_grad():
        z = sam(torch.randn(1, 2051, 16), torch.ones(1, 2051), p[:1])
        assert z["mask_logits"].shape == (1, 2051)


def test_loss_per_instance():
    # Unequal positive and negative losses distinguish class balancing from a token mean.
    logits = torch.zeros(5, 257)
    logits[:, 0] = math.log(3)
    logits.requires_grad_()
    valid = torch.arange(257) < torch.tensor([257, 2, 1, 9, 0])[:, None]
    labels = torch.zeros_like(logits)
    labels[:3, 0] = 1
    labels[~valid] = float("nan")
    out = mask_losses(logits, labels, valid, torch.tensor([1., 3., 2., 10., 10.]))
    pos = -math.log(.75)
    bce = (4 * (pos + math.log(2)) / 2 + 2 * pos) / 6
    dice = sum(w * (1 - 2.5 / (2.75 + .5 * (n - 1))) for n, w in [(257, 1), (2, 3), (1, 2)]) / 6
    assert set(out) == {"loss", "balanced_bce_loss", "dice_loss"}
    assert out["balanced_bce_loss"].item() == pytest.approx(bce)
    assert out["dice_loss"].item() == pytest.approx(dice)
    assert out["loss"].item() == pytest.approx(.5 * (bce + dice))
    out["loss"].backward()
    assert logits.grad[0, 0] < 0 and not logits.grad[~valid].any() and not logits.grad[3:].any()


def test_sam_two_way_cross_attention_gradients_nonzero():
    sam = ProteinSAMV2(32, 48, num_heads=4, intermediate_size=64, dropout=0.)
    x, p = torch.randn(2, 16, 32), torch.randn(2, 1, 48)
    valid = torch.ones(2, 16, dtype=torch.bool)
    y = torch.zeros_like(valid)
    y[:, 3] = True
    sam(x, valid, p, y)["loss"].backward()

    def check(grad):
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().max() > 1e-6

    for layer in sam.decoder.layers:
        for attn in (layer.p2r_attn, layer.r2p_attn, layer.res_self_attn):
            for module in (attn.q_proj, attn.k_proj, attn.v_proj, attn.out_proj,
                           attn.q_norm, attn.k_norm):
                check(module.weight.grad)
    check(sam.decoder.bg_token.grad)
    check(sam.pos_scale.grad)
    for module in (sam.esm_norm, sam.decoder.res_head, sam.decoder.prompt_head,
                   sam.decoder.res_feat_norm, sam.decoder.prompt_feat_norm):
        for param in module.parameters():
            check(param.grad)


@torch.no_grad()
def test_sam_qk_norm_bounds_attention_logits_under_weight_scaling(monkeypatch):
    # Keep the production head dimension (320) and the two prompt/background keys.
    sam = ProteinSAMV2(640, 48, num_heads=2, intermediate_size=64).eval()
    attn = sam.decoder.layers[1].r2p_attn
    query, mem = torch.randn(2, 16, 640), torch.randn(2, 2, 640)
    # Isolate multiplicative scaling of the two weight matrices.
    attn.q_proj.bias.zero_()
    attn.k_proj.bias.zero_()
    logits = []
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def record(q, k, v, **kwargs):
        logits.append((q @ k.transpose(-1, -2)) / math.sqrt(attn.head_dim))
        return sdpa(q, k, v, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", record)

    def run():
        assert torch.isfinite(attn(query, mem, mem)).all()
        heads = (attn.num_heads, attn.head_dim)
        q = attn.q_proj(query).unflatten(-1, heads).transpose(1, 2)
        k = attn.k_proj(mem).unflatten(-1, heads).transpose(1, 2)
        return (q @ k.transpose(-1, -2)).abs().max() / math.sqrt(attn.head_dim)

    raw = run()
    attn.q_proj.weight.mul_(100)
    attn.k_proj.weight.mul_(100)
    torch.testing.assert_close(run(), raw * 10_000)
    before, after = logits
    assert after.shape == (2, 2, 16, 2) and 0 < after.abs().max() < 50
    torch.testing.assert_close(after, before, rtol=1e-3, atol=1e-4)


def test_sam_spatial_variance_and_single_residue_overfit():
    sam = ProteinSAMV2(32, 48, num_heads=4, intermediate_size=64, dropout=0.)
    x = torch.nn.functional.normalize(torch.randn(1, 128, 32), dim=-1) * 14
    prompt = torch.nn.functional.normalize(torch.randn(1, 48), dim=-1) * 130
    valid = torch.ones(1, 128, dtype=torch.bool)
    y = torch.arange(128)[None] == 63
    assert sam(x, valid, prompt)["mask_probs"].std(unbiased=False) > 0
    opt = torch.optim.AdamW(sam.parameters(), lr=.003)
    for _ in range(25):
        opt.zero_grad(set_to_none=True)
        sam(x, valid, prompt, y)["loss"].backward()
        opt.step()
    probs = sam.eval()(x, valid, prompt)["mask_probs"]
    assert probs[y].item() > .8 and probs[~y].mean() < .2


def test_sam_stage1_ddp_all_params_used_when_no_points():
    sam = ProteinSAMV2(16, 32, intermediate_size=32)
    for n in (16, 1):
        sam.zero_grad(set_to_none=True)
        x, prompt = torch.randn(2, n, 16), torch.randn(2, 32)
        valid = torch.ones(2, n, dtype=torch.bool)
        logits = sam(x, valid, prompt, point_positions=None)["mask_logits"]
        (logits.sum() * (0. if n == 1 else 1.)).backward()
        for name, param in sam.named_parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all(), name


def test_sam_padding_does_not_affect_gradients():
    sam = ProteinSAMV2(16, 32, intermediate_size=32).eval()
    x, prompt = torch.randn(3, 9, 16), torch.randn(3, 32, requires_grad=True)
    valid = torch.arange(9) < torch.tensor([9, 4, 0])[:, None]
    y = valid & (torch.arange(9) == 1)

    def run(fill):
        z = x.masked_fill(~valid[..., None], fill).requires_grad_()
        out = sam(z, valid, prompt, y, point_positions=torch.tensor([2, -1, 8]))
        grads = torch.autograd.grad(out["loss"], (z, prompt, *sam.parameters()))
        assert all(torch.isfinite(g).all() for g in grads)
        assert not grads[0][~valid].any()
        assert (out["mask_logits"][~valid] == -1e4).all()
        return out["mask_logits"], *grads

    baseline = run(0.)
    for fill in (1000., float("nan")):
        assert all(torch.equal(a, b) for a, b in zip(baseline, run(fill)))


def test_sparse_components_and_no_padding_bridge():
    x = torch.zeros(3, 40)
    x[0, [0, 3, 4, 6, 39]] = 1
    x[1, :31] = 1
    x[1, 15] = 0
    valid = torch.ones_like(x).bool()
    valid[0, 39] = False
    assert decode_masks_to_spans(x, valid) == [[(0, 1), (3, 5), (6, 7)], [(0, 31)], []]
    valid[1, 15] = False
    assert decode_masks_to_spans(x, valid)[1] == [(0, 15), (16, 31)]


def test_real_discovery_crop_and_store(tok, tmp_path):
    row = next(task_rows(DATA, "val", "discovery"))
    assert row["length"] == 8903 and len(row["target_instances"]) == 31
    with ESMFeatureStoreWriter(tmp_path, 2) as w:
        w.write(row["uid"], torch.arange(8903).view(-1, 1).expand(-1, 2))
    ds = SwissProtV2Dataset(tok, "val", feature_store=tmp_path, rows=[row], max_seq_len=1536)
    r = ds[0]
    assert len(r["sequence"]) == len(r["protein_features"]) == 1536
    assert r["window_start"] == 0
    assert len(r["target_masks"]) == r["answer"].count("<frag_position>") == 5
    assert r["answer"].index(row["target_instances"][0]["referring_description"]) < r["answer"].index("<frag_position>")
    for target, truth in zip(row["target_instances"], r["target_masks"]):
        assert truth.sum() == target["residue_count"]
    ds.answer_budget = len(encode(tok, r["answer"].split("\n")[0])) + 1
    assert len(ds[0]["target_masks"]) == 1 and ds[0]["answer"].endswith("<region_end>")
    with pytest.raises(ValueError):
        SwissProtV2Dataset(tok, "test")


def test_real_templates_and_collator(tok, tmp_path):
    ref = next(task_rows(DATA, "train", "referring"))
    rows = [ref]
    want = {0, 1, 2}
    for row in task_rows(DATA, "train", "grounding"):
        k = min(2, row["num_targets"])
        if k in want and row["length"] < 1536:
            rows.append(row)
            want.remove(k)
        if not want:
            break
    assert not want
    ds = SwissProtV2Dataset(tok, rows=rows)
    examples = list(ds)
    assert sum(r["answer"] == REJECTION for r in examples) == 1
    assert len(examples[0]["position_ref"]) == len(ref["spans"])
    batch = SwissProtV2Collator(tok, lambda seq: torch.randn(len(seq), 16))(examples)
    assert batch["protein_features"].shape[:2] == batch["protein_attention_mask"].shape
    ids = tok.convert_tokens_to_ids(SPECIAL_TOKENS)
    for i, r in enumerate(examples):
        n = r["prompt_length"]
        assert (batch["labels"][i, :n] == -100).all()
        assert (batch["input_ids"][i] == ids[0]).sum() == len(r["sequence"])
        assert (batch["input_ids"][i] == ids[1]).sum() == (4 if i == 0 else 0)
        assert (batch["labels"][i, 1:] == ids[2]).sum() == len(r["target_masks"])
        assert batch["labels"][i, n:n+len(encode(tok, r["answer"]))].tolist() == encode(tok, r["answer"])
    assert (batch["labels"][~batch["attention_mask"].bool()] == -100).all()
    assert ids[2] not in prompt_ids(tok, ref)
    assert len(weighted_sampler(rows)) == 4
    tok.save_pretrained(tmp_path)
    other = AutoTokenizer.from_pretrained(tmp_path, local_files_only=True)
    assert bind_tokens(other, text_config(QWEN)["vocab_size"]) == ids


def test_windows_and_jitter():
    items = [dict(spans=[(a, a+2)]) for a in [80, 81, 91, 0]]
    row = dict(task="grounding", target_instances=items, length=100)
    start, kept = choose_window(row, 16, False)
    assert len(kept) == 3 and 77 <= start <= 80
    assert choose_window(dict(row, target_instances=[]), 16, False) == (42, [])
    for spans in ([(3, 4)], [(3, 22)], [(0, 21), (25, 29)]):
        assert jitter(spans, 40) == spans
    assert weight_for(dict(spans=[(0, 1), (5, 6)])) == 4
    for _ in range(20):
        (a, b), = jitter([(6, 206)], 220)
        assert abs(a-6) <= 5 and abs(b-206) <= 5


@pytest.mark.parametrize("missing", ["lm_head.weight", "model.norm.weight", None])
def test_text_remap(tmp_path, missing):
    source = mock_checkpoint(tmp_path, missing)
    if missing:
        with pytest.raises(AssertionError, match=missing):
            ProteinQwen35ForCausalLM.from_qwen35_pretrained(tmp_path, dtype=torch.float32)
    else:
        m = ProteinQwen35ForCausalLM.from_qwen35_pretrained(tmp_path, dtype=torch.float32)
        assert not m.missing_keys
        for k, v in source.state_dict().items():
            assert torch.equal(m.state_dict()[k], v)
        assert m(input_ids=torch.tensor([[1, 3]])).logits.isfinite().all()


def frozen_snapshot(m, opt):
    tables = [m.get_input_embeddings(), m.get_output_embeddings()]
    params = {p for group in opt.param_groups for p in group["params"]}
    assert all(w in params for w in m.token_tables)
    assert all(not t.base_weight.requires_grad and t.base_weight not in params for t in tables)
    return [t.base_weight.detach().clone() for t in tables]


def check_frozen(m, opt, original):
    for layer, old in zip((m.get_input_embeddings(), m.get_output_embeddings()), original):
        assert layer.base_weight.grad is None and layer.base_weight not in opt.state
        assert torch.equal(layer.base_weight, old)
        assert opt.state[layer.extra_weight]["exp_avg"].shape == (5, 32)


def test_stage1_gradients_and_optimizer():
    m, _ = tiny()
    configure_stage(m, 1)
    opt = torch.optim.AdamW(optimizer_groups(m, 1e-3, 1e-5))
    b = batch()
    original = [w.detach().clone() for w in m.token_tables]
    frozen = frozen_snapshot(m, opt)
    prompts = []
    hook = m.protein_sam.register_forward_pre_hook(lambda mod, args: prompts.append(args[2].detach()))
    out = m(**b)
    hook.remove()
    assert len(prompts) == 1 and prompts[0].shape == (2, 32)
    torch.testing.assert_close(out.loss, out.ce_loss + 5 * out.position_loss)
    out.loss.backward()
    assert m.model.norm.weight.grad is None
    for w in m.token_tables:
        assert w.shape == (5, 32) and w.grad.abs().sum() > 0
    assert (m.lm_head.extra_weight.grad.abs().sum(1) > 0).all()
    for name in m.extra_modules:
        assert any(p.grad is not None and p.grad.abs().sum() for p in getattr(m, name).parameters())
    opt.step()
    for w, old in zip(m.token_tables, original):
        assert not torch.equal(w, old)
    check_frozen(m, opt, frozen)
    state = m.extract_non_lora_state_dict()
    for name in ("embed_tokens.new_rows", "lm_head.new_rows"):
        assert state[name].shape == (5, 32)
        assert state[name].untyped_storage().nbytes() == 5 * 32 * 4


def test_disjoint_mask_repulsion_training_only():
    model, _ = tiny()
    data = batch()
    calls = []
    hook = model.protein_sam.register_forward_hook(lambda m, args, out: calls.append(out))
    assert model.config.disjoint_mask_repulsion == 0.
    default = model(**data)
    assert default.repulsion_loss == 0 and not default.repulsion_loss.requires_grad
    assert torch.equal(default.loss, default.ce_loss + 5 * default.position_loss)
    model.config.disjoint_mask_repulsion = .25
    out = model(**data)
    assert len(calls) == 2 and out.position_loss is calls[-1]["loss"]
    probs = calls[-1]["mask_probs"]
    a, b = probs[:, :2]
    expected = 2 * (a * b).sum() / (a.sum() + b.sum() + 1e-6)
    assert out.repulsion_loss > 0
    torch.testing.assert_close(out.repulsion_loss, expected)
    torch.testing.assert_close(out.loss, out.ce_loss + 5 * out.position_loss + .25 * expected)
    probs.retain_grad()
    out.repulsion_loss.backward()
    assert probs.grad[:, :2].abs().sum() > 0 and not probs.grad[:, 2:].any()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.protein_sam.parameters())

    for target in (torch.tensor([1, 1]), torch.tensor([0, 0])):
        nested = model(**{**data, "target_masks": [[], [target, torch.tensor([0, 1])]]})
        assert nested.repulsion_loss == 0 and nested.position_loss is calls[-1]["loss"]
        assert torch.equal(nested.loss, nested.ce_loss + 5 * nested.position_loss)
    model.eval()
    evaluated = model(**data)
    hook.remove()
    assert len(calls) == 5 and evaluated.repulsion_loss == 0
    assert evaluated.position_loss is calls[-1]["loss"]
    assert torch.equal(evaluated.loss, evaluated.ce_loss + 5 * evaluated.position_loss)


def test_repulsion_averages_pairs_and_masks_padding():
    from models.protein_qwen35 import _disjoint_mask_repulsion
    # Three valid pairs for the first protein, one for the second. Padding
    # overlaps in both truth and predictions, and the last protein is a singleton.
    truth = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 0, 0]])
    valid = torch.tensor([[1, 1, 1], [1, 1, 0], [1, 1, 1]])
    p = torch.tensor([[.8, .2, .1]] * 3 + [[.1, .1, 1.]] * 2 + [[1., 0., 0.]], requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        penalty = _disjoint_mask_repulsion(p, truth, valid, [3, 2, 1], p.sum() * 0)
    expected = (3 * (2 * .69 / (2.2 + 1e-6)) + 2 * .02 / (.4 + 1e-6)) / 4
    assert penalty.item() == pytest.approx(expected)
    penalty.backward()
    assert not p.grad[3:5, 2].any() and not p.grad[-1].any()


def test_slots_shift_and_dummy():
    m, _ = tiny()
    b = batch()
    for key, value in (("position_refs", [None, None]), ("target_masks", [[], []]),
                       ("protein_attention_mask", torch.ones(2, 4))):
        with pytest.raises(AssertionError):
            m(**{**b, key: value})
    b["input_ids"][0, 4:8] = 50  # user-only position tokens must never reach SAM
    b["labels"][1, 2:] = 9
    b.update(position_refs=[None, None], target_masks=[[], []])
    out = m(**b)
    assert out.position_loss == 0
    out.loss.backward()
    for mod in [m.protein_sam, m.fragment_adapter]:
        assert all(p.grad is not None and p.grad.count_nonzero() == 0 for p in mod.parameters())


def test_generate_first_token_and_zero_steps():
    m, t = tiny()
    m.eval()
    args = dict(input_ids=torch.tensor([[48, 48, 48, 3]]), protein_features=torch.randn(1, 3, 16),
                protein_attention_mask=torch.ones(1, 3), attention_mask=torch.ones(1, 4).long())
    assert m.generate_with_grounding(t, **args, max_new_tokens=0)["per_sample_masks"] == [[]]
    seen = []
    hook = m.protein_sam.register_forward_pre_hook(lambda mod, a: seen.append(a[2].detach()))
    with torch.no_grad():
        expected = m(**args, output_hidden_states=True, use_cache=False).hidden_states[-1][:, -1]
    result = m.generate_with_grounding(t, **args, max_new_tokens=2, do_sample=False,
                                       prefix_allowed_tokens_fn=lambda i, ids: [50], window_start=[9])
    hook.remove()
    assert len(seen) == 1 and len(seen[0]) == 2
    torch.testing.assert_close(seen[0][:1], expected, atol=1e-5, rtol=1e-5)
    assert len(result["per_sample_masks"][0]) == 2
    for item in result["per_sample_masks"][0]:
        assert item["mask"].shape == (3,)
        assert item["absolute_spans"] == [(s+9, e+9) for s, e in item["spans"]]
    negative = m.generate_with_grounding(t, **args, max_new_tokens=1,
                                         prefix_allowed_tokens_fn=lambda i, ids: [1])
    assert negative["per_sample_masks"] == [[]]


@pytest.mark.parametrize("size", [1, 2])
@pytest.mark.parametrize("collapsed", [False, True])
@torch.no_grad()
def test_generation_norm_matches_all_hidden_states(size, collapsed):
    m, t = tiny()
    if collapsed:
        m.collapse_token_tables()
    m.eval()
    pos = m.config.frag_position_id
    ids = torch.tensor([[48, 48, 48, 3], [0, 0, 48, 4]])[:size]
    features = torch.randn(size, 3, 16)
    valid = torch.tensor([[True, True, True], [True, False, False]])[:size]
    attention = ids.ne(t.pad_token_id).long()
    offsets = [7, 20][:size]
    # Force an extra EOS ID on the short row. HF then fills its tail with
    # the marker itself, which must never be sent to SAM.
    tokens = [[pos, 8, pos, t.eos_token_id], [pos, 9]]
    generation = dict(max_new_tokens=4, do_sample=False, use_cache=True,
                      eos_token_id=[t.eos_token_id, 9], pad_token_id=pos,
                      prefix_allowed_tokens_fn=lambda b, seq: [tokens[b][min(len(seq), len(tokens[b]) - 1)]])
    old = m.generate(inputs_embeds=m.multimodal_embeddings(ids, features, valid),
                     attention_mask=attention, output_hidden_states=True,
                     return_dict_in_generate=True, **generation)
    if size > 1:
        assert old.sequences[1].tolist() == [pos, 9, pos, pos]
    states = torch.stack([step[-1][:, -1] for step in old.hidden_states], dim=1)
    rows = [0, 0] + ([1] if size > 1 else [])
    prompts = states[rows, [0, 2, 0][:len(rows)]]
    expected = m.protein_sam(features[rows], valid[rows], prompts)["mask_probs"]
    norm, sam = [], []
    norm_hook = m.model.norm.register_forward_hook(lambda mod, args, out: norm.append(out[:, -1].clone()))
    sam_hook = m.protein_sam.register_forward_pre_hook(lambda mod, args: sam.append(args[2]))
    try:
        out = m.generate_with_grounding(t, ids, features, valid, attention, window_start=offsets,
                                        **generation)
    finally:
        norm_hook.remove()
        sam_hook.remove()
    torch.testing.assert_close(torch.stack(norm, dim=1), states, atol=0, rtol=0)
    assert len(sam) == 1
    torch.testing.assert_close(sam[0], prompts, atol=0, rtol=0)
    assert out["generated_texts"] == t.batch_decode(tokens[:size], skip_special_tokens=False)
    assert [len(items) for items in out["per_sample_masks"]] == [2, 1][:size]
    flat = [item for items in out["per_sample_masks"] for item in items]
    for i, b in enumerate(rows):
        torch.testing.assert_close(flat[i]["probs"], expected[i, valid[b]], atol=0, rtol=0)
        assert flat[i]["absolute_spans"] == [(a + offsets[b], e + offsets[b]) for a, e in flat[i]["spans"]]


def test_generation_norm_cleanup_and_empty_output(monkeypatch):
    m, t = tiny()
    m.eval()
    args = dict(input_ids=torch.tensor([[48, 3], [48, 4]]), protein_features=torch.randn(2, 1, 16),
                protein_attention_mask=torch.ones(2, 1), attention_mask=torch.ones(2, 2).long())
    hooks = dict(m.model.norm._forward_hooks)
    empty = dict(generated_texts=["", ""], per_sample_masks=[[], []])
    assert m.generate_with_grounding(t, **args, max_new_tokens=0) == empty

    def fail(input_ids, scores):
        assert len(m.model.norm._forward_hooks) == len(hooks) + 1
        raise RuntimeError("interrupted after prefill")

    with pytest.raises(RuntimeError, match="interrupted after prefill"):
        m.generate_with_grounding(t, **args, max_new_tokens=2, logits_processor=[fail])
    assert dict(m.model.norm._forward_hooks) == hooks

    def no_steps(self, **kwargs):
        assert not kwargs.get("output_hidden_states")
        return SimpleNamespace(sequences=torch.empty((2, 0), dtype=torch.long))

    monkeypatch.setattr(Qwen3_5ForCausalLM, "generate", no_steps)
    assert m.generate_with_grounding(t, **args, max_new_tokens=2, output_hidden_states=True) == empty
    assert dict(m.model.norm._forward_hooks) == hooks


@torch.no_grad()
def test_bf16_lora_merge_rounds_only_the_sum():
    from scripts.merge_lora_v2 import merge_projections
    base, _ = tiny()
    model = configure_stage(base.bfloat16(), 2)
    layer = base.model.layers[1].self_attn.q_proj
    # Just above the midpoint between 1 and the next bf16 number. Rounding
    # the delta first would produce an exact tie and round the sum back to 1.
    layer.get_base_layer().weight[0, 0] = 1.
    a = layer.lora_A["default"].float().weight
    b = layer.lora_B["default"].float().weight
    a.zero_()
    b.zero_()
    a[0, 0] = 1.
    b[0, 0] = (2**-8 + 2**-20) / layer.scaling["default"]
    merged = merge_projections(model)
    weight = merged.model.layers[1].self_attn.q_proj.weight
    assert weight.dtype == torch.bfloat16 and weight[0, 0].item() == 1. + 2**-7
    assert not any("lora_" in name for name, _ in merged.named_parameters())


def test_stage2_lora_merge_and_reload(tmp_path, monkeypatch):
    from scripts import merge_lora_v2
    m, t = tiny()
    base, _ = tiny()
    base.load_state_dict(m.state_dict())
    model = configure_stage(m, 2)
    names = [name for name, _ in model.named_parameters() if "lora_A" in name]
    assert len(names) == 13 and all(".model.layers." in name for name in names)
    assert not any("in_proj_a" in n or "in_proj_b" in n for n in names)
    opt = torch.optim.AdamW(optimizer_groups(model, .001, .001))
    frozen = frozen_snapshot(m, opt)
    b = batch()
    model(**b).loss.backward()
    opt.step()
    check_frozen(m, opt, frozen)
    model.eval()
    path = tmp_path / "export"
    save_trainables(model, t, path)
    other = merge_model(base, path)
    torch.testing.assert_close(other(**b).loss, model(**b).loss)
    restore_trainables(model, path)
    # The two standalone probes must use the same frozen lm_head. On CUDA
    # changing requires_grad can change the bf16 last-token matmul.
    head_flags = []
    probe = merge_lora_v2.probe

    def record_head(model, batch):
        head = model.get_output_embeddings()
        if isinstance(head, torch.nn.Linear):
            head_flags.append(head.weight.requires_grad)
        return probe(model, batch)

    monkeypatch.setattr(merge_lora_v2, "probe", record_head)
    stats = export_merged(other, t, tmp_path / "merged")
    assert head_flags == [False, False]
    assert stats["reload_max_abs"] < 1e-5 and stats["collapse_max_abs"] < 1e-5
    standalone, info = ProteinQwen35ForCausalLM.from_pretrained(
        tmp_path / "merged", local_files_only=True, output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert isinstance(standalone.get_input_embeddings(), torch.nn.Embedding)
    assert isinstance(standalone.get_output_embeddings(), torch.nn.Linear)
    torch.testing.assert_close(standalone.eval()(**b).loss, model(**b).loss)


def test_stage2_distributed_restore_matches_peft(tmp_path, monkeypatch):
    from peft.utils import save_and_load

    base, tok = tiny()
    model = configure_stage(base, 2)
    trainable = {k: p for k, p in model.named_parameters() if p.requires_grad}
    assert any("lora_" in k for k in trainable) and set(base.token_tables) <= set(trainable.values())
    with torch.no_grad():
        for p in trainable.values():
            p.normal_(std=.02)  # Include initially zero LoRA B matrices and biases.
    expected = {k: p.detach().clone() for k, p in trainable.items()}
    save_trainables(model, tok, tmp_path)

    def reload():
        with torch.no_grad():
            for p in trainable.values():
                p.zero_()
        restore_trainables(model, tmp_path)
        return {k: p.detach().clone() for k, p in trainable.items()}

    reference = reload()
    assert all(torch.equal(reference[k], expected[k]) for k in trainable)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(save_and_load, "_maybe_shard_state_dict_for_tp",
                        lambda *args: pytest.fail("DDP must not enter the PEFT TP path"))
    restored = reload()
    assert all(torch.equal(restored[k], reference[k]) for k in trainable)

    path = tmp_path / "adapter_model.safetensors"
    saved = {k: v.clone() for k, v in load_file(path).items()}
    missing = next(iter(saved))
    save_file({k: v for k, v in saved.items() if k != missing}, path)
    with pytest.raises(ValueError, match="lora_"):
        restore_trainables(model, tmp_path)
    save_file({**saved, "unexpected.weight": torch.ones(1)}, path)
    with pytest.raises(ValueError, match="unexpected"):
        restore_trainables(model, tmp_path)


def test_stage2_optimizer_decay_and_learning_rates():
    base, _ = tiny()
    model = configure_stage(base, 2)
    defaults = optimizer_groups(model, 5e-5, 3e-6)
    assert len(defaults) == 3 and all(g["weight_decay"] == 0 for g in defaults)
    groups = optimizer_groups(model, 5e-5, 3e-6, weight_decay=.01)
    assert len(groups) == 5 and all(g["params"] for g in groups)
    sam, tables = set(base.protein_sam.parameters()), set(base.token_tables)
    seen = set()
    for group in groups:
        for p in group["params"]:
            assert p not in seen and p.requires_grad
            seen.add(p)
            assert group["lr"] == (3e-6 if p in sam else 5e-5)
            assert group["weight_decay"] == (.01 if p.ndim >= 2 and p not in tables else 0.)
    assert seen == {p for p in model.parameters() if p.requires_grad}
    assert tables <= seen and sam <= seen
    for invalid in (dict(lora_r=0), dict(lora_alpha=0), dict(lora_dropout=1.), dict(lora_dropout=-.1)):
        with pytest.raises(ValueError):
            configure_stage(base, 2, **invalid)


@pytest.mark.parametrize("lora", [{}, dict(lora_r=64, lora_alpha=128, lora_dropout=.05)])
def test_prenorm_stage2_merge_cli_and_reload(tmp_path, monkeypatch, capsys, lora):
    import ast
    from scripts import merge_lora_v2

    base, path, output = tmp_path / "base", tmp_path / "adapter", tmp_path / "merged"
    base.mkdir()
    mock_checkpoint(base)
    tok = tiny_tok()
    m = ProteinQwen35ForCausalLM.from_qwen35_pretrained(base, tok, fragment_adapter_arch="prenorm_qknorm")
    model = configure_stage(m, 2, **lora)
    peft = model.peft_config["default"]
    assert (peft.r, peft.lora_alpha, peft.lora_dropout) == ((64, 128, .05) if lora else (32, 64, .1))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(std=.001)
    save_trainables(model, tok, path)
    monkeypatch.setattr(sys, "argv", ["merge", "--model-path", str(base), "--checkpoint", str(path),
                                     "--output-dir", str(output), "--device", "cpu", "--check"])
    merge_lora_v2.main()
    stats = ast.literal_eval(capsys.readouterr().out.strip().splitlines()[-1])
    assert stats["reload_max_abs"] == 0.
    standalone = ProteinQwen35ForCausalLM.from_pretrained(output, local_files_only=True, dtype=torch.bfloat16)
    assert standalone.config.fragment_adapter_arch == "prenorm_qknorm"
    assert isinstance(standalone.fragment_adapter.cross_attention, PreNormCrossAttentionLayer)
    torch.testing.assert_close(standalone.fragment_adapter.state_dict(), m.fragment_adapter.state_dict(),
                               rtol=0, atol=0)


def stage0_grounding(mode, split="val", width=100, length=220, instances=None, **kwargs):
    if instances is None:
        instances = [dict(spans=[[5, 6], [95, 96]], ft_type="binding"),
                     dict(spans=[[0, 4]], ft_type="site"),
                     dict(spans=[[98, 108]], ft_type="domain"),
                     dict(spans=[[9, 10], [160, 161]], ft_type="binding")]
    row = dict(task="grounding", uid="A", length=length, split=split, is_positive=True,
               grounding_query="Locate the sites.", target_instances=instances)
    # The feature at each residue exposes its global index, including after cropping.
    features = SimpleNamespace(records={"A": dict(length=length)},
                               get=lambda uid, start, end: torch.arange(start, end)[:, None])
    prompts = {prompt_key(row): torch.ones(1, 32)}
    return Stage0Dataset(DATA, split, features, prompts, width, [row], mode, **kwargs)


def test_stage0_point_guided_foreground_and_noise(monkeypatch):
    ds = stage0_grounding("point_guided")
    assert len(ds) == 3 and ds.weights == [4., 2., 1.]
    for i, expected in enumerate(([5, 95], [0, 1, 2, 3], list(range(98, 108)))):
        x, _, truth, groups, point = ds[i]
        assert x[truth, 0].tolist() == expected
        assert x[point, 0].item() == (95, 1, 102)[i]
        assert groups == [True, i < 2, i == 0, False]
    # In a full-length crop the local coordinates are also the global coordinates.
    pocket = [dict(spans=[[5, 6], [95, 96]], ft_type="binding")]
    val = stage0_grounding("point_guided", length=100, instances=pocket)
    assert val[0][-1] == 95
    train = stage0_grounding("point_guided", "train", length=100, instances=pocket,
                             point_noise_std=0.)
    for _ in range(16):
        assert train[0][-1] in {5, 95}

    noisy = stage0_grounding("point_guided", "train", length=100, instances=pocket,
                             point_noise_std=20.)
    draws = iter([-300., -1.6, 0., 1.6, 300.])
    def noise(mu, std):
        assert (mu, std) == (0., 20.)
        return next(draws)
    monkeypatch.setattr("random.gauss", noise)
    monkeypatch.setattr("random.choice", lambda fg: fg[0])
    assert [noisy[0][-1] for _ in range(5)] == [0, 3, 5, 7, 99]


def test_stage0_semantic_union_and_hybrid_masks(monkeypatch):
    sem = stage0_grounding("semantic_only")
    assert len(sem) == 1
    x, _, union, groups, point = sem[0]
    assert x[0, 0] == 0 and point == -1 and groups == [True, False, True, False]
    assert union.nonzero().flatten().tolist() == [0, 1, 2, 3, 5, 95]
    # Neither the clipped [98,108) nor the visible part of the too-wide target belongs here.
    assert not union[98:].any() and not union[9]
    hybrid = stage0_grounding("hybrid", "train", null_position_prob=.5, point_noise_std=0.)
    assert len(hybrid) == 3
    draws = iter([.49, .5, .8, .1])
    monkeypatch.setattr("random.random", lambda: next(draws))
    data = collate([hybrid[1] for _ in range(4)])
    _, valid, _, y, groups, positions = data
    assert positions.tolist() == [-1, 1, 1, -1] and valid.all()
    assert torch.equal(y[0], union) and torch.equal(y[3], union)
    assert torch.equal(y[1], y[2]) and y[1].nonzero().flatten().tolist() == [0, 1, 2, 3]
    assert groups[:, 2].tolist() == [True, False, False, True]
    val = stage0_grounding("hybrid", null_position_prob=1.)
    assert val[1][-1] == 1 and torch.equal(val[1][2], y[1])


def test_stage0_semantic_window_and_domain_groups():
    domains = [dict(spans=[[85, 145]], ft_type="domain"), dict(spans=[[147, 197]], ft_type="domain")]
    def sample():
        return stage0_grounding("semantic_only", width=128, length=300, instances=domains)[0]
    x, _, truth, groups, _ = sample()
    assert x[0, 0] == 77 and truth.sum() == 110
    assert groups == [True, False, False, True]
    domains[1]["ft_type"] = "binding"
    assert sample()[3] == [True, False, False, False]
    # The first target is isolated. Only a later crop can include the other three.
    sites = [dict(spans=[[i, i + 1]], ft_type="site") for i in (0, 120, 160, 205)]
    ds = stage0_grounding("semantic_only", instances=sites)
    x, _, truth, groups, _ = ds[0]
    assert x[truth, 0].tolist() == [120, 160, 205] and groups == [True, True, False, False]
    assert torch.equal(x, ds[0][0])


def test_stage0_rejects_invalid_settings():
    for options in (dict(split="other"), dict(mode="invalid"), dict(width=2049), dict(width=0),
                    dict(null_position_prob=-.01), dict(null_position_prob=1.01),
                    dict(point_noise_std=-1.), dict(point_noise_std=float("nan"))):
        with pytest.raises(ValueError):
            stage0_grounding(**{"mode": "hybrid", **options})


def test_stage0_window_limit():
    domain = [dict(spans=[[1, 2049]], ft_type="domain")]
    ds = stage0_grounding("point_guided", width=2048, length=2050, instances=domain)
    x, _, truth, _, _ = ds[0]
    assert len(x) == 2048 and x[0, 0] == 1 and truth.all()


@pytest.mark.parametrize("world", [2, 4])
def test_stage0_prompt_hash_sharding_and_resume(tmp_path, monkeypatch, world):
    from scripts import precompute_qwen_stage0_prompts as prompts

    encoded = []

    class StubTextModel(torch.nn.Module):
        config = SimpleNamespace(vocab_size=48, hidden_size=1)

        def resize_token_embeddings(self, size, mean_resizing):
            self.embedding = torch.nn.Embedding(size, 1)

        def get_input_embeddings(self):
            return self.embedding

        def model(self, input_ids, attention_mask, use_cache):
            # With tiny_tok each numeric query is its own first token.
            encoded.extend(input_ids[:, 0].tolist())
            return SimpleNamespace(last_hidden_state=input_ids.cumsum(1).float().unsqueeze(-1))

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: tiny_tok())
    monkeypatch.setattr(prompts, "frozen_text_model", lambda _: StubTextModel())
    # Duplicates straddle odd/even rows, batch boundaries and splits. Exclude the final query.
    queries = [3, 3, 5, 4, 9, 5, 4, 9, 3, 6]
    rows = [dict(uid=str(i), split="train" if i < 5 else "val", task="grounding",
                 grounding_query=str(q)) for i, q in enumerate(queries)]
    limit = len(rows) - 1
    keys = {int(r["grounding_query"]): prompt_key(r) for r in rows[:limit]}
    single, multi = tmp_path / "single", tmp_path / "multi"
    assert precompute(rows, single, "stub", 2, limit, "cpu") == len(keys)
    assert sorted(encoded) == sorted(keys)

    def run(rank):
        encoded.clear()
        return precompute(iter(rows), multi, "stub", 2, limit, "cpu", shard_rank=rank, num_shards=world)

    shards = []
    for rank in range(world):
        expected = {key for key in keys.values() if int(key[:16], 16) % world == rank}
        if world == 2:
            assert expected
        assert run(rank) == len(expected)
        shards.append({keys[q] for q in encoded})
        assert shards[-1] == expected and len(encoded) == len(expected)
    assert sum(map(len, shards)) == len(set().union(*shards)) == len(keys)
    assert (multi / "index.json").is_file()

    reference = ESMFeatureStore(single)

    def check_merged():
        merged = ESMFeatureStore(multi)
        assert set(merged.records) == set(reference.records) == set(keys.values())
        for key in keys.values():
            assert torch.equal(merged.get(key), reference.get(key))

    check_merged()
    for rank in range(world):
        assert run(rank) == len(shards[rank])
        assert not encoded
    check_merged()


def test_stage0_adamw_param_groups_and_grad_norm():
    sam = ProteinSAMV2(32, 48, num_heads=4, intermediate_size=64, dropout=0.)
    opt = build_stage0_optimizer(sam, lr=2e-5, weight_decay=0.01, beta2=0.98, adam_eps=1e-6)
    params = [p for p in sam.parameters() if p.requires_grad]
    decay, no_decay = opt.param_groups
    assert decay["weight_decay"] == 0.01 and no_decay["weight_decay"] == 0.
    assert set(decay["params"]) == {p for p in params if p.ndim == 2}
    assert set(no_decay["params"]) == {p for p in params if p.ndim != 2}
    assert len(decay["params"]) + len(no_decay["params"]) == len(params)
    for group in opt.param_groups:
        assert group["betas"] == (0.9, 0.98) and group["eps"] == 1e-6

    data = collate([(torch.randn(n, 32), torch.randn(48), torch.arange(n) == 3,
                     [True, True, False, False], 3) for n in (16, 12)])
    x, valid, prompt, y, _, points = data
    loss = sam(x, valid, prompt, y, point_positions=points)["loss"]
    grads = torch.autograd.grad(loss, params)
    expected = torch.cat([g.flatten() for g in grads]).norm().item()
    assert expected > 1.
    stats = {}
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.)
    result = update(sam, data, opt, sched, torch.device("cpu"), stats=stats)
    assert isinstance(result, float) and result == loss.item()
    assert stats["gnorm"] == pytest.approx(expected, rel=1e-5)
    assert torch.cat([p.grad.flatten() for p in params]).norm() <= 1.00001


def test_stage0_real_rows_and_frozen_prompts(tmp_path):
    root = tmp_path / "tiny"
    root.mkdir()
    mock_checkpoint(root)
    tok = tiny_tok()
    tok.save_pretrained(root)
    rows = list(itertools.islice(task_rows(DATA, "train", "referring"), 4))
    val_rows = list(itertools.islice((r for r in task_rows(DATA, "val", "referring")
                                      if r["length"] <= 340 and not r.get("is_temporal_new")), 2))
    assert len(val_rows) == 2
    out = tmp_path / "prompts"
    count = precompute(rows + rows + val_rows, out, root, 2, device="cpu")
    assert count == len(set(map(prompt_key, rows + val_rows)))
    with ESMFeatureStoreWriter(tmp_path / "x", 16) as w:
        for r in rows + val_rows:
            if r["uid"] not in w.records:
                w.add(r["uid"], torch.randn(r["length"], 16))
    features, prompts = ESMFeatureStore(tmp_path / "x"), ESMFeatureStore(out)
    ds = Stage0Dataset(DATA, "train", features, prompts, rows=rows)
    assert ds.width == 2048 and ds.null_position_prob == 0.20
    data = collate(list(ds))
    assert len(data) == 6 and data[-1].dtype == torch.long and data[-1].shape == (len(ds),)
    model = ProteinSAMV2(16, 32, intermediate_size=16)
    opt = torch.optim.AdamW(model.parameters())
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: lr_factor(i, 2, 6))
    assert opt.param_groups[0]["lr"] == .0005 and lr_factor(6, 2, 6) == 0
    assert math.isfinite(update(model, data, opt, schedule, torch.device("cpu")))
    assert opt.param_groups[0]["lr"] == .001
    for mode in ("point_guided", "semantic_only"):
        val = Stage0Dataset(DATA, "val", features, prompts, rows=val_rows, mode=mode)
        batch = collate(list(val))
        assert (batch[-1] == -1).all() if mode == "semantic_only" else (batch[-1] >= 0).all()
        metrics = evaluate(model, [batch], torch.device("cpu"))
        assert metrics["Overall"]["n"] == len(val_rows)
        assert all(0 <= metrics["Overall"][name] <= 1 for name in ("F1", "IoU"))


def test_stage0_combined_f1_fallbacks():
    def metrics(f1):
        return {"Overall": {"F1": f1}}
    assert combined_f1(metrics(.25), metrics(.75)) == .5
    assert combined_f1(metrics(None), metrics(.75)) == .75
    assert combined_f1(metrics(0.), metrics(None)) == 0.
    assert combined_f1(metrics(None), metrics(None)) == -1.


def test_stage0_resume_matches_uninterrupted_and_stage1(tmp_path):
    def fresh():
        model = ProteinSAMV2(16, 32, intermediate_size=32)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: lr_factor(i, 2, 8))
        return model, opt, sched

    device = torch.device("cpu")
    data = collate([(torch.randn(n, 16), torch.randn(32), torch.arange(n) == 2,
                     [True, True, False, False], pos) for n, pos in [(7, 2), (5, -1)]])
    model, opt, sched = fresh()
    for _ in range(2):
        update(model, data, opt, sched, device, check_grad=True)
    path = tmp_path / "last_checkpoint.pt"
    save_resume_checkpoint(path, model, opt, sched, epoch=1, step=2, best=.625,
                           args=SimpleNamespace(output_dir=tmp_path))
    assert path.exists() and not path.with_name(path.name + ".tmp").exists()
    restored, opt2, sched2 = fresh()
    state = load_resume_checkpoint(path, restored, opt2, sched2, map_location=device)
    assert (state["epoch"], state["step"], state["best"]) == (1, 2, .625)
    assert state["init_args"] == model.init_args
    assert sched2.last_epoch == sched.last_epoch == 2
    assert sched2.state_dict() == sched.state_dict()
    assert any(s["exp_avg"].abs().max() > 0 for s in opt2.state.values())
    torch.testing.assert_close(opt2.state_dict(), opt.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)

    # Compare one stochastic step, including dropout, after a fresh process would reload.
    expected = update(model, data, opt, sched, device)
    restored, opt2, sched2 = fresh()
    load_resume_checkpoint(path, restored, opt2, sched2, map_location="cpu")
    assert update(restored, data, opt2, sched2, device) == expected
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(opt2.state_dict(), opt.state_dict(), rtol=0, atol=0)
    assert sched2.state_dict() == sched.state_dict()

    best = tmp_path / "best.pt"
    restored.save_model(best)
    snapshot = torch.load(best, weights_only=True, map_location="cpu")
    assert set(snapshot) == {"init_args", "model_state_dict"}
    stage1, _ = tiny()
    stage1.protein_sam.load_state_dict(ProteinSAMV2.load_model(best).state_dict(), strict=True)
    torch.testing.assert_close(stage1.protein_sam.state_dict(), restored.state_dict(), rtol=0, atol=0)


def test_stage0_cli_dual_validation_and_resume(tmp_path, monkeypatch, capsys):
    from scripts import train_stage0_proteinsam_v2 as stage0

    def rows(root, split, task):
        if task == "grounding":
            yield dict(split=split, task=task, uid=split, length=12, is_positive=True,
                       grounding_query="Locate both sites.", target_instances=[
                           dict(spans=[[1, 2]], ft_type="site"), dict(spans=[[9, 11]], ft_type="site")])

    with ESMFeatureStoreWriter(tmp_path / "features", 16) as writer:
        for split in ("train", "val"):
            writer.write(split, torch.randn(12, 16))
    with ESMFeatureStoreWriter(tmp_path / "prompts", 32) as writer:
        row = next(rows(None, "train", "grounding"))
        writer.write(prompt_key(row), torch.randn(1, 32))
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setattr(stage0, "_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(stage0, "ProteinSAMV2", lambda: ProteinSAMV2(16, 32, intermediate_size=32))
    monkeypatch.setattr(stage0, "task_rows", rows)
    out = tmp_path / "run"
    argv = ["stage0", "--feature-store", str(tmp_path / "features"),
            "--prompt-store", str(tmp_path / "prompts"), "--output-dir", str(out),
            "--epochs", "3", "--batch-size", "1", "--workers", "0", "--max-steps", "3",
            "--point-noise-std", "0"]
    monkeypatch.setattr(sys, "argv", argv)

    def interrupt_after_save(*args):
        save_resume_checkpoint(*args)
        raise InterruptedError("after epoch zero")

    with monkeypatch.context() as context:
        context.setattr(stage0, "save_resume_checkpoint", interrupt_after_save)
        with pytest.raises(InterruptedError, match="after epoch zero"):
            stage0.main()
    path = out / "last_checkpoint.pt"
    first = torch.load(path, weights_only=True)
    assert first["train_args"]["max_seq_len"] == 2048
    assert first["train_args"]["null_position_prob"] == 0.20
    assert first["train_args"]["warmup_steps"] == 1000 and first["train_args"]["lr"] == 2e-5
    decay, no_decay = first["optimizer_state_dict"]["param_groups"]
    assert decay["weight_decay"] == 0.01 and no_decay["weight_decay"] == 0.
    assert decay["betas"] == (0.9, 0.98) and decay["eps"] == 1e-6
    assert (first["epoch"], first["step"]) == (0, 2)
    argv.append("--resume")
    stage0.main()
    stage0.main()  # Already at --max-steps, even though another epoch is configured.
    last = torch.load(path, weights_only=True)
    assert (last["epoch"], last["step"]) == (1, 3)
    assert last["scheduler_state_dict"]["last_epoch"] == 3
    lines = capsys.readouterr().out.splitlines()
    steps = [line for line in lines if line.startswith("step ")]
    assert len(steps) == 3 and all(" gnorm " in line and " pos_scale " in line for line in steps)
    reports = [json.loads(line[4:]) for line in lines if line.startswith("val {")]
    assert [(m["epoch"], m["step"]) for m in reports] == [(0, 2), (1, 3)]
    for m in reports:
        point, sem = m["point_guided"]["Overall"], m["semantic_only"]["Overall"]
        assert (point["n"], sem["n"]) == (2, 1)
        assert m["combined_f1"] == .5 * (point["F1"] + sem["F1"])
    best = max(reports, key=lambda m: m["combined_f1"])
    assert last["best"] == best["combined_f1"]
    assert json.loads((out / "best.json").read_text()) == best
    snapshot = first if best["epoch"] == 0 else last
    torch.testing.assert_close(ProteinSAMV2.load_model(out / "best.pt").state_dict(),
                               snapshot["model_state_dict"], rtol=0, atol=0)


def test_stage0_cli_mid_epoch_resume(tmp_path, monkeypatch, capsys):
    from scripts import train_stage0_proteinsam_v2 as stage0

    # Seven samples give four steps, including a partial last batch and random crops.
    row = dict(task="grounding", uid="A", length=20, is_positive=True,
               grounding_query="Locate the sites.", target_instances=[
                   dict(spans=[[i, i + 1]], ft_type="site") for i in range(2, 16, 2)])
    x = torch.randn(20, 16)
    features = SimpleNamespace(records={"A": dict(length=20)}, get=lambda uid, lo, hi: x[lo:hi])
    prompts = {prompt_key(row): torch.randn(1, 32)}
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setattr(stage0, "_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(stage0, "ProteinSAMV2", lambda: ProteinSAMV2(16, 32, intermediate_size=32))
    monkeypatch.setattr(stage0, "ESMFeatureStore", {"features": features, "prompts": prompts}.__getitem__)
    monkeypatch.setattr(stage0, "task_rows", lambda root, split, task:
                        [dict(row, split=split)] if task == "grounding" else [])
    argv = ["stage0", "--feature-store", "features", "--prompt-store", "prompts",
            "--epochs", "2", "--batch-size", "2", "--workers", "0", "--max-seq-len", "12",
            "--output-dir"]
    reference, out = tmp_path / "reference", tmp_path / "resumed"

    def reports():
        return [json.loads(line[4:]) for line in capsys.readouterr().out.splitlines()
                if line.startswith("val {")]

    monkeypatch.setattr(sys, "argv", argv + [str(reference)])
    stage0.main()
    expected = torch.load(reference / "last_checkpoint.pt", weights_only=True)
    expected_reports = reports()
    assert [(m["epoch"], m["step"]) for m in expected_reports] == [(0, 4), (1, 8)]

    saves = []

    def interrupt_once(*args, **kwargs):
        save_resume_checkpoint(*args, **kwargs)
        saves.append(torch.load(out / "last_checkpoint.pt", weights_only=True))
        if len(saves) == 1:
            raise InterruptedError("preempted")

    monkeypatch.setattr(stage0, "save_resume_checkpoint", interrupt_once)
    argv += [str(out), "--save-every-steps", "2"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(InterruptedError, match="preempted"):
        stage0.main()
    assert not reports()
    argv.append("--resume")
    stage0.main()
    assert [(s["epoch"], s["step"], s["in_epoch_step"], s["epoch_completed"]) for s in saves] == [
        (0, 2, 2, False), (0, 4, 0, True), (1, 6, 2, False), (1, 8, 0, True)]
    assert reports() == expected_reports
    actual = saves[-1]
    assert actual["step"] == expected["step"] == 8
    assert actual["best"] == expected["best"]
    assert actual["scheduler_state_dict"] == expected["scheduler_state_dict"]
    for key in ("model_state_dict", "optimizer_state_dict"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    assert (out / "best.json").read_bytes() == (reference / "best.json").read_bytes()


def _mock_stage0(monkeypatch, seen):
    from scripts import train_stage0_proteinsam_v2 as stage0

    class Synthetic:
        width = 24
        items = [(str(i), None, 3 + i % 28) for i in range(53)]
        weights = [float(i % 3 + 1) for i in range(53)]

        def __init__(self, *args, mode="hybrid", **kwargs):
            self.mode = mode

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            if self.mode == "hybrid":
                seen.append(i)
            n = min(self.width, self.items[i][2])
            return (torch.ones(n, 16), torch.ones(32), torch.arange(n) == 0,
                    [True, True, False, False], -1)

    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setattr(stage0, "_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(stage0, "ProteinSAMV2", lambda: ProteinSAMV2(16, 32, intermediate_size=16))
    monkeypatch.setattr(stage0, "ESMFeatureStore", lambda path: None)
    monkeypatch.setattr(stage0, "Stage0Dataset", Synthetic)
    return stage0, Synthetic()


def test_stage0_length_bucket_determinism_and_mid_epoch_resume(tmp_path, monkeypatch):
    import random

    seen = []
    stage0, train = _mock_stage0(monkeypatch, seen)
    a = SimpleNamespace(seed=42, batch_size=3, length_bucket_mult=4)
    world, epoch = 4, 2
    n = math.ceil(len(train) / world)
    draw = torch.multinomial(torch.tensor(train.weights), n * world, replacement=True,
                             generator=torch.Generator().manual_seed(a.seed + epoch)).tolist()
    ranks = [stage0.epoch_indices(train, a, epoch, r, world) for r in range(world)]
    assert all(len(ids) == n for ids in ranks)
    assert sorted(itertools.chain(*ranks)) == sorted(draw)
    length = lambda i: min(train.width, train.items[i][2])
    batches = []
    for i in range(0, len(draw), 48):
        ordered = sorted(draw[i:i + 48], key=length)
        batches.extend(ordered[j:j + 12] for j in range(0, len(ordered), 12))
    tail = batches.pop()
    random.Random(a.seed + epoch * 100003 + 7).shuffle(batches)
    assert len(tail) == 8
    for step, chunk in enumerate([*batches, tail]):
        local = [ids[step * 3:step * 3 + 3] for ids in ranks]
        assert local == [chunk[r::world] for r in range(world)]
        assert [max(map(length, ids)) for ids in local] == list(map(length, chunk[-world:]))
    for r, ids in enumerate(ranks):
        assert stage0.epoch_indices(train, a, epoch, r, world) == ids
    a.length_bucket_mult = 0
    assert stage0.epoch_indices(train, a, epoch, 2, world) == draw[2::world]

    # Exercise the actual CLI slice across a mid-epoch stop, including a short final batch.
    a.length_bucket_mult = 4
    expected = stage0.epoch_indices(train, a, 0, 0, 1)
    args = ["stage0", "--feature-store", "x", "--prompt-store", "p", "--output-dir", str(tmp_path),
            "--epochs", "1", "--workers", "0", "--batch-size", "3", "--length-bucket-mult", "4"]
    monkeypatch.setattr(sys, "argv", args + ["--max-steps", "5"])
    stage0.main()
    ckpt = torch.load(tmp_path / "last_checkpoint.pt", weights_only=True)
    assert ckpt["in_epoch_step"] == 5 and not ckpt["epoch_completed"]
    assert seen == expected[:15]
    monkeypatch.setattr(sys, "argv", args + ["--resume"])
    stage0.main()
    assert seen == expected
    assert torch.load(tmp_path / "last_checkpoint.pt", weights_only=True)["epoch_completed"]


def test_stage0_probe_gate_pass_and_fail_exit(tmp_path, monkeypatch, capsys):
    stage0, train = _mock_stage0(monkeypatch, [])
    args = ["stage0", "--feature-store", "x", "--prompt-store", "p", "--epochs", "1",
            "--batch-size", "20", "--workers", "0", "--probe-at-step", "2", "--output-dir"]
    calls = []
    values = dict(std=.06, point=.4, sem=.3, short=.15, disc=.15)

    def evaluate(model, loader, device):
        calls.append(loader.dataset.mode)
        result = {k: dict(n=1, F1=.2, IoU=.1) for k in stage0.GROUPS}
        result["prob_std"] = values["std"]
        result["Overall"]["F1"] = values["point" if calls[-1] == "point_guided" else "sem"]
        result["1-5 aa"]["F1"] = values["short"]
        result["discontinuous"]["F1"] = values["disc"]
        return result

    monkeypatch.setattr(stage0, "evaluate", evaluate)
    for key, bad in [("std", .05), ("point", .3), ("short", .149), ("disc", .149)]:
        out = tmp_path / key
        calls.clear()
        with monkeypatch.context() as ctx:
            ctx.setitem(values, key, bad)
            ctx.setattr(sys, "argv", args + [str(out), "--max-steps", "2"])
            with pytest.raises(SystemExit) as err:
                stage0.main()
            assert err.value.code == 2
        log = capsys.readouterr().out
        assert "probe_val {" in log and "PROBE_GATE_FAILED" in log
        assert calls == ["point_guided", "semantic_only"]
        state = torch.load(out / "last_checkpoint.pt", weights_only=True)
        assert state["step"] == 2 and not state["epoch_completed"] and (out / "best.json").is_file()

    calls.clear()
    out = tmp_path / "passed"
    monkeypatch.setattr(sys, "argv", args + [str(out)])
    stage0.main()
    assert calls == ["point_guided", "semantic_only"] * 2
    log = capsys.readouterr().out
    assert "PROBE_GATE_PASSED" in log and "semantic_only prob_std=" in log
    state = torch.load(out / "last_checkpoint.pt", weights_only=True)
    assert state["step"] == math.ceil(len(train) / 20) and state["epoch_completed"]
    monkeypatch.setattr(sys, "argv", args + [str(out), "--resume"])
    stage0.main()
    assert "probe_val" not in capsys.readouterr().out


def test_stage0_prob_std_ignores_padding_and_short_rows():
    probs = torch.tensor([[.1, .9, .7], [.4, .4, .4], [.1, .3, .4], [.2, .5, .7]])
    valid = torch.arange(3) < torch.tensor([2, 3, 1, 0])[:, None]
    model = torch.nn.Identity()
    model.forward = lambda *a, **kw: dict(mask_probs=probs, mask_predictions=probs >= .5)
    groups = torch.ones(4, 4, dtype=torch.bool)
    batch = (probs, valid, probs, valid, groups, torch.full((4,), -1))
    assert evaluate(model, [batch], torch.device("cpu"))["prob_std"] == pytest.approx(.2)
    assert evaluate(model, [], torch.device("cpu"))["prob_std"] == 0.


@pytest.mark.parametrize("option, value", [
    ("--save-every-steps", "-1"), ("--max-steps", "-1"), ("--probe-at-step", "-1"),
    ("--length-bucket-mult", "-1"), ("--weight-decay", "-1"), ("--beta2", "0"),
    ("--beta2", "1"), ("--adam-eps", "0"),
])
def test_stage0_cli_rejects_invalid_settings(monkeypatch, tmp_path, option, value):
    from scripts import train_stage0_proteinsam_v2 as stage0

    monkeypatch.setattr(sys, "argv", ["stage0", "--feature-store", "unused", "--prompt-store", "unused",
                                     "--output-dir", str(tmp_path), option, value])
    with pytest.raises(ValueError, match=option):
        stage0.main()


def test_stage0_checkpoint_keeps_previous_file_on_failed_save(tmp_path, monkeypatch):
    model = ProteinSAMV2(16, 32, intermediate_size=32)
    opt = torch.optim.AdamW(model.parameters())
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 1.)
    path = tmp_path / "last_checkpoint.pt"
    save_resume_checkpoint(path, model, opt, sched, 0, 2, .2)
    original = path.read_bytes()

    def fail(state, target):
        assert target.parent == path.parent and target.suffix == ".tmp"
        target.write_bytes(b"interrupted")
        raise OSError("interrupted write")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError, match="interrupted write"):
        save_resume_checkpoint(path, model, opt, sched, 1, 4, .4)
    assert path.read_bytes() == original and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("stage", [1, 2])
def test_trainer_resume(tmp_path, stage):
    m, t = tiny()
    m = configure_stage(m, stage)
    args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to="none", warmup_steps=.06,
                             max_steps=1, per_device_train_batch_size=1, remove_unused_columns=False,
                             save_strategy="steps", save_steps=1, label_names=["labels"],
                             eval_strategy="steps", eval_steps=1, prediction_loss_only=True,
                             load_best_model_at_end=True, metric_for_best_model="eval_loss",
                             activation_checkpointing=True, activation_checkpointing_kwargs={"use_reentrant": False})
    trainer = FragTrainer(model=m, args=args, sam_lr=1e-5, processing_class=t,
                          data_collator=lambda items: items[0], train_dataset=[batch()], eval_dataset=[batch()])
    trainer.train()
    path = tmp_path / "checkpoint-1"
    assert (path / "non_lora_trainables.pt").exists()
    assert (path / "optimizer.pt").exists()
    args.max_steps = 2
    trainer.train(resume_from_checkpoint=str(path))
    assert trainer.state.global_step == 2


def test_actual_shifted_prompts_and_mask_order():
    m, _ = tiny()
    m.eval()
    b = batch()
    recorded = []
    handle = m.protein_sam.register_forward_pre_hook(lambda mod, args: recorded.append(args))
    with torch.no_grad():
        x = m.multimodal_embeddings(b["input_ids"], b["protein_features"],
                                    b["protein_attention_mask"], b["position_refs"])
        expected = m.model(inputs_embeds=x, attention_mask=b["attention_mask"],
                           use_cache=False).last_hidden_state
        m(**b)
    handle.remove()
    features, valid, prompts, labels = recorded[0]
    torch.testing.assert_close(prompts, expected[1, [3, 6]])
    assert valid.tolist() == [[1, 1, 0, 0]] * 2
    assert labels.tolist() == [[1, 0, 0, 0], [0, 1, 0, 0]]


def test_no_partial_positive_and_orphan_windows(tok):
    r = next(task_rows(DATA, "train", "grounding"))
    with pytest.warns(UserWarning, match="skipped 1"):
        ds = SwissProtV2Dataset(tok, rows=[r], max_seq_len=5, sequences={})
    assert len(ds) == 0 and ds.skipped == 1
    row = next(task_rows(DATA, "val", "discovery"))
    ds = SwissProtV2Dataset(tok, "val", rows=[row], max_discovery_targets=2)
    d = ds[0]
    assert len(d["sequence"]) == 2048
    assert len(d["target_masks"]) == d["answer"].count("<frag_position>") == 2
    assert "ignore_spans" not in d
    for truth, t in zip(d["target_masks"], row["target_instances"]):
        indices = [i for a, b in t["spans"] for i in range(a, b)]
        assert (truth.nonzero().flatten() + d["window_start"]).tolist() == indices


def test_bf16_checkpoint_and_token_binding(tmp_path):
    mock_checkpoint(tmp_path)
    tok = tiny_tok()
    m = ProteinQwen35ForCausalLM.from_qwen35_pretrained(tmp_path, tok)
    assert m.dtype == torch.bfloat16 and m.config.vocab_size == 53
    assert m.generation_config.eos_token_id == [1, 0]
    assert not any(p.is_meta for p in m.parameters())
    with torch.no_grad():
        result = m.eval()(**batch())
    assert torch.isfinite(result.loss)


@torch.no_grad()
def test_bf16_rotary_frequencies_survive_reload(tmp_path):
    source = mock_checkpoint(tmp_path)
    model = ProteinQwen35ForCausalLM.from_qwen35_pretrained(tmp_path).eval()
    model.save_pretrained(tmp_path / "standalone")
    loaded = ProteinQwen35ForCausalLM.from_pretrained(
        tmp_path / "standalone", local_files_only=True, dtype=torch.bfloat16).eval()
    for name in ("inv_freq", "original_inv_freq"):
        expected = getattr(source.model.rotary_emb, name)
        for m in (model, loaded):
            actual = getattr(m.model.rotary_emb, name)
            assert actual.dtype == torch.float32 and torch.equal(actual, expected)
    ids = torch.randint(1, 48, (1, 128))
    torch.testing.assert_close(model(input_ids=ids, use_cache=False).logits,
                               loaded(input_ids=ids, use_cache=False).logits, atol=1e-5, rtol=1e-5)


def test_deepspeed_config():
    config = json.loads((REPO_ROOT / "scripts/zero2_gpu_only.json").read_text())
    zero = config["zero_optimization"]
    assert zero["stage"] == 2 and zero["overlap_comm"] and zero["contiguous_gradients"]
    assert "offload" not in json.dumps(config)


def test_legacy_adapter_state_dict():
    m = HierarchicalFragmentAdapter(16, 32, 4, 4, 2, 0)
    old = m.state_dict()
    for name in ("fg_size_emb", "span_width_emb", "gap_emb", "num_segs_emb", "abs_ratio_emb"):
        del old["position_encoder." + name + ".weight"]
    key = "position_encoder.overlap_emb.weight"
    old[key] = old[key][:2]
    m.load_state_dict(old, strict=True)
    torch.testing.assert_close(m.position_encoder.overlap_emb.weight[2], old[key][1])
    assert m(torch.randn(30, 16), (2, 5)).shape == (4, 32)


def test_real_esm_tokenizer_rotary_beyond_1024():
    from transformers import EsmConfig, EsmModel
    config = EsmConfig.from_pretrained(ESM, local_files_only=True)
    config.num_hidden_layers = 1
    config.hidden_size = 16
    config.num_attention_heads = 2
    config.intermediate_size = 24
    model = EsmModel(config, add_pooling_layer=False).eval()
    tokenizer = AutoTokenizer.from_pretrained(ESM, local_files_only=True)
    x = extract_sequence("ACDE" * 384, tokenizer, model, window_size=1536)
    assert x.shape == (1536, 16) and torch.isfinite(x).all()


def test_real_tokenizer_to_tiny_qwen(tok):
    r = next(task_rows(DATA, "train", "referring"))
    g = next(task_rows(DATA, "train", "grounding"))
    d = next(task_rows(DATA, "train", "discovery"))
    ds = SwissProtV2Dataset(tok, rows=[r, g, d])
    inputs = SwissProtV2Collator(tok, lambda seq: torch.randn(len(seq), 16))(list(ds))
    config = cfg()
    config.vocab_size = text_config(QWEN)["vocab_size"]
    m = ProteinQwen35ForCausalLM(config).eval()
    m.bind_special_tokens(tok)
    with torch.no_grad():
        result = m(**inputs)
    assert torch.isfinite(result.loss) and result.position_loss > 0


@pytest.mark.parametrize("inference", [False, True])
def test_offline_collator_preserves_feature_store(tok, tmp_path, inference):
    rows = []
    for r in task_rows(DATA, "train", "referring"):
        if r["length"] < 512 and (not rows or r["length"] != rows[0]["length"]):
            rows.append(r)
        if len(rows) == 2:
            break
    with ESMFeatureStoreWriter(tmp_path) as writer:
        for i, row in enumerate(rows, 1):
            writer.write(row["uid"], torch.full((row["length"], 2560), i, dtype=torch.bfloat16))
    store = ESMFeatureStore(tmp_path)
    ds = SwissProtV2Dataset(tok, "train", feature_store=store, rows=rows)
    collator = SwissProtV2Collator(tok, online_encoder=None, inference=inference)
    examples = list(ds)
    inputs = collator(examples)
    assert "protein_features" in inputs and "sequences" not in inputs
    features = inputs["protein_features"]
    assert features.shape == (2, max(r["length"] for r in rows), 2560)
    assert features.dtype == torch.bfloat16
    for i, r in enumerate(rows):
        valid = inputs["protein_attention_mask"][i]
        assert torch.equal(features[i, valid], store.get(r["uid"]))
        assert not features[i, ~valid].count_nonzero()
    mixed = dict(examples[1])
    del mixed["protein_features"]
    for bad in ([examples[0], mixed], [mixed, examples[0]]):
        with pytest.raises(ValueError, match="inconsistent"):
            collator(bad)
    with pytest.raises(ValueError, match="dtype"):
        collator([examples[0], dict(examples[1], protein_features=features[1].float())])
    with pytest.raises(ValueError, match="empty"):
        collator([])


def test_split_table_equivalence_and_rebind():
    m = ProteinQwen35ForCausalLM(cfg())
    t = tiny_tok()
    original_ptrs = [w.weight.data_ptr() for w in (m.get_input_embeddings(), m.get_output_embeddings())]
    m.bind_special_tokens(t)
    emb, head = m.get_input_embeddings(), m.get_output_embeddings()
    assert isinstance(emb, PartialTrainableEmbedding) and isinstance(head, PartialTrainableLMHead)
    assert [layer.base_weight.data_ptr() for layer in (emb, head)] == original_ptrs
    assert m.token_tables[0] is emb.extra_weight and m.token_tables[1] is head.extra_weight
    ids = torch.tensor([[0, 47, 48, 49, 50, 51, 52]])
    h = torch.randn(2, 3, 32, requires_grad=True)
    output = head(h)
    ref = head.to_standard_linear()(h)
    torch.testing.assert_close(emb(ids), emb.to_standard_embedding()(ids), rtol=0, atol=0)
    torch.testing.assert_close(output, ref)
    torch.testing.assert_close(torch.autograd.grad(output.sum(), h)[0], torch.autograd.grad(ref.sum(), h)[0])
    state = m.extract_non_lora_state_dict()
    m.bind_special_tokens(t)
    assert m.get_input_embeddings() is emb
    m.collapse_token_tables()
    state["lm_head.new_rows"].fill_(.25)
    state["embed_tokens.new_rows"].fill_(.75)
    m.load_non_lora(state)
    assert (m.lm_head.weight[-5:] == .25).all()
    assert (m.model.embed_tokens.weight[-5:] == .75).all()
    m.bind_special_tokens(t)
    assert (m.token_tables[0] == .75).all() and (m.token_tables[1] == .25).all()
    assert m.config.vocab_size == 53 and m.config.orig_vocab_size == 48


def test_real_9b_trainable_budget_without_loading_weights(tok):
    from accelerate import init_empty_weights
    with init_empty_weights(include_buffers=False):
        m = ProteinQwen35ForCausalLM(ProteinQwen35Config(**text_config(QWEN)))
    m.bind_special_tokens(tok)
    assert all(w.device.type == "meta" and w.shape == (5, 4096) for w in m.token_tables)
    assert sum(w.numel() for w in m.token_tables) == 40960
    for stage in (1, 2):
        model = configure_stage(m, stage)
        trainable = {p for p in model.parameters() if p.requires_grad}
        groups = optimizer_groups(model, 5e-5, 1e-5)
        assert {p for group in groups for p in group["params"]} == trainable
        assert m.model.embed_tokens.base_weight not in trainable
        assert m.lm_head.base_weight not in trainable
        count = sum(p.numel() for p in trainable)
        # Two-way SAM + modality and fragment adapters + two 5-row token tables.
        sam_params = sum(w.numel() for w in m.protein_sam.parameters())
        assert sam_params == 204_008_962
        base = sam_params + 13_637_632 + 96_024_847 + 40_960
        assert count == base + (80_216_064 if stage == 2 else 0)


@pytest.mark.parametrize("disc,cap", [(3., 3.6), (4., 4.8)])
def test_sample_weights_and_bucket_draw(disc, cap):
    ref = dict(task="referring", length=30, spans=[(0, 1), (4, 6)])
    neg = dict(task="grounding", is_positive=False, length=40, target_instances=[])
    item = dict(ft_type="binding site", spans=[(0, 20)])
    discovery = dict(task="discovery", length=50, target_instances=[item])
    types = ("domain", "repeat", "short sequence motif", "region of interest", "zinc finger region")
    rows = [ref, dict(ref, ligand_id="CHEBI:1"), dict(ref, ligand_name="ATP"),
            dict(neg, is_positive=True, negative_type="hard_same_family", target_instances=[item]),
            dict(neg, negative_type="hard_same_family"), dict(neg, negative_type="easy_cross_family"),
            neg, discovery, dict(discovery, target_instances=[item] * 3)]
    rows.extend(dict(discovery, target_instances=[dict(item, ft_type=ft)]) for ft in types)
    rows = [compact(r) for r in rows]
    assert "ligand_name" not in rows[0] and "negative_type" not in rows[0]
    assert compute_sample_weights(rows) is None
    assert compute_sample_weights(rows, task_weights={"discovery": 1.}) is None
    legacy = _sampling_weights(rows)
    assert compute_sample_weights(rows, balanced_sampling=True) == legacy
    options = dict(task_weights={"discovery": disc}, ligand_boost=1.8, hard_neg_boost=1.8,
                   easy_neg_boost=1.3, discovery_complex_boost=1.2, max_weight=cap)
    weights = compute_sample_weights(rows, **options)
    assert weights == [1., 1.8, 1.8, 1., 1.8, 1.3, 1.3, disc] + [min(cap, disc * 1.2)] * 6
    both = compute_sample_weights(rows, balanced_sampling=True, **options)
    assert both == [min(cap, w * old) for w, old in zip(weights, legacy)]
    assert compute_sample_weights(rows, **{**options, "max_weight": 2.}) == [min(2., w) for w in weights]
    assert compute_sample_weights(rows, task_weights={"referring": 2., "grounding": .5},
                                  ligand_boost=1.8, hard_neg_boost=1.8)[:5] == [2., 3.6, 3.6, .5, .9]

    kwargs = dict(max_seq_len=2048, micro_batch=2, world=2, grad_accum=2, length_bucket_mult=2, seed=73)
    assert LengthBucketSampler(rows, sample_weights=[], **kwargs).weights is None
    assert LengthBucketSampler(rows, balanced_sampling=True, sample_weights=[], **kwargs).weights.tolist() == legacy
    for supplied in (weights, torch.tensor(weights, dtype=torch.double)):
        sampler = LengthBucketSampler(rows, balanced_sampling=True, sample_weights=supplied, **kwargs)
        assert sampler.weights.tolist() == weights
        draws = []
        for epoch in (0, 1, 0):
            sampler.set_epoch(epoch)
            draws.append(list(sampler))
            expected = torch.multinomial(sampler.weights, len(rows), replacement=True,
                                         generator=torch.Generator().manual_seed(73 + epoch))
            assert len(draws[-1]) == len(rows) and sorted(draws[-1]) == sorted(expected.tolist())
            plain = weighted_sampler(rows, torch.Generator().manual_seed(73), sample_weights=supplied)
            plain.set_epoch(epoch)
            assert list(plain) == expected.tolist()
        assert draws[0] == draws[2] and draws[0] != draws[1]


def test_sample_weights_reject_invalid_factors_and_products():
    rows = [dict(task="referring", ligand_id="X")]
    for option in ("ligand_boost", "hard_neg_boost", "easy_neg_boost", "discovery_complex_boost",
                   "task_weights", "max_weight"):
        for bad in (-1., float("inf"), float("nan"), 0.):
            if option == "max_weight" and bad == 0.:
                continue
            with pytest.raises(ValueError):
                compute_sample_weights(rows, **{option: {"referring": bad} if option == "task_weights" else bad})
    for extreme in (1e300, 1e-300):
        with pytest.raises(ValueError):
            compute_sample_weights(rows, task_weights={"referring": extreme}, ligand_boost=extreme)


def test_balanced_sampling_and_rank_sharding(tmp_path):
    from accelerate.data_loader import BatchSamplerShard
    from torch.utils.data import BatchSampler, WeightedRandomSampler
    class Rows(torch.utils.data.Dataset):
        rows = [dict(task="referring", spans=spans)
                for spans in ([(0, 20)], [(0, 1)], [(0, 1), (8, 9)], [(0, 6), (8, 10)])] * 8
        def __len__(self):
            return len(self.rows)
        def __getitem__(self, i):
            return self.rows[i]
    ds = Rows()
    m, t = tiny()
    args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to="none",
                             data_seed=73, remove_unused_columns=False, per_device_train_batch_size=2)
    trainer = FragTrainer(model=configure_stage(m, 1), args=args, train_dataset=ds,
                          sam_lr=1e-5, processing_class=t, data_collator=lambda batch: batch)
    assert not isinstance(trainer._get_train_sampler(), WeightedRandomSampler)
    trainer.balanced_sampling = True
    sampler = trainer._get_train_sampler(ds)
    assert isinstance(sampler, WeightedRandomSampler) and sampler.replacement
    assert sampler.weights.tolist() == [1, 2, 4, 2] * 8
    assert len(trainer.get_train_dataloader()) == 16
    draw = list(sampler)
    sampler.set_epoch(1)
    assert list(sampler) != draw
    sampler.set_epoch(0)
    assert list(sampler) == draw
    # Simulate Accelerate's two rank-local batch streams, no process group required.
    ranks = [list(BatchSamplerShard(BatchSampler(trainer._get_train_sampler(), 2, False),
                                   num_processes=2, process_index=rank)) for rank in range(2)]
    assert [i for pair in zip(*ranks) for local in pair for i in local] == draw


def test_smoke_generation_contract_on_cpu(monkeypatch):
    from scripts import smoke_test_v2_gpu as smoke
    monkeypatch.setattr(smoke, "DEVICE", torch.device("cpu"))
    m, t = tiny()
    examples = [dict(input_ids=torch.tensor([48, 48, 48, 3]), prompt_length=4,
                     protein_features=torch.randn(3, 16), sequence="AAA", position_ref=None,
                     window_start=0) for _ in range(4)]
    # Force a harmless ordinary word as the greedy choice, without changing
    # the prefix constraints for the deterministic probes. No task is learned.
    def prefer_word(module, args, logits):
        logits[..., 7] = 10
    handle = m.get_output_embeddings().register_forward_hook(prefer_word)
    try:
        info = smoke.generation(m, t, examples, max_new_tokens=2)
    finally:
        handle.remove()
    assert len(info["interface"]) == 4 and all(info["interface"].values())
    assert not info["free_generation"]["positive"] and not info["free_generation"]["negative"]
    assert info["forced_first_absolute_spans"] == [(17, 20)]
    assert len(info["texts"]) == 4
    def inject_nan(module, args, logits):
        logits[..., 7] = float("nan")
    handle = m.get_output_embeddings().register_forward_hook(inject_nan)
    try:
        with pytest.raises(AssertionError, match="non-finite"):
            smoke.generation(m, t, examples, max_new_tokens=1)
    finally:
        handle.remove()


class BucketRows(torch.utils.data.Dataset):
    width = 2048

    def __init__(self, n):
        self.rows = [dict(task="referring", length=20 + i * 137 % 2450,
                          spans=[(0, 1), (8, 9)] if i % 2 else [(0, 20)]) for i in range(n)]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return i


@pytest.mark.parametrize("balanced", [False, True])
def test_length_bucket_global_draw_and_tail(balanced):
    import random

    ds = BucketRows(4219)
    sampler = LengthBucketSampler(ds.rows, max_seq_len=ds.width, micro_batch=4, world=4,
                                  grad_accum=4, length_bucket_mult=32, seed=73, balanced_sampling=balanced)
    initial = list(sampler)
    sampler.set_epoch(2)
    actual = list(sampler)
    assert len(sampler) == len(actual) == len(ds)
    assert list(sampler) == actual and actual != initial
    sampler.set_epoch(0)
    assert list(sampler) == initial

    rng = torch.Generator().manual_seed(75)
    if balanced:
        draw = list(weighted_sampler(ds.rows, generator=rng))
        assert sorted(draw) == sorted(actual)
        assert .76 < sum(i % 2 for i in actual) / len(ds) < .84
    else:
        draw = torch.randperm(len(ds), generator=rng).tolist()
        assert sorted(actual) == list(range(len(ds)))
    # Cap lengths before the stable sort. The final 11 indices must stay together
    # at the end even though the last block also has several full groups.
    groups = []
    for start in range(0, len(ds), 2048):
        block = sorted(draw[start:start + 2048], key=lambda i: min(ds.rows[i]["length"], ds.width))
        groups.extend(block[j:j + 16] for j in range(0, len(block), 16))
    tail = groups.pop()
    assert actual[-11:] == tail
    random.Random(73 + 2 * 100003 + 7).shuffle(groups)
    assert [actual[i:i + 16] for i in range(0, len(ds) - 11, 16)] == groups


def test_length_bucket_accelerate_shards(tmp_path, monkeypatch):
    from accelerate.data_loader import BatchSamplerShard
    from torch.utils.data import BatchSampler

    ds = BucketRows(8197)
    m, t = tiny()
    args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to="none", data_seed=73,
                             per_device_train_batch_size=4, gradient_accumulation_steps=4)
    trainer = FragTrainer(model=configure_stage(m, 1), args=args, processing_class=t,
                          train_dataset=ds, sam_lr=1e-5, length_bucket_mult=0)
    assert isinstance(trainer._get_train_sampler(), torch.utils.data.RandomSampler)
    trainer.length_bucket_mult = 32
    monkeypatch.setattr(TrainingArguments, "world_size", 4)
    sampler = trainer._get_train_sampler()
    assert (sampler.step_batch, sampler.mega_size) == (16, 2048)
    ranks = [list(BatchSamplerShard(BatchSampler(trainer._get_train_sampler(ds), 4, False),
                                   num_processes=4, process_index=rank)) for rank in range(4)]
    steps = list(zip(*ranks))
    flat = [i for step in steps for local in step for i in local]
    # Only Accelerate pads the last micro-step with the start of the global stream.
    assert flat == list(sampler) + flat[:11]
    lengths = torch.tensor([min(r["length"], ds.width) for r in ds.rows])

    def spread(indices):
        # Compare maximum padded sequence length on each of the four ranks.
        local = lengths[indices[:8192]].reshape(-1, 4, 4).amax(2)
        return (local.amax(1) - local.amin(1)).float().mean()

    raw = torch.randperm(len(ds), generator=torch.Generator().manual_seed(73))
    assert spread(flat) < spread(raw) / 10
    trainer.balanced_sampling = True
    assert sorted(trainer._get_train_sampler()) == sorted(weighted_sampler(
        ds.rows, generator=torch.Generator().manual_seed(73)))


def test_eval_save_steps_and_world(monkeypatch):
    total = math.ceil(720562 / 64)
    half = compute_eval_save_steps(720562, 4, 4, 4)
    assert (total, half) == (11259, 5629) and 2 * half <= total
    assert compute_eval_save_steps(720562, 4, 4, 4, max_steps=7) == 7
    assert compute_eval_save_steps(1, 4, 4, 4) == 1
    assert compute_eval_save_steps(65, 4, 4, 4) == 1
    assert compute_eval_save_steps(256, 4, 4, 4, max_steps=10) == 2
    for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK"):
        monkeypatch.setenv(key, "0,1,2,3")
    assert distributed_world_size() == 1
    assert "RANK" not in os.environ and "LOCAL_RANK" not in os.environ
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_RANK", "0")
    assert distributed_world_size() == 4 and os.environ["LOCAL_RANK"] == "0"


def test_fragment_adapter_arch_inheritance(tmp_path):
    old, revised = tmp_path / "old", tmp_path / "revised"
    old.mkdir()
    old_cfg = cfg().to_dict()
    del old_cfg["fragment_adapter_arch"]
    (old / "config.json").write_text(json.dumps(old_cfg))
    arch = "prenorm_qknorm"
    cfg(arch).save_pretrained(revised)
    assert resolve_fragment_adapter_arch(1) == "default"
    assert resolve_fragment_adapter_arch(1, arch) == arch
    for path, expected in ((old, "default"), (revised, arch)):
        assert resolve_fragment_adapter_arch(1, resume_ckpt=path) == expected
        assert resolve_fragment_adapter_arch(1, expected, resume_ckpt=path) == expected
        assert resolve_fragment_adapter_arch(2, stage1_dir=path) == expected
        assert resolve_fragment_adapter_arch(2, expected, stage1_dir=path) == expected
    assert resolve_fragment_adapter_arch(2, stage1_dir=old, resume_ckpt=revised) == arch
    assert resolve_fragment_adapter_arch(2, stage1_dir=revised, resume_ckpt=old) == "default"
    with pytest.raises(ValueError, match="conflicts"):
        resolve_fragment_adapter_arch(1, arch, resume_ckpt=old)
    with pytest.raises(ValueError, match="conflicts"):
        resolve_fragment_adapter_arch(2, arch, stage1_dir=old)
    with pytest.raises(ValueError, match="conflicts"):
        resolve_fragment_adapter_arch(2, arch, stage1_dir=revised, resume_ckpt=old)
    with pytest.raises(ValueError, match="fragment_adapter_arch"):
        resolve_fragment_adapter_arch(1, "invalid")
    with pytest.raises(ValueError, match="Stage 1"):
        resolve_fragment_adapter_arch(2)


def test_eval_and_save_intervals(tmp_path):
    dims = (720512, 4, 4, 4)
    assert compute_eval_and_save_steps(*dims, save_steps=0) == (5629, 5629)
    assert compute_eval_and_save_steps(*dims, save_steps=6000) == (6000, 6000)
    assert compute_eval_and_save_steps(*dims, max_steps=6, save_steps=2) == (6, 2)
    with pytest.raises(ValueError, match="save_steps"):
        compute_eval_and_save_steps(*dims, save_steps=-1)
    e, s = compute_eval_and_save_steps(*dims, save_steps=938)
    assert (e, s) == (5628, 938)
    args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to="none",
                             eval_strategy="steps", save_strategy="steps", eval_steps=e, save_steps=s,
                             load_best_model_at_end=(s % e == 0), metric_for_best_model="eval_loss",
                             greater_is_better=False, save_total_limit=2)
    assert not args.load_best_model_at_end


@pytest.mark.parametrize("option, value", [("--save-steps", "-1"), ("--save-total-limit", "0"),
                                           ("--save-total-limit", "-1"), ("--fragment-adapter-arch", "bad"),
                                           ("--epochs", "0"), ("--weight-decay", "-1"),
                                           ("--lora-r", "0"), ("--lora-alpha", "-1"),
                                           ("--lora-dropout", "1"), ("--disjoint-mask-repulsion", "nan"),
                                           ("--position-loss-weight", "0"), ("--max-sample-weight", "-1"),
                                           ("--discovery-weight", "inf"), ("--ligand-boost", "0")])
def test_invalid_stage1_options(tmp_path, monkeypatch, capsys, option, value):
    from scripts import train_fragllm_v2 as train
    monkeypatch.setattr(sys, "argv", ["train", "--stage", "1", "--output-dir", str(tmp_path),
                                     "--feature-store", "unused", option, value])
    with pytest.raises(SystemExit) as exc:
        train.main()
    assert exc.value.code == 2 and option in capsys.readouterr().err.splitlines()[-1]


def test_resolve_resume_checkpoint(tmp_path):
    assert resolve_resume_checkpoint(True, tmp_path / "absent") is None
    assert resolve_resume_checkpoint(True, tmp_path) is None
    for step in (9, 12, 21, 25, "30.tmp"):
        path = tmp_path / f"checkpoint-{step}"
        path.mkdir()
        if step != 21:
            (path / "trainer_state.json").touch()
        if step != 25:
            (path / "non_lora_trainables.pt").touch()
    assert resolve_resume_checkpoint(False, tmp_path) is None
    assert resolve_resume_checkpoint(None, tmp_path) is None
    assert resolve_resume_checkpoint(True, tmp_path) == str(tmp_path / "checkpoint-12")
    path = tmp_path / "checkpoint-9"
    assert resolve_resume_checkpoint(str(path / ".." / path.name), tmp_path) == str(path)
    for step in (21, 25, 99):
        with pytest.raises(ValueError, match="trainer_state.json and non_lora_trainables.pt"):
            resolve_resume_checkpoint(str(tmp_path / f"checkpoint-{step}"), tmp_path)


def test_stage1_cli_cold_start_and_bucket_validation(tmp_path, monkeypatch, capsys):
    from scripts import train_fragllm_v2 as train

    argv = ["train", "--output-dir", str(tmp_path), "--feature-store", "unused", "--resume"]
    for stage in (1, 2):
        monkeypatch.setattr(sys, "argv", argv + ["--stage", str(stage)])
        with pytest.raises(SystemExit) as exc:
            train.main()
        assert exc.value.code == 2 and f"--stage{stage - 1}" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", argv + ["--stage", "1", "--length-bucket-mult", "-1"])
    with pytest.raises(SystemExit) as exc:
        train.main()
    assert exc.value.code == 2 and "--length-bucket-mult" in capsys.readouterr().err
    with pytest.raises(ValueError, match="length_bucket_mult"):
        FragTrainer(sam_lr=1e-5, length_bucket_mult=-1)


def test_bucket_mid_epoch_resume_with_batch_sampler_shard(tmp_path, monkeypatch):
    from accelerate.data_loader import prepare_data_loader
    from torch.utils.data import DataLoader

    # Run one simulated rank, including Trainer's real skip_first_batches wrapper.
    ds = BucketRows(24)
    m, t = tiny()
    args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to="none",
                             max_steps=6, per_device_train_batch_size=1, gradient_accumulation_steps=2,
                             save_steps=4, remove_unused_columns=False, label_names=["labels"])
    seen = []
    sample = batch()

    def collate_indices(indices):
        return dict(sample, window_start=torch.tensor(indices))

    def record(mod, inputs, kwargs):
        seen.extend(kwargs["window_start"].tolist())

    def make_trainer():
        trainer = FragTrainer(model=configure_stage(m, 1), args=args, sam_lr=1e-5, processing_class=t,
                              train_dataset=ds, data_collator=collate_indices, length_bucket_mult=2)
        with monkeypatch.context() as patch:
            patch.setattr(TrainingArguments, "world_size", 4)
            sampler = trainer._get_train_sampler()
        loader = prepare_data_loader(DataLoader(ds, batch_size=1, sampler=sampler, collate_fn=collate_indices),
                                     num_processes=4, process_index=2)
        monkeypatch.setattr(trainer, "get_train_dataloader", lambda: loader)
        return trainer

    handle = m.register_forward_pre_hook(record, with_kwargs=True)
    try:
        make_trainer().train()
        reference = seen.copy()
        assert len(reference) == 12
        seen.clear()
        resumed = make_trainer()
        resumed.train(resume_from_checkpoint=resolve_resume_checkpoint(str(tmp_path / "checkpoint-4"), tmp_path))
        assert resumed.state.global_step == 6
        assert seen == reference[8:]
    finally:
        handle.remove()


@pytest.mark.parametrize("max_steps, last", [(6, 6), (10, 8)])
def test_stage1_frequent_save_resume_and_best_export(tmp_path, monkeypatch, max_steps, last):
    from functools import partial
    from transformers import EarlyStoppingCallback, TrainerCallback
    from scripts import train_fragllm_v2 as train

    base, stage0, root = tmp_path / "base", tmp_path / "stage0.pt", tmp_path / "output"
    base.mkdir()
    mock_checkpoint(base)
    tiny_tok().save_pretrained(base)
    model, _ = tiny()
    model.protein_sam.save_model(stage0)
    data = [batch() for _ in range(8)]
    monkeypatch.setattr(train, "SwissProtV2Dataset", lambda tok, split, *a, **kw:
                        data if split == "train" else data[:1])
    monkeypatch.setattr(train, "SwissProtV2Collator", lambda tok: lambda items: items[0])
    monkeypatch.setattr(train, "TrainingArguments", partial(TrainingArguments, use_cpu=True))
    starts = []

    class Interrupt(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            starts.append(state.global_step)
            assert (args.save_steps, args.eval_steps, args.save_total_limit) == (2, 4, 2)
            assert not args.load_best_model_at_end

        def on_save(self, args, state, control, **kwargs):
            if state.global_step == 4:
                raise InterruptedError("preempted after checkpoint-4")

    class TrialTrainer(FragTrainer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            assert any(isinstance(cb, EarlyStoppingCallback) for cb in self.callback_handler.callbacks)
            self.add_callback(Interrupt())

        def evaluation_loop(self, *args, **kwargs):
            result = super().evaluation_loop(*args, **kwargs)
            # Force the real evaluation after resume to rank below checkpoint-4.
            if self.state.global_step > 4:
                result.metrics["eval_loss"] += 100.
            return result

    monkeypatch.setattr(train, "FragTrainer", TrialTrainer)
    argv = ["train", "--stage", "1", "--model-path", str(base), "--output-dir", str(root),
            "--feature-store", "unused", "--batch-size", "1", "--grad-accum", "1", "--workers", "0",
            "--length-bucket-mult", "0", "--lr", ".002", "--deepspeed", "none", "--save-steps", "2",
            "--save-total-limit", "2", "--max-steps", str(max_steps), "--patience", "1", "--resume"]
    monkeypatch.setattr(sys, "argv", argv + ["--stage0", str(stage0), "--fragment-adapter-arch", "prenorm_qknorm"])
    with pytest.raises(InterruptedError, match="checkpoint-4"):
        train.main()
    best = root / "checkpoint-4"
    assert resolve_resume_checkpoint(True, root) == str(best)
    assert (root / "checkpoint-2" / "optimizer.pt").is_file()
    assert not (root / "stage1_summary.json").exists()
    monkeypatch.setattr(sys, "argv", argv)
    train.main()
    assert starts == [0, 4]
    latest = root / f"checkpoint-{last}"
    assert set(root.glob("checkpoint-*")) == {best, latest}
    assert resolve_fragment_adapter_arch(1, resume_ckpt=root) == "prenorm_qknorm"
    summary = audit_stage1(root)
    assert summary["global_step"] == last and summary["best_model_checkpoint"] == str(best)
    assert [r["step"] for r in summary["eval_history"]] == [4, last]
    assert summary["eval_loss"] == summary["best_metric"] == summary["eval_history"][0]["eval_loss"]

    def weights(path):
        return torch.load(path / "non_lora_trainables.pt", map_location="cpu", weights_only=True)

    exported, selected, final = map(weights, (root, best, latest))
    assert exported.keys() == selected.keys() == final.keys()
    assert all(torch.equal(exported[k], selected[k]) for k in selected)
    assert any(not torch.equal(exported[k], final[k]) for k in final)


def test_stage2_eval_milestones_survive_rotation_and_load(tmp_path, monkeypatch):
    from functools import partial
    from scripts import infer_fragllm_v2 as infer, train_fragllm_v2 as train

    base, stage1, out = tmp_path / "base", tmp_path / "stage1", tmp_path / "out"
    base.mkdir()
    mock_checkpoint(base)
    tiny_tok().save_pretrained(base)
    model, tok = tiny()
    save_trainables(configure_stage(model, 1), tok, stage1)
    data = [batch(), batch()]
    monkeypatch.setattr(train, "SwissProtV2Dataset", lambda tok, split, *a, **kw:
                        data if split == "train" else data[:1])
    monkeypatch.setattr(train, "SwissProtV2Collator", lambda tok: lambda items: items[0])
    monkeypatch.setattr(train, "TrainingArguments", partial(TrainingArguments, use_cpu=True))
    monkeypatch.setattr(sys, "argv", [
        "train", "--stage", "2", "--stage1", str(stage1), "--model-path", str(base),
        "--feature-store", "unused", "--output-dir", str(out), "--deepspeed", "none",
        "--workers", "0", "--grad-accum", "1", "--length-bucket-mult", "0", "--max-steps", "3",
        "--save-eval-milestones", "--save-steps", "1", "--save-total-limit", "1", "--patience", "6"])
    prev_mha = torch.backends.mha.get_fastpath_enabled()
    try:
        train.main()
    finally:
        torch.backends.mha.set_fastpath_enabled(prev_mha)

    root = out / "milestones"
    paths = {step: root / f"ep{step / 2:.1f}_step{step}" for step in (1, 2, 3)}
    assert set(root.iterdir()) == set(paths.values())
    expected = {"adapter_model.safetensors", "adapter_config.json", "non_lora_trainables.pt",
                "config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                "milestone_meta.json"}
    for step, path in paths.items():
        assert all((path / name).stat().st_size > 0 for name in expected)
        assert {p.name for p in path.iterdir()} <= expected | {"README.md"}
        meta = json.loads((path / "milestone_meta.json").read_bytes())
        assert (meta["step"], meta["epoch"]) == (step, step / 2)
        assert all(math.isfinite(meta[k]) for k in train.EVAL_LOSSES)

    # HF may keep both the best and latest checkpoints even with save_total_limit=1.
    assert (out / "checkpoint-3" / "optimizer.pt").is_file()
    removed = [p for step, p in paths.items() if not (out / f"checkpoint-{step}").exists()]
    assert removed
    merged, _ = infer.load_model(SimpleNamespace(merged_model=None, checkpoint_dir=removed[0],
                                                 base_model_path=base, merge_lora=True, device="cpu"))
    assert not any("lora_" in name for name, _ in merged.named_parameters())
    assert torch.isfinite(merged(**batch(), use_cache=False).loss)


def test_eval_milestone_rank_retry_and_cleanup(tmp_path, monkeypatch):
    from scripts import train_fragllm_v2 as train

    model, tok = tiny()
    callback = train.EvalMilestoneCallback()
    args = SimpleNamespace(output_dir=tmp_path, should_save=True)
    state = SimpleNamespace(global_step=0, epoch=None)
    root = tmp_path / "milestones"
    callback.on_evaluate(args, state, None)
    state.global_step = 7
    args.should_save = False
    with monkeypatch.context() as patch:
        barriers = []
        patch.setattr(torch.distributed, "is_initialized", lambda: True)
        patch.setattr(torch.distributed, "barrier", lambda: barriers.append(True))
        callback.on_evaluate(args, state, None)
        assert barriers == [True]
    assert not root.exists()

    args.should_save = True
    wrapped = SimpleNamespace(module=SimpleNamespace(module=model))
    target = root / "ep0.0_step7"

    def fail_save(model, tokenizer, directory):
        assert directory.name.startswith(".tmp_ep0.0_step7_") and not target.exists()
        (directory / "partial").touch()
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(train, "save_trainables", fail_save)
        with pytest.raises(OSError, match="interrupted"):
            callback.on_evaluate(args, state, None, wrapped, tok)
    assert not list(root.iterdir())
    callback.on_evaluate(args, state, None, wrapped, tok, {"eval_loss": 1.5, "eval_text": "x", "loss": 2})
    callback.on_evaluate(args, state, None, wrapped, tok)
    assert list(root.iterdir()) == [target]
    assert (target / "non_lora_trainables.pt").is_file()
    assert json.loads((target / "milestone_meta.json").read_bytes()) == {"step": 7, "epoch": 0., "eval_loss": 1.5}


def test_stage2_cli_weighted_training_and_repulsion_logs(tmp_path, capsys, monkeypatch):
    from scripts import train_fragllm_v2 as train

    base, stage1, output = tmp_path / "base", tmp_path / "stage1", tmp_path / "output"
    base.mkdir()
    mock_checkpoint(base)
    tiny_tok().save_pretrained(base)
    m, tok = tiny()
    save_trainables(configure_stage(m, 1), tok, stage1)

    class TinyRows(BucketRows):
        def __init__(self, *args, **kwargs):
            self.rows = [dict(task="referring", length=4, ligand_name="ATP"),
                         dict(task="grounding", length=4, is_positive=False, negative_type="hard_same_family"),
                         dict(task="discovery", length=4, target_instances=[dict(ft_type="domain")])]

        def __getitem__(self, i):
            return batch()

    class TrialTrainer(FragTrainer):
        def train(self, **kwargs):
            assert self.args.num_train_epochs == 2.5
            assert self._get_train_sampler().weights.tolist() == [1.8, 1.8, 4.8]
            assert self.model.peft_config["default"].r == 64
            assert self.model.config.position_loss_weight == 2.5
            assert self.model.config.disjoint_mask_repulsion == .25
            assert [g["weight_decay"] for g in self.create_optimizer().param_groups] == [.01, 0., .01, 0., 0.]
            assert not torch.backends.mha.get_fastpath_enabled()
            result = super().train(**kwargs)
            step, = (r for r in self.state.log_history if "loss" in r)
            assert step["repulsion_loss"] > 0
            metric, = (r for r in self.state.log_history if "eval_loss" in r)
            assert "eval_repulsion_loss" not in metric
            assert metric["eval_loss"] == pytest.approx(metric["eval_ce_loss"] + 2.5 * metric["eval_position_loss"])
            return result

    monkeypatch.setattr(train, "SwissProtV2Dataset", TinyRows)
    monkeypatch.setattr(train, "SwissProtV2Collator", lambda tok: lambda items: items[0])
    monkeypatch.setattr(train, "TrainingArguments", lambda **kw: TrainingArguments(
        **{**kw, "use_cpu": True, "logging_steps": 1}))
    monkeypatch.setattr(train, "FragTrainer", TrialTrainer)
    monkeypatch.setattr(sys, "argv", [
        "train", "--stage", "2", "--stage1", str(stage1), "--model-path", str(base),
        "--output-dir", str(output), "--feature-store", "unused", "--deepspeed", "none",
        "--grad-accum", "1", "--workers", "0", "--max-steps", "1", "--epochs", "2.5",
        "--lora-r", "64", "--lora-alpha", "128", "--lora-dropout", ".05", "--weight-decay", ".01",
        "--position-loss-weight", "2.5", "--disjoint-mask-repulsion", ".25", "--ligand-boost", "1.8",
        "--hard-neg-boost", "1.8", "--discovery-weight", "4", "--discovery-complex-boost", "1.2",
        "--max-sample-weight", "4.8"])
    prev_mha = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(True)
    try:
        train.main()
    finally:
        torch.backends.mha.set_fastpath_enabled(prev_mha)
    assert capsys.readouterr().out.count("effective_task_shares referring=") == 1
    saved = ProteinQwen35Config.from_pretrained(output, local_files_only=True)
    assert not (output / "milestones").exists()
    assert saved.disjoint_mask_repulsion == .25 and saved.position_loss_weight == 2.5


def test_stage1_component_logs_optimizer_and_summary(tmp_path, capsys, monkeypatch):
    m, t = tiny()
    args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to="none",
                             per_device_train_batch_size=1, per_device_eval_batch_size=1,
                             gradient_accumulation_steps=2, num_train_epochs=1, logging_steps=2,
                             save_steps=2, eval_strategy="steps", eval_steps=2, label_names=["labels"],
                             remove_unused_columns=False, prediction_loss_only=True,
                             load_best_model_at_end=True, metric_for_best_model="eval_loss")
    trainer = FragTrainer(model=configure_stage(m, 1), args=args, sam_lr=1e-5, processing_class=t,
                          data_collator=lambda items: items[0],
                          train_dataset=[batch() for _ in range(8)], eval_dataset=[batch() for _ in range(3)])
    optimizer = trainer.create_optimizer()
    assert isinstance(optimizer, torch.optim.AdamW)
    assert [g["lr"] for g in optimizer.param_groups] == [args.learning_rate, 1e-5, args.learning_rate]
    assert all(g["betas"] == (.9, .98) and g["eps"] == 1e-6 and g["foreach"] is False
               for g in optimizer.param_groups)
    loss, out = trainer.compute_loss(m, batch(), return_outputs=True, num_items_in_batch=2)
    assert loss is out.loss and loss.requires_grad
    assert torch.is_tensor(trainer.compute_loss(m, batch()))

    train, val = [], []
    def record(mod, inputs, out):
        target = train if mod.training else val
        target.append((out.ce_loss.item(), out.position_loss.item()))
    handle = m.register_forward_hook(record)
    try:
        result = trainer.train()
    finally:
        handle.remove()
    assert len(train) == 8 and len(val) == 6
    for observations, width, prefix in ((train, 4, ""), (val, 3, "eval_")):
        logs = [r for r in trainer.state.log_history if prefix + "loss" in r]
        assert [r["step"] for r in logs] == [2, 4]
        for j, entry in enumerate(logs):
            interval = observations[j * width:(j + 1) * width]
            for k, key in enumerate(("ce_loss", "position_loss")):
                assert entry[prefix + key] == pytest.approx(sum(x[k] for x in interval) / width)
    check = trainer.evaluate(metric_key_prefix="check")
    assert check["check_loss"] == pytest.approx(check["check_ce_loss"] + 5 * check["check_position_loss"])

    trainer.save_model()
    # Force the earlier point to be best to catch accidentally copying the last log entry.
    trainer.state.best_model_checkpoint = str(tmp_path / "checkpoint-2")
    trainer.state.best_metric = logs[0]["eval_loss"]
    summary_path = tmp_path / "stage1_summary.json"
    with monkeypatch.context() as patch:
        patch.setattr(trainer, "is_world_process_zero", lambda: False)
        write_stage_summary(trainer, 1, result.metrics)
        assert not summary_path.exists()
    write_stage_summary(trainer, 1, result.metrics)
    summary = json.loads(summary_path.read_text())
    assert summary["global_step"] == 4 and summary["stage"] == 1
    assert summary["trainable_params"] == sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert [r["step"] for r in summary["eval_history"]] == [2, 4]
    for key in ("eval_loss", "eval_ce_loss", "eval_position_loss"):
        assert summary[key] == logs[0][key] == summary["eval_history"][0][key]
    assert summary["train_loss"] == result.training_loss
    assert "STAGE1_SUMMARY" in capsys.readouterr().out
    trainer.state.log_history.clear()
    trainer.state.best_model_checkpoint = trainer.state.best_metric = None
    write_stage_summary(trainer, 1, result.metrics)
    empty = json.loads(summary_path.read_text())
    assert not empty["eval_history"]
    assert all(empty[k] is None for k in ("eval_loss", "eval_ce_loss", "eval_position_loss"))


@pytest.mark.parametrize("arch", FRAGMENT_ADAPTER_ARCHS)
def test_stage1_offline_audit(tmp_path, arch, capsys):
    m, t = tiny(arch)
    configure_stage(m, 1)
    count = sum(p.numel() for p in m.parameters() if p.requires_grad)
    save_trainables(m, t, tmp_path)
    weights = tmp_path / "non_lora_trainables.pt"
    summary_path = tmp_path / "stage1_summary.json"
    summary = dict(stage=1, global_step=2, best_model_checkpoint="checkpoint-1", trainable_params=count,
                   eval_loss=2., eval_ce_loss=1., eval_position_loss=.2)
    summary_path.write_text(json.dumps(summary))
    assert audit_stage1(tmp_path) == summary
    w = m.fragment_adapter.out_layer_norm.weight.float()
    assert (f"fragment_adapter_arch={arch} out_layer_norm.weight mean={w.mean().item():.6f} "
            f"l2={w.norm().item():.6f}") in capsys.readouterr().out
    assert audit_stage1(tmp_path, count) == summary
    summary_path.write_text(json.dumps(dict(summary, trainable_params=count + 1)))
    with pytest.raises(ValueError, match="summary"):
        audit_stage1(tmp_path)
    with pytest.raises(ValueError, match="trainable parameters"):
        audit_stage1(tmp_path, count + 1)
    summary_path.write_text(json.dumps(dict(summary, eval_position_loss=None)))
    with pytest.raises(ValueError, match="eval_position_loss"):
        audit_stage1(tmp_path, count)
    summary_path.write_text(json.dumps(summary))

    state = m.extract_non_lora_state_dict()
    for prefix in (*m.extra_modules, "embed_tokens", "lm_head"):
        missing = next(k for k in state if k.startswith(prefix + "."))
        torch.save({k: v for k, v in state.items() if k != missing}, weights)
        with pytest.raises(ValueError, match="missing Stage 1 keys"):
            audit_stage1(tmp_path, count)
    torch.save({**state, "embed_tokens.new_rows": state["embed_tokens.new_rows"].T}, weights)
    with pytest.raises(ValueError, match="Invalid tensor"):
        audit_stage1(tmp_path, count)
    torch.save({**state, "lm_head.new_rows": state["lm_head.new_rows"].long()}, weights)
    with pytest.raises(ValueError, match="Invalid tensor"):
        audit_stage1(tmp_path)
    torch.save({**state, "unused": torch.zeros(1)}, weights)
    with pytest.raises(ValueError, match="Unexpected"):
        audit_stage1(tmp_path)
    state["lm_head.new_rows"][0, 0] = torch.nan
    torch.save(state, weights)
    with pytest.raises(ValueError, match="Non-finite"):
        audit_stage1(tmp_path, count)
    (tmp_path / "tokenizer.json").unlink()
    with pytest.raises(ValueError, match="tokenizer.json"):
        audit_stage1(tmp_path, count)


@pytest.mark.parametrize("arch, expected", [("default", 313_712_401), ("prenorm_qknorm", 320_274_961)])
def test_stage1_9b_export_schema(tok, tmp_path, arch, expected):
    # Exercise the production parameter budget and real tokenizer with just one
    # shared CPU scalar for the module weights and a metadata-only backbone.
    with torch.device("meta"):
        model = ProteinQwen35ForCausalLM(ProteinQwen35Config(**text_config(QWEN), fragment_adapter_arch=arch))
    model.bind_special_tokens(tok)
    zero = torch.zeros((), dtype=torch.bfloat16)
    for name in model.extra_modules:
        module = getattr(model, name)
        assert module.state_dict().keys() == dict(module.named_parameters()).keys()
        module.load_state_dict({k: zero.expand(p.shape) for k, p in module.named_parameters()}, assign=True)
    for layer in (model.model.embed_tokens, model.lm_head):
        layer.extra_weight = torch.nn.Parameter(zero.expand(layer.extra_weight.shape))
    configure_stage(model, 1)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert count == expected and model.config.orig_vocab_size == 248_320
    save_trainables(model, tok, tmp_path)
    summary = dict(stage=1, global_step=2, best_model_checkpoint="checkpoint-1", trainable_params=count,
                   eval_loss=2., eval_ce_loss=1., eval_position_loss=.2)
    (tmp_path / "stage1_summary.json").write_text(json.dumps(summary))
    assert audit_stage1(tmp_path) == summary


# Stage 1 diagnostics. All model calls here use tiny CPU weights.
from scripts import diagnose_stage1_v2 as diag


def test_diag_curve_and_spikes(tmp_path):
    log = tmp_path / "run_stage1_align_v2.log"
    (tmp_path / "stage1_summary.json").write_text('{"global_step": 1010}')
    log.write_text(
        "init\n{'eval_loss': 1.2, 'eval_ce_loss': .1}\n"
        "{'loss':'1', 'ce_loss':'0.5', 'position_loss': '0.1', 'grad_norm':'1e-3'}\r"
        "49%|#####   | 500/1010 [1:00]\r"
        "{'loss':'20', 'ce_loss':1, 'position_loss':0.15, 'grad_norm':2}\n"
        "{'loss':'3', 'ce_loss':2, 'position_loss':0.2, 'grad_norm':4}\n"
        '{"step":520,"loss":1,"ce_loss":1,"position_loss":0.1,"grad_norm":"inf"}\n'
        "{'step':530,'loss':1,'ce_loss':1,'position_loss':0.1,'grad_norm':1}\n"
        "{'step':540,'loss':1,'ce_loss':1,'position_loss':0.1,'grad_norm':1}\n"
        "{'step':1000,'loss':nan,'ce_loss':1,'position_loss':0.1,'grad_norm':1}\n"
        "{'step':1010,'loss':2,'ce_loss':1,'position_loss':0.2,'grad_norm':1}\n")
    curve = diag.training_curve(log)
    json.dumps(curve, allow_nan=False)
    a, b = curve["bins"]
    assert (a["n"], b["n"], a["end"], b["start"]) == (7, 1, 1000, 1001)
    assert a["spike_steps"] == [510, 520, 1000] and a["nonfinite"] == 2
    assert a["max_grad_norm"] == 4 and a["loss"] == pytest.approx(27 / 6)
    assert a["ce_loss"] == pytest.approx(7.5 / 7)
    assert b["position_loss"] == .2 and b["spikes"] == 0
    assert curve["records"][0]["step"] == 10 and 20 in curve["missing_steps"]
    # A progress line can anchor only one record. Later lines may be missing
    # from the progress bar even though every Trainer dict was printed.
    log.write_text("50%|#### | 500/1010 [1:00]\r" +
                   "{'loss':1,'ce_loss':1,'position_loss':0,'grad_norm':2}\n" * 3)
    assert [r["step"] for r in diag.training_curve(log)["records"]] == [500, 510, 520]


def test_diag_static_weights(tmp_path):
    m, _ = tiny()
    stage0 = tmp_path / "best.pt"
    m.protein_sam.save_model(stage0)
    with torch.no_grad():
        m.protein_sam.pos_scale.fill_(.75)
        m.fragment_adapter.position_encoder.direction_score_bias.weight[0] = .125
        m.token_tables[0][2].fill_(2)
    torch.save(m.extract_non_lora_state_dict(), tmp_path / "non_lora_trainables.pt")
    w = diag.audit_weights(m, stage0, tmp_path)
    assert w["pos_scale"] == [.5, .75]
    assert w["protein_sam"]["pos_scale"]["relative_l2"] == .5
    assert w["protein_sam"]["Overall"]["max_abs"] == .25
    assert w["protein_sam"]["two_way"]["delta_l2"] == 0.
    assert w["protein_sam"]["input_norm"]["relative_l2"] == 0.
    parts = w["fragment_parameters"]
    assert parts["position_encoder.position_score_bias.weight"]["nonzero_fraction"] == 0
    d = parts["position_encoder.direction_score_bias.weight"]
    assert d["zero_initialized"] and d["l2"] == .125 and d["nonzero_fraction"] == 1 / 3
    assert not parts["global_selector.query_proj.weight"]["zero_initialized"]
    assert w["fragment_adapter"]["latents"]["l2"] > 0
    assert w["modality_adapter"]["0.weight"]["std"] == pytest.approx(
        m.modality_adapter[0].weight.std(unbiased=False).item())
    emb = w["token_tables"]["embed_tokens"]
    assert emb["new_rows"]["<frag_position>"]["l2"] == pytest.approx(2 * math.sqrt(32))
    assert emb["original_mean_l2"] == pytest.approx(m.model.embed_tokens.base_weight.norm(dim=1).mean().item())
    assert w["token_tables"]["lm_head"]["original_rows"] == 48


def test_diag_shift_and_real_donor(tmp_path):
    import random
    rng = random.Random(42)
    for spans, length in [([(1, 3), (6, 9)], 20), ([(0, 2), (8, 10)], 10), ([(4, 5)], 9)]:
        ref = diag.shifted_ref(spans, length, rng)
        assert sorted(b - a for a, b in ref) == sorted(b - a for a, b in spans)
        occupied = {i for a, b in spans for i in range(a, b)}
        for a, b in ref:
            assert 0 <= a < b <= length and not occupied.intersection(range(a, b))
            occupied.update(range(a, b))
        if length == 20:
            assert ref[1][0] - ref[0][1] == 3
    assert diag.shifted_ref([(2, 6)], 8, rng) is None
    assert diag.shifted_ref([(1, 7)], 8, rng) is None
    lengths = {"a": 13, "b": 8, "c": 2}
    with ESMFeatureStoreWriter(tmp_path, 1) as writer:
        for uid, n in lengths.items():
            writer.write(uid, torch.arange(n)[:, None])
    store = ESMFeatureStore(tmp_path)
    x, donor = diag.wrong_protein(store, lengths, "a", 4, rng)
    assert donor == dict(uid="b", length=8, start=2, tiled=False)
    assert x.flatten().tolist() == [2, 3, 4, 5]
    x, donor = diag.wrong_protein(store, lengths, "a", 13, rng)
    assert donor["tiled"] and donor["uid"] == "b"
    assert x.flatten().tolist() == list(range(8)) + list(range(5))
    with pytest.raises(ValueError, match="another val"):
        diag.wrong_protein(store, {"a": 13}, "a", 3, rng)
    store.close()


@pytest.mark.parametrize("has_masks", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_diag_matches_forward(has_masks, dtype):
    m, _ = tiny()
    m.eval().to(dtype=dtype)
    b = batch()
    if not has_masks:
        b["labels"][b["labels"] == 50] = 7
        b["target_masks"] = [[], []]
    prompts = []
    handle = m.protein_sam.register_forward_hook(
        lambda mod, args, out: prompts.append((args[2].clone(), out["mask_probs"].clone())))
    try:
        expected = m(**b, use_cache=False)
        actual = diag.diagnostic_forward(m, b)
    finally:
        handle.remove()
    for key in ("ce_loss", "position_loss"):
        torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
    torch.testing.assert_close(prompts[0], prompts[1], rtol=0, atol=0)
    torch.testing.assert_close(actual["first_logits"], expected.logits[[0, 2]].float(), atol=0, rtol=0)
    assert actual["first_labels"].tolist() == [9, 51]
    labels = b["labels"][b["labels"] != -100]
    per_token = torch.nn.functional.cross_entropy(expected.logits.float(), labels, reduction="none")
    torch.testing.assert_close(actual["sample_ce"], torch.stack((per_token[:2].mean(), per_token[2:].mean())))
    if has_masks:
        torch.testing.assert_close(actual["mask_probs"], prompts[0][1])
        assert actual["rows"].tolist() == [1, 1]
    else:
        assert actual["position_loss"].item() == 0


def test_diag_decision_and_paired_ce():
    ids = (3, 1, 2)
    out = dict(first_logits=torch.tensor([[0., 0., 0., 1.], [0., 1., 2., 0.], [0., 1., 1., 2.]]),
               first_labels=torch.tensor(ids))
    scores = diag.first_scores(out, ids, [0, 1, 2])
    assert scores[0] == pytest.approx(math.log(2) - 1)
    assert scores[1] == pytest.approx(math.log(math.exp(1) + math.exp(2)))
    with pytest.raises(ValueError, match="first supervised"):
        diag.first_scores(out, ids, [1, 0, 2])
    data = [(diag.POS, 2), (diag.POS, 0), (diag.HARD, 2), (diag.HARD, -1), (diag.EASY, -2)]
    rows = [dict(task=t, real=dict(score_pos=s, ce_loss=1.), wrong_protein=dict(ce_loss=1. + .1 * s))
            for t, s in data]
    rows[0]["shifted_ref"] = dict(ce_loss=2)
    d = diag.classification(rows, "real")
    assert d["accuracy"] == 3 / 5 and d["recall"] == d["tnr_hard"] == .5 and d["tnr_easy"] == 1
    assert d["auroc_hard"] == .625 and d["auroc_easy"] == 1 and d["auroc"] == .75
    assert diag.auroc([1], []) is None
    p = diag.paired(rows, "wrong_protein")
    assert p["n"] == 5 and p["delta"] == pytest.approx(.02) and p["win_rate"] == .4
    assert diag.paired(rows, "shifted_ref") == dict(n=1, real=1., ablated=2., delta=1., win_rate=1.)


def test_diag_localization_matches_stage0():
    probs = torch.tensor([[.5, .8, .7, .9], [.4, .5, .7, .2], [.5, .9, .9, .1]])
    valid = torch.arange(4) < torch.tensor([2, 4, 1])[:, None]
    truth = torch.tensor([[1, 0, 0, 0], [0, 1, 0, 1], [1, 0, 0, 0]]).bool()
    flags = torch.tensor([[1, 1, 0, 0], [1, 0, 1, 1], [1, 1, 1, 0]]).bool()
    model = torch.nn.Identity()
    model.forward = lambda *a, **kw: dict(mask_probs=probs, mask_predictions=probs >= .5)
    stage0 = evaluate(model, [(probs, valid, probs, truth, flags, torch.full((3,), -1))], torch.device("cpu"))
    results = diag.mask_metrics(probs, valid, truth)
    rows = [dict(targets=[dict(groups=[g for g, use in zip(diag.GROUPS, group) if use], real=stats)
                          for stats, group in zip(results, flags)])]
    actual = diag.localization(rows, "real")
    for name in diag.GROUPS:
        for key in ("n", "F1", "IoU"):
            assert actual[name][key] == pytest.approx(stage0[name][key])
    assert actual["Overall"]["prob_std"] == pytest.approx(stage0["prob_std"])
    assert actual["1-5 aa"]["prob_std"] == pytest.approx(.15)
    assert actual["Overall"]["n_std"] == 2
    assert diag.target_groups(dict(spans=[[2, 4], [8, 9]], ft_type="site")) == list(diag.GROUPS[:3])
    assert diag.target_groups(dict(spans=[[0, 100]], ft_type="domain")) == ["Overall", "long_domain"]


def test_diag_generation_format_and_unmatched_masks():
    assert diag.format_ok(diag.REF, "Functional description.", 0, 0)
    assert not diag.format_ok(diag.REF, "<protein_seq>", 0, 0)
    assert diag.format_ok(diag.HARD, REJECTION, 0, 0)
    assert not diag.format_ok(diag.EASY, "No", 0, 0)
    assert diag.format_ok(diag.POS, "The match is <frag_position>.", 1, 1)
    assert not diag.format_ok(diag.POS, "The match is <frag_position>.", 1, 2)
    text = "1. <region_start>site <frag_position><region_end>"
    assert diag.format_ok(diag.DIS, text, 1, 2)
    assert not diag.format_ok(diag.DIS, text + "<region_start>", 1, 1)
    assert not diag.format_ok(diag.DIS, text.replace("site", ""), 1, 1)
    m = torch.tensor([True, False])
    record = diag.generation_record(tiny_tok(), dict(task=diag.POS, targets=[dict(spans=[[9, 10]])] * 2),
                                    dict(target_masks=[m, m], position_ref=None, answer="answer"),
                                    "The match is <frag_position>.",
                                    [dict(mask=m, absolute_spans=[(9, 10)])])
    assert record["mask_f1"] == record["mask_iou"] == .5 and not record["format_ok"]


def test_diag_split_guard(monkeypatch):
    with pytest.raises(AssertionError):
        diag.validation_data(None, None, None, 8, split="train")
    def unsafe(root, split, task):
        assert split == "val"
        yield dict(split=split, task=task, is_temporal_new=True)
    monkeypatch.setattr(diag, "task_rows", unsafe)
    with pytest.raises(AssertionError):
        diag.validation_data(None, None, None, 8)


def diagnostic_fixture(root):
    import gzip
    from tokenizers import pre_tokenizers
    base, stage1, store = root / "base", root / "stage1", root / "esm"
    base.mkdir()
    stage1.mkdir()
    mock_checkpoint(base)
    words = ["[PAD]", "[EOS]", "[UNK]", "No", "The", "There", "site", "role"]
    vocab = {word: i for i, word in enumerate(words + [str(j) for j in range(8, 48)])}
    engine = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    engine.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=engine, pad_token="[PAD]", eos_token="[EOS]",
                                  unk_token="[UNK]")
    tok.chat_template = "{{ messages[0]['content'] }}"
    tok.save_pretrained(base)
    m = ProteinQwen35ForCausalLM.from_qwen35_pretrained(base, tok)
    stage0 = root / "best.pt"
    m.protein_sam.save_model(stage0)
    torch.save(m.extract_non_lora_state_dict(), stage1 / "non_lora_trainables.pt")
    (stage1 / "run_stage1_align_v2.log").write_text(
        "{'loss':1.2,'ce_loss':0.7,'position_loss':0.1,'grad_norm':'1e-2'}\n")
    with ESMFeatureStoreWriter(store, 16) as writer:
        for task in ("referring", "grounding", "discovery"):
            (root / task).mkdir()
            with gzip.open(root / task / "val.jsonl.gz", "wt") as f:
                for i in range(8 if task == "grounding" else 4):
                    name = f"{task}-{i}"
                    n = 120 if i == 2 else 13 + i
                    row = dict(task=task, sample_id=name, split="val", uid=name, length=n,
                               is_temporal_new=False, homology_tier=diag.TIERS[i % 3])
                    writer.write(name, torch.randn(n, 16))
                    spans = [[[1, 2]], [[0, 2], [5, 7]], [[1, 101]], [[1, 7]]][i % 4]
                    t = dict(instance_id=name, ft_type="domain" if i == 2 else "site",
                             spans=spans, referring_description="site role")
                    if task == "referring":
                        row.update(t)
                    else:
                        if task == "grounding":
                            count = (2 if i == 3 else 1) if i < 4 else 0
                            row.update(is_positive=i < 4, grounding_query="site",
                                       negative_type=None if count else diag.HARD if i < 6 else diag.EASY)
                        else:
                            count = [1, 2, 3, 5][i]
                        row["target_instances"] = [t] if count else []
                        for j in range(1, count):
                            row["target_instances"].append(dict(t, instance_id=f"{name}-{j}",
                                                                spans=[[8, 14]] if task == "grounding"
                                                                else [[7 + j, 8 + j]]))
                    f.write(json.dumps(row) + "\n")
    return SimpleNamespace(model_path=base, stage0=stage0, stage1=stage1, data_dir=root,
                           feature_store=store, output_json=None, seed=42, device="cpu",
                           batch_size=4, max_seq_len=128)


def test_diag_run_diagnostics(tmp_path, capsys, monkeypatch):
    args = diagnostic_fixture(tmp_path)
    quotas = {task: {g: 1 if task not in (diag.HARD, diag.EASY) else 2 for g in groups}
              for task, groups in diag.QUOTAS.items()}
    calls, forwards = [], []
    generate = ProteinQwen35ForCausalLM.generate_with_grounding
    forward = diag.diagnostic_forward

    def check_generation(self, tok, **kw):
        assert self.config.use_cache and kw["use_cache"] and kw["do_sample"] is False
        assert "labels" not in kw and "target_masks" not in kw
        assert kw["input_ids"].shape[0] == 4 and not torch.is_grad_enabled()
        calls.append(kw["max_new_tokens"])
        return generate(self, tok, **kw)

    def check_forward(model, batch):
        assert not model.config.use_cache and not torch.is_grad_enabled()
        forwards.append(batch)
        return forward(model, batch)

    monkeypatch.setattr(ProteinQwen35ForCausalLM, "generate_with_grounding", check_generation)
    monkeypatch.setattr(diag, "diagnostic_forward", check_forward)
    report = diag.run_diagnostics(args, quotas=quotas)
    lines = capsys.readouterr().out.splitlines()
    assert calls == [96, 64, 48, 256]
    assert lines[-2:] == ["DIAG_STAGE1_OK", "STAGE1_DIAG_DONE"]
    assert len(lines[lines.index(diag.summary_lines(report)[0]):]) <= 85
    output = args.stage1 / "stage1_diagnostics.json"
    result = json.loads(output.read_bytes())
    assert result["split"] == "val" and len(result["samples"]) == 16
    assert len(result["generation"]["samples"]) == 16
    assert all(r["uid"] != r["donor"]["uid"] for r in result["samples"])
    assert result["answer_token_ids"] == {"No": 3, "The": 4, "There": 5}
    metrics = result["metrics"]
    assert metrics["n_shifted"] == 3
    assert metrics["grounding"]["Overall"]["real"]["n"] == 8
    assert metrics["localization"][diag.DIS]["Overall"]["real"]["Overall"]["n"] == 11
    assert metrics["localization"][diag.POS]["Overall"]["wrong_protein"]["Overall"]["n"] == 5
    for task, groups in metrics["ce"].items():
        samples = [r for r in result["samples"] if r["task"] == task]
        assert groups["Overall"]["wrong_protein"]["real"] == pytest.approx(
            sum(r["real"]["ce_loss"] for r in samples) / len(samples))
    assert len(forwards) == 11
    shifted = forwards.pop(6)
    reference = forwards[4]
    assert all(x is not None for x in shifted["position_refs"])
    for key in ("input_ids", "labels", "protein_features", "protein_attention_mask"):
        assert torch.equal(reference[key][:3], shifted[key])
    assert shifted["position_refs"] != reference["position_refs"][:3]
    for j in range(0, 10, 2):
        real, wrong = forwards[j:j + 2]
        for key in ("input_ids", "labels", "attention_mask", "protein_attention_mask"):
            assert torch.equal(real[key], wrong[key])
        assert real["position_refs"] == wrong["position_refs"]
        assert not torch.equal(real["protein_features"], wrong["protein_features"])
    report["curve"]["bins"] *= 120
    assert len(diag.summary_lines(report)) <= 85
    before = output.read_bytes()
    with pytest.raises(ValueError):
        diag.write_report(output, dict(invalid=float("nan")))
    assert output.read_bytes() == before and not list(args.stage1.glob("*.partial"))
