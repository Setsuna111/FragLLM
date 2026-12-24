"""Offline inference contracts using the local tokenizers and tiny CPU models only."""
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoTokenizer, EsmModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset.swissprot_v2_dataset import (
    DATA, ESM, REJECTION, TASKS, SwissProtV2Dataset, chat_prefix, discovery_entry,
    grounding_answer, task_rows)
from models.esm_feature_store import ESMFeatureStoreWriter
from models.protein_qwen35 import ProteinQwen35ForCausalLM
from scripts import infer_fragllm_v2 as infer
from scripts.extract_esm2_3b_features import extract_sequence
from scripts.merge_lora_v2 import export_merged
from scripts.train_fragllm_v2 import configure_stage, save_trainables
from test_fragllm_v2 import cfg, cpu_reference, diagnostic_fixture, tiny_tok, tok


def options(**kwargs):
    return SimpleNamespace(**dict(dict(device="cpu", max_seq_len=8, mask_threshold=.5,
                                       ref_instruction=0, max_new_tokens=16, feature_store=None,
                                       esm_path=None, merged_model=None), **kwargs))


def test_validation_prompts_equal_training_prefixes(tok):
    examples = [next(task_rows(DATA, "val", "referring"))]
    for positive in (True, False):
        examples.append(next(r for r in task_rows(DATA, "val", "grounding")
                             if r["is_positive"] == positive and r["length"] <= 2048))
    examples.append(next(task_rows(DATA, "val", "discovery")))
    ds = SwissProtV2Dataset(tok, split="val", rows=examples)
    assert len(ds) == 4
    for row, sample in zip(examples, ds, strict=True):
        width = len(sample["sequence"])
        prompt = infer.prompt_ids(tok, row, width)
        assert torch.equal(prompt, sample["input_ids"][:sample["prompt_length"]])
        assert prompt.tolist().count(tok.convert_tokens_to_ids(infer.SEQ)) == width
        if row["task"] == "referring":
            assert list(infer.windows(row, 2048)) == [(sample["window_start"], sample["position_ref"])]
            other = infer.prompt_ids(tok, row, width, 1)
            assert other.tolist() == chat_prefix(tok, infer.SEQ * width + "\n" + infer.REGION * 4
                                                 + "\n" + infer.REF_INSTRUCTIONS[1])
        else:
            # Inference must not need target_instances, is_positive or a reference answer.
            minimal = {k: v for k, v in row.items() if k in ("grounding_query", "task", "length")}
            assert torch.equal(infer.prompt_ids(tok, minimal, width), prompt)


def test_decode_singletons_components_and_empty():
    p = torch.zeros(300)
    assert infer.decode_mask(p) is None
    p[[146, 172, 195]] = torch.tensor([.9, .5, .7])
    result = infer.decode_mask(p)
    assert result["spans"] == [[146, 147], [172, 173], [195, 196]]
    assert result["score"] == pytest.approx(.7)
    assert infer.decode_mask(p, .75)["spans"] == [[146, 147]]
    p = torch.ones(42)
    p[20] = 0
    assert infer.decode_mask(p, offset=5)["spans"] == [[5, 25], [26, 47]]


def test_feature_store_and_lazy_online_fallback(tmp_path, monkeypatch):
    with ESMFeatureStoreWriter(tmp_path, 2) as writer:
        writer.write("cached", torch.arange(16).reshape(8, 2))
    calls = []

    class FakeESM(torch.nn.Module):
        device = "cpu"

        def forward(self, input_ids, **kwargs):
            calls.append(input_ids.size(1))
            index = torch.arange(input_ids.size(1)).expand_as(input_ids)
            return SimpleNamespace(last_hidden_state=torch.stack((input_ids, index), -1).bfloat16())

    monkeypatch.setattr(EsmModel, "from_pretrained", lambda *a, **kw: FakeESM())
    source = infer.Features(options(feature_store=tmp_path, esm_path=ESM))
    assert source.get("cached", "ACDEFGHI", 3, 5).tolist() == [[6, 7], [8, 9]]
    assert source.model is None
    with pytest.raises(ValueError, match="Stale"):
        source.get("cached", "ABC", 0, 3)
    with pytest.raises(KeyError, match="esm-path"):
        infer.Features(options()).get("absent", "ACD", 0, 3)
    seq = "ACDEFGHIKL" * 430
    a = source.get("absent", seq, 0, 2048)
    b = source.get("absent", seq, 1900, 3948)
    c = source.get("absent", seq, 2252, 4300)
    assert calls == [2050] * 4
    full = extract_sequence(seq, source.tokenizer, FakeESM())
    for chunk, start in ((a, 0), (b, 1900), (c, 2252)):
        torch.testing.assert_close(chunk, full[start:start+2048], rtol=0, atol=0)


class MockModel:
    def __init__(self, outputs, scores=False):
        self.outputs = iter(outputs)
        self.calls = []
        self.scores = scores

    def generate_with_grounding(self, tok, **kw):
        assert not torch.is_grad_enabled() and kw["use_cache"] and not kw["do_sample"]
        assert "labels" not in kw and "target_masks" not in kw
        self.calls.append(kw)
        text, masks = next(self.outputs)
        if self.scores and kw["logits_processor"]:
            processor, = kw["logits_processor"]
            logits = torch.zeros((1, len(tok)))
            logits[0, processor.ids] = torch.tensor([.1, .6, .3]).log()
            assert processor(None, logits) is logits
            processor(None, torch.zeros_like(logits))
        items = []
        for hits in masks:
            probs = torch.zeros(kw["protein_features"].size(1))
            for index, value in hits.items():
                probs[index] = value
            items.append(dict(probs=probs, spans=[], absolute_spans=[]))
        return dict(generated_texts=[text + tok.eos_token + "ignored"], per_sample_masks=[items])


class FakeFeatures:
    def get(self, uid, sequence, start, end):
        return torch.arange(start, end).view(-1, 1)


def long_sample(tok, task, outputs, **fields):
    model = MockModel(outputs)
    row = dict(task=task, length=16, sample_id="sample", uid="u", grounding_query="site?", **fields)
    pred = infer.predict(model, tok, FakeFeatures(), row, "A" * 16, options())
    assert all(call["protein_features"].shape == (1, 8, 1) for call in model.calls)
    assert all(call["input_ids"].eq(tok.convert_tokens_to_ids(infer.SEQ)).sum() == 8
               for call in model.calls)
    if task != "referring":
        assert [c["window_start"].item() for c in model.calls] == [0, 4, 8]
        assert all(c["position_refs"] == [None] for c in model.calls)
    return pred, model.calls


def test_ref_crop_and_overwide_target(tok):
    pred, calls = long_sample(tok, "referring", [("catalytic", [])], spans=[[6, 7], [9, 10]])
    assert calls[0]["position_refs"] == [[(2, 3), (5, 6)]]
    assert calls[0]["protein_features"].flatten().tolist() == list(range(4, 12))
    assert pred["pred_instances"] == [dict(text="catalytic", score=1., spans=[])]
    _, calls = long_sample(tok, "referring", [("domain", [])], spans=[[1, 15]])
    assert calls[0]["position_refs"] == [[(0, 8)]]
    _, calls = long_sample(tok, "referring", [("site", [])], spans=[[0, 1], [15, 16]])
    start = calls[0]["window_start"].item()
    (s, e), = calls[0]["position_refs"][0]
    assert 0 <= s < e <= 8 and (s + start, e + start) in ((0, 1), (15, 16))


def test_grounding_fusion_and_all_reject(tok):
    one = grounding_answer(1)
    pred, _ = long_sample(tok, "grounding", [
        (one, [{1: .6, 6: .7}]), (one, [{2: .9, 3: .8, 4: .9}]), (REJECTION, [])])
    assert not pred["pred_abstain"] and pred["abstain_score"] == 0.
    item, = pred["pred_instances"]
    assert item["spans"] == [[1, 2], [6, 9]]
    assert item["score"] == pytest.approx(.8)
    pred, _ = long_sample(tok, "grounding", [
        (REJECTION, []), (one, [{0: .4}]), (REJECTION + one, [{2: .9}])])
    assert pred["pred_abstain"] and pred["abstain_score"] == 1. and not pred["pred_instances"]


def test_grounding_multi_instance_window_order(tok):
    two = grounding_answer(2)
    pred, _ = long_sample(tok, "grounding", [
        (two, [{4: .8}, {6: .7}]), (two, [{2: .9, 3: .9}, {0: .9}]), (REJECTION, [])])
    assert [i["spans"] for i in pred["pred_instances"]] == [[[4, 5]], [[6, 8]]]


def test_discovery_alignment_and_cross_window_iou(tok):
    first = "\n".join(discovery_entry(i, s) for i, s in enumerate(["empty", "low", "first"], 1))
    second = infer.POSITION + "\n" + discovery_entry(1, "high")
    pred, _ = long_sample(tok, "discovery", [
        (first, [{}, {5: .6, 7: .6}, {0: .7}]),
        (second, [{0: .9}, {1: .95}]), (discovery_entry(1, "last"), [{3: .8, 7: .8}])])
    assert [(i["text"], i["spans"]) for i in pred["pred_instances"]] == [
        ("first", [[0, 1]]), ("high", [[5, 6]]), ("last", [[11, 12], [15, 16]])]
    assert pred["pred_instances"][1]["score"] == pytest.approx(.95)


def test_discovery_comparison_signs_and_unfinished_entries():
    text = infer.START + "incomplete " + infer.POSITION + "\n"
    text += discovery_entry(2, "active at pH > 7 and < 9") + "\n" + infer.START + "truncated"
    masks = [torch.tensor([.9, 0.]), torch.tensor([0., .8])]
    (_, item), = infer.discovery_entries(text, masks, 4, .5)
    assert item["text"] == "active at pH > 7 and < 9"
    assert item["spans"] == [[5, 6]]


def make_dataset(root):
    def write(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

    sequences = []
    with ESMFeatureStoreWriter(root / "store", 16) as writer:
        for split in ("test", "temporal_new"):
            common = dict(uid="u_" + split, split=split, length=6, is_temporal_new=split == "temporal_new")
            sequences.append(dict(common, sequence="ACDEFG"))
            writer.write(common["uid"], torch.randn(6, 16))
            for task in TASKS:
                rows = []
                for i in range(5 if task == "grounding" else 1):
                    row = dict(common, task=task, sample_id=f"{split}_{task}_{i}")
                    if task == "grounding":
                        row["grounding_query"] = f"site {i}"
                    if task == "referring":
                        row["spans"] = [[1, 2]]
                    rows.append(row)
                write(root / task / f"{split}.jsonl.gz", rows)
    write(root / "sequences.jsonl.gz", sequences)
    return ["--data-dir", str(root), "--feature-store", str(root / "store"),
            "--device", "cpu", "--output-dir", str(root / "out")]


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def check_contract(row):
    assert set(row) == {"uid", "sample_id", "task", "pred_abstain", "abstain_score", "pred_instances"}
    assert all(type(row[k]) is str and row[k] for k in ("uid", "sample_id", "task"))
    assert type(row["pred_abstain"]) is bool and type(row["abstain_score"]) is float
    assert 0 <= row["abstain_score"] <= 1 and type(row["pred_instances"]) is list
    for item in row["pred_instances"]:
        assert set(item) == {"spans", "text", "score"}
        assert type(item["score"]) is float and 0 <= item["score"] <= 1
        assert type(item["text"]) is str and type(item["spans"]) is list
        assert all(type(s) is list and len(s) == 2 and all(type(k) is int for k in s)
                   and 0 <= s[0] < s[1] <= 6 for s in item["spans"])


def test_cli_mock_jsonl_all_tasks_and_splits(tmp_path, tok, monkeypatch):
    argv = make_dataset(tmp_path)
    outputs = [
        ("A binding site.", []),
        (grounding_answer(1), [{0: .7, 4: .9}]),
        (grounding_answer(2), [{1: .99}, {4: .8, 5: .8}]),
        (REJECTION, []), (grounding_answer(1), [{}]), ("unknown", []),
        (discovery_entry(1, "first") + "\n" + discovery_entry(2, "second"), [{0: .9}, {3: .8}])]
    model = MockModel(outputs * 2, scores=True)
    monkeypatch.setattr(infer, "load_model", lambda args: (model, tok))
    infer.main(argv + ["--checkpoint-dir", str(tmp_path)])
    assert len(model.calls) == 14
    for split in ("test", "temporal_new"):
        ref, ground, disc = [read(tmp_path / "out" / f"{t}_{split}.jsonl") for t in TASKS]
        for row in ref + ground + disc:
            check_contract(row)
            assert row["uid"] == "u_" + split and row["sample_id"].startswith(split)
        assert not ref[0]["pred_abstain"] and ref[0]["abstain_score"] == 0.
        assert ref[0]["pred_instances"] == [dict(spans=[], score=1., text="A binding site.")]
        assert all(r["abstain_score"] == pytest.approx(.1) for r in ground)
        assert [r["pred_abstain"] for r in ground] == [False, False, True, True, True]
        assert [len(r["pred_instances"]) for r in ground] == [1, 2, 0, 0, 0]
        assert ground[0]["pred_instances"][0]["spans"] == [[0, 1], [4, 5]]
        assert all(not i["text"] for r in ground for i in r["pred_instances"])
        assert [i["text"] for i in disc[0]["pred_instances"]] == ["first", "second"]


def test_resume_and_checked_merge(tmp_path, tok, monkeypatch):
    argv = make_dataset(tmp_path) + ["--tasks", "grounding", "--splits", "test", "--num-shards", "2"]
    model = MockModel([(REJECTION, [])] * 5)
    monkeypatch.setattr(infer, "load_model", lambda args: (model, tok))
    run = argv + ["--merged-model", str(tmp_path)]
    infer.main(run + ["--max-samples", "1"])
    first = tmp_path / "out/grounding_test.rank0-of-2.jsonl"
    with first.open("ab") as f:
        f.write(b'{"sample_id":')
    for rank in (1, 0):
        infer.main(run + ["--shard-rank", str(rank), "--resume"])
    assert len(model.calls) == 5
    assert [r["sample_id"][-1] for r in read(first)] == list("024")
    merge = argv + ["--merge-shards"]
    with first.open("ab") as f:
        f.write(first.read_bytes().splitlines(keepends=True)[0])
    infer.main(merge)
    final = tmp_path / "out/grounding_test.jsonl"
    assert [r["sample_id"][-1] for r in read(final)] == list("01234")
    before = final.read_bytes()
    data = read(first)
    for error, content in [
        ("Corrupt JSON", b"not json\n"),
        ("Missing", b""),
        ("Conflicting", first.read_bytes() + json.dumps(dict(data[0], abstain_score=.4)).encode()),
        ("Invalid prediction", b'{"sample_id":"broken"}\n')]:
        first.write_bytes(content)
        with pytest.raises(ValueError, match=error):
            infer.main(merge)
        assert final.read_bytes() == before


def test_parallel_shell_two_cpu_workers(tmp_path):
    make_dataset(tmp_path)
    config = cfg()
    config.layer_types = ["full_attention"] * config.num_hidden_layers
    model = ProteinQwen35ForCausalLM(config)
    t = tiny_tok()
    model.bind_special_tokens(t)
    model.collapse_token_tables().save_pretrained(tmp_path / "merged")
    t.save_pretrained(tmp_path / "merged")
    env = dict(os.environ, FRAGLLM_PYTHON=sys.executable, FRAGLLM_DATA_DIR=str(tmp_path),
               FRAGLLM_OUTPUT_DIR=str(tmp_path / "out"), FRAGLLM_FEATURE_STORE=str(tmp_path / "store"),
               FRAGLLM_CACHE_DIR=str(tmp_path / "cache"), FRAGLLM_TRITON_CACHE_DIR=str(tmp_path / "triton"),
               FRAGLLM_MERGED_MODEL=str(tmp_path / "merged"), FRAGLLM_TASKS="grounding",
               FRAGLLM_SPLITS="temporal_new", FRAGLLM_MAX_NEW_TOKENS="2", FRAGLLM_MASK_THRESHOLD=".6",
               FRAGLLM_NUM_GPUS="2", FRAGLLM_MAX_SAMPLES="3", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    proc = subprocess.run(["bash", str(ROOT / "scripts/run_infer_v2.sh"), "--device", "cpu"],
                          env=env, capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, proc.stderr
    assert "merged grounding_temporal_new.jsonl rows=3" in proc.stdout.splitlines()[-40:]
    assert "INFER_V2_DONE" in proc.stdout
    files = sorted((tmp_path / "out").glob("*.rank*.jsonl"))
    assert [len(read(path)) for path in files] == [2, 1]
    assert [r["sample_id"][-1] for r in read(tmp_path / "out/grounding_temporal_new.jsonl")] == list("012")


def test_real_generation_and_checkpoint_roundtrip(tmp_path):
    fixture = diagnostic_fixture(tmp_path)
    t = AutoTokenizer.from_pretrained(fixture.model_path, local_files_only=True)
    base = ProteinQwen35ForCausalLM.from_qwen35_pretrained(
        fixture.model_path, t, dtype=torch.float32, fragment_adapter_arch="prenorm_qknorm", adapter_dim=20)
    stage1, stage2, merged, raw = [tmp_path / n for n in ("s1", "s2", "merged", "raw")]
    save_trainables(configure_stage(base, 1), t, stage1)
    args = options(base_model_path=fixture.model_path, checkpoint_dir=stage1)
    original, _ = infer.load_model(args)
    assert original.config.fragment_adapter_arch == "prenorm_qknorm" and original.config.adapter_dim == 20
    torch.testing.assert_close(original.state_dict(), base.state_dict(), rtol=0, atol=0)
    base.save_pretrained(raw)
    t.save_pretrained(raw)
    standalone, _ = infer.load_model(options(merged_model=raw))
    torch.testing.assert_close(standalone.state_dict(), base.state_dict(), rtol=0, atol=0)
    adapter = configure_stage(base, 2)
    with torch.no_grad():
        for name, p in adapter.named_parameters():
            if "lora_B" in name:
                p.normal_(std=.02)
    save_trainables(adapter, t, stage2)
    args.checkpoint_dir = stage2
    loaded, tok2 = infer.load_model(args)
    assert not loaded.training and not any(p.requires_grad for p in loaded.parameters())
    assert loaded.config.use_cache and loaded.config.fragment_adapter_arch == "prenorm_qknorm"
    row = dict(uid="u", sample_id="s", length=6, task="grounding", grounding_query="site")
    x = torch.randn(6, 16)
    features = SimpleNamespace(get=lambda *a: x)
    ids = infer.prompt_ids(tok2, row, 6)[None]
    batch = dict(input_ids=ids, attention_mask=torch.ones_like(ids), protein_features=x[None],
                 protein_attention_mask=torch.ones(1, 6, dtype=torch.bool))
    def logits(model):
        with torch.no_grad():
            return model.eval()(**batch, use_cache=False, logits_to_keep=1).logits[0, -1]
    expected = logits(adapter)
    torch.testing.assert_close(logits(loaded), expected)
    assert not torch.allclose(logits(original), expected)
    # Exercise the real generate_with_grounding path, including its first-step processor.
    pred = infer.predict(loaded, tok2, features, row, "ACDEFG", args)
    check_contract(pred)
    candidate_ids = infer.FirstStep(tok2).ids
    assert pred["abstain_score"] == pytest.approx(expected[candidate_ids].softmax(0)[0].item(), abs=1e-5)
    export_merged(adapter, t, merged, check=False)
    model, _ = infer.load_model(options(merged_model=merged))
    assert model.config.fragment_adapter_arch == "prenorm_qknorm"
    torch.testing.assert_close(logits(model), expected, atol=1e-5, rtol=1e-5)
    (stage2 / "adapter_config.json").unlink()
    with pytest.raises(ValueError, match="Incomplete LoRA"):
        infer.load_model(args)
