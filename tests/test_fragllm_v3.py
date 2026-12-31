"""V3 CPU contracts. Tiny weights, real tokenizer, no network or dataset writes."""
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from accelerate.data_loader import BatchSamplerShard

from test_fragllm_v2 import cfg, cpu_reference, tiny_tok, tok, mock_checkpoint
from test_infer_fragllm_v2 import FakeFeatures, options
from dataset import swissprot_v2_dataset as data
from eval_v2 import quick_eval
from model_grounding_segformer.protein_sam_v3 import ProteinSAMV3, match_targets
from model_grounding_segformer.protein_sam_v2 import mask_losses
from models.protein_qwen35 import ProteinQwen35Config, ProteinQwen35ForCausalLM
from scripts import infer_fragllm_v2 as infer, train_fragllm_v2 as train, merge_lora_v2 as merge
from scripts import train_stage0_proteinsam_v3 as stage0, precompute_qwen_stage0_v3_prompts as pre


def sam():
    return ProteinSAMV3(16, 32, 4, 2, 24, dropout=0.)


def tiny():
    config = cfg()
    config.architecture_version = "v3"
    model, tokenizer = ProteinQwen35ForCausalLM(config), tiny_tok()
    model.bind_special_tokens(tokenizer)
    return model, tokenizer


def example(kind="mixed"):
    ids = torch.tensor([[48, 48, 48, 48, 49, 9, 8, 7, 6, 1],
                        [48, 48, 51, 7, 50, 52, 51, 50, 52, 1],
                        [48, 48, 48, 7, 6, 8, 50, 7, 6, 1],
                        [48, 48, 22, 7, 4, 6, 8, 9, 3, 1]])
    labels = ids.clone()
    labels[0, :5], labels[1:, :3] = -100, -100
    batch = dict(input_ids=ids, labels=labels, attention_mask=torch.ones_like(ids),
                 protein_features=torch.randn(4, 4, 16),
                 position_refs=[[(0, 1), (3, 4)], None, None, None],
                 protein_attention_mask=ids[:, :4] == 48, match_groups=[[], ["domain"]*2, ["grounding"], []],
                 target_masks=[[], [torch.tensor([1, 0]), torch.tensor([0, 1])], [torch.tensor([0, 1, 0])], []])
    sl = {"ref": slice(1), "negative": slice(3, 4), "positive": slice(1, 3), "mixed": slice(None)}[kind]
    return {k: v[sl] for k, v in batch.items()}


def test_strict_padding_noncontiguous_and_empty():
    head = sam().eval()
    x, p = torch.randn(3, 13, 16), torch.randn(3, 2, 32)
    valid = torch.arange(13) < torch.tensor([11, 7, 0])[:, None]
    keep = torch.tensor([[1, 1], [1, 0], [0, 0]], dtype=torch.bool)
    expected = head(x, valid, p, keep)
    for loc in ([0, 1], [2, 6]):
        wide = torch.full((3, 8, 32), float("nan"))
        wide[:, loc] = p
        mask = torch.zeros(3, 8, dtype=torch.bool)
        mask[:, loc] = keep
        got = head(x, valid, wide, mask)
        for key in ("mask_probs", "mask_logits"):
            assert (expected[key] - got[key][:, loc]).abs().max().item() == 0.
            assert not got[key][~mask].any()
    zero = head(x, valid, p, torch.zeros_like(keep), torch.ones(3, 2, 13))
    assert zero["loss"].item() == 0 and not zero["mask_probs"].any()
    zero["loss"].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
    assert head(x, valid, p[:, 0])["mask_probs"].shape == (3, 1, 13)


def test_hungarian_symmetry_loss_and_gradients():
    model = sam()
    x, p = torch.randn(2, 9, 16), torch.randn(2, 1, 32).expand(2, 3, 32)
    valid = torch.arange(9) < torch.tensor([9, 6])[:, None]
    query = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool)
    labels = torch.eye(9)[:3].repeat(2, 1, 1)
    labels[1, 2] = float("nan")
    groups = [["repeat", "repeat", "domain"], ["grounding", "grounding"]]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(x, valid, p, query, labels, groups, torch.tensor([1., 2.]))
        rev = model(x, valid, p, query, labels[:, [1, 0, 2]], groups, torch.tensor([[1.]*3, [2.]*3]))
    assert out["loss"].dtype == torch.float32
    assert not torch.equal(out["mask_probs"][0, 0], out["mask_probs"][0, 1])
    torch.testing.assert_close(out["loss"], rev["loss"], atol=0, rtol=0)
    out["loss"].backward()
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in model.parameters())
    assert model.order_scale.grad.abs() > 0


def test_match_respects_nested_types_and_weights():
    truth = torch.tensor([[[1., 1, 1, 1], [0., 1, 0, 0]]])
    z = (truth.flip(1) - .5) * 16
    valid, keep = torch.ones(1, 4, dtype=torch.bool), torch.ones(1, 2, dtype=torch.bool)
    assert torch.equal(match_targets(z, truth, valid, keep, [["domain", "site"]]), truth)
    assert torch.equal(match_targets(z, truth, valid, keep, [["same"] * 2]), truth.flip(1))
    out = sam()(torch.randn(1, 4, 16), valid, torch.randn(1, 2, 32), keep, truth,
                [["domain", "site"]], torch.tensor([[3., 1.]]))
    ref = mask_losses(out["mask_logits"][0], truth[0], valid.expand(2, -1), torch.tensor([3., 1.]))
    torch.testing.assert_close(out["loss"], ref["loss"])


@pytest.mark.parametrize("stage", [1, 2])
@pytest.mark.parametrize("kind", ["ref", "positive", "negative", "mixed"])
def test_model_packing_and_unused_parameters(stage, kind):
    base, _ = tiny()
    assert base.fragment_adapter is None and not base.region_mask_emb.any()
    assert isinstance(base.protein_sam, ProteinSAMV3)
    model = train.configure_stage(base, stage, lora_r=2, lora_alpha=4)
    groups = train.optimizer_groups(model, 1.e-4, 1.e-5, .01)
    trained = [v for g in groups for v in g["params"]]
    assert len(trained) == len(set(trained)) and set(trained) == {p for p in model.parameters() if p.requires_grad}
    calls = []
    handle = base.protein_sam.register_forward_pre_hook(lambda m, x: calls.append(x[2].shape))
    out = model(**example(kind))
    handle.remove()
    out.loss.backward()
    assert torch.isfinite(out.loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trained)
    if kind in ("mixed", "positive"):
        assert calls == [(2, 2, 32)]
    else:
        assert out.position_loss.item() == 0.
    if kind in ("mixed", "ref"):
        assert base.region_mask_emb.grad.abs().sum() > 0


def test_pooling_highlight_and_reject_invalid_regions():
    model, _ = tiny()
    model.eval()
    batch = example("ref")
    ids, features = batch["input_ids"], batch["protein_features"]
    features[:, 1:3] = 999.
    valid, refs = batch["protein_attention_mask"], batch["position_refs"]
    seen = []
    hook = model.region_pool_adapter.register_forward_pre_hook(lambda m, x: seen.append(x[0].clone()))
    a = model.multimodal_embeddings(ids, features, valid, refs)
    hook.remove()
    assert torch.equal(seen[0], features[:, [0, 3]].float().mean(1))
    with torch.no_grad():
        model.region_mask_emb.fill_(1.)
    b = model.multimodal_embeddings(ids, features, valid, refs)
    assert torch.equal(b[0, [0, 3]], a[0, [0, 3]] + 1)
    assert torch.equal(b[0, 1:3], a[0, 1:3])
    with pytest.raises(ValueError):
        model.multimodal_embeddings(ids, features, valid, [[(0, 5)]])
    with pytest.raises(AssertionError):
        model.multimodal_embeddings(ids, features, valid, [None])
    with pytest.raises(ValueError):
        ProteinQwen35Config(architecture_version="v4")


@pytest.mark.parametrize("spans,expected", [
    ([[0, 1]], "(1 aa, 1): H."), ([[1, 4]], "(3 aa, 2-4): AHD."),
    ([[3, 4], [0, 1], [0, 1]], "(2 aa, discontinuous): H1, D4."),
    ([[0, 21]], "(21 aa, 1-21)."), ([[0, 12], [13, 23]], "(22 aa, 1-23, discontinuous).")])
def test_referring_hint_and_inference_prefix(tok, spans, expected):
    sequence = "HAHD" + "A"*30
    assert data.format_v3_region_hint(sequence, spans) == "Target region " + expected
    row = dict(split="val", task="referring", uid="u", sample_id="s", length=len(sequence),
               spans=sorted(spans), referring_description="SECRET_DESC", ligand_id="SECRET_ID",
               ligand_name="SECRET_NAME")
    item = data.SwissProtV2Dataset(tok, "val", rows=[row], sequences={"u": sequence}, dataset_version="v3")[0]
    prefix = item["input_ids"][:item["prompt_length"]]
    decoded = tok.decode(prefix)
    assert "SECRET" not in decoded and decoded.count("<region_feat>") == 1
    window = infer._prepare_window(tok, row, sequence, 0, row["spans"], options(max_seq_len=64), True)
    assert torch.equal(prefix, window["input_ids"])
    for bad in ([], [[1, 1]], [[-1, 1]], [[0, len(sequence)+1]]):
        with pytest.raises(ValueError):
            data.format_v3_region_hint(sequence, bad)


def test_discovery_64_and_jitter(tok, monkeypatch):
    targets = [dict(ft_type="zinc finger region", spans=[[i, i+1]], instance_id=str(i),
                    referring_description="SECRET") for i in range(65)]
    common = dict(split="train", length=65, uid="u", sample_id="s")
    rows = [dict(common, task="discovery", target_instances=targets[::-1]),
            dict(common, task="referring", spans=[[2, 22]], referring_description="SECRET"),
            dict(common, task="grounding", is_positive=True, grounding_query="where?", target_instances=targets[:2]),
            dict(common, task="grounding", is_positive=False, grounding_query="where?", target_instances=[])]
    monkeypatch.setattr(data.random, "randint", lambda lo, hi: hi)
    ds = data.SwissProtV2Dataset(tok, rows=rows, sequences={"u": "A"*65}, dataset_version="v3")
    disc, ref, pos, neg = list(ds)
    assert disc["instance_ids"] == list(map(str, range(64))) and "SECRET" not in disc["answer"]
    assert disc["answer"].splitlines()[-1] == data.discovery_entry(64, "zinc finger region")
    assert ref["position_ref"] == [(3, 23)]
    assert data.format_v3_region_hint(ref["sequence"], ref["position_ref"]) in tok.decode(ref["input_ids"])
    assert data.jitter([(1, 20)], 65) == [(1, 20)]
    assert data.jitter([(1, 23), (24, 30)], 65) == [(1, 23), (24, 30)]
    assert data.SwissProtV2Collator(tok)([disc, ref, pos, neg])["match_groups"] == [
        ["zinc finger region"]*64, [], ["grounding"]*2, []]


def test_train_only_frequency_bands():
    rows, expected = [], []
    for n, multiplier in [(1, 4.5), (5, 4.5), (6, 3.), (20, 3.), (21, 2.), (100, 2.),
                          (101, 1.4), (500, 1.4), (501, 1.1)]:
        rows.extend(dict(task="referring", split="train", ligand_id=f" L{n} " if i else "",
                         ligand_name=f"l{n}") for i in range(n))
        expected.extend([min(6., 2 * multiplier)]*n)
    rows.extend(dict(task="referring", split=split, ligand_id="L5") for split in ("val", "test", "temporal_new"))
    rows += [dict(task="referring", ligand_name=" "), dict(task="grounding", ligand_id="L5")]
    weights = data.compute_sample_weights(rows, task_weights={"referring": 2.}, max_weight=6.,
                                          ligand_freq_weighting=True)
    assert weights == expected + [2., 2., 2., 2., 1.]
    plain = data.compute_sample_weights(rows, ligand_freq_weighting=True)
    assert plain[:6] == [4.5]*6 and plain[6] == 3.
    report = data.ligand_weight_report(rows, weights)
    assert report["1-5"]["n"] == 6 and report["1-5"]["share"] == pytest.approx(36/sum(weights))


@pytest.mark.parametrize("world", [4, 16])
@pytest.mark.parametrize("weighted", [True, False])
def test_global_draw_sharded_exactly_once(world, weighted):
    rows = [dict(length=i%29) for i in range(259)]
    sampler = data.LengthBucketSampler(rows, max_seq_len=2048, micro_batch=4, world=world,
                                       grad_accum=16//world, length_bucket_mult=2, seed=42,
                                       sample_weights=list(range(1, 260)) if weighted else None)
    sampler.set_epoch(2)
    batches = data.ExactBatchSampler(sampler, world, 4)
    shards = [list(BatchSamplerShard(batches, world, rank)) for rank in range(world)]
    assert all(len(s) == math.ceil(259/(4*world)) for s in shards)
    assert all(0 < len(batch) <= 4 for s in shards for batch in s)
    observed = Counter(i for s in shards for batch in s for i in batch)
    assert observed == Counter(sampler)
    if not weighted:
        assert observed == Counter(range(259))

@pytest.mark.parametrize("schedule,steps", [
    ("cosine_min_lr", {0: 0., 3: .5, 6: 1., 53: .55, 100: .1}),
    ("wsd", {0: 0., 2: .4, 5: 1., 80: 1., 90: .55, 100: .1})])
def test_lr_groups_and_resume(schedule, steps):
    def make():
        opt = torch.optim.AdamW([dict(params=[torch.nn.Parameter(torch.ones(1))], lr=rate)
                                 for rate in (7.e-5, 3.e-6)])
        trainer = SimpleNamespace(optimizer=opt, lr_scheduler=None, schedule=(schedule, .1, .05, .75))
        return opt, train.FragTrainer.create_scheduler(trainer, 100)
    opt, sched = make()
    for i in range(101):
        if i in steps:
            assert sched.get_last_lr() == pytest.approx([rate*steps[i] for rate in (7.e-5, 3.e-6)])
        if i == 85:
            fresh, new = make()
            fresh.load_state_dict(opt.state_dict())
            new.load_state_dict(sched.state_dict())
            assert new.last_epoch == 85 and new.get_last_lr() == sched.get_last_lr()
            opt, sched = fresh, new
        opt.step()
        sched.step()


def test_activation_modes():
    model, _ = tiny()
    for name, flags in [("full", [True, True]), ("selective", [True, False]), ("off", [False, False])]:
        train.configure_activation(model, name)
        assert [layer.gradient_checkpointing for layer in model.model.layers] == flags


def test_full_plateau_checkpoint_and_resume(tmp_path):
    from transformers import TrainingArguments
    def make(path):
        model, tokenizer = tiny()
        model = train.configure_stage(model, 2, lora_r=2, lora_alpha=4, lora_dropout=.05)
        args = TrainingArguments(output_dir=str(path), use_cpu=True, max_steps=5, save_steps=5,
                                 per_device_train_batch_size=1, remove_unused_columns=False,
                                 save_total_limit=1, disable_tqdm=True, report_to="none", seed=7)
        return train.FragTrainer(model=model, args=args, processing_class=tokenizer, sam_lr=1.e-5,
                                 train_dataset=rows, data_collator=lambda b: b[0], schedule="wsd",
                                 callbacks=[train.PlateauCheckpoint(.80)])
    rows = [example() for _ in range(5)]
    trainer = make(tmp_path)
    trainer.train()
    path = tmp_path / "plateau_checkpoint"
    assert json.loads((path / "meta.json").read_text())["step"] == 4
    assert all((path / f).is_file() for f in ("trainer_state.json", "optimizer.pt", "scheduler.pt",
               "rng_state.pth", "non_lora_trainables.pt", "adapter_model.safetensors"))
    assert not (tmp_path / "checkpoint-4").exists()
    resumed = make(tmp_path / "resumed")
    # A production resume reloads the identical frozen Qwen base.
    for dst, src in zip(resumed.model.parameters(), trainer.model.parameters(), strict=True):
        if not dst.requires_grad:
            dst.data.copy_(src)
    resumed.train(resume_from_checkpoint=str(path))
    assert resumed.state.global_step == 5
    assert resumed.lr_scheduler.get_last_lr() == trainer.lr_scheduler.get_last_lr()
    for a, b in zip(resumed.model.parameters(), trainer.model.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_merged_v3_check_cli(tmp_path, monkeypatch, capsys):
    root, ckpt, dest = tmp_path / "base", tmp_path / "train", tmp_path / "merged"
    root.mkdir()
    mock_checkpoint(root)
    tokenizer = tiny_tok()
    model = ProteinQwen35ForCausalLM.from_qwen35_pretrained(root, tokenizer, architecture_version="v3")
    model = train.configure_stage(model, 2, lora_r=2, lora_alpha=4)
    with torch.no_grad():
        train.backbone(model).region_mask_emb.fill_(.125)
        for name, v in model.named_parameters():
            if "lora_B" in name:
                v.normal_(std=.001)
    train.save_trainables(model, tokenizer, ckpt)
    monkeypatch.setattr(sys, "argv", ["merge", "--model-path", str(root), "--checkpoint", str(ckpt),
                                       "--output-dir", str(dest), "--device", "cpu", "--check"])
    merge.main()
    assert "'reload_max_abs': 0.0" in capsys.readouterr().out
    reloaded = ProteinQwen35ForCausalLM.from_pretrained(dest, dtype=torch.bfloat16)
    assert reloaded.fragment_adapter is None
    state = reloaded.extract_non_lora_state_dict()
    for k, v in train.backbone(model).extract_non_lora_state_dict().items():
        assert torch.equal(v, state[k]) and torch.isfinite(v).all()


def test_generation_packs_all_positive_rows():
    model, tokenizer = tiny()
    model.eval()
    batch = example("positive")
    inputs = {k: v for k, v in batch.items() if k not in ("labels", "match_groups", "target_masks")}
    calls = []
    hook = model.protein_sam.register_forward_pre_hook(lambda m, args: calls.append(args[2].shape))
    out = model.generate_with_grounding(tokenizer, **inputs, max_new_tokens=2, threshold=0., do_sample=False,
                                        prefix_allowed_tokens_fn=lambda i, tokens: [50])
    hook.remove()
    assert calls == [(2, 2, 32)]
    assert [[r["spans"] for r in rows] for rows in out["per_sample_masks"]] == [
        [[(0, 2)], [(0, 2)]], [[(0, 3)], [(0, 3)]]]


def test_two_step_discovery_jsonl(tok, tmp_path):
    class Mock:
        config = SimpleNamespace(architecture_version="v3")
        calls = []
        def generate_with_grounding(self, tokenizer, **kw):
            self.calls.append(kw)
            if kw["position_refs"][0] is not None:
                assert len(kw["position_refs"]) == 2
                return dict(generated_texts=["first domain", "nested site"], per_sample_masks=[[], []])
            texts, masks = [], []
            for start in kw["window_start"].tolist():
                text = "\n".join(data.discovery_entry(i, name) for i, name in enumerate(
                    ["domain", "domain", "site", "binding site"], 1))
                hits = []
                for score in [.65, .88 if start else .75, .91, .0]:
                    prob = torch.zeros(8)
                    prob[4-start:7-start] = score
                    hits.append(dict(probs=prob))
                texts.append(text)
                masks.append(hits)
            return dict(generated_texts=texts, per_sample_masks=masks)

    row = dict(uid="u", sample_id="s", task="discovery", length=12, split="val",
               target_instances=[dict(spans=[[4, 7]], referring_description=t) for t in ("first domain", "nested site")])
    model = Mock()
    result = infer.predict(model, tok, FakeFeatures(), row, "A"*12, options(batch_size=4))
    infer.validate(result, "discovery")
    assert len(model.calls) == 2 and all(len(v["input_ids"]) == 2 for v in model.calls)
    assert sorted(p["score"] for p in result["pred_instances"]) == pytest.approx([.88, .91])
    assert all(p["spans"] == [[4, 7]] for p in result["pred_instances"])
    assert [p["text"] for p in result["pred_instances"]] == ["first domain", "nested site"]
    root = tmp_path / "discovery"
    root.mkdir()
    with gzip.open(root / "val.jsonl.gz", "wt") as stream:
        stream.write(json.dumps(row) + "\n")
    path = tmp_path / "discovery_val.jsonl"
    path.write_text(json.dumps(result) + "\n")
    metrics, _ = quick_eval.evaluate("discovery", quick_eval.aligned(path, tmp_path, "discovery", "val", None))
    assert metrics["overall"]["loc_disc_f1"] == metrics["overall"]["matched_rouge_l"] == 1.


def test_stage0_packs_and_gate_matches_quick_eval():
    class Store:
        records = {"u": {"length": 10}}
        def get(self, uid, start=0, end=1):
            return torch.ones(end-start, 16 if uid == "u" else 32)
        def __contains__(self, key):
            return True
    items = [dict(ft_type="repeat", spans=[[i, i+1]]) for i in (3, 0)]
    shared = dict(target_instances=items, length=10, uid="u", split="val")
    rows = [dict(shared, task="grounding", is_positive=True, grounding_query="query"),
            dict(shared, task="discovery", ignore_spans=[[2, 3]])]
    dataset = stage0.Stage0Dataset(None, "val", Store(), Store(), {"repeat": torch.ones(32)}, 8, rows)
    batch = stage0.collate(list(dataset))
    assert batch[0]["match_groups"] == [["grounding"]*2, ["repeat"]*2]
    assert batch[1][1]["target_instances"][0]["spans"] == [[0, 1]]
    out = stage0.forward_batch(sam(), batch, torch.device("cpu"))
    out["loss"].backward()
    assert torch.isfinite(out["loss"])
    counts = Counter()
    for row in batch[1]:
        stage0.accumulate(counts, row, torch.eye(8)[[0, 2]])
    scores = stage0.summarize(counts)
    assert scores["discovery"]["loc_disc_f1"] == pytest.approx(2/3)
    assert scores["discovery"]["raw_loc_disc_f1"] == .5
    assert scores["discovery"]["recall_by_type"]["repeat"] == .5


def test_idempotent_categories_and_read_only_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(pre, "text_config", lambda path: {"hidden_size": 32})
    torch.save({k: torch.ones(32) for k in data.FT_TYPES}, tmp_path / "category_prompts.pt")
    assert len(pre.precompute(tmp_path)) == 9
    assert (tmp_path / "meta.json").exists()
    with pytest.raises(ValueError):
        pre.precompute(tmp_path / "07_stage0_qwen_prompts")


def test_v3_cli_stage1_to_final_stage2(tmp_path, monkeypatch):
    from functools import partial
    from transformers import TrainingArguments
    root, first, second = tmp_path / "base", tmp_path / "align", tmp_path / "sft"
    root.mkdir()
    mock_checkpoint(root)
    tiny_tok().save_pretrained(root)
    tiny()[0].protein_sam.save_model(tmp_path / "best.pt")
    examples = [example() for _ in range(4)]
    monkeypatch.setattr(train, "SwissProtV2Dataset", lambda *a, **kw: examples)
    monkeypatch.setattr(train, "SwissProtV2Collator", lambda t: lambda items: items[0])
    monkeypatch.setattr(train, "TrainingArguments", partial(TrainingArguments, use_cpu=True))
    args = ["train", "--model-path", str(root), "--feature-store", "unused", "--deepspeed", "none",
            "--workers", "0", "--grad-accum", "1", "--length-bucket-mult", "0", "--save-total-limit", "1",
            "--save-steps", "3", "--max-steps", "4", "--activation-checkpointing", "selective", "--resume"]
    monkeypatch.setattr(sys, "argv", args + ["--stage", "1", "--architecture-version", "v3",
                        "--stage0", str(tmp_path / "best.pt"), "--output-dir", str(first),
                        "--lr-scheduler", "cosine_min_lr"])
    train.main()
    assert train.audit_stage1(first)["global_step"] == 4
    monkeypatch.setattr(sys, "argv", args + ["--stage", "2", "--stage1", str(first), "--output-dir", str(second),
                        "--lr-scheduler", "wsd", "--save-plateau-checkpoint", "--save-eval-milestones",
                        "--no-load-best-at-end", "--lora-r", "2", "--lora-alpha", "4"])
    train.main()
    assert json.loads((second / "config.json").read_text())["architecture_version"] == "v3"
    assert json.loads((second / "stage2_summary.json").read_text())["exported_step"] == 4
    assert json.loads((second / "plateau_checkpoint/meta.json").read_text())["step"] == 3
    assert len(list((second / "milestones").glob("ep*"))) == 2
    exported, last = [torch.load(p / "non_lora_trainables.pt", weights_only=True)
                      for p in (second, second / "checkpoint-4")]
    assert all(torch.equal(v, last[k]) for k, v in exported.items())


@pytest.mark.parametrize("spec,flags", [
    ({"LOCAL_RANK": "0,1,2,3"}, ["--standalone", "accum=4"]),
    ({"PET_NNODES": "4", "PET_NODE_RANK": "2", "PET_MASTER_ADDR": "main", "PET_MASTER_PORT": "12678",
      "LOCAL_RANK": "0,1,2,3"}, ["--nnodes=4", "--node_rank=2", "--master_addr=main", "--master_port=12678"]),
    ({"WORLD_SIZE": "16", "RANK": "12", "MASTER_ADDR": "server"},
     ["--nnodes=4", "--node_rank=3", "--master_addr=server", "accum=1"])])
def test_launch_environment(spec, flags):
    script = Path(__file__).resolve().parents[1] / "scripts/_z4_dist_env.sh"
    cmd = 'source "$1"; [[ -z ${RANK+x} && -z ${WORLD_SIZE+x} && -z ${LOCAL_RANK+x} ]]; ' \
          'echo "accum=$GRAD_ACCUM"; launch_torchrun -m scripts.train_fragllm_v2'
    out = subprocess.check_output(["bash", "-ec", cmd, "_", str(script)],
                                  env=dict(spec, FRAGLLM_PYTHON="/bin/echo"), text=True)
    assert "--nproc_per_node=4" in out and all(flag in out for flag in flags)


def test_nms_threshold_boundary_and_empty():
    text = "\n".join(data.discovery_entry(i, "domain") for i in range(1, 5))
    masks = [torch.cat((torch.full((n,), p), torch.zeros(20-n))) for n, p in [(20,.95), (17,.9), (16,.8), (0,.6)]]
    kept = infer.v3_candidates([(0, text, masks, None)], .5)
    assert [item["spans"] for _, item in kept] == [[[0, 16]], [[0, 20]]]


def test_stage0_resume_identical_from_in_epoch(tmp_path, monkeypatch):
    class Store:
        records = {"u": {"length": 12}}
        def get(self, uid, start=0, end=1):
            if uid == "u":
                return torch.arange(12*16).float().view(12, 16)[start:end] / 100.
            return torch.ones(1, 32)
        def __contains__(self, key):
            return True

    def rows(root, split, task):
        for i in range(3):
            yield dict(task=task, split=split, uid="u", length=12, is_positive=True, grounding_query="query",
                       target_instances=[dict(spans=[[4, 5]], ft_type="domain"), dict(spans=[[6, 7]], ft_type="domain")])

    monkeypatch.setattr(stage0, "task_rows", rows)
    monkeypatch.setattr(stage0, "ESMFeatureStore", lambda path: Store())
    monkeypatch.setattr(stage0, "load_categories", lambda path: {"domain": torch.ones(32)})
    monkeypatch.setattr(stage0, "ProteinSAMV3", lambda: ProteinSAMV3(16, 32, 4, 2, 24))
    monkeypatch.setattr(stage0, "audit", lambda path, total: None)
    args = SimpleNamespace(seed=11, data_dir=None, feature_store=None, prompt_store=None, category_prompts=None,
                           max_seq_len=8, batch_size=2, length_bucket_mult=2, epochs=2, warmup_steps=2, lr=2e-5,
                           workers=0, save_every_steps=1, output_dir=tmp_path / "continuous", resume=True)
    stage0.train_stage0(args, torch.device("cpu"), 0, 1)
    original = stage0.save_resume_checkpoint
    def interrupt(*args, **kwargs):
        original(*args, **kwargs)
        raise InterruptedError
    args.output_dir = tmp_path / "resumed"
    with monkeypatch.context() as patch:
        patch.setattr(stage0, "save_resume_checkpoint", interrupt)
        with pytest.raises(InterruptedError):
            stage0.train_stage0(args, torch.device("cpu"), 0, 1)
    stage0.train_stage0(args, torch.device("cpu"), 0, 1)
    full, resumed = [torch.load(tmp_path / folder / "last_checkpoint.pt", weights_only=True)
                     for folder in ("continuous", "resumed")]
    assert full["step"] == resumed["step"] == 6
    assert full["scheduler_state_dict"] == resumed["scheduler_state_dict"]
    for k, v in full["model_state_dict"].items():
        assert torch.equal(v, resumed["model_state_dict"][k])
