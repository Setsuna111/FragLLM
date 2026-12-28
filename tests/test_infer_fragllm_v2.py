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


def test_first_step_per_row(tok):
    first = infer.FirstStep(tok)
    scores = torch.zeros(4, len(tok))
    scores[:, first.ids] = torch.tensor([[.2, .4, .4], [.7, .1, .2], [0., 0., 0.], [.1, .8, .1]]).log()
    before = scores.clone()
    assert first(None, scores) is scores
    assert torch.equal(scores, before)
    first(None, torch.zeros_like(scores))
    assert first.scores[:2] == pytest.approx([.2, .7])
    assert first.scores[2] is None and first.scores[3] == pytest.approx(.1)
    single = infer.FirstStep(tok)
    assert single.score is None
    single(None, scores[:1])
    assert single.score == scores[0, single.ids].softmax(0)[0].item()
    ambiguous = infer.FirstStep(tiny_tok())
    ambiguous(None, scores)
    assert ambiguous.scores == [None] * 4


@pytest.mark.parametrize("task", TASKS)
@torch.no_grad()
def test_hybrid_left_padding_greedy(task, monkeypatch):
    t = tiny_tok()
    t.add_tokens(["No", "The", "There"])
    assert len(set(infer.FirstStep(t).ids)) == 3
    config = cfg()
    config.vocab_size = len(t)
    assert config.layer_types == ["linear_attention", "full_attention"]
    model = ProteinQwen35ForCausalLM(config).eval()
    model.bind_special_tokens(t)
    model.collapse_token_tables()
    # Give the tiny model a predictable greedy continuation with a real SAM
    # slot. Keep both attention blocks intact and every generation step free.
    response = {"referring": [7], "grounding": [config.frag_position_id],
                "discovery": [config.region_start_id, 7, config.frag_position_id, config.region_end_id]}
    path = [t.unk_token_id, *response[task], t.eos_token_id]
    for i, (src, dst) in enumerate(zip(path, path[1:])):
        basis = torch.eye(config.hidden_size)[i]
        model.model.embed_tokens.weight[src].copy_(basis)
        model.lm_head.weight[dst].copy_(basis)
    model.model.embed_tokens.weight[t.pad_token_id].fill_(2.)  # expose unmasked recurrent padding

    lengths = [4, 13, 57, 73]  # include padding across a DeltaNet chunk boundary
    data = {str(n): torch.randn(n, config.esm_dim) for n in lengths}
    features = SimpleNamespace(get=lambda uid, seq, a, b: data[uid][a:b])
    samples = [(dict(uid=str(n), sample_id=str(n), task=task, length=n,
                     spans=[[1, 3]], grounding_query="site?"), "A" * n) for n in lengths]
    generate = model.generate_with_grounding
    generated, positions, hidden = [], [], []

    def record(*args, **kw):
        out = generate(*args, **kw)
        generated.extend(zip(out["generated_texts"], out["per_sample_masks"], strict=True))
        return out

    def check_positions(module, args, kw):
        pos = kw["position_ids"]
        if len(pos) == 4:
            if not positions:
                mask = kw["attention_mask"]
                assert kw["inputs_embeds"] is not None and (mask[:, 0] == 0).sum() == 3
                for row, valid in zip(pos, mask.bool()):
                    assert torch.equal(row[valid], torch.arange(valid.sum()))
                    assert not row[~valid].any()
            else:
                assert torch.equal(pos, positions[-1][:, -1:] + 1)
            positions.append(pos)

    monkeypatch.setattr(model, "generate_with_grounding", record)
    model.model.register_forward_pre_hook(check_positions, with_kwargs=True)
    model.lm_head.register_forward_pre_hook(lambda mod, args: hidden.append(args[0][:, -1].clone()))
    args = options(max_seq_len=96, batch_size=4, bucket_mult=1, max_new_tokens=8)
    batched = list(infer.predict_rows(model, t, features, samples, args))
    steps = len(path) - 1
    assert len(positions) == len(hidden) == steps
    for i, (row, sequence) in enumerate(samples):
        expected = infer.predict(model, t, features, row, sequence, options(max_seq_len=96, max_new_tokens=8))
        actual = batched[i]
        infer.validate(actual, task)
        text, masks = generated[i]
        single_text, single_masks = generated[4 + i]
        assert text == single_text == t.decode(path[1:])
        for j in range(steps):
            torch.testing.assert_close(hidden[j][i], hidden[(i + 1) * steps + j][0], atol=1e-5, rtol=1e-5)
        assert len(masks) == len(single_masks) == int(task != "referring")
        for mask, single in zip(masks, single_masks):
            torch.testing.assert_close(mask["probs"], single["probs"], atol=1e-6, rtol=1e-5)
            assert torch.equal(mask["mask"], single["mask"])
            assert mask["spans"] == single["spans"] and mask["absolute_spans"] == single["absolute_spans"]
        assert actual["abstain_score"] == pytest.approx(expected["abstain_score"], abs=1e-6)
        assert actual["pred_abstain"] == expected["pred_abstain"]
        for a, b in zip(actual["pred_instances"], expected["pred_instances"], strict=True):
            assert a["spans"] == b["spans"] and a["text"] == b["text"]
            assert a["score"] == pytest.approx(b["score"], abs=1e-6)
    assert any(item["pred_instances"] for item in batched)
    if task == "grounding":
        assert len({item["abstain_score"] for item in batched}) == 4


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


def test_bucket_prompt_sort_and_lazy_features(tok):
    pending, loaded, calls = [], [], []

    def samples():
        for n in (3, 6, 5, 2, 4):
            pending.append(n)
            # Short protein, longest prompt. The last row belongs to a new bucket.
            query = "site " * (20 if n == 3 else 1)
            yield dict(task="grounding", uid=str(n), sample_id=str(n), length=n, grounding_query=query), "A" * n

    def get(uid, seq, start, end):
        loaded.append(int(uid))
        return torch.zeros(end - start, 1)

    def generate(tok, **kw):
        widths = kw["protein_attention_mask"].sum(1).tolist()
        calls.append((len(pending), len(loaded), widths))
        assert kw["attention_mask"].sum(1).tolist() == sorted(kw["attention_mask"].sum(1).tolist())
        return dict(generated_texts=[REJECTION] * len(widths), per_sample_masks=[[] for _ in widths])

    args = options(batch_size=2, bucket_mult=2)
    results = list(infer.predict_rows(SimpleNamespace(generate_with_grounding=generate), tok,
                                     SimpleNamespace(get=get), samples(), args))
    assert calls == [(4, 2, [2, 5]), (4, 4, [6, 3]), (5, 5, [4])]
    assert loaded == [2, 5, 6, 3, 4]
    assert [int(row["uid"]) for row in results] == loaded


@pytest.mark.parametrize("flag", ["--batch-size", "--bucket-mult"])
@pytest.mark.parametrize("value", ["0", "-1", "1.5"])
def test_invalid_batch_arguments(flag, value, tmp_path):
    with pytest.raises(SystemExit) as exc:
        infer.main(["--output-dir", str(tmp_path), "--merge-shards", flag, value])
    assert exc.value.code == 2


@pytest.mark.parametrize("task", ["grounding", "discovery"])
def test_batched_windows_resume_and_merge(task, tmp_path, monkeypatch, tok):
    lengths = [6, 13, 3, 2, 36, 9, 5, 7, 4, 5]
    rows = [dict(task=task, uid=str(i), sample_id=f"s{i}", length=n, grounding_query="site?")
            for i, n in enumerate(lengths)]
    sequences = {("test", str(i)): "A" * n for i, n in enumerate(lengths)}
    monkeypatch.setattr(infer, "rows", lambda *args: iter(rows))
    args = options(output_dir=tmp_path, shard_rank=0, num_shards=2, resume=False)
    first = infer.output_path(args, task, "test", 0)
    final = infer.output_path(args, task, "test")
    calls = []
    interrupt = False

    def generate(tok, **kw):
        widths = kw["protein_attention_mask"].sum(1).tolist()
        starts = kw["window_start"].tolist()
        calls.append(list(zip(widths, starts)))
        if interrupt and len(calls) == 2:
            # The previous batch completed two samples out of input order
            # and only the first window of s4. Check flush before closing.
            assert [r["sample_id"] for r in read(first)] == ["s2", "s0"]
            raise RuntimeError("interrupted during long sample")
        if task == "grounding":
            processor, = kw["logits_processor"]
            scores = torch.zeros(len(widths), len(tok))
            scores[:, processor.ids[0]] = -kw["window_start"].float() / 10
            processor(None, scores)
            text = grounding_answer(1)
        else:
            assert not kw["logits_processor"]
            text = discovery_entry(1, "site")
        masks = [[dict(probs=torch.full((n,), .75 + start / 256))]
                 for n, start in zip(widths, starts)]
        return dict(generated_texts=[text + tok.eos_token + infer.POSITION] * len(widths),
                    per_sample_masks=masks)

    def run(rank):
        args.shard_rank = rank
        infer.run_shard(args, task, "test", sequences, SimpleNamespace(generate_with_grounding=generate),
                        tok, FakeFeatures())

    run(0)
    run(1)
    assert all(len(call) == 1 for call in calls)
    infer.merge_shards(args, task, "test")
    baseline = final.read_bytes()
    if task == "grounding":
        record = read(final)[4]
        assert record["pred_instances"][0]["spans"] == [[0, 36]]
        assert record["abstain_score"] == pytest.approx(torch.tensor([-2.8, 0., 0.]).softmax(0)[0].item())
    else:
        assert len(read(final)[5]["pred_instances"]) == 1  # deduplicate overlapping windows

    calls.clear()
    args.batch_size, args.bucket_mult = 3, 2
    interrupt = True
    with pytest.raises(RuntimeError, match="interrupted during long sample"):
        run(0)
    assert calls == [[(3, 0), (6, 0), (8, 0)], [(8, 4), (8, 8), (8, 12)]]
    with first.open("ab") as f:
        f.write(b'{"sample_id":')
    calls.clear()
    interrupt = False
    args.resume = True
    run(0)
    assert [start for call in calls for width, start in call if width == 8] == list(range(0, 29, 4))
    assert sorted(r["sample_id"] for r in read(first)) == ["s0", "s2", "s4", "s6", "s8"]
    calls.clear()
    run(0)
    assert not calls
    args.resume = False
    run(1)
    assert max(map(len, calls)) == 3
    infer.merge_shards(args, task, "test")
    assert final.read_bytes() == baseline


@pytest.mark.parametrize("batched", [False, True])
def test_parallel_shell_two_cpu_workers(tmp_path, batched):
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
    if batched:
        env.update(FRAGLLM_INFER_BATCH_SIZE="2", FRAGLLM_INFER_BUCKET_MULT="1")
    proc = subprocess.run(["bash", str(ROOT / "scripts/run_infer_v2.sh"), "--device", "cpu"],
                          env=env, capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, proc.stderr
    assert "merged grounding_temporal_new.jsonl rows=3" in proc.stdout.splitlines()[-40:]
    assert "INFER_V2_DONE" in proc.stdout
    files = sorted((tmp_path / "out").glob("*.rank*.jsonl"))
    assert [len(read(path)) for path in files] == [2, 1]
    assert [r["sample_id"][-1] for r in read(tmp_path / "out/grounding_temporal_new.jsonl")] == list("012")


@pytest.mark.parametrize("both", [False, True])
def test_stage2_quick_eval_requires_one_source(both):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FRAGLLM_")}
    if both:
        env.update(FRAGLLM_MERGED_MODEL="merged", FRAGLLM_CKPT_DIR="checkpoint")
    proc = subprocess.run(["bash", ROOT / "scripts/run_stage2_quick_eval_v2_z4.sh"],
                          env=env, text=True, capture_output=True, timeout=10)
    assert proc.returncode == 1
    assert "exactly one of FRAGLLM_MERGED_MODEL or FRAGLLM_CKPT_DIR" in proc.stderr


@pytest.mark.parametrize("run", ["s2d_b_anneal", "s2e_b_disc36", "s2f_lora128_lig", "s2g_balanced_hard"])
def test_stage2_final_quick_eval_selects_latest_complete(tmp_path, run):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    entry = scripts / f"run_stage2_v3_{run[2]}_final_quick_eval_z4.sh"
    entry.write_bytes((ROOT / "scripts" / entry.name).read_bytes())
    (scripts / "run_stage2_quick_eval_v2_z4.sh").write_text('echo "$FRAGLLM_CKPT_DIR"\n')
    root = tmp_path / "checkpoints" / f"v2_stage2_{run}" / "milestones"

    def create(name):
        path = root / name
        path.mkdir(parents=True)
        for file in ("adapter_model.safetensors", "adapter_config.json", "non_lora_trainables.pt", "config.json"):
            (path / file).write_bytes(b"x")
        return path

    create(".tmp_ep3.0_step200")
    (create("ep2.5_step120") / "adapter_config.json").unlink()
    (create("ep2.0_step101") / "non_lora_trainables.pt").write_bytes(b"")
    proc = subprocess.run(["bash", entry], text=True, capture_output=True, timeout=10)
    assert proc.returncode == 1 and "No complete milestone" in proc.stderr
    create("ep1.0_step9")
    latest = create("ep1.0_step100")
    assert subprocess.check_output(["bash", entry], text=True, timeout=10).strip() == str(latest)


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
    assert any("lora_B" in name for name, _ in loaded.named_parameters())
    in_memory, _ = infer.load_model(options(base_model_path=fixture.model_path, checkpoint_dir=stage2,
                                            merge_lora=True))
    assert not any("lora_" in name for name, _ in in_memory.named_parameters())
    torch.testing.assert_close(logits(in_memory), expected, atol=1e-5, rtol=1e-5)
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
