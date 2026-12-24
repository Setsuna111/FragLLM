"""Offline CPU checks. No BLAST executables, model downloads or actual task data."""
from collections import Counter
import gzip
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

import pytest
import torch

from baselines_v2 import run_blastp_baseline as b
from eval_v2 import quick_eval as qe


@pytest.fixture
def folder():
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)


def test_gapped_alignment_and_nonconflicting_hsps():
    high = b.HSP(3, 9, 6, 11, 1e-8, 90, "AB-CDXEF", "ABC-D-EF")
    low = b.HSP(1, 3, 5, 7, 0.2, 15, "ABC", "ABC")
    repeat = b.HSP(3, 3, 12, 12, 0.5, 10, "A", "A")
    mapping, reverse = b.alignment_maps([low, repeat, high], 9, 12)
    assert mapping == {4: 0, 5: 2, 6: 3, 8: 5, 9: 7, 10: 8, 11: 2}
    assert reverse[2] == [5, 11]
    assert b.project([[5, 11]], mapping, 9) == [[2, 4], [5, 6], [7, 9]]
    assert b.project([[4, 6], [8, 9], [10, 12]], mapping, 9) == [[0, 1], [2, 3], [5, 6], [8, 9]]
    assert b.project([[10, 11]], mapping, 9) == [[8, 9]]
    assert b.project([[7, 8]], mapping, 9) == []


def test_invalid_endpoints_and_projection():
    with pytest.raises(ValueError, match="endpoints"):
        b.alignment_maps([b.HSP(1, 2, 1, 2, 1, 1, "AA", "A-")], 2, 2)
    with pytest.raises(ValueError, match="bounds"):
        b.alignment_maps([b.HSP(0, 1, 1, 2, 1, 1, "AA", "AA")], 2, 2)
    with pytest.raises(ValueError, match="outside query"):
        b.project([[0, 1]], {0: 5}, 5)


def hit(uid, ev=0.01):
    return b.Hit(uid, [b.HSP(1, 1, 1, 1, ev, 99, "M", "M")])


def test_referring_first_overlap_then_iou_then_intersection():
    homologs = [(hit("A"), [b.Region([[8, 9]], "miss")]),
                (hit("B"), [b.Region([[0, 1]], "worse"), b.Region([[0, 2]], "short"),
                            b.Region([[0, 8]], "more residues")]),
                (hit("C"), [b.Region([[0, 4]], "later perfect match")])]
    assert b.referring([[0, 4]], homologs, 10) == "more residues"
    assert b.referring([[9, 10]], homologs, 10) == ""
    assert b.referring([[0, 1]], [], 10) == ""


def ground_row(positive):
    return dict(task="grounding", split="val", length=10, uid="Q", is_positive=positive,
                negative_type=None if positive else "hard_same_family",
                grounding_query="match" if positive else "negative", sample_id=str(positive),
                target_instances=[{"spans": [[0, 1]]}, {"spans": [[4, 5]]}] if positive else [])


def test_grounding_same_text_only_on_winner_and_rejection():
    homologs = [(hit("A"), [b.Region([[7, 9]], "other")]),
                (hit("B"), [b.Region([[0, 1]], "site"), b.Region([[4, 5]], "site")]),
                (hit("C"), [b.Region([[2, 3]], "site")])]

    def similarity(queries, docs):
        assert queries == ["match", "negative"]
        assert docs == ["other", "site"]
        return [[0.4, 0.8], [0.3, -0.1]]

    pos, neg = ground_row(True), ground_row(False)
    pos_c, neg_c = b.grounding_choices([pos, neg], homologs, similarity, [1.0, 1e-5])
    pred = b.grounding_prediction(pos, pos_c[1.0], 0.8)
    assert not pred["pred_abstain"] and pred["abstain_score"] == pytest.approx(0.2)
    assert pred["pred_instances"] == [dict(spans=x["spans"], text="", score=0.8)
                                      for x in pos["target_instances"]]
    rejected = b.grounding_prediction(neg, neg_c[1.0], 0.8)
    assert rejected["pred_abstain"] and not rejected["pred_instances"]
    assert rejected["abstain_score"] == pytest.approx(0.7)
    assert b.grounding_prediction(pos, pos_c[1e-5], 0.2)["abstain_score"] == 1.0
    assert b.grounding_prediction(pos, (1.00001, [[[0, 1]]]), 0.2)["abstain_score"] == 0.
    assert b.grounding_prediction(neg, (-0.5, [[[0, 1]]]), 0.2)["abstain_score"] == 1.


def test_joint_grid_matches_quick_eval_for_every_threshold():
    rows = [ground_row(True), ground_row(False)]
    homologs = [(hit("A", 5.0), [b.Region([[8, 9]], "decoy")]),
                (hit("B", 0.1), [b.Region([[0, 1]], "site"), b.Region([[4, 5]], "site")])]
    choices = b.grounding_choices(rows, homologs, lambda q, d: [[0.98, 0.8], [0.95, 0.39]], b.EVALUE_GRID)
    result = b.calibrate(zip(rows, choices))
    assert (result["tau"], result["max_evalue"], result["e2e_f1"]) == (0.4, 1.0, 1.0)
    assert len(result["grid"]) == 456
    for point in result["grid"]:
        pairs = [(r, b.grounding_prediction(r, c[point["max_evalue"]], point["tau"]))
                 for r, c in zip(rows, choices)]
        metrics, _ = qe.evaluate("grounding", pairs)
        assert point["e2e_f1"] == metrics["overall"]["e2e_f1"]
    with pytest.raises(ValueError, match="exclusively"):
        b.calibrate([(dict(rows[0], split="test"), choices[0])])


def test_discovery_fallback_no_projection_and_strict_top1():
    index = {"B": [b.Region([[4, 6]], "last"), b.Region([[2, 3]], "gap"),
                   b.Region([[0, 1], [3, 4]], "first")],
             "C": [b.Region([[1, 2]], "unused")]}
    maps = {"B": {0: 1, 3: 5, 4: 6, 5: 7}}
    hits = [hit("A"), hit("B"), hit("C")]
    stats = Counter()
    assert b.discovery(hits, index, maps, 8, False, stats) == [
        dict(spans=[[1, 2], [5, 6]], text="first", score=1.0),
        dict(spans=[[6, 8]], text="last", score=1.0)]
    assert stats["fallback"] == 1
    assert not b.discovery(hits, index, maps, 8, True, stats)
    assert not b.discovery(hits[1:], index, {"B": {}}, 8, False, stats)
    assert stats["no_record"] == stats["empty_projection"] == 1


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as out:
        for r in rows:
            out.write(json.dumps(r) + "\n")


def sequence(uid, split):
    return dict(split=split, uid=uid, length=6, sequence="ACDEFG", protein_name=uid,
                is_temporal_new=split == "temporal_new", homology_tier="low_le30")


def save_hits(folder, split, lines):
    with gzip.open(folder / f"hits_{split}.tsv.gz", "wt") as f:
        f.writelines(lines)


def line(uid, sid, score=100):
    return f"{uid}\t{sid}\t100\t4\t2\t5\t1\t4\t1e-10\t{score}\tACDE\tACDE\n"


def test_top20_and_subject_leakage(folder):
    train = {str(i): 6 for i in range(22)}
    lengths = dict(train=train, val={"V": 6})
    save_hits(folder, "val", [line("V", sid, sid) for sid in train] + [line("V", "sp|0|", 99)])
    [(uid, hits)] = b.hit_groups(folder, lengths, "val")
    assert uid == "V" and len(hits) == 20
    assert hits[0].uid == "0" and hits[-1].uid == "3"
    save_hits(folder, "val", [line("V", "V")])
    with pytest.raises(ValueError, match="outside train"):
        list(b.hit_groups(folder, lengths, "val"))


def test_build_db_guards_and_chunk_resume(folder, monkeypatch):
    data = folder / "data"
    rows = [sequence("T", "train"), sequence("N", "temporal_new")]
    rows += [sequence(f"V{i}", "val") for i in range(3)]
    write_rows(data / "sequences.jsonl.gz", rows)
    args = ["--work-dir", str(folder), "--data-dir", str(data)]
    with pytest.raises(ValueError, match="Expected 112924"):
        b.main([*args, "build-db"])
    monkeypatch.setattr(b, "TRAIN_SIZE", 1)
    calls = []

    def fake(cmd, check):
        assert check
        out = Path(cmd[cmd.index("-out") + 1])
        if cmd[0].endswith("makeblastdb"):
            assert out.with_suffix(".fasta").read_text() == ">T\nACDEFG\n"
            out.with_suffix(".pin").touch()
            return
        assert cmd[cmd.index("-outfmt") + 1] == b.OUTFMT
        ids = [s[1:] for s in Path(cmd[cmd.index("-query") + 1]).read_text().splitlines()
               if s.startswith(">")]
        calls.append(ids)
        if len(calls) == 2:
            raise subprocess.CalledProcessError(1, cmd)
        out.write_text("".join(line(uid, "sp|T|") for uid in ids))

    monkeypatch.setattr(b.subprocess, "run", fake)
    b.main(["build-db", *args])
    search = [*args, "search", "--splits", "val", "--chunk-size", "2"]
    with pytest.raises(subprocess.CalledProcessError):
        b.main(search)
    result = folder / "hits_val.tsv.gz"
    assert not result.exists()
    b.main(search)
    assert calls == [["V0", "V1"], ["V2"], ["V2"]]
    with gzip.open(result, "rt") as src:
        assert src.read() == "".join(line(f"V{i}", "sp|T|") for i in range(3))
    original = result.read_bytes()
    before = set(folder.iterdir())
    b.main([*search, "--max-queries", "1"])
    assert calls[-1] == ["V0"] and result.read_bytes() == original
    assert set(folder.iterdir()) == before
    b.main([*search, "--evalue", "1.0"])
    assert calls[-2:] == [["V0", "V1"], ["V2"]]
    rows[-1].update(split="train", is_temporal_new=True)
    write_rows(data / "sequences.jsonl.gz", rows)
    with pytest.raises(ValueError, match="temporal flag"):
        b.main([*args, "build-db"])


def test_pooling_with_left_and_right_padding():
    hidden = torch.arange(6).reshape(2, 3, 1)
    assert b.last_token_pool(hidden, torch.tensor([[0, 1, 1], [1, 1, 1]])).tolist() == [[2], [5]]
    assert b.last_token_pool(hidden, torch.tensor([[1, 1, 0], [1, 0, 0]])).tolist() == [[1], [3]]


def mock_encoder(monkeypatch):
    # Distinct query/doc text, with an exactly representable 0.5 negative similarity.
    vectors = {"site": [2., 0.], b.PREFIX + "match": [3., 0.],
               b.PREFIX + "negative": [1., 3. ** 0.5], b.PREFIX + "no hit": [0., 1.]}

    class Batch(dict):
        def to(self, device):
            assert str(device) == "cpu"
            return self

    class Tokenizer:
        @staticmethod
        def from_pretrained(path, padding_side, local_files_only):
            assert path == b.MODEL and padding_side == "left" and local_files_only
            return Tokenizer()

        def __call__(self, texts, **options):
            assert options["max_length"] == 256 and options["truncation"] and options["padding"]
            assert list(map(len, texts)) == sorted(map(len, texts))
            tokens = torch.tensor([[[0., 0.], vectors[text]] for text in texts])
            return Batch(input_ids=tokens, attention_mask=torch.tensor([[0, 1]] * len(texts)))

    class Model(torch.nn.Module):
        @staticmethod
        def from_pretrained(path, dtype, local_files_only):
            assert path == b.MODEL and dtype == torch.bfloat16 and local_files_only
            return Model()

        def forward(self, input_ids, attention_mask, use_cache):
            assert not self.training and not use_cache
            return SimpleNamespace(last_hidden_state=input_ids)

    monkeypatch.setitem(b.sys.modules, "transformers", SimpleNamespace(AutoModel=Model, AutoTokenizer=Tokenizer))
    monkeypatch.setattr(b, "DIM", 2)


def make_data(folder):
    data = folder / "data"
    train = sequence("T", "train")
    unused = sequence("U", "train")
    sequences = [train, unused]
    site = dict(spans=[[0, 1]], ft_type="domain", referring_description="site")
    write_rows(data / "referring/train.jsonl.gz", [
        dict(train, task="referring", sample_id="train1", **site),
        dict(train, task="referring", sample_id="train2", spans=[[2, 3]], referring_description="site"),
        dict(unused, task="referring", sample_id="train3", spans=[[0, 2]], referring_description="unused")])
    write_rows(data / "discovery/train.jsonl.gz", [
        dict(train, task="discovery", sample_id="d0", target_instances=[site])])
    for split in b.SPLITS:
        uid = split.upper()
        seq, absent = sequence(uid, split), sequence("NO" + uid, split)
        sequences.extend([seq, absent])
        save_hits(folder, split, [line(uid, "sp|T|")])
        target = dict(site, spans=[[1, 2]])
        write_rows(data / f"referring/{split}.jsonl.gz", [
            dict(seq, task="referring", sample_id="ref1", **target),
            dict(absent, task="referring", sample_id="ref2", **target)])
        write_rows(data / f"grounding/{split}.jsonl.gz", [
            ground_row(True) | seq | dict(target_instances=[target, dict(spans=[[3, 4]])]),
            ground_row(False) | seq,
            ground_row(False) | absent | dict(sample_id="none", grounding_query="no hit")])
        write_rows(data / f"discovery/{split}.jsonl.gz", [
            dict(seq, task="discovery", sample_id="disc", target_instances=[target])])
    write_rows(data / "sequences.jsonl.gz", sequences)
    return data


def test_cpu_end_to_end_with_actual_quick_eval(folder, monkeypatch):
    mock_encoder(monkeypatch)
    monkeypatch.setattr(b, "TRAIN_SIZE", 2)
    data = make_data(folder)
    args = ["--work-dir", str(folder), "--data-dir", str(data)]
    b.main([*args, "prepare-texts"])
    texts, _ = b.read_texts(folder)
    assert texts == {"queries": ["match", "negative", "no hit"], "docs": ["site"]}
    lengths = b.sequence_index(data)
    for task in qe.TASKS:
        for row in b.task_rows(data, lengths, task, "test"):
            assert {"referring_description", "is_positive", "target_instances"}.isdisjoint(row)
    for rank in range(2):
        b.main(["encode-embeddings", *args, "--num-shards", "2", "--shard-rank", str(rank),
                "--device", "cpu"])
    b.main([*args, "merge-embeddings", "--num-shards", "2"])
    b.main([*args, "predict"])
    calibration = json.loads((folder / "val_grounding_calibration.json").read_text())
    assert calibration["split"] == "val" and calibration["n"] == 3
    assert calibration["tau"] == 0.51 and calibration["e2e_f1"] == 1.
    qe.main(["--pred-dir", str(folder), "--data-dir", str(data), "--skip-bertscore"])
    metrics = json.loads((folder / "metrics.json").read_text())
    assert (folder / "summary.md").is_file()
    for split in ("test", "temporal_new"):
        assert metrics["grounding"][split]["overall"]["e2e_f1"] == 1.
        assert metrics["referring"][split]["overall"]["rouge_l"] == 0.5
        assert metrics["discovery"][split]["overall"]["loc_disc_f1"] == 1.
        assert (folder / f"samples_referring_{split}.md").is_file()
        assert (folder / f"samples_discovery_{split}.md").is_file()
        for task in qe.TASKS:
            for r in qe.jsonl(folder / f"{task}_{split}.jsonl"):
                assert set(r) == {"sample_id", "uid", "task", "pred_abstain", "abstain_score",
                                  "pred_instances"}
                assert type(r["pred_abstain"]) is bool and 0 <= r["abstain_score"] <= 1
                for inst in r["pred_instances"]:
                    assert set(inst) == {"spans", "text", "score"}
                    assert 0 <= inst["score"] <= 1
                    assert bool(inst["spans"]) == (task != "referring")
    # Stale or reordered text manifests must not silently reuse the previous vectors.
    b.save_json(folder / "emb_texts.json", dict(texts, docs=["different"]))
    with pytest.raises(ValueError, match="Stale"):
        b.Similarity(folder)


def test_prediction_needs_no_held_out_labels_and_rejects_duplicate_ids(folder, monkeypatch):
    monkeypatch.setattr(b, "TRAIN_SIZE", 2)
    data = make_data(folder)
    lengths = b.sequence_index(data)
    args = SimpleNamespace(work_dir=folder, data_dir=data, strict_top1=False)
    ref = b.train_regions(data, lengths, "referring")
    disc = b.train_regions(data, lengths, "discovery")
    for task in qe.TASKS:
        path = data / task / "test.jsonl.gz"
        inputs = list(b.task_rows(data, lengths, task, "test"))
        write_rows(path, [dict(r, split="test", is_temporal_new=False) for r in inputs])

    def predict():
        b.predict_split(args, lengths, "test", ref, disc, lambda q, d: [[0.8] for _ in q],
                        dict(tau=0.5, max_evalue=10.0))

    predict()
    output = folder / "referring_test.jsonl"
    before = output.read_bytes()
    path = data / "referring/test.jsonl.gz"
    r, s = qe.jsonl(path)
    write_rows(path, [r, dict(s, sample_id=r["sample_id"])])
    with pytest.raises(ValueError, match="duplicate"):
        predict()
    assert output.read_bytes() == before


def test_only_train_rows_allowed_in_annotation_index(folder, monkeypatch):
    monkeypatch.setattr(b, "TRAIN_SIZE", 2)
    data = make_data(folder)
    lengths = b.sequence_index(data)
    for task in ("referring", "discovery"):
        path = data / task / "train.jsonl.gz"
        row = next(qe.jsonl(path))
        write_rows(path, [dict(row, uid="TEST")])
        with pytest.raises(ValueError, match="Wrong task"):
            b.train_regions(data, lengths, task)
