"""Offline fixtures only. No pretrained weights, production features or GPUs."""
import gzip
import json
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from baselines_v2 import extract_eval_esm2_features as ex
from baselines_v2 import run_esm2_nn_copy as nn
from models.esm_feature_store import ESMFeatureStore, ESMFeatureStoreWriter


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        for row in rows:
            print(json.dumps(row), file=f)


@pytest.mark.parametrize("spans,indices", [
    ([[1, 2]], [1]),
    ([[0, 3]], [0, 1, 2]),
    ([[0, 1], [2, 4]], [0, 2, 3]),
    ([[1, 3], [2, 4]], [1, 2, 3]),
])
def test_float32_residue_mean(spans, indices):
    x = torch.tensor([[256, 1], [3, 4], [-1, 2], [1, 5]], dtype=torch.bfloat16)
    expected = x[indices].double().mean(0)
    actual = nn.pool_region(x, spans)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual.double(), expected / expected.norm(), rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("spans", [[], [[0, 0]], [[-1, 2]], [[1, 4]], [[0, 1.5]]])
def test_invalid_spans(spans):
    with pytest.raises(ValueError):
        nn.pool_region(torch.ones(3, 2), spans)


def test_exact_cosine_and_ties():
    # Slightly larger unnormalized dot product for the wrong candidate.
    bank = torch.tensor([[1, 0.01], [1, 0], [1, 0]], dtype=torch.float16)
    queries = torch.tensor([[1, 0.001], [-1, 0], [1, 0]], dtype=torch.float16)
    ids, scores = nn.nearest(queries, bank, 2, "cpu")
    ref = torch.nn.functional.cosine_similarity(queries.double()[:, None], bank.double(), dim=-1)
    assert ids == ref.argmax(1).tolist() == [1, 0, 1]
    assert scores == pytest.approx(ref.max(1).values.tolist(), abs=2e-7)


@pytest.fixture
def toy(tmp_path, monkeypatch):
    data = tmp_path / "05_tasks"
    out = tmp_path / "predictions"
    cache = out / "train_region_bank.pt"
    # Disk order differs from task order. V would be the best match if val leaked.
    features = {
        "B": [[3, 4]], "V": [[3, 1]], "A": [[1, 0], [0, 1], [0, 1], [1, 0]],
        "N": [[3, 4]], "T": [[2, 0], [0, 2], [20, 0], [1, 1]],
    }
    for name, uids in ((nn.TRAIN_STORE, "BVA"), (nn.EVAL_STORE, "NT")):
        with ESMFeatureStoreWriter(tmp_path / name, hidden_size=2, window_size=2048,
                                   max_shard_bytes=12) as writer:
            for uid in uids:
                writer.write(uid, torch.tensor(features[uid]))

    def row(uid, spans, label):
        split = {"N": "temporal_new", "T": "test"}.get(uid, "train")
        return dict(uid=uid, task="referring", sample_id=uid + str(spans), split=split,
                    is_temporal_new=split == "temporal_new", length=len(features[uid]), spans=spans,
                    referring_description=label, homology_tier="low_le30", ft_type="region")

    train = [row("A", [[0, 1], [3, 4]], "horizontal"), row("B", [[0, 1]], "diagonal"),
             row("A", [[1, 3]], "vertical")]
    test = [row("T", [[0, 1], [3, 4]], "held out"), row("T", [[1, 2]], "vertical")]
    temporal = [row("N", [[0, 1]], "diagonal")]
    for split, rows in zip(("train", "test", "temporal_new"), (train, test, temporal)):
        write_rows(data / "referring" / f"{split}.jsonl.gz", rows)
    write_rows(data / "sequences.jsonl.gz", [dict(uid=r["uid"], split=r["split"], protein_name="Toy")
                                              for r in (test[0], temporal[0])])
    monkeypatch.setattr(nn, "COUNTS", dict(train=3, test=2, temporal_new=1))
    monkeypatch.setattr(nn, "HIDDEN", 2)
    args = ["--data-dir", str(data), "--output-dir", str(out), "--bank-cache", str(cache),
            "--batch-size", "2", "--device", "cpu"]
    return SimpleNamespace(data=data, out=out, cache=cache, args=args, train=train, queries=test + temporal)


def test_nn_copy_cache_and_quick_eval(toy, monkeypatch):
    reads = []
    real_get = ESMFeatureStore.get

    def logged(store, uid, *args):
        reads.append(uid)
        return real_get(store, uid, *args)

    monkeypatch.setattr(ESMFeatureStore, "get", logged)
    nn.main(toy.args)
    assert reads == ["B", "A", "N", "T"]
    assert not list(toy.out.glob("*.tmp"))
    bank = torch.load(toy.cache, weights_only=True)["vectors"]
    assert bank.dtype == torch.float16 and bank.shape == (3, 2)
    torch.testing.assert_close(bank, torch.tensor([[1, 0], [0.6, 0.8], [0, 1]], dtype=torch.float16))

    paths = [toy.out / f"referring_{s}.jsonl" for s in nn.SPLITS]
    saved = [p.read_bytes() for p in paths]
    preds = [json.loads(line) for text in saved for line in text.splitlines()]
    # The first query points along (3, 1). Compute its stored cosine independently
    # in double precision, including the direction change when writing FP16.
    direction = torch.tensor([3., 1.], dtype=torch.float64)
    stored = (direction / direction.norm()).half().double()
    expected = (stored[0] / stored.norm()).item()
    for pred, query, label, score in zip(preds, toy.queries, ["horizontal", "vertical", "diagonal"],
                                         [expected, 1, 1], strict=True):
        assert pred == dict(uid=query["uid"], sample_id=query["sample_id"], task="referring",
                            pred_abstain=False, abstain_score=0.0,
                            pred_instances=[dict(spans=[], text=label, score=pytest.approx(score, abs=1e-6))])
    reads.clear()
    nn.main(toy.args)
    assert reads == ["N", "T"]
    assert saved == [p.read_bytes() for p in paths]

    subprocess.run([sys.executable, str(nn.ROOT / "eval_v2/quick_eval.py"), "--pred-dir", str(toy.out),
                    "--data-dir", str(toy.data), "--tasks", "referring", "--splits", *nn.SPLITS,
                    "--skip-bertscore", "--model-name", "ESM-2 3B NN-Copy"], check=True)
    metrics = json.loads((toy.out / "metrics.json").read_text())["referring"]
    assert metrics["test"]["overall"]["n"] == 2
    assert metrics["test"]["overall"]["rouge_l"] == 0.5
    assert metrics["temporal_new"]["overall"]["rouge_l"] == 1
    assert "ESM-2 3B NN-Copy" in (toy.out / "summary.md").read_text()
    for split in nn.SPLITS:
        assert (toy.out / f"samples_referring_{split}.md").stat().st_size > 0


@pytest.mark.parametrize("bad", [dict(split="val"), dict(split="test"), dict(is_temporal_new=True),
                                 dict(split="temporal_new", is_temporal_new=True)])
def test_reject_leak_even_with_cache(toy, bad):
    nn.main(toy.args)
    toy.train[0].update(bad)
    write_rows(toy.data / "referring/train.jsonl.gz", toy.train)
    with pytest.raises(ValueError, match="Invalid split"):
        nn.main(toy.args)


def test_truncated_train_rejected_before_pooling(toy):
    write_rows(toy.data / "referring/train.jsonl.gz", toy.train[:-1])
    with pytest.raises(ValueError, match="expected 3 regions, got 2"):
        nn.main(toy.args)
    assert not toy.cache.exists()


def test_disjoint_feature_stores_required(toy):
    path = toy.data.parent / nn.EVAL_STORE / "index.json"
    index = json.loads(path.read_bytes())
    index["records"]["A"] = index["records"]["T"]
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="share UIDs"):
        nn.main(toy.args)


def test_cache_invalidated_by_changed_order(toy):
    nn.main(toy.args)
    write_rows(toy.data / "referring/train.jsonl.gz", toy.train[::-1])
    nn.main(toy.args)
    first = json.loads((toy.out / "referring_test.jsonl").read_text().splitlines()[0])
    assert first["pred_instances"][0]["text"] == "horizontal"


@pytest.fixture
def eval_data(tmp_path, monkeypatch):
    rows = [dict(uid=uid, split=split, length=n, sequence="A" * n) for uid, split, n in (
        ("train", "train", 2), ("short", "test", 1), ("val", "val", 4),
        ("mid", "temporal_new", 5), ("small", "test", 3),
        ("window", "test", 2049), ("long", "temporal_new", 2055))]
    write_rows(tmp_path / "sequences.jsonl.gz", rows)
    monkeypatch.setattr(ex, "PROTEINS", {"test": 3, "temporal_new": 2})
    monkeypatch.setattr(ex, "HIDDEN", 4)
    out = tmp_path / ex.EVAL_STORE
    return SimpleNamespace(data=tmp_path, out=out, args=["--data-dir", str(tmp_path),
                           "--output-dir", str(out), "--device", "cpu"])


def test_only_eval_splits_and_writes(eval_data, monkeypatch):
    d = eval_data
    assert [r["uid"] for r in ex.sequences(d.data)] == ["short", "mid", "small", "window", "long"]
    with pytest.raises(ValueError, match="Only test"):
        list(ex.sequences(d.data, ["test", "train"]))
    with pytest.raises(SystemExit):
        ex.main(d.args + ["--splits", "val"])

    received = []
    monkeypatch.setattr(ex.esm2, "extract", lambda rows, *args: received.extend(rows))
    ex.main(d.args + ["--splits", "temporal_new", "--max-proteins", "1"])
    assert [r["uid"] for r in received] == ["mid"]
    protected = d.data / ex.TRAIN_STORE
    protected.mkdir()
    alias = d.data / "alias"
    alias.symlink_to(protected, target_is_directory=True)
    for path in (protected, protected / "child", alias):
        with pytest.raises(ValueError, match="protected"):
            ex.main(d.args + ["--output-dir", str(path)])
    assert not list(protected.iterdir())


def test_two_rank_extraction_resume_and_audit(eval_data, monkeypatch, capsys):
    # Keep the original extract() and writer, replacing just model loading and inference.
    d = eval_data
    model = torch.nn.Module()
    model.config = SimpleNamespace(hidden_size=ex.HIDDEN)
    loader = SimpleNamespace(from_pretrained=lambda *args, **kwargs: model)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=loader, EsmModel=loader))
    calls = []

    def fake_sequence(seq, tokenizer, model, window):
        calls.append(len(seq))
        assert window == 2048
        if len(calls) == 2:
            handler = signal.getsignal(signal.SIGTERM)
            assert callable(handler)
            handler(signal.SIGTERM, None)
        return torch.arange(len(seq)).float()[:, None].expand(-1, ex.HIDDEN)

    monkeypatch.setattr(ex.esm2, "extract_sequence", fake_sequence)
    args = d.args + ["--num-shards", "2", "--shard-rank"]
    with pytest.raises(SystemExit) as stopped:
        ex.main(args + ["0"])
    assert stopped.value.code == 143
    part = json.loads((d.out / "rank_0.json").read_bytes())
    assert part["complete"] is False and list(part["records"]) == ["short"]
    ex.main(args + ["0", "--max-proteins", "3"])
    assert calls == [1, 3, 3]
    ex.main(args + ["0"])
    ex.main(args + ["1"])
    assert calls == [1, 3, 3, 2055, 5, 2049]
    ex.main(d.args + ["--audit"])
    output = capsys.readouterr().out
    assert "AUDIT_EVAL_ESM2_OK records=5 missing=0 extra=0" in output
    assert all(f"uid={uid} " in output for uid in ("short", "mid", "window", "long"))


@pytest.fixture
def audit_store(eval_data):
    with ESMFeatureStoreWriter(eval_data.out, hidden_size=ex.HIDDEN, window_size=2048) as writer:
        for row in ex.sequences(eval_data.data):
            writer.write(row["uid"], torch.ones(row["length"], ex.HIDDEN))
    return eval_data


@pytest.mark.parametrize("key,bad", [("complete", False), ("window_size", 1536),
                                      ("hidden_size", 1), ("dtype", "float16")])
def test_reject_bad_metadata(audit_store, key, bad):
    path = audit_store.out / "index.json"
    index = json.loads(path.read_bytes())
    index[key] = bad
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError):
        ex.main(audit_store.args + ["--audit"])


def test_reject_replaced_uid_with_unchanged_count(audit_store):
    path = audit_store.out / "index.json"
    index = json.loads(path.read_bytes())
    index["records"]["val"] = index["records"].pop("small")
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="missing=1 extra=1"):
        ex.main(audit_store.args + ["--audit"])


@pytest.mark.parametrize("failure", ["nonfinite", "slice", "shape"])
def test_audit_checks_sample_tensors(audit_store, monkeypatch, failure):
    original = ESMFeatureStore.get

    def corrupt(store, uid, start=0, end=None):
        x = original(store, uid, start, end)
        if uid == "window":
            if failure == "slice" and end is not None:
                return x + 1
            if failure == "nonfinite":
                return x * float("nan")
            if failure == "shape":
                return x[:-1]
        return x

    monkeypatch.setattr(ESMFeatureStore, "get", corrupt)
    with pytest.raises(ValueError, match="window"):
        ex.main(audit_store.args + ["--audit"])
