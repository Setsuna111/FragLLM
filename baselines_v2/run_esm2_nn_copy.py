"""Exact nearest-neighbour description transfer for Swiss-Prot v2 Referring."""
import argparse
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baselines_v2.extract_eval_esm2_features import (
    DATA, EVAL_STORE, HIDDEN, TRAIN_STORE, WINDOW, writable_path,
)
from dataset.swissprot_v2_dataset import json_lines
from models.esm_feature_store import ESMFeatureStore

COUNTS = {"train": 256199, "test": 29895, "temporal_new": 5349}
SPLITS = ("test", "temporal_new")
OUTPUT = ROOT / "eval_results_v2/esm2_nn_copy"


@dataclass(slots=True)
class Region:
    uid: str
    sample_id: str
    spans: list
    description: str | None


def regions(data_dir, split, store):
    """Validate every row even on a cache hit. Never retain query labels."""
    rows, seen = [], set()
    path = data_dir / "referring" / f"{split}.jsonl.gz"
    for row in json_lines(path):
        sid, uid = row["sample_id"], row["uid"]
        if (row["task"] != "referring" or row["split"] != split
                or row.get("is_temporal_new") is not (split == "temporal_new")):
            raise ValueError(f"Invalid split, task or temporal flag in {path}: {sid}")
        if sid in seen:
            raise ValueError(f"Duplicate sample_id: {sid}")
        seen.add(sid)
        if uid not in store or row["length"] != store.records[uid]["length"]:
            raise ValueError(f"Missing features or length mismatch in {store.root}: {uid}")
        text = row["referring_description"] if split == "train" else None
        rows.append(Region(uid, sid, row["spans"], text))
    if len(rows) != COUNTS[split]:
        raise ValueError(f"{path}: expected {COUNTS[split]} regions, got {len(rows)}")
    return rows


def pool_region(features, spans):
    """Mean of the union of zero-based half-open spans, weighted by residues."""
    if not spans:
        raise ValueError("Empty region")
    for start, end in spans:
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(features):
            raise ValueError(f"Invalid span [{start}, {end}) for length {len(features)}")
    if len(spans) == 1:
        start, end = spans[0]
        selected = features[start:end]
    else:
        mask = torch.zeros(len(features), dtype=torch.bool)
        for start, end in spans:
            mask[start:end] = True
        selected = features[mask]
    pooled = selected.mean(dim=0, dtype=torch.float32)
    norm = torch.linalg.vector_norm(pooled)
    if not 0 < norm.item() < float("inf"):
        raise ValueError("Undefined cosine for zero or non-finite region")
    return pooled / norm


def embed(rows, store, label):
    """Read each UID once in physical order, scatter back to input order for ties."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row.uid].append(i)

    def position(uid):
        rec = store.records[uid]
        return rec["shard"], rec["offset"]

    vectors = torch.empty((len(rows), store.hidden_size), dtype=torch.float16)
    for n, uid in enumerate(sorted(groups, key=position), 1):
        features = store.get(uid)
        for i in groups[uid]:
            vectors[i] = pool_region(features, rows[i].spans)
        del features
        if n % 5000 == 0 or n == len(groups):
            print(f"{label}: pooled {n}/{len(groups)} proteins", flush=True)
    return vectors


def bank_key(data_dir, store):
    # Bind vector order to the frozen rows and index. Check shard metadata, not their contents.
    digest = hashlib.sha256(b"referring/train:mean-f32:l2:fp16:v1")
    for path in (data_dir / "referring/train.jsonl.gz", store.root / "index.json"):
        with path.open("rb") as f:
            digest.update(hashlib.file_digest(f, "sha256").digest())
    for shard in sorted({rec["shard"] for rec in store.records.values()}):
        stat = (store.root / f"shard_{shard:03d}.bin").stat()
        digest.update(f"{shard}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def temporary_path(path):
    tmp = path.with_name(path.name + ".tmp")
    if tmp.is_symlink() or (tmp.exists() and tmp.stat().st_nlink != 1):
        raise ValueError(f"Refusing to write linked file: {tmp}")
    return tmp


def train_bank(data_dir, store, rows, cache):
    if cache is None:
        return embed(rows, store, "train")
    cache = writable_path(cache)
    key = bank_key(data_dir, store)
    if cache.is_file():
        saved = torch.load(cache, map_location="cpu", weights_only=True)
        if saved.get("key") == key:
            bank = saved["vectors"]
            if bank.shape != (len(rows), store.hidden_size) or bank.dtype != torch.float16:
                raise ValueError(f"Invalid cached training bank: {cache}")
            print(f"Reused training bank {cache}", flush=True)
            return bank
        print("Training inputs changed, rebuilding bank", flush=True)
        del saved
    bank = embed(rows, store, "train")
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = temporary_path(cache)
    torch.save({"key": key, "vectors": bank}, tmp)
    tmp.replace(cache)
    print(f"Saved training bank {cache}", flush=True)
    return bank


@torch.inference_mode()
def nearest(queries, bank, batch_size, device):
    """Exhaustive cosine search. Correct the small norm changes caused by FP16 storage."""
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    device = torch.device(device)
    cuda = device.type == "cuda"
    dtype = torch.float16 if cuda else torch.float32
    bank = bank.to(device=device, dtype=dtype)
    norms = torch.linalg.vector_norm(bank, dim=1, dtype=torch.float32)
    if not (torch.isfinite(norms) & (norms > 0)).all():
        raise ValueError("Invalid training bank norms")
    indices, scores = [], []
    for batch in queries.split(batch_size):
        q = batch.to(device=device, dtype=dtype)
        # PyTorch 2.9 CUDA supports FP32 output without expanding the full bank.
        sims = torch.mm(q, bank.T, out_dtype=torch.float32) if cuda else q @ bank.T
        sims.div_(norms)
        values, ids = sims.max(dim=1)
        values.div_(torch.linalg.vector_norm(q, dim=1, dtype=torch.float32))
        if not torch.isfinite(values).all():
            raise ValueError("Non-finite cosine similarity")
        scores.extend(values.tolist())
        indices.extend(ids.tolist())
        if len(indices) == len(queries) or len(indices) % (10 * batch_size) == 0:
            print(f"Retrieved {len(indices)}/{len(queries)} regions", flush=True)
    return indices, scores


def write_predictions(path, rows, train, indices, scores):
    tmp = temporary_path(path)
    with tmp.open("w", encoding="utf-8") as f:
        for row, idx, cosine in zip(rows, indices, scores, strict=True):
            inst = dict(spans=[], text=train[idx].description, score=max(0.0, min(1.0, cosine)))
            pred = dict(uid=row.uid, sample_id=row.sample_id, task="referring", pred_abstain=False,
                        abstain_score=0.0, pred_instances=[inst])
            f.write(json.dumps(pred, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def run(data_dir, output_dir, bank_cache, batch_size, device):
    output_dir = writable_path(output_dir)
    with (closing(ESMFeatureStore(data_dir.parent / TRAIN_STORE)) as source,
          closing(ESMFeatureStore(data_dir.parent / EVAL_STORE)) as target):
        for store in (source, target):
            if (store.index.get("complete") is not True or store.hidden_size != HIDDEN
                    or store.index["window_size"] != WINDOW):
                raise ValueError(f"Incomplete or incompatible feature store: {store.root}")
        if source.index["esm_model"] != target.index["esm_model"]:
            raise ValueError("Training and evaluation ESM models differ")
        if not source.records.keys().isdisjoint(target.records):
            raise ValueError("Training/validation and evaluation feature stores share UIDs")

        train = regions(data_dir, "train", source)
        by_split = {split: regions(data_dir, split, target) for split in SPLITS}
        queries = [row for split in SPLITS for row in by_split[split]]
        bank = train_bank(data_dir, source, train, bank_cache)
        vectors = embed(queries, target, "eval")
    indices, scores = nearest(vectors, bank, batch_size, device)
    output_dir.mkdir(parents=True, exist_ok=True)
    start = 0
    for split, rows in by_split.items():
        end = start + len(rows)
        subset = scores[start:end]
        write_predictions(output_dir / f"referring_{split}.jsonl", rows, train, indices[start:end], subset)
        print(f"{split}: n={len(rows)} mean_best_cos={mean(subset):.6f} "
              f"median_best_cos={median(subset):.6f}", flush=True)
        start = end


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA, help="05_tasks beside the two feature stores")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--bank-cache", type=Path)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if torch.device(args.device).type == "cuda":
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    print(f"Referring NN-Copy device={args.device} batch_size={args.batch_size}", flush=True)
    run(args.data_dir, args.output_dir, args.bank_cache, args.batch_size, args.device)


if __name__ == "__main__":
    main()
