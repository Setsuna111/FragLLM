"""Extract or audit ESM-2 features for the two frozen evaluation splits."""
import argparse
from contextlib import closing
from itertools import islice
import json
from pathlib import Path
import signal
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset.swissprot_v2_dataset import default_esm_path, json_lines
from models.esm_feature_store import ESMFeatureStore
from scripts import extract_esm2_3b_features as esm2

DATA = ROOT / "data_v2_swissprot/05_tasks"
TRAIN_STORE = "06_esm2_3b_features"
EVAL_STORE = "06b_esm2_3b_eval_features"
PROTEINS = {"test": 13285, "temporal_new": 1953}
HIDDEN = 2560
WINDOW = 2048


def writable_path(path, *, features=False):
    """Protect the training store, including paths reached through symlinks."""
    path = Path(path)
    forbidden = {TRAIN_STORE} if features else {TRAIN_STORE, EVAL_STORE}
    if forbidden.intersection(path.parts) or forbidden.intersection(path.resolve().parts):
        raise ValueError(f"Refusing to write to a protected feature store: {path}")
    return path.resolve()


def sequences(data_dir, splits=("test", "temporal_new")):
    if not splits or not set(splits) <= PROTEINS.keys():
        raise ValueError("Only test and temporal_new are allowed")
    seen = set()
    for row in json_lines(Path(data_dir) / "sequences.jsonl.gz"):
        if row["split"] not in splits:
            continue
        uid = row["uid"]
        if uid in seen or not row["length"] or row["length"] != len(row["sequence"]):
            raise ValueError(f"Duplicate UID or incorrect sequence length: {uid}")
        seen.add(uid)
        yield row


def check_resume(output, rows, rank, world):
    # The existing writer appends to shards. Never follow links into other stores.
    for path in output.glob("shard_*.bin"):
        if path.is_symlink() or path.stat().st_nlink != 1:
            raise ValueError(f"Refusing to append to linked shard: {path}")
    part = output / ("index.json" if world == 1 else f"rank_{rank}.json")
    if part.exists():
        records = json.loads(part.read_bytes())["records"]
        expected = {r["uid"]: r["length"] for r in rows[rank::world]}
        if any(expected.get(uid) != rec["length"] for uid, rec in records.items()):
            raise ValueError(f"Incompatible split, limit or rank assignment in {part}")
    elif world == 1 and any(output.glob("rank_*.json")):
        raise ValueError("Resume with the original number of shards")


def progress(rows, rank, world):
    # Keep the full stream intact. extract() performs i % world and resume skips.
    total = len(range(rank, len(rows), world))
    print(f"[rank {rank}] assigned {total} proteins", flush=True)
    for i, row in enumerate(rows):
        yield row
        if i % world == rank:
            n = i // world + 1
            if n % 250 == 0 or n == total:
                print(f"[rank {rank}] processed {n}/{total} (including resumed)", flush=True)


def audit(data_dir, output):
    lengths = {}
    counts = dict.fromkeys(PROTEINS, 0)
    for row in sequences(data_dir):
        lengths[row["uid"]] = row["length"]
        counts[row["split"]] += 1
    if counts != PROTEINS:
        raise ValueError(f"Frozen sequence counts {counts}, expected {PROTEINS}")

    with closing(ESMFeatureStore(output)) as store:
        if store.index.get("complete") is not True:
            raise ValueError("Incomplete evaluation index")
        for key, expected in (("hidden_size", HIDDEN), ("window_size", WINDOW), ("dtype", "bfloat16")):
            if store.index.get(key) != expected:
                raise ValueError(f"Expected {key}={expected}, got {store.index.get(key)}")
        records = store.records
        missing = lengths.keys() - records.keys()
        extra = records.keys() - lengths.keys()
        coverage = f"records={len(records)} missing={len(missing)} extra={len(extra)}"
        if missing or extra:
            raise ValueError(f"{coverage} examples: {next(iter(missing), None)}, {next(iter(extra), None)}")

        # Unindexed tails after preemption are valid. Overlaps and short files are not.
        sizes, ends = {}, {}
        row_bytes = 2 * HIDDEN
        for uid, rec in sorted(records.items(), key=lambda item: (item[1]["shard"], item[1]["offset"])):
            shard, offset = rec["shard"], rec["offset"]
            if shard not in sizes:
                sizes[shard] = (store.root / f"shard_{shard:03d}.bin").stat().st_size
            end = offset + lengths[uid] * row_bytes
            if (rec["length"] != lengths[uid] or offset < ends.get(shard, 0)
                    or end > sizes[shard]):
                raise ValueError(f"Invalid record or truncated shard: {uid}")
            ends[shard] = end

        ordered = sorted(lengths, key=lengths.get)
        samples = {"shortest": ordered[0], "median": ordered[len(ordered) // 2],
                   "sliding": next(u for u in ordered if lengths[u] > WINDOW),
                   "longest": ordered[-1]}
        for label, uid in samples.items():
            n = lengths[uid]
            x = store.get(uid)
            if x.shape != (n, HIDDEN) or x.dtype != torch.bfloat16 or not torch.isfinite(x).all():
                raise ValueError(f"Invalid tensor: {uid}")
            # get(start, end) issues a separate os.pread; straddle the window edge if possible.
            mid = WINDOW if n > WINDOW else n // 2
            lo, hi = max(0, mid - 2), min(n, mid + 3)
            if not torch.equal(store.get(uid, lo, hi), x[lo:hi]):
                raise ValueError(f"pread slice mismatch: {uid}")
            print(f"{label} uid={uid} shape={tuple(x.shape)} slice=[{lo},{hi}) OK")
            del x
    print(f"AUDIT_EVAL_ESM2_OK {coverage}", flush=True)


def _terminate(signum, frame):
    # Unwind the existing writer's context manager and checkpoint incomplete work.
    raise SystemExit(128 + signum)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--model-path", type=Path, default=default_esm_path())
    parser.add_argument("--output-dir", type=Path, default=DATA.parent / EVAL_STORE)
    parser.add_argument("--splits", nargs="+", choices=tuple(PROTEINS), default=tuple(PROTEINS))
    parser.add_argument("--window-size", type=int, default=WINDOW)
    parser.add_argument("--shard-rank", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-proteins", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--audit", action="store_true", help="Check the full frozen evaluation store")
    args = parser.parse_args(argv)
    output = writable_path(args.output_dir, features=True)
    if args.audit:
        return audit(args.data_dir, output)
    rank, world = args.shard_rank, args.num_shards
    if not 0 <= rank < world or args.window_size < 2:
        parser.error("Invalid shard rank, shard count or window size")
    if args.max_proteins is not None and args.max_proteins < 1:
        parser.error("--max-proteins must be positive")
    rows = list(islice(sequences(args.data_dir, args.splits), args.max_proteins))
    check_resume(output, rows, rank, world)
    previous = signal.signal(signal.SIGTERM, _terminate)
    try:
        esm2.extract(progress(rows, rank, world), output, args.model_path,
                     args.window_size, rank, world, args.device)
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()
