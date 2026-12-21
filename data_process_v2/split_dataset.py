"""Split historical C70 components and audit similarity to the final training set."""
import argparse
import gzip
import hashlib
import json
import random
import subprocess
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import NamedTuple


SPLITS = ("train", "val", "test", "temporal_new")
TIERS = ("low_le30", "mid_30_50", "high_gt50")
DEFAULT_TEMPORAL_CUTOFF = date(2025, 1, 1)
MAX_IDENTITY = 0.70
MIN_COVERAGE = 0.8


class Protein(NamedTuple):
    uid: str
    seq_hash: str
    group_id: str
    is_temporal_new: bool
    interpro_ids: list
    count: int
    gold: int


def seq_hash(sequence):
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()[:16]


def write_fasta(path, keys, sequences):
    with path.open("w", encoding="ascii", newline="\n") as stream:
        for key in sorted(keys):
            stream.write(">%s\n%s\n" % (key, sequences[key]))


def temporal_state(row, cutoff):
    is_new = bool(row["is_temporal_new"])
    if not is_new and "created" in row:
        created = row["created"]
        if not isinstance(created, str) or date.fromisoformat(created) >= cutoff:
            raise ValueError(f"Historical protein {row['uid']} must have created < {cutoff} (got {created!r})")
    return is_new


def load_proteins(path, temporal_cutoff=DEFAULT_TEMPORAL_CUTOFF):
    proteins, sequences, seen = [], {}, set()
    group_states = {}
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            uid, sequence = row["uid"], row["sequence"]
            if uid in seen:
                raise ValueError("Duplicate uid: " + uid)
            seen.add(uid)
            key = seq_hash(sequence)
            if sequences.setdefault(key, sequence) != sequence:
                raise ValueError("Truncated sequence hash collision: " + key)
            group_id = row.get("c70_cluster_id") or key
            is_new = temporal_state(row, temporal_cutoff)
            if group_states.setdefault(group_id, is_new) != is_new:
                raise ValueError("Mixed temporal_new state inside c70_cluster_id")
            gold = sum(bool(i.get("is_experimental_gold")) for i in row["instances"])
            proteins.append(Protein(uid, key, group_id, is_new,
                                    row.get("interpro_ids", []), len(row["instances"]), gold))
    return proteins, sequences


class UnionFind:
    """Each C70 cluster starts intact. Its component is named by the smallest cluster ID."""

    def __init__(self, ids):
        self.parent = {key: key for key in ids}

    def find(self, key):
        while key != self.parent[key]:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return False
        self.parent[max(a, b)] = min(a, b)
        return True


def historical_components(args, sequences, proteins):
    components = UnionFind(p.group_id for p in proteins if not p.is_temporal_new)
    group_by_hash = {}
    for p in proteins:
        if not p.is_temporal_new:
            first = group_by_hash.setdefault(p.seq_hash, p.group_id)
            if first != p.group_id:
                components.union(first, p.group_id)

    merged = 0
    if not args.skip_mmseqs_search and len(group_by_hash) > 1:
        fasta = args.out_dir / "hist_all.fasta"
        hits = args.out_dir / "hist_gt70_hits.tsv"
        write_fasta(fasta, group_by_hash, sequences)
        search(args, fasta, fasta, hits, args.out_dir / "tmp_gt70", self_search=True)
        for query, target, identity in covered_hits(hits, group_by_hash, group_by_hash):
            if query != target and identity > MAX_IDENTITY:
                # Reciprocal hits and cycles must not inflate the count of merges.
                merged += components.union(group_by_hash[query], group_by_hash[target])
    return {group: components.find(group) for group in components.parent}, merged


def take_components(ids, sizes, target):
    """Fill a protein quota, deferring large components so smaller ones can fit."""
    selected, deferred = [], []
    for key in ids:
        if sizes[key] <= target:
            selected.append(key)
            target -= sizes[key]
        else:
            deferred.append(key)
    if target and deferred:
        smallest = min(deferred, key=sizes.__getitem__)
        if sizes[smallest] - target < target:
            deferred.remove(smallest)
            selected.append(smallest)
    return selected, deferred


def assign_groups(proteins, components, seed, test_ratio, val_ratio):
    sizes = Counter()
    with_gold = set()
    for p in proteins:
        if not p.is_temporal_new:
            key = components[p.group_id]
            sizes[key] += 1
            if p.gold:
                with_gold.add(key)

    assignment = {}
    strata = [[], []]
    for key in sizes:
        strata[int(key in with_gold)].append(key)

    rng = random.Random(seed)
    for ids in strata:
        ids.sort()
        rng.shuffle(ids)
        total = sum(sizes[key] for key in ids)
        test, remaining = take_components(ids, sizes, round(total * test_ratio))
        val, train = take_components(remaining, sizes, round(total * val_ratio))
        assignment.update(dict.fromkeys(test, "test"))
        assignment.update(dict.fromkeys(val, "val"))
        assignment.update(dict.fromkeys(train, "train"))
    return {p.group_id: "temporal_new" if p.is_temporal_new else assignment[components[p.group_id]]
            for p in proteins}


def search(args, query, target, hits, tmp, self_search=False):
    cmd = [args.mmseqs_bin, "easy-search", str(query), str(target), str(hits), str(tmp),
           "-s", "7.5", "-e", "1000", "--max-seqs", "5000"]
    if self_search:
        cmd.extend(["--min-seq-id", f"{MAX_IDENTITY:.2f}"])
    cmd.extend(["-c", str(MIN_COVERAGE), "--cov-mode", "0", "--format-output",
                "query,target,fident,qcov,tcov", "--threads", str(args.threads)])
    subprocess.run(cmd, check=True)


def covered_hits(path, queries, targets):
    with path.open(encoding="ascii") as stream:
        for line in stream:
            if not line.strip():
                continue
            query, target, value, qcov, tcov = line.split()
            if query not in queries or target not in targets:
                raise ValueError("Unexpected sequence in MMseqs2 search results")
            identity = float(value)
            if identity > 1.0:
                identity /= 100.0
            if not 0 <= identity <= 1:
                raise ValueError("Invalid MMseqs2 identity: " + value)
            qcov, tcov = float(qcov), float(tcov)
            if not (0 <= qcov <= 1 and 0 <= tcov <= 1):
                raise ValueError("Invalid MMseqs2 coverage")
            if qcov >= MIN_COVERAGE and tcov >= MIN_COVERAGE:
                yield query, target, identity


def read_maxima(path, queries, train):
    # Keep full precision for the leakage check, including hits just above 0.70.
    maxima = dict.fromkeys(queries, 0.0)
    for query, _, identity in covered_hits(path, queries, train):
        maxima[query] = max(maxima[query], identity)
    return maxima


def measure(args, sequences, proteins, assignment):
    if args.skip_mmseqs_search:
        return None
    train = {p.seq_hash for p in proteins if assignment[p.group_id] == "train"}
    queries = {p.seq_hash for p in proteins if assignment[p.group_id] != "train"}
    if not train or not queries:
        return None

    out = args.out_dir
    query, target = out / "eval_queries.fasta", out / "train.fasta"
    hits, tmp = out / "train_hits.tsv", out / "tmp_search"
    write_fasta(query, queries, sequences)
    write_fasta(target, train, sequences)
    search(args, query, target, hits, tmp)
    return read_maxima(hits, queries, train)


def validate_splits(proteins, assignment, maxima):
    peaks = {"test": None, "val": None}
    for p in proteins:
        label = assignment[p.group_id]
        if (label == "temporal_new") != p.is_temporal_new:
            raise ValueError(f"Temporal state conflicts with {label} split for {p.uid}")
        if maxima is not None and label in peaks:
            identity = maxima[p.seq_hash]
            if identity > MAX_IDENTITY:
                raise ValueError(f"{label} protein {p.uid}: max_fident_to_train={identity} > 0.70")
            if peaks[label] is None or identity > peaks[label]:
                peaks[label] = identity
    return peaks


def homology_tier(identity):
    if identity <= 0.30:
        return "low_le30"
    if identity <= 0.50:
        return "mid_30_50"
    return "high_gt50"


def counts():
    return dict(proteins=0, instances=0, experimental_gold_instances=0)


def add_protein(stats, protein):
    stats["proteins"] += 1
    stats["instances"] += protein.count
    stats["experimental_gold_instances"] += protein.gold


def write_splits(args, proteins, assignment, maxima, component_count, merged):
    peaks = validate_splits(proteins, assignment, maxima)
    train_ipr = {ipr for p in proteins if assignment[p.group_id] == "train" for ipr in p.interpro_ids}
    groups = Counter(assignment.values())
    unique = defaultdict(set)
    stats = {label: counts() for label in SPLITS}
    tiers = TIERS if maxima is not None else ("unmeasured",)
    by_tier = {label: {tier: counts() for tier in tiers} for label in ("test", "temporal_new")}
    out = args.out_dir
    with gzip.open(out / "uid_splits.jsonl.gz", "wt", encoding="utf-8", newline="\n") as stream:
        for p in proteins:
            label = assignment[p.group_id]
            if label == "train":
                identity, tier = 1.0, "train"
            elif maxima is None:
                identity, tier = None, None
            else:
                identity = maxima[p.seq_hash]
                tier = homology_tier(identity)
            unique[label].add(p.seq_hash)
            add_protein(stats[label], p)
            if label in by_tier:
                add_protein(by_tier[label][tier or "unmeasured"], p)
            row = dict(uid=p.uid, seq_hash=p.seq_hash, c70_cluster_id=p.group_id, split=label,
                       max_fident_to_train=identity, homology_tier=tier,
                       has_same_ipr_in_train=not train_ipr.isdisjoint(p.interpro_ids),
                       num_instances=p.count, num_experimental_gold_instances=p.gold,
                       has_experimental_gold=bool(p.gold))
            stream.write(json.dumps(row) + "\n")

    for label in SPLITS:
        stats[label].update(unique_sequences=len(unique[label]), c70_groups=groups[label])
    summary = dict(total_input_proteins=len(proteins), dropped_proteins=0,
                   temporal_cutoff=args.temporal_cutoff.isoformat(),
                   historical_connected_components=component_count, merged_gt70_bridge_pairs=merged,
                   test_max_fident_to_train=peaks["test"], val_max_fident_to_train=peaks["val"],
                   ratios=dict(train=args.train_ratio, val=args.val_ratio, test=args.test_ratio),
                   splits=stats, test_by_homology_tier=by_tier["test"],
                   temporal_new_by_homology_tier=by_tier["temporal_new"],
                   mmseqs_search_performed=maxima is not None)
    report = json.dumps(summary, indent=2)
    (out / "split_summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)
    return summary


def run_split(args):
    args.out_dir.mkdir(parents=True, exist_ok=True)
    proteins, sequences = load_proteins(args.instances_jsonl, args.temporal_cutoff)
    components, merged = historical_components(args, sequences, proteins)
    assignment = assign_groups(proteins, components, args.seed, args.test_ratio, args.val_ratio)
    maxima = measure(args, sequences, proteins, assignment)
    return write_splits(args, proteins, assignment, maxima, len(set(components.values())), merged)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instances-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mmseqs-bin", default="mmseqs")
    parser.add_argument("--skip-mmseqs-search", action="store_true")
    parser.add_argument("--temporal-cutoff", type=date.fromisoformat, default=DEFAULT_TEMPORAL_CUTOFF)
    parser.add_argument("--train-ratio", type=float, default=0.85)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(argv)
    ratios = (args.train_ratio, args.val_ratio, args.test_ratio)
    if not (all(r >= 0 for r in ratios) and 1 - 1e-6 <= sum(ratios) <= 1 + 1e-6):
        parser.error("Split ratios must be nonnegative and sum to 1 within 1e-6")
    if args.threads <= 0:
        parser.error("Thread count must be positive")
    return run_split(args)


if __name__ == "__main__":
    main()
