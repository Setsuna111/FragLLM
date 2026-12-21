"""Deduplicate historical and novel temporal sequences in independent C70 pools."""
import argparse
import gzip
import json
import subprocess
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

if __package__:
    from . import llm_label_rewriter_and_validator as llm
    from .split_dataset import DEFAULT_TEMPORAL_CUTOFF, seq_hash, temporal_state, write_fasta
else:
    import llm_label_rewriter_and_validator as llm
    from split_dataset import DEFAULT_TEMPORAL_CUTOFF, seq_hash, temporal_state, write_fasta


KEEP_REASONS = ("primary_rep", "exempt_experimental_gold", "exempt_functional_divergence")


def gold_count(protein):
    return sum(bool(i.get("is_experimental_gold")) for i in protein["instances"])


def quality_key(protein):
    """Sort best first, breaking ties by ascending UID."""
    cc = protein.get("cc_texts", {})
    chars = sum(len(lines) if isinstance(lines, str) else sum(map(len, lines))
                for lines in cc.values())
    return (-gold_count(protein), -len(cc), -len(protein["instances"]), -chars, protein["uid"])


def ligand_keys(protein):
    keys = set()
    for inst in protein["instances"]:
        key = inst.get("ligand_id") or (inst.get("ligand_name") or "").strip().lower()
        if key:
            keys.add(key)
    return keys


def has_inactive_polarity(protein):
    descriptions = " ".join(i.get("raw_ft_desc") or "" for i in protein["instances"])
    text = llm.norm_text(llm.cc_text(protein) + " " + descriptions)
    return bool(llm.INACTIVE.search(text))


@dataclass
class Candidate:
    uid: str
    rank: tuple
    ligands: set
    inactive: bool


@dataclass
class Pool:
    sequences: dict = field(default_factory=dict)
    best: dict = field(default_factory=dict)
    cluster_of: dict = field(default_factory=dict)
    primary_uid: dict = field(default_factory=dict)
    reasons: dict = field(default_factory=dict)

    def add(self, protein):
        sequence = protein["sequence"]
        key = seq_hash(sequence)
        if self.sequences.setdefault(key, sequence) != sequence:
            raise ValueError("Truncated sequence hash collision: " + key)
        rank = quality_key(protein)
        if key not in self.best or rank < self.best[key].rank:
            self.best[key] = Candidate(protein["uid"], rank, ligand_keys(protein),
                                       has_inactive_polarity(protein))

    def cluster(self, args, name, tsv):
        self.cluster_of = cluster_c70(args, self.sequences, name, tsv)
        self.sequences.clear()
        self.primary_uid, self.reasons = select_c70(self.best, self.cluster_of)

    def stats(self):
        return dict(input_proteins=0, dropped_c100_exact_proteins=0,
                    c70_clusters=len(self.primary_uid), kept_proteins=len(self.reasons),
                    dropped_c70_redundant_proteins=len(self.best) - len(self.reasons))


def load_c100(path, temporal_cutoff=DEFAULT_TEMPORAL_CUTOFF):
    # Keep only selection metadata in memory. Replay the input for the full records.
    hist, temp, seen = Pool(), Pool(), set()
    for protein in llm.read_jsonl(path):
        uid = protein["uid"]
        if uid in seen:
            raise ValueError("Duplicate uid: " + uid)
        seen.add(uid)
        pool = temp if temporal_state(protein, temporal_cutoff) else hist
        pool.add(protein)

    # A historical occurrence can appear after all temporal copies of a sequence.
    for key in temp.sequences.keys() & hist.sequences.keys():
        if temp.sequences.pop(key) != hist.sequences[key]:
            raise ValueError("Truncated sequence hash collision: " + key)
        del temp.best[key]
    return hist, temp


def read_clusters(path, sequences):
    cluster_of = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            rep, member = line.rstrip("\r\n").split("\t")
            if not rep.strip() or member not in sequences:
                raise ValueError("Unexpected C70 row for " + member)
            if cluster_of.setdefault(member, rep) != rep:
                raise ValueError("Conflicting C70 clusters for " + member)
    if len(cluster_of) != len(sequences):
        raise ValueError("Missing %d C70 memberships" % (len(sequences) - len(cluster_of)))
    for rep in cluster_of.values():
        if rep in cluster_of and cluster_of[rep] != rep:
            raise ValueError("Conflicting C70 clusters for representative " + rep)
    return cluster_of


def cluster_c70(args, sequences, name, tsv):
    if not sequences:
        return {}
    out = args.out_dir
    fasta = out / f"{name}_unique_c100.fasta"
    write_fasta(fasta, sequences, sequences)
    if tsv is None:
        if name == "temp" and args.precomputed_cluster_tsv is not None:
            # Offline historical TSV only: novel sequences form singleton clusters.
            return {key: "T_" + key for key in sequences}
        prefix = out / f"{name}_cluster70"
        subprocess.run([args.mmseqs_bin, "easy-cluster", str(fasta), str(prefix),
                        str(out / f"tmp_{name}_c70"), "--min-seq-id", str(args.min_seq_id),
                        "-c", str(args.coverage), "--cov-mode", str(args.cov_mode),
                        "--threads", str(args.threads)], check=True)
        tsv = out / f"{name}_cluster70_cluster.tsv"
    membership = read_clusters(tsv, sequences)
    id_prefix = "H_" if name == "hist" else "T_"
    for key, rep in membership.items():
        membership[key] = id_prefix + rep
    return membership


def select_c70(best, cluster_of):
    clusters = defaultdict(list)
    for key, rep in cluster_of.items():
        clusters[rep].append(key)
    primary_uid, reasons = {}, {}
    for rep, members in clusters.items():
        members.sort(key=lambda key: best[key].rank)
        primary_uid[rep] = best[members[0]].uid
        covered_ligands, covered_polarity = set(), set()
        for index, key in enumerate(members):
            candidate = best[key]
            if index == 0:
                reason = "primary_rep"
            elif candidate.rank[0] < 0:  # Negative experimental gold count.
                reason = "exempt_experimental_gold"
            elif (not candidate.ligands.issubset(covered_ligands)
                  or candidate.inactive not in covered_polarity):
                reason = "exempt_functional_divergence"
            else:
                continue
            reasons[key] = reason
            covered_ligands.update(candidate.ligands)
            covered_polarity.add(candidate.inactive)
    return primary_uid, reasons


def write_outputs(args, hist, temp):
    out = args.out_dir
    hist_stats = dict(hist.stats(), unique_c100_sequences=len(hist.best))
    temp_stats = dict(temp.stats(), unique_novel_c100_sequences=len(temp.best),
                      dropped_exact_in_historical_proteins=0)
    summary = dict(
        input_proteins=0, input_instances=0, input_experimental_gold_instances=0,
        historical_pool=hist_stats, temporal_new_pool=temp_stats,
        unique_c100_sequences=len(hist.best) + len(temp.best),
        c70_clusters=len(hist.primary_uid) + len(temp.primary_uid),
        kept_proteins=len(hist.reasons) + len(temp.reasons),
        kept_by_reason=dict.fromkeys(KEEP_REASONS, 0),
        kept_instances=0, kept_discontinuous_instances=0, kept_experimental_gold_instances=0,
        kept_temporal_new_proteins=len(temp.reasons), temporal_cutoff=args.temporal_cutoff.isoformat(),
        min_seq_id=args.min_seq_id, coverage=args.coverage, cov_mode=args.cov_mode,
    )
    with gzip.open(out / "proteins_c70_dedup.jsonl.gz", "wt", encoding="utf-8", newline="\n") as data, \
            gzip.open(out / "c70_dedup_manifest.jsonl.gz", "wt", encoding="utf-8", newline="\n") as manifest:
        for protein in llm.read_jsonl(args.instances_jsonl):
            uid, key = protein["uid"], seq_hash(protein["sequence"])
            is_new = bool(protein["is_temporal_new"])
            pool, stats = (temp, temp_stats) if is_new else (hist, hist_stats)
            stats["input_proteins"] += 1
            instances, gold = protein["instances"], gold_count(protein)
            summary["input_proteins"] += 1
            summary["input_instances"] += len(instances)
            summary["input_experimental_gold_instances"] += gold

            reason = None
            rep = pool.cluster_of.get(key)
            if is_new and key in hist.best:
                status, representative = "dropped_temporal_exact_in_historical", hist.best[key].uid
                temp_stats["dropped_exact_in_historical_proteins"] += 1
            elif uid != pool.best[key].uid:
                status, representative = "dropped_c100_exact", pool.best[key].uid
                stats["dropped_c100_exact_proteins"] += 1
            elif key not in pool.reasons:
                status, representative = "dropped_c70_redundant", pool.primary_uid[rep]
            else:
                status, representative = "kept", uid
                reason = pool.reasons[key]
                protein.update(c70_cluster_id=rep, c70_keep_reason=reason)
                data.write(json.dumps(protein, ensure_ascii=False) + "\n")
                summary["kept_by_reason"][reason] += 1
                summary["kept_instances"] += len(instances)
                summary["kept_discontinuous_instances"] += sum(len(i.get("spans", [])) > 1 for i in instances)
                summary["kept_experimental_gold_instances"] += gold

            row = dict(uid=uid, seq_hash=key, c70_cluster_id=rep, status=status,
                       keep_reason=reason, representative_uid=representative)
            manifest.write(json.dumps(row) + "\n")
    for field_name in ("dropped_c100_exact_proteins", "dropped_c70_redundant_proteins"):
        summary[field_name] = hist_stats[field_name] + temp_stats[field_name]
    summary["dropped_temporal_exact_in_historical_proteins"] = temp_stats["dropped_exact_in_historical_proteins"]
    report = json.dumps(summary, indent=2)
    (out / "c70_dedup_summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)
    return summary


def run_dedup(args):
    args.out_dir.mkdir(parents=True, exist_ok=True)
    hist, temp = load_c100(args.instances_jsonl, args.temporal_cutoff)
    hist.cluster(args, "hist", args.precomputed_cluster_tsv)
    temp.cluster(args, "temp", args.precomputed_temporal_cluster_tsv)
    return write_outputs(args, hist, temp)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instances-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mmseqs-bin", default="mmseqs")
    parser.add_argument("--temporal-cutoff", type=date.fromisoformat, default=DEFAULT_TEMPORAL_CUTOFF)
    parser.add_argument("--precomputed-cluster-tsv", type=Path, help="Historical C70 memberships")
    parser.add_argument("--precomputed-temporal-cluster-tsv", type=Path,
                        help="Temporal C70 memberships (default with historical TSV: singletons)")
    parser.add_argument("--min-seq-id", type=float, default=0.70)
    parser.add_argument("--coverage", type=float, default=0.80)
    parser.add_argument("--cov-mode", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(argv)
    if not (0 <= args.min_seq_id <= 1 and 0 <= args.coverage <= 1 and args.threads > 0):
        parser.error("Invalid sequence identity, coverage or thread count")
    return run_dedup(args)


if __name__ == "__main__":
    main()
