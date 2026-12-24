"""Train-only protein retrieval. Run build-db, search, prepare-texts,
encode-embeddings (merge-embeddings for multiple shards), then predict.
Use search --max-queries N for an isolated benchmark, never for production hits.
"""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import gzip
import hashlib
from itertools import groupby
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from eval_v2 import quick_eval as qe

BASE = Path("/project/fileset/02012503/240307004")
BIN = BASE / "env/fragllm/bin"
MODEL = (BASE / "cache/hf/hub/models--Qwen--Qwen3-Embedding-8B/snapshots"
         / "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af")
PREFIX = ("Instruct: Given a protein functional region query, retrieve the matching "
          "protein functional region description.\nQuery: ")
DIM = 4096
SPLITS = ("val", "test", "temporal_new")
TRAIN_SIZE = 112924
FULL_SIZE = 21881
OUTFMT = "6 qseqid sseqid pident length qstart qend sstart send evalue bitscore qseq sseq"
TAUS = tuple(i / 100 for i in range(20, 96))
EVALUE_GRID = (10.0, 1.0, 0.1, 0.01, 0.001, 1e-5)


@contextmanager
def atomic(path):
    """Publish only closed, complete files, including on a shared filesystem."""
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / path.name
        yield pending
        pending.replace(path)


def save_json(path, obj):
    with atomic(path) as pending:
        pending.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")


def sequences(data_dir):
    seen = set()
    for r in qe.jsonl(data_dir / "sequences.jsonl.gz"):
        uid, split = r["uid"], r["split"]
        if not uid or uid in seen or any(c.isspace() or c == ">" for c in uid):
            raise ValueError(f"Invalid or duplicate UID: {uid}")
        seen.add(uid)
        if (split not in ("train", *SPLITS) or r["is_temporal_new"] != (split == "temporal_new")
                or not r["sequence"].isalpha() or r["length"] != len(r["sequence"])):
            raise ValueError(f"Invalid split, temporal flag or sequence for {uid}")
        yield r


def fasta(r):
    return f">{r['uid']}\n{r['sequence']}\n".encode("ascii")


def check_size(n):
    if n != TRAIN_SIZE:
        raise ValueError(f"Expected {TRAIN_SIZE} non-temporal train proteins, got {n}")


def build_db(args):
    folder = args.work_dir / "db"
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / "train.fasta"
    n = 0
    with atomic(source) as pending, pending.open("wb") as out:
        for r in sequences(args.data_dir):
            if r["split"] == "train" and not r["is_temporal_new"]:
                out.write(fasta(r))
                n += 1
        check_size(n)
    print(f"train.fasta: {n} unique train proteins (is_temporal_new=false)", flush=True)
    subprocess.run([str(BIN / "makeblastdb"), "-dbtype", "prot", "-parse_seqids",
                    "-in", str(source), "-out", str(folder / "train")], check=True)


def run_chunk(args, db, batch, dest):
    """Keep uncompressed I/O and compression outside the blastp timer."""
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        q, tsv = Path(tmp) / "queries.fa", Path(tmp) / "hits.tsv"
        q.write_bytes(batch)
        cmd = [str(BIN / "blastp"), "-db", str(db), "-query", str(q), "-out", str(tsv),
               "-outfmt", OUTFMT, "-max_target_seqs", str(args.max_target_seqs),
               "-evalue", str(args.evalue), "-num_threads", str(args.num_threads)]
        start = perf_counter()
        subprocess.run(cmd, check=True)
        elapsed = perf_counter() - start
        with tsv.open("rb") as src, gzip.open(Path(tmp) / dest.name, "wb", compresslevel=3) as out:
            shutil.copyfileobj(src, out)
        (Path(tmp) / dest.name).replace(dest)
    return elapsed


def search_split(args, db, db_hash, split, queries, folder):
    # A changed query, database or search setting invalidates its cache key.
    settings = (db_hash, OUTFMT, args.max_target_seqs, args.evalue, args.num_threads)
    parts = folder / ".chunks" / split
    parts.mkdir(parents=True, exist_ok=True)
    chunks, seconds, searched = [], 0.0, 0
    for i in range(0, len(queries), args.chunk_size):
        rows = queries[i:i + args.chunk_size]
        batch = b"".join(rows)
        digest = hashlib.sha256(repr(settings).encode() + batch).hexdigest()
        dest = parts / f"{i:06d}-{digest}.tsv.gz"
        chunks.append(dest)
        if dest.exists():
            print(f"{split} [{i}:{i + len(rows)}] resumed", flush=True)
            continue
        elapsed = run_chunk(args, db, batch, dest)
        seconds += elapsed
        searched += len(rows)
        print(f"{split} [{i}:{i + len(rows)}] blastp={elapsed:.6f}s", flush=True)
    # Concatenated gzip members form a single valid gzip stream, even for empty chunks.
    with atomic(folder / f"hits_{split}.tsv.gz") as pending, pending.open("wb") as out:
        for chunk in chunks:
            with chunk.open("rb") as src:
                shutil.copyfileobj(src, out)
    return searched, seconds


def subject_uid(seqid):
    # makeblastdb -parse_seqids reports Swiss-Prot accessions as sp|UID|.
    fields = seqid.split("|")
    if len(fields) == 3 and fields[0] in {"sp", "tr"}:
        return fields[1]
    return seqid


def search(args):
    started = perf_counter()
    db = args.work_dir / "db/train"
    if not db.with_suffix(".pin").is_file():
        raise FileNotFoundError(f"Run build-db first: {db}")
    queries = {s: [] for s in args.splits}
    if len(queries) != len(args.splits):
        raise ValueError("Duplicate splits")
    lengths = {s: {} for s in ("train", *queries)}
    digest = hashlib.sha256()
    for r in sequences(args.data_dir):
        split = r["split"]
        if split == "train":
            lengths["train"][r["uid"]] = r["length"]
            digest.update(fasta(r))
        elif split in queries and (args.max_queries is None or len(queries[split]) < args.max_queries):
            queries[split].append(fasta(r))
            lengths[split][r["uid"]] = r["length"]
    check_size(len(lengths["train"]))
    with db.with_suffix(".fasta").open("rb") as src:
        if hashlib.file_digest(src, "sha256").digest() != digest.digest():
            raise ValueError("Train FASTA mismatch. Rebuild the database.")
    bench = args.max_queries is not None
    count = 0
    seconds = 0.0
    with tempfile.TemporaryDirectory(dir=args.work_dir) as tmp:
        folder = Path(tmp) if bench else args.work_dir
        for split, rows in queries.items():
            if bench:
                rows = rows[:args.max_queries - count]
            if not rows:
                raise ValueError(f"No queries for {split}")
            n, elapsed = search_split(args, db, digest.hexdigest(), split, rows, folder)
            count += n
            seconds += elapsed
            if bench:
                # Exercise the production parser and coordinate checks on the actual output.
                matched = 0
                for uid, hits in hit_groups(folder, lengths, split):
                    matched += 1
                    for h in hits:
                        alignment_maps(h.hsps, lengths[split][uid], lengths["train"][h.uid])
                print(f"{split}: verified {matched} queries with hits, {n - matched} without hits")
                if count == args.max_queries:
                    break
    total = perf_counter() - started
    print(f"queries={count} requested_threads={args.num_threads} "
          f"os_cpu_count={os.cpu_count()} benchmark={bench}")
    if count:
        for label, duration in (("blastp", seconds), ("search", total)):
            print(f"{label}: wall={duration:.6f}s throughput={count / duration:.6f} queries/s "
                  f"estimated_{FULL_SIZE}={duration * FULL_SIZE / count / 3600:.6f} h")
    if bench:
        print("Benchmark temporary files removed. Production hits and db unchanged.")


def sequence_index(data_dir):
    lengths = {s: {} for s in ("train", *SPLITS)}
    for r in sequences(data_dir):
        lengths[r["split"]][r["uid"]] = r["length"]
    check_size(len(lengths["train"]))
    return lengths


def task_rows(data_dir, lengths, task, split):
    """Hold out labels at the input boundary. Only calibration reads validation labels."""
    path = data_dir / task / f"{split}.jsonl.gz"
    for r in qe.jsonl(path):
        uid = r["uid"]
        if (r["split"] != split or r["task"] != task or lengths[split].get(uid) != r["length"]
                or r["is_temporal_new"] != (split == "temporal_new")):
            raise ValueError(f"Wrong task, split, temporal flag or length in {path}: {uid}")
        if split == "train":
            yield r
            continue
        inputs = {k: r[k] for k in ("sample_id", "uid", "task", "length")}
        if task == "referring":
            inputs["spans"] = r["spans"]
        elif task == "grounding":
            inputs["grounding_query"] = r["grounding_query"]
        yield inputs


def prepare_texts(args):
    lengths = sequence_index(args.data_dir)
    subjects, queries = set(), set()
    for split in SPLITS:
        for _, hits in hit_groups(args.work_dir, lengths, split):
            subjects.update(h.uid for h in hits)
        queries.update(r["grounding_query"] for r in
                       task_rows(args.data_dir, lengths, "grounding", split))
    docs = {r["referring_description"] for r in task_rows(args.data_dir, lengths, "referring", "train")
            if r["uid"] in subjects}
    save_json(args.work_dir / "emb_texts.json", dict(queries=sorted(queries), docs=sorted(docs)))
    print(f"train subjects={len(subjects)} unique queries={len(queries)} docs={len(docs)}")


def read_texts(work_dir):
    raw = (work_dir / "emb_texts.json").read_bytes()
    texts = json.loads(raw)
    return texts, hashlib.sha256(raw).hexdigest()


def last_token_pool(hidden, mask):
    import torch

    if mask[:, -1].sum().item() == mask.shape[0]:
        return hidden[:, -1]
    return hidden[torch.arange(hidden.size(0), device=hidden.device), mask.sum(dim=1) - 1]


def encode_texts(texts, tokenizer, model, device, batch_size):
    import torch

    output = torch.empty((len(texts), DIM), dtype=torch.float16)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            ids = order[start:start + batch_size]
            batch = tokenizer([texts[i] for i in ids], padding=True, truncation=True,
                              max_length=256, return_tensors="pt").to(device)
            hidden = model(**batch, use_cache=False).last_hidden_state
            vectors = last_token_pool(hidden, batch["attention_mask"])
            output[ids] = torch.nn.functional.normalize(vectors.float(), dim=1).half().cpu()
            del hidden, vectors
    return output


def embedding_path(folder, rank=0, num_shards=1):
    suffix = f".rank{rank}-of-{num_shards}" if num_shards > 1 else ""
    return folder / f"embeddings{suffix}.pt"


def encode_embeddings(args):
    import torch
    from transformers import AutoModel, AutoTokenizer

    rank, n = args.shard_rank, args.num_shards
    if not 0 <= rank < n:
        raise ValueError("Expected 0 <= shard-rank < num-shards")
    texts, fingerprint = read_texts(args.work_dir)
    device = torch.device(args.device or f"cuda:{rank}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, padding_side="left", local_files_only=True)
    model = AutoModel.from_pretrained(MODEL, dtype=torch.bfloat16, local_files_only=True)
    model.to(device).eval()
    data = dict(fingerprint=fingerprint, rank=rank, num_shards=n)
    for key in ("queries", "docs"):
        rows = texts[key][rank::n]
        if key == "queries":
            rows = [PREFIX + row for row in rows]
        data[key] = encode_texts(rows, tokenizer, model, device, args.batch_size)
        print(f"rank={rank} {key}={len(rows)}", flush=True)
    with atomic(embedding_path(args.work_dir, rank, n)) as pending:
        torch.save(data, pending)


def load_vectors(folder, texts, fingerprint, rank=0, n=1):
    import torch

    path = embedding_path(folder, rank, n)
    data = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if (data["fingerprint"], data["rank"], data["num_shards"]) != (fingerprint, rank, n):
        raise ValueError(f"Stale or incorrect embedding shard: {path}")
    for key in ("queries", "docs"):
        matrix = data[key]
        if matrix.shape != (len(range(rank, len(texts[key]), n)), DIM) or matrix.dtype != torch.float16:
            raise ValueError(f"Unexpected {key} shape or dtype in {path}")
    return data


def merge_embeddings(args):
    import torch

    texts, fingerprint = read_texts(args.work_dir)
    data = dict(fingerprint=fingerprint, rank=0, num_shards=1)
    for key in ("queries", "docs"):
        data[key] = torch.empty((len(texts[key]), DIM), dtype=torch.float16)
    n = args.num_shards
    for rank in range(n):
        shard = load_vectors(args.work_dir, texts, fingerprint, rank, n)
        for key in ("queries", "docs"):
            data[key][rank::n] = shard[key]
    path = embedding_path(args.work_dir)
    with atomic(path) as pending:
        torch.save(data, pending)
    print(f"Merged {n} shards into {path}")


class Similarity:
    def __init__(self, folder):
        texts, fingerprint = read_texts(folder)
        self.vectors = load_vectors(folder, texts, fingerprint)
        self.queries = {s: i for i, s in enumerate(texts["queries"])}
        self.docs = {s: i for i, s in enumerate(texts["docs"])}

    def __call__(self, queries, docs):
        # Use only the candidate rows for one protein. Accumulate the dot product in FP32.
        q = self.vectors["queries"][[self.queries[s] for s in queries]].float()
        d = self.vectors["docs"][[self.docs[s] for s in docs]].float()
        return (q @ d.T).tolist()


@dataclass(frozen=True, slots=True)
class HSP:
    qstart: int
    qend: int
    sstart: int
    send: int
    evalue: float
    bitscore: float
    qseq: str
    sseq: str


@dataclass(slots=True)
class Hit:
    uid: str
    hsps: list

    @property
    def evalue(self):
        # Filter homologs, not individual aligned segments.
        return min(h.evalue for h in self.hsps)


def hit_groups(folder, lengths, split):
    """BLAST tabular output is grouped by query. Keep only one query in memory."""
    seen = set()
    with gzip.open(folder / f"hits_{split}.tsv.gz", "rt") as src:
        for uid, lines in groupby(src, key=lambda line: line.split("\t", 1)[0]):
            if uid in seen or uid not in lengths[split]:
                raise ValueError(f"Noncontiguous or wrong-split query {uid} in {split}")
            seen.add(uid)
            groups = defaultdict(list)
            for line in lines:
                _, sid, _, size, qs, qend, ss, se, ev, bits, q, s = line.rstrip().split("\t")
                sid = subject_uid(sid)
                if sid not in lengths["train"]:
                    raise ValueError(f"Subject outside train: {sid}")
                if len(q) != len(s) or len(q) != int(size):
                    raise ValueError(f"Invalid alignment length: {uid} {sid}")
                groups[sid].append(HSP(int(qs), int(qend), int(ss), int(se), float(ev),
                                       float(bits), q, s))
            hits = [Hit(sid, hsps) for sid, hsps in groups.items()]
            hits.sort(key=lambda x: max(h.bitscore for h in x.hsps), reverse=True)
            yield uid, hits[:20]


def alignment_maps(hsps, query_len, subject_len):
    """Each subject position votes once. Repeats can map multiple positions to one query site."""
    s_to_q, q_to_s = {}, defaultdict(list)
    for h in sorted(hsps, key=lambda x: x.bitscore, reverse=True):
        if not (1 <= h.qstart <= h.qend <= query_len and 1 <= h.sstart <= h.send <= subject_len):
            raise ValueError(f"Out-of-bounds HSP: {h}")
        qi, si = h.qstart - 1, h.sstart - 1
        for qc, sc in zip(h.qseq, h.sseq, strict=True):
            if qc != "-" and sc != "-" and si not in s_to_q:
                s_to_q[si] = qi
                q_to_s[qi].append(si)
            qi += qc != "-"
            si += sc != "-"
        if qi != h.qend or si != h.send:
            raise ValueError(f"Inconsistent inclusive BLAST endpoints: {h}")
    return s_to_q, q_to_s


def project(spans, s_to_q, query_len):
    sites = {s_to_q[i] for a, b in spans for i in range(a, b) if i in s_to_q}
    result = []
    for i in sorted(sites):
        if not 0 <= i < query_len:
            raise ValueError(f"Projected residue {i} outside query of length {query_len}")
        if result and result[-1][1] == i:
            result[-1][1] += 1
        else:
            result.append([i, i + 1])
    return result


@dataclass(slots=True)
class Region:
    spans: list
    text: str


def train_regions(data_dir, lengths, task):
    index = defaultdict(list)
    for r in task_rows(data_dir, lengths, task, "train"):
        regions = [r] if task == "referring" else r["target_instances"]
        index[r["uid"]].extend(Region(x["spans"], x["referring_description"]) for x in regions)
    return index


def projected(regions, mapping, length):
    return [Region(spans, r.text) for r in regions if (spans := project(r.spans, mapping, length))]


def referring(target_spans, homologs, length):
    target = qe.residues({"spans": target_spans}, length)
    for _, regions in homologs:
        best, text = (0.0, 0), ""
        for region in regions:
            sites = qe.residues({"spans": region.spans}, length)
            overlap = len(target & sites)
            if overlap:
                key = (overlap / (len(target) + len(sites) - overlap), overlap)
                if key > best:
                    best, text = key, region.text
        if best[1]:
            return text
    return ""


def discovery(hits, index, maps, length, strict_top1, stats):
    stats["total"] += 1
    for rank, hit in enumerate(hits[:1] if strict_top1 else hits, 1):
        if hit.uid not in index:
            continue
        stats["top1" if rank == 1 else "fallback"] += 1
        regions = projected(index[hit.uid], maps[hit.uid], length)
        regions.sort(key=lambda x: x.spans)
        if not regions:
            stats["empty_projection"] += 1
        return [dict(spans=r.spans, text=r.text, score=1.0) for r in regions]
    stats["no_record" if hits else "no_hit"] += 1
    return []


def grounding_choices(rows, homologs, similarity, cutoffs):
    """One similarity per distinct text, but group instances within a single homolog."""
    candidates, docs = [], {}
    for hit, regions in homologs:
        groups = defaultdict(list)
        for region in regions:
            groups[region.text].append(region.spans)
        for text, masks in groups.items():
            candidates.append((hit.evalue, docs.setdefault(text, len(docs)), masks))
    if not candidates:
        return [{c: (0.0, []) for c in cutoffs} for _ in rows]
    scores = similarity([r["grounding_query"] for r in rows], list(docs))
    choices = []
    for sims in scores:
        best = {}
        for c in cutoffs:
            # Stable maximum: earlier BLAST hit wins a tie, then train record order.
            winner = max((p for p in candidates if p[0] <= c),
                         key=lambda p: sims[p[1]], default=None)
            best[c] = (float(sims[winner[1]]), winner[2]) if winner else (0.0, [])
        choices.append(best)
    return choices


def prediction(row, instances, abstain_score=0.0):
    return dict(uid=row["uid"], sample_id=row["sample_id"], task=row["task"],
                pred_abstain=row["task"] == "grounding" and not instances,
                abstain_score=abstain_score, pred_instances=instances)


def grounding_prediction(row, choice, tau):
    sim, masks = choice
    score = float(max(0.0, min(1.0, sim)))
    instances = [dict(spans=spans, text="", score=score) for spans in masks] if sim >= tau else []
    return prediction(row, instances, 1.0 - score)


def calibrate(samples):
    """Use quick_eval for both possible decisions. Sweep thresholds without rescoring masks."""
    totals = {c: [0.0] * len(TAUS) for c in EVALUE_GRID}
    count = 0
    for row, choices in samples:
        if row["split"] != "val" or row["task"] != "grounding":
            raise ValueError("Calibration requires grounding/val exclusively")
        count += 1
        reject = qe.grounding(row, [], True)["e2e_f1"]
        accepted = {}
        for c, values in totals.items():
            sim, masks = choices[c]
            stop = bisect_right(TAUS, sim) if masks else 0
            if stop and id(masks) not in accepted:
                pred = [qe.residues({"spans": spans}, row["length"]) for spans in masks]
                accepted[id(masks)] = qe.grounding(row, pred, False)["e2e_f1"]
            for i in range(stop):
                values[i] += accepted[id(masks)]
            if reject:
                for i in range(stop, len(TAUS)):
                    values[i] += reject
    if not count:
        raise ValueError("Empty grounding validation set")
    # Iteration order resolves ties: least restrictive e-value, then lowest tau.
    grid = [dict(tau=t, max_evalue=c, e2e_f1=v / count)
            for c, values in totals.items() for t, v in zip(TAUS, values, strict=True)]
    return dict(split="val", n=count, **max(grid, key=lambda x: x["e2e_f1"]), grid=grid)


def protein_groups(args, lengths, split, tasks, ref_index):
    """Stream BLAST groups and emit missing-hit queries too, including their negatives."""
    inputs = defaultdict(lambda: defaultdict(list))
    for task in tasks:
        for r in task_rows(args.data_dir, lengths, task, split):
            inputs[r["uid"]][task].append(r)
    for uid, hits in hit_groups(args.work_dir, lengths, split):
        if uid not in inputs:
            continue
        rows = inputs.pop(uid)
        length = lengths[split][uid]
        maps = {h.uid: alignment_maps(h.hsps, length, lengths["train"][h.uid])[0]
                for h in hits}
        homologs = [(h, projected(ref_index.get(h.uid, []), maps[h.uid], length)) for h in hits]
        yield rows, hits, maps, homologs
    for rows in inputs.values():
        yield rows, [], {}, []


def validation_samples(args, lengths, ref_index, similarity):
    labels = {}
    for r in qe.jsonl(args.data_dir / "grounding/val.jsonl.gz"):
        if r["sample_id"] in labels:
            raise ValueError(f"Duplicate validation sample {r['sample_id']}")
        labels[r["sample_id"]] = r
    for rows, _, _, homologs in protein_groups(args, lengths, "val", ["grounding"], ref_index):
        items = rows["grounding"]
        choices = grounding_choices(items, homologs, similarity, EVALUE_GRID)
        for r, options in zip(items, choices, strict=True):
            yield labels.pop(r["sample_id"]), options
    if labels:
        raise ValueError("Incomplete validation predictions")


def predict_split(args, lengths, split, ref_index, disc_index, similarity, calibration):
    stats, results = Counter(), {task: {} for task in qe.TASKS}
    cutoff = calibration["max_evalue"]
    for rows, hits, maps, homologs in protein_groups(args, lengths, split, qe.TASKS, ref_index):
        for r in rows["referring"]:
            text = referring(r["spans"], homologs, r["length"])
            results["referring"][r["sample_id"]] = prediction(r, [dict(spans=[], text=text, score=1.)])
        if rows["grounding"]:
            choices = grounding_choices(rows["grounding"], homologs, similarity, [cutoff])
            for r, options in zip(rows["grounding"], choices, strict=True):
                results["grounding"][r["sample_id"]] = grounding_prediction(
                    r, options[cutoff], calibration["tau"])
        for r in rows["discovery"]:
            instances = discovery(hits, disc_index, maps, r["length"], args.strict_top1, stats)
            results["discovery"][r["sample_id"]] = prediction(r, instances)
    print(f"{split} discovery strict_top1={args.strict_top1} {dict(stats)}")
    for task, records in results.items():
        path = args.work_dir / f"{task}_{split}.jsonl"
        count = 0
        with atomic(path) as pending, pending.open("w", encoding="utf-8") as out:
            # An independent input pass catches duplicates, dropped samples and wrong UIDs.
            for r in task_rows(args.data_dir, lengths, task, split):
                sid = r["sample_id"]
                pred = records.pop(sid, None)
                if pred is None or pred["uid"] != r["uid"] or pred["task"] != task:
                    raise ValueError(f"Missing, duplicate or mismatched sample: {sid}")
                for inst in pred["pred_instances"]:
                    qe.residues(inst, r["length"])
                out.write(json.dumps(pred, ensure_ascii=False, allow_nan=False) + "\n")
                count += 1
            if records or not count:
                raise ValueError(f"Extra predictions or empty input for {path}")
        print(f"{path.name}: verified {count} samples", flush=True)


def predict(args):
    import torch

    torch.set_num_threads(1)
    lengths = sequence_index(args.data_dir)
    similarity = Similarity(args.work_dir)
    ref_index = train_regions(args.data_dir, lengths, "referring")
    calibration = calibrate(validation_samples(args, lengths, ref_index, similarity))
    save_json(args.work_dir / "val_grounding_calibration.json", calibration)
    print(f"val n={calibration['n']} E2E-F1={calibration['e2e_f1']:.6f} "
          f"tau={calibration['tau']} max_evalue={calibration['max_evalue']}", flush=True)
    disc_index = train_regions(args.data_dir, lengths, "discovery")
    for split in ("test", "temporal_new"):
        predict_split(args, lengths, split, ref_index, disc_index, similarity, calibration)


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


def main(argv=None):
    common = argparse.ArgumentParser(add_help=False, argument_default=argparse.SUPPRESS)
    common.add_argument("--work-dir", type=Path)
    common.add_argument("--data-dir", type=Path)
    parser = argparse.ArgumentParser(description=__doc__, parents=[common])
    commands = parser.add_subparsers(required=True)

    def command(name, function):
        sub = commands.add_parser(name, parents=[common])
        sub.set_defaults(function=function)
        return sub

    command("build-db", build_db)
    p = command("search", search)
    p.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    p.add_argument("--num-threads", type=positive, default=8)
    p.add_argument("--max-queries", type=positive, help="Temporary timed search, total across splits")
    p.add_argument("--evalue", type=float, default=10.0)
    p.add_argument("--max-target-seqs", type=positive, default=20)
    p.add_argument("--chunk-size", type=positive, default=1000)
    command("prepare-texts", prepare_texts)
    p = command("encode-embeddings", encode_embeddings)
    p.add_argument("--batch-size", type=positive, default=128)
    p.add_argument("--shard-rank", type=int, default=0)
    p.add_argument("--num-shards", type=positive, default=1)
    p.add_argument("--device", help="Default cuda:<shard-rank>")
    p = command("merge-embeddings", merge_embeddings)
    p.add_argument("--num-shards", type=positive, required=True)
    p = command("predict", predict)
    p.add_argument("--strict-top1", action="store_true",
                   help="Discovery: never fall back when rank 1 lacks a train record")
    args = parser.parse_args(argv)
    if not hasattr(args, "work_dir"):
        args.work_dir = ROOT / "eval_results_v2/blastp"
    if not hasattr(args, "data_dir"):
        args.data_dir = ROOT / "data_v2_swissprot/05_tasks"
    if hasattr(args, "evalue") and not (math.isfinite(args.evalue) and args.evalue > 0):
        parser.error("evalue must be finite and positive")
    args.function(args)


if __name__ == "__main__":
    main()
