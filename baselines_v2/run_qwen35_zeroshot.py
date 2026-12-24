"""Text-only Qwen3.5-9B baseline for Swiss-Prot v2.

Run --benchmark-100 on one GPU before running run_qwen35_zeroshot_4gpu.sh.
For manual inference, run one process per rank, then --merge-shards with
the same --num-shards, task, split, window and generation settings.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
from functools import cache
import gc
import gzip
import json
import os
from pathlib import Path
import re
import signal
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset.swissprot_v2_dataset import (
    bounds, choose_window, default_data_dir, default_qwen_path, fits, json_lines,
)

LIMITS = {"referring": 160, "grounding": 128, "discovery": 512}
SPLITS = ("test", "temporal_new")
BENCHMARK = {"referring": 40, "grounding": 40, "discovery": 20}
NO_THINK = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
FORMAT_FLAGS = ("strict_json_ok", "salvaged_json_ok", "parsed_ok", "think_tag_hits", "empty_outputs")
STOP = False


def inputs(data_dir, task, split):
    """Project onto inference inputs only. No label, family or protein name in prompts."""
    for row in json_lines(data_dir / task / f"{split}.jsonl.gz"):
        if (row["task"], row["split"]) != (task, split):
            raise ValueError(f"Wrong task/split for {row['sample_id']}")
        item = {k: row[k] for k in ("task", "sample_id", "uid", "length")}
        if task == "referring":
            item["spans"] = row["spans"]
        elif task == "grounding":
            item["grounding_query"] = row["grounding_query"]
        yield item


def window(row, width):
    length = row["length"]
    width = min(length, width)
    if row["task"] != "referring":
        return 0, width
    if fits(row, width):
        start, _ = choose_window(row, width, train=False)
    else:
        # Match FragLLM evaluation when the target itself is wider than the window.
        center = sum(bounds(row)) // 2
        start = center - width // 2
        if not any(a < start + width and b > start for a, b in row["spans"]):
            nearest = min((min(max(center, a), b - 1) for a, b in row["spans"]),
                          key=lambda p: abs(p - center))
            start = max(0, min(nearest - width // 2, length - width))
    return start, start + width


def numbered(sequence, offset=0):
    return " ".join(f"{offset + i + 1}:{sequence[i:i+10]}" for i in range(0, len(sequence), 10))


def prompt(row, sequence, width):
    if not sequence or len(sequence) != row["length"]:
        raise ValueError(f"Sequence length mismatch for {row['uid']}")
    start, end = window(row, width)
    header = (f"Protein sequence, residues {start+1}..{end} of {len(sequence)} aa. "
              "Coordinates are 1-based inclusive in the original protein. "
              "Each number marks the first residue of a block.\n"
              f"{numbered(sequence[start:end], start)}\n")
    if row["task"] == "referring":
        marks = []
        for left, right in row["spans"]:
            a, b = max(start, left), min(end, right)
            if a >= b:
                continue
            if b - a <= 5:
                marks.extend(f"{i+1}({sequence[i]})" for i in range(a, b))
            else:
                marks.append(f"{a+1}-{b} ({b-a} aa): {sequence[a:b]}")
        label = "Target residues" if fits(row, width) else "Target residues (visible part only)"
        return (header + f"{label}: {', '.join(marks)}\n"
                "Describe the biochemical role and mechanism of these residues in 1-3 concise "
                "English sentences. Answer directly in plain text without preamble or Markdown.")
    header += "Use only shown coordinates. Write a single residue as [pos, pos] and a continuous region as one [start, end] span. "
    if row["task"] == "grounding":
        return (header + f"Query: {row['grounding_query']}\n"
                "Based on sequence motifs, domains, and biochemical patterns, predict the 1-based inclusive "
                "residue coordinates matching this query. Return only one line of JSON: "
                'if present, {"abstain": false, "instances": [{"spans": [[start, end], ...]}]}; '
                'if absent from this protein, {"abstain": true, "instances": []}.')
    return (header + "Based on sequence motifs, conserved patterns, and domain architecture, predict the main "
            "putative catalytic sites, ligand-binding sites, motifs, and functional domains in N-to-C order, "
            "each with a concise English biochemical description. Return only compact JSON: "
            '{"instances": [{"spans": [[start, end], ...], "text": "..."}]}.')


def chat_prompt(tokenizer, content):
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)
    if not rendered.endswith(NO_THINK):
        raise RuntimeError("Expected the closed Qwen3.5 no-thinking prefix. Refusing to generate.")
    return rendered


def load_tokenizer(path):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    chat_prompt(tok, "Check")
    return tok


def load_model(path):
    if not torch.cuda.is_available():
        raise RuntimeError("Qwen3.5-9B inference requires CUDA")
    # Transformers 5.24 resolves these functions at Qwen module import time.
    # Fail early rather than silently paying for the slow torch fallback.
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
    from models.protein_qwen35 import frozen_text_model

    model = frozen_text_model(path, dtype=torch.bfloat16).to("cuda")
    model.config.use_cache = True
    print("Loaded frozen Qwen3_5ForCausalLM (bf16), FLA and causal_conv1d available", flush=True)
    return model


def generate(model, tok, token_lists, limit):
    padded = tok.pad({"input_ids": token_lists}, padding=True, return_attention_mask=True,
                     return_tensors="pt").to(model.device)
    # The text config terminates on endoftext, the chat tokenizer on im_end.
    stops = list(dict.fromkeys([tok.eos_token_id, model.config.eos_token_id]))
    with torch.inference_mode():
        ids = model.generate(input_ids=padded["input_ids"], attention_mask=padded["attention_mask"],
                             max_new_tokens=limit, do_sample=False, use_cache=True,
                             logits_to_keep=1, pad_token_id=tok.pad_token_id, eos_token_id=stops,
                             temperature=None, top_p=None)
    tails = ids[:, padded["input_ids"].shape[1]:].tolist()
    results = []
    for tokens in tails:
        # Count the actual EOS step once, never the padding of a finished sequence.
        end = next((i for i, t in enumerate(tokens) if t in stops), len(tokens))
        text = tok.decode(tokens[:end], skip_special_tokens=False)
        results.append((text, min(end + 1, len(tokens))))
    return results


def normalize_spans(value, length):
    """Convert inclusive model coordinates once, rejecting bad endpoints without clipping."""
    if not isinstance(value, list):
        value = [value]
    elif len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
        value = [value]
    valid = []
    for span in value:
        if type(span) is int:
            a = b = span
        elif isinstance(span, str):
            match = re.fullmatch(r"\s*([0-9]{1,10})(?:\s*[-–]\s*([0-9]{1,10}))?\s*", span)
            if not match:
                continue
            a, b = int(match[1]), int(match[2] or match[1])
        elif isinstance(span, list) and len(span) == 2 and all(type(n) is int for n in span):
            a, b = span
        else:
            continue
        if 1 <= a <= b <= length:
            valid.append((a - 1, b))
    merged = []
    for a, b in sorted(valid):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def invalid_constant(value):
    raise ValueError(value)


def decode_json(text, discovery):
    """Return (value, strict, salvaged). Never interpret a broken entry's inner array as a root."""
    try:
        return json.loads(text, parse_constant=invalid_constant), True, False
    except (ValueError, RecursionError):
        pass
    decoder = json.JSONDecoder(parse_constant=invalid_constant)
    for match in re.finditer(r"[\[{]", text):
        fragment = text[match.start():]
        try:
            return decoder.raw_decode(fragment)[0], False, True
        except (ValueError, RecursionError):
            pass
        # Only rescue complete, top-level array elements. raw_decode respects
        # escaped quotes and braces in descriptions, unlike a regex on objects.
        array = re.match(r'(?:\{\s*"instances"\s*:\s*)?\[\s*', fragment)
        if discovery and array:
            items, pos = [], array.end()
            while pos < len(fragment) and fragment[pos] == "{":
                try:
                    item, pos = decoder.raw_decode(fragment, pos)
                except (ValueError, RecursionError):
                    break
                if "spans" in item and "text" in item:
                    items.append(item)
                sep = re.match(r"\s*,\s*", fragment[pos:])
                if not sep:
                    break
                pos += sep.end()
            if items:
                return items, False, True
        if re.match(r'(?:\{\s*"|\[\s*[\[{"0-9])', fragment):
            break
    return None, False, False


def parse_output(task, raw, length, new_tokens):
    """Build an evaluator record body and independent per-sample format counters."""
    think = bool(re.search(r"</?think\s*>", raw, re.I))
    text = re.sub(r"<think\s*>.*?(?:</think\s*>|\Z)", "", raw, flags=re.I | re.S)
    text = re.sub(r"^.*?</think\s*>", "", text, flags=re.I | re.S).strip()
    text = re.sub(r"^```(?:json|text|markdown|plaintext)?\s*|\s*```$", "",
                  text, flags=re.I).strip()
    instances = []
    strict = salvaged = False
    if task == "referring":
        instances.append(dict(spans=[], text=text, score=1.0))
        parsed = bool(text)
    else:
        obj, strict, salvaged = decode_json(text, task == "discovery")
        abstain = task == "grounding" and isinstance(obj, dict) and obj.get("abstain") is True
        if isinstance(obj, dict) and "spans" in obj:
            entries = [obj]
        else:
            entries = obj.get("instances") if isinstance(obj, dict) else obj
        parsed = isinstance(entries, list) and not entries and (
            task == "discovery" or abstain or isinstance(obj, list))
        if isinstance(entries, list) and entries and not abstain:
            if task == "grounding" and not any(isinstance(x, dict) for x in entries):
                entries = [{"spans": entries}]
            for item in entries:
                if not isinstance(item, dict):
                    continue
                spans = normalize_spans(item.get("spans"), length)
                desc = item.get("text") if task == "discovery" else ""
                if not spans or not isinstance(desc, str) or (task == "discovery" and not desc.strip()):
                    continue
                # json.loads accepts isolated surrogate escapes that cannot be written to UTF-8 reports.
                if re.search(r"[\ud800-\udfff]", desc):
                    continue
                instances.append(dict(spans=spans, text=desc.strip(), score=1.0))
            instances.sort(key=lambda x: x["spans"])
            parsed = bool(instances)
    reject = task == "grounding" and not instances
    body = dict(pred_instances=instances, pred_abstain=reject, abstain_score=float(reject))
    stats = dict(strict_json_ok=int(strict), salvaged_json_ok=int(salvaged and parsed),
                 parsed_ok=int(parsed), think_tag_hits=int(think),
                 empty_outputs=int(not text), new_tokens=new_tokens)
    return body, stats


def check_stop():
    if STOP:
        raise SystemExit(143)


def encode_inputs(rows, sequences, tok, width):
    encoded = []
    for i in range(0, len(rows), 256):
        check_stop()
        chunk = rows[i:i + 256]
        prompts = [chat_prompt(tok, prompt(r, sequences[r["uid"]], width)) for r in chunk]
        ids = tok(prompts, add_special_tokens=False, return_attention_mask=False)["input_ids"]
        encoded.extend(zip(chunk, ids, strict=True))
    return sorted(encoded, key=lambda pair: len(pair[1]))


def batch_size(ordered, start, cap, budget):
    # Max prompt length is always the last one. A single long prompt runs alone.
    n = 1
    while n < cap and start + n < len(ordered) and (n + 1) * len(ordered[start + n][1]) <= budget:
        n += 1
    return n


def infer_batches(args, task, rows, sequences, tok, model):
    ordered = encode_inputs(rows, sequences, tok, args.max_seq_len)
    start, cap = 0, args.max_batch_size
    limit = args.limits[task]
    while start < len(ordered):
        size = batch_size(ordered, start, cap, args.token_budget)
        retried_single = False
        while True:
            check_stop()
            batch = ordered[start:start + size]
            try:
                results = generate(model, tok, [ids for _, ids in batch], limit)
                break
            except torch.cuda.OutOfMemoryError:
                if retried_single:
                    raise
                retried_single = size == 1
                cap = max(1, size // 2)
                print(f"WARNING CUDA OOM {task} batch={size}, retrying with {cap}", flush=True)
                size = cap
            # Drop the exception traceback (and the failed generate's tensors) first.
            gc.collect()
            torch.cuda.empty_cache()
        records = []
        for (row, _), (text, n) in zip(batch, results, strict=True):
            body, event = parse_output(task, text, min(row["length"], args.max_seq_len), n)
            if event["think_tag_hits"]:
                print(f"WARNING generated <think> tag in {row['sample_id']}", flush=True)
            pred = dict(task=task, uid=row["uid"], sample_id=row["sample_id"], **body)
            records.append((pred, event))
        yield records
        start += size
    check_stop()


def summary(counts):
    n = counts["total"]
    result = {key: counts[key] for key in ("total", *FORMAT_FLAGS, "new_tokens")}
    result["format_compliance_rate"] = counts["parsed_ok"] / n if n else None
    result["avg_new_tokens"] = counts["new_tokens"] / n if n else None
    return result


def line(obj):
    return json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n"


@contextmanager
def atomic_output(path):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_stats(path, obj):
    with atomic_output(path) as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def shard_paths(args, task, split, rank):
    name = f"{task}_{split}.rank{rank}"
    return (args.output_dir / f"{name}.jsonl", args.output_dir / f"format_stats_{name}.json",
            args.output_dir / f"format_stats_{name}.events.jsonl")


def settings(args, task, split, rank):
    return dict(task=task, split=split, rank=rank, num_shards=args.num_shards,
                model=str(args.model_path.resolve()), max_seq_len=args.max_seq_len,
                max_new_tokens=args.limits[task])


def validate(pred, row, width):
    task = row["task"]
    instances = pred["pred_instances"]
    reject = task == "grounding" and not instances
    if (pred.keys() != {"sample_id", "uid", "task", "pred_instances", "pred_abstain", "abstain_score"}
            or pred["task"] != task or pred["uid"] != row["uid"]
            or pred["pred_abstain"] is not reject or type(pred["abstain_score"]) is not float
            or pred["abstain_score"] != float(reject)
            or not isinstance(instances, list) or (task == "referring" and len(instances) != 1)):
        raise ValueError(f"Invalid prediction or UID mismatch for {row['sample_id']}")
    for inst in instances:
        spans, text = inst["spans"], inst["text"]
        if (inst.keys() != {"spans", "text", "score"} or type(inst["score"]) is not float or inst["score"] != 1.0
                or not isinstance(text, str) or (task == "grounding" and text)
                or (task == "discovery" and not text.strip()) or not isinstance(spans, list)
                or bool(spans) != (task != "referring")):
            raise ValueError(f"Invalid instance for {row['sample_id']}")
        prev = -1
        for a, b in spans:
            if type(a) is not int or type(b) is not int or not prev < a < b <= min(width, row["length"]):
                raise ValueError(f"Invalid span for {row['sample_id']}")
            prev = b


def read_rank(args, task, split, rank, rows, repair=False):
    """Replay only committed predictions. Events are flushed before the corresponding batch."""
    path, _, journal = shard_paths(args, task, split, rank)
    records, counts = {}, Counter()
    expected = {r["sample_id"]: r for r in rows}
    if len(expected) != len(rows):
        raise ValueError(f"Duplicate sample_id in frozen {task}/{split}")
    if repair and (not path.exists() or path.stat().st_size == 0):
        return records, counts
    mode = "r+b" if repair else "rb"
    with path.open(mode) as preds, journal.open(mode) as events:
        if json.loads(events.readline()) != settings(args, task, split, rank):
            raise ValueError(f"Incompatible shard settings in {journal}")
        for raw in iter(preds.readline, b""):
            try:
                pred = json.loads(raw)
            except ValueError:
                if repair and not raw.endswith(b"\n"):
                    preds.truncate(preds.tell() - len(raw))
                    break
                raise
            sid = pred["sample_id"]
            if sid not in expected or sid in records:
                raise ValueError(f"Unexpected or duplicate sample in {path}: {sid}")
            validate(pred, expected[sid], args.max_seq_len)
            event = json.loads(events.readline())
            if (event.pop("sample_id") != sid or event.keys() != {*FORMAT_FLAGS, "new_tokens"}
                    or any(type(event[k]) is not int or event[k] not in (0, 1) for k in FORMAT_FLAGS)
                    or type(event["new_tokens"]) is not int
                    or not 0 <= event["new_tokens"] <= args.limits[task]):
                raise ValueError(f"Format event mismatch in {journal}: {sid}")
            counts.update(event)
            counts["total"] += 1
            records[sid] = pred
            if not raw.endswith(b"\n"):
                if not repair:
                    raise ValueError(f"Unterminated line in {path}")
                preds.write(b"\n")
        if repair:
            events.truncate(events.tell())
        elif events.readline() or len(records) != len(rows):
            raise ValueError(f"Incomplete shard or unmatched format events in {path}")
    return records, counts


def run_shard(args, task, split, rows, sequences, runtime):
    rank = args.shard_rank
    path, stats_path, journal = shard_paths(args, task, split, rank)
    if args.resume:
        done, counts = read_rank(args, task, split, rank, rows, repair=True)
    else:
        done, counts = {}, Counter()
    pending = [r for r in rows if r["sample_id"] not in done]
    print(f"{path.name} completed={len(done)}/{len(rows)}", flush=True)
    if pending:
        tok, model = runtime()
        check_stop()
    if not done:
        path.write_bytes(b"")
        journal.write_text(line(settings(args, task, split, rank)), encoding="utf-8")
    if not pending:
        write_stats(stats_path, summary(counts))
        return
    last = time.monotonic()
    try:
        with path.open("a", encoding="utf-8") as out, journal.open("a", encoding="utf-8") as events:
            for batch in infer_batches(args, task, pending, sequences, tok, model):
                for pred, event in batch:
                    events.write(line(dict(sample_id=pred["sample_id"], **event)))
                events.flush()
                for pred, event in batch:
                    out.write(line(pred))
                    counts.update(event)
                    counts["total"] += 1
                out.flush()
                if time.monotonic() - last >= 60:
                    last = time.monotonic()
                    write_stats(stats_path, summary(counts))
                    print(f"{path.name} completed={counts['total']}/{len(rows)} "
                          f"think_tag_hits={counts['think_tag_hits']}", flush=True)
    finally:
        write_stats(stats_path, summary(counts))
    print(f"{path.name} {summary(counts)}", flush=True)


def merge_shards(args):
    overall, report = Counter(), {}
    for task in args.tasks:
        report[task] = {}
        for split in args.splits:
            check_stop()
            rows = list(inputs(args.data_dir, task, split))
            records, counts = {}, Counter()
            for rank in range(args.num_shards):
                part, stats = read_rank(args, task, split, rank, rows[rank::args.num_shards])
                if records.keys() & part.keys():
                    raise ValueError(f"Duplicate sample across {task}/{split} shards")
                records.update(part)
                counts.update(stats)
            if not rows or len(rows) != len(records):
                raise ValueError(f"Incomplete predictions for {task}/{split}")
            path = args.output_dir / f"{task}_{split}.jsonl"
            with atomic_output(path) as f:
                for row in rows:
                    f.write(line(records[row["sample_id"]]))
            overall.update(counts)
            report[task][split] = summary(counts)
            print(f"merged {path.name} {summary(counts)}", flush=True)
    report["overall"] = summary(overall)
    write_stats(args.output_dir / "format_stats.json", report)


def length_sample(rows, n):
    """One deterministic midpoint from each equal-mass length stratum."""
    ordered = sorted(rows, key=lambda r: r["length"])
    if len(ordered) < n:
        raise ValueError(f"Need at least {n} benchmark candidates")
    return [ordered[(2*i + 1) * len(ordered) // (2*n)] for i in range(n)]


def benchmark(args, sequences, tok, model):
    samples, sizes = {}, {}
    for task, n in BENCHMARK.items():
        test = list(inputs(args.data_dir, task, "test"))
        samples[task] = length_sample(test, n)
        with gzip.open(args.data_dir / task / "temporal_new.jsonl.gz", "rb") as f:
            sizes[task] = len(test) + sum(1 for raw in f if raw.strip())
    # Compile prefill and recurrent decode kernels before starting the clock.
    warmup = tok.encode(chat_prompt(tok, "Describe a protein."), add_special_tokens=False)
    generate(model, tok, [warmup, warmup], 2)
    torch.cuda.synchronize()
    gpu_seconds = 0.0
    for task, n in BENCHMARK.items():
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        counts = Counter()
        for batch in infer_batches(args, task, samples[task], sequences, tok, model):
            for _, event in batch:
                counts.update(event)
                counts["total"] += 1
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if counts["total"] != n:
            raise RuntimeError(f"Incomplete benchmark for {task}")
        gpu_seconds += sizes[task] * elapsed / n
        stats = summary(counts)
        stats.update(seconds=elapsed, samples_per_second=n / elapsed, full_samples=sizes[task],
                     peak_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30,
                     strict_json_rate=counts["strict_json_ok"] / n if task != "referring" else None)
        print(f"benchmark {task} {json.dumps(stats)}", flush=True)
    hours = gpu_seconds / 3600
    print(f"Estimated inference only (test + temporal_new, {sum(sizes.values()):,} samples, "
          f"ideal 4xA100 scaling): wall_hours={hours/4:.4f} gpu_hours={hours:.4f} "
          f"<=20_GPU_hours={'YES' if hours <= 20 else 'NO'}", flush=True)
    print("Excludes model load, warmup, file I/O, queue time and evaluation. "
          "Small buckets, task mix and rank imbalance can change actual throughput.", flush=True)


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=default_data_dir())
    p.add_argument("--output-dir", type=Path, default=ROOT / "eval_results_v2/qwen35_zeroshot")
    p.add_argument("--model-path", type=Path, default=default_qwen_path())
    p.add_argument("--tasks", nargs="+", choices=LIMITS, default=list(LIMITS))
    p.add_argument("--splits", nargs="+", choices=(*SPLITS, "val"), default=SPLITS)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-rank", type=int, default=0)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--token-budget", type=int, default=28672, help="Padded prompt tokens per batch")
    p.add_argument("--max-batch-size", type=int, default=32)
    for task, limit in LIMITS.items():
        p.add_argument(f"--max-new-tokens-{task}", type=int, default=limit)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--merge-shards", action="store_true")
    mode.add_argument("--benchmark-100", action="store_true",
                      help="Single-GPU 40/40/20 length-stratified test benchmark, no predictions saved")
    args = p.parse_args(argv)
    args.limits = {task: getattr(args, f"max_new_tokens_{task}") for task in LIMITS}
    if not 0 <= args.shard_rank < args.num_shards:
        p.error("Invalid shard rank/count")
    if min(args.max_seq_len, args.token_budget, args.max_batch_size, *args.limits.values()) < 1:
        p.error("Lengths, token budgets and batch sizes must be positive")
    if args.benchmark_100 and args.num_shards != 1:
        p.error("--benchmark-100 requires a single process")
    return args


def request_stop(signum, frame):
    global STOP
    STOP = True


def main(argv=None):
    args = parse_args(argv)
    if args.merge_shards:
        merge_shards(args)
        return

    @cache
    def runtime():
        # A requeue during merge or evaluation need not reload four 9B models.
        return load_tokenizer(args.model_path), load_model(args.model_path)

    splits = ("test",) if args.benchmark_100 else args.splits
    sequences = {s: {} for s in splits}
    for row in json_lines(args.data_dir / "sequences.jsonl.gz"):
        if row["split"] in sequences:
            sequences[row["split"]][row["uid"]] = row["sequence"]
    if args.benchmark_100:
        benchmark(args, sequences["test"], *runtime())
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split in splits:
        for task in args.tasks:
            check_stop()
            rows = [r for i, r in enumerate(inputs(args.data_dir, task, split))
                    if i % args.num_shards == args.shard_rank]
            run_shard(args, task, split, rows, sequences[split], runtime)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, request_stop)
    main()
