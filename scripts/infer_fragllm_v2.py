"""Generate one prediction per Swiss-Prot sample, or validate and merge rank outputs."""
import argparse
from dataclasses import dataclass, field
from itertools import islice
import json
import math
from pathlib import Path
import re
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset.swissprot_v2_dataset import (
    DISCOVER, DISCOVER_V3, FT_TYPES, v3_referring_prompt, REF_INSTRUCTIONS, REJECTION, SPECIAL_TOKENS, TASKS, SwissProtV2Collator,
    bind_tokens, bounds, chat_prefix, choose_window, default_data_dir, default_qwen_path,
    encode, fits, grounding_answer, json_lines, local_spans)
from models.esm_feature_store import ESMFeatureStore
from scripts.extract_esm2_3b_features import extract_sequence, window_starts

SEQ, REGION, POSITION, START, END = SPECIAL_TOKENS
# Descriptions can contain comparisons such as "< 5" or "pH > 7".
ENTRY = re.compile(rf"{START}((?:(?!{START}|{END}|{POSITION}).)+?){POSITION}\s*{END}", re.S)
SPLITS = ("val", "test", "temporal_new")


def load_model(args):
    from transformers import AutoTokenizer
    from models.protein_qwen35 import ProteinQwen35ForCausalLM

    root = args.merged_model or args.checkpoint_dir
    dtype = torch.float32 if torch.device(args.device).type == "cpu" else torch.bfloat16
    source = root if (root / "tokenizer.json").exists() else args.base_model_path
    tok = AutoTokenizer.from_pretrained(source, local_files_only=True)
    if args.merged_model:
        # A raw save_pretrained can still contain the two split token tables.
        from safetensors import safe_open
        index = root / "model.safetensors.index.json"
        if index.exists():
            keys = json.loads(index.read_bytes())["weight_map"]
        else:
            with safe_open(root / "model.safetensors", framework="pt") as f:
                keys = f.keys()
        cls = ProteinQwen35ForCausalLM
        if "model.embed_tokens.extra_weight" in keys:
            class SplitTables(ProteinQwen35ForCausalLM):
                def __init__(self, config):
                    super().__init__(config)
                    self.bind_special_tokens(tok)
            cls = SplitTables
        model, info = cls.from_pretrained(root, dtype=dtype, local_files_only=True,
                                          output_loading_info=True)
        if info["missing_keys"] or info["unexpected_keys"]:
            raise ValueError(f"Incomplete merged weights: {info}")
        ids = bind_tokens(tok, model.config.orig_vocab_size)
        if ids != [getattr(model.config, t.strip("<>") + "_id") for t in SPECIAL_TOKENS]:
            raise ValueError("Tokenizer/config special-token mismatch")
    else:
        from scripts.train_fragllm_v2 import restore_trainables
        config = root / "config.json"
        saved = json.loads(config.read_bytes()) if config.exists() else {}
        fields = ("architecture_version", "fragment_adapter_arch", "esm_dim", "adapter_dim", "adapter_dropout",
                  "sam_intermediate", "protein_heads", "ce_loss_weight", "position_loss_weight")
        overrides = {k: saved[k] for k in fields if k in saved}
        model = ProteinQwen35ForCausalLM.from_qwen35_pretrained(
            args.base_model_path, tok, dtype=dtype, **overrides)
        restore_trainables(model, root)
        adapter = (root / "adapter_config.json").exists()
        if adapter != (root / "adapter_model.safetensors").exists():
            raise ValueError(f"Incomplete LoRA adapter in {root}")
        if adapter:
            from peft import PeftModel
            peft_model = PeftModel.from_pretrained(model, root, is_trainable=False, local_files_only=True)
            if getattr(args, "merge_lora", False):
                # Match the standalone exporter. Merging changes bf16 rounding,
                # so retain the original active adapters unless explicitly requested.
                from scripts.merge_lora_v2 import merge_projections
                model = merge_projections(peft_model.eval())
            else:
                model = peft_model.get_base_model()
    if _is_v3(model):
        torch.backends.mha.set_fastpath_enabled(False)
    model.config.use_cache = True
    return model.eval().requires_grad_(False).to(args.device), tok


class Features:
    """Slice the store directly. On a miss, retain only overlapping ESM chunks on CPU."""
    def __init__(self, args):
        self.path, self.device = args.esm_path, args.device
        self.store = None
        if args.feature_store and ((args.feature_store / "index.json").is_file() or not self.path):
            self.store = ESMFeatureStore(args.feature_store)
        self.model = None
        self.chunks = {}

    def get(self, uid, sequence, start, end):
        if self.store is not None and uid in self.store:
            if self.store.records[uid]["length"] != len(sequence):
                raise ValueError(f"Stale ESM record for {uid}")
            return self.store.get(uid, start, end)
        if not self.path:
            raise KeyError(f"{uid} missing from feature store, supply --esm-path")
        if self.model is None:
            from transformers import AutoTokenizer, EsmModel
            self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True)
            self.model = EsmModel.from_pretrained(self.path, add_pooling_layer=False,
                                                  dtype=torch.bfloat16, local_files_only=True)
            self.model.requires_grad_(False).eval().to(self.device)

        # Match extract_sequence's full-protein grid and triangular weights without
        # allocating its [full_length, 2560] float32 accumulator on the GPU.
        width = 2048
        starts = [s for s in window_starts(len(sequence), width) if s < end and s + width > start]
        self.chunks = {k: v for k, v in self.chunks.items() if k[0] == uid and k[1] in starts}
        acc = None
        for left in starts:
            key = uid, left
            if key not in self.chunks:
                chunk = sequence[left:left + width]
                x = extract_sequence(chunk, self.tokenizer, self.model, width).cpu()
                if len(x) != len(chunk) or not torch.isfinite(x).all():
                    raise ValueError(f"Bad ESM features for {uid}")
                self.chunks[key] = x
            x = self.chunks[key]
            if len(starts) == 1:
                return x[start-left:end-left]
            if acc is None:
                acc = torch.zeros(end - start, x.size(1))
                norm = torch.zeros(end - start, 1)
                ramp = torch.arange(width, dtype=torch.float32)
                triangle = .05 + .95 * torch.minimum(ramp, ramp.flip(0)) / (width // 2 - 1)
            weights = triangle.clone()
            if left == 0:
                weights[:width // 2] = 1
            if left + width == len(sequence):
                weights[width // 2:] = 1
            lo, hi = max(left, start), min(left + width, end)
            src, dst = slice(lo - left, hi - left), slice(lo - start, hi - start)
            acc[dst].addcmul_(x[src].float(), weights[src, None])
            norm[dst] += weights[src, None]
        return (acc / norm).bfloat16()


def windows(row, width):
    if row["task"] != "referring":
        for start in window_starts(row["length"], width):
            yield start, None
        return
    if fits(row, width):
        start, _ = choose_window(row, width, train=False)
        yield start, local_spans(row, start)
        return
    # Some evaluation targets themselves exceed the budget. Keep the visible
    # residues, moving to the nearest component if the midpoint is in a long gap.
    a, b = bounds(row)
    center = (a + b) // 2
    start = center - width // 2
    if not any(s < start + width and e > start for s, e in row["spans"]):
        nearest = min((min(max(center, s), e - 1) for s, e in row["spans"]),
                      key=lambda i: abs(i - center))
        start = max(0, min(nearest - width // 2, row["length"] - width))
    yield start, [(max(0, s), min(width, e)) for s, e in local_spans(row, start)
                  if s < width and e > 0]


def prompt_ids(tok, row, width, ref_instruction=0):
    if row["task"] == "referring":
        question = REGION * 4 + "\n" + REF_INSTRUCTIONS[ref_instruction]
    elif row["task"] == "grounding":
        question = row["grounding_query"]
    else:
        question = DISCOVER
    return torch.tensor(chat_prefix(tok, SEQ * width + "\n" + question))


class FirstStep:
    """Read only the first scores during generation. Never change decoding."""
    def __init__(self, tok):
        self.ids = [encode(tok, grounding_answer(n))[0] for n in (0, 1, 2)]
        self.scores = None

    @property
    def score(self):
        """Preserve the original scalar accessor for single-window callers."""
        return self.scores[0] if self.scores and len(self.scores) == 1 else self.scores

    def __call__(self, input_ids, scores):
        if self.scores is None:
            if len(set(self.ids)) == 3:
                probs = scores[:, self.ids].float().softmax(-1)[:, 0].tolist()
                self.scores = [p if math.isfinite(p) else None for p in probs]
            else:
                self.scores = [None] * len(scores)
        return scores


@dataclass
class _Sample:
    row: dict
    sequence: str
    window_count: int | None = None
    outputs: list = field(default_factory=list)


def _is_v3(model):
    return getattr(getattr(model, "config", None), "architecture_version", "v2") == "v3"


def _prepare_window(tok, row, sequence, start, ref, args, v3=False):
    end = min(len(sequence), start + args.max_seq_len)
    if v3 and row["task"] != "grounding":
        user = (v3_referring_prompt(sequence[start:end], ref, REF_INSTRUCTIONS[args.ref_instruction])
                if row["task"] == "referring" else DISCOVER_V3)
        ids = torch.tensor(chat_prefix(tok, SEQ * (end - start) + "\n" + user))
    else:
        ids = prompt_ids(tok, row, end - start, args.ref_instruction)
    return dict(input_ids=ids, prompt_length=len(ids), sequence=sequence[start:end],
                window_start=start, position_ref=ref)


def _generate_batch(model, tok, features, group, args):
    # Only the active batch needs ESM tensors. The sort buffer holds prompts.
    inputs = []
    for sample, window in group:
        start = window["window_start"]
        end = start + len(window["sequence"])
        x = features.get(sample.row["uid"], sample.sequence, start, end)
        inputs.append(dict(window, protein_features=x))
    batch = SwissProtV2Collator(tok, inference=True)(inputs)
    batch = {k: v.to(args.device) if torch.is_tensor(v) else v for k, v in batch.items()}
    first = FirstStep(tok) if group[0][0].row["task"] == "grounding" else None
    out = model.generate_with_grounding(
        tok, **batch, threshold=args.mask_threshold, use_cache=True, do_sample=False,
        max_new_tokens=args.max_new_tokens, logits_processor=[first] if first else [])
    scores = first.scores if first and first.scores is not None else [None] * len(group)
    for (sample, window), text, items, score in zip(
            group, out["generated_texts"], out["per_sample_masks"], scores, strict=True):
        for stop in (tok.eos_token, tok.pad_token):
            if stop:
                text = text.split(stop, 1)[0]
        masks = []
        for item in items[:text.count(POSITION)]:
            p = item["probs"].detach().float().cpu()
            if p.shape != (len(window["sequence"]),) or not ((0 <= p) & (p <= 1)).all():
                raise ValueError(f"Invalid mask probabilities for {sample.row['sample_id']}")
            masks.append(p)
        yield sample, window["window_start"], (text.strip(), masks, score)


def generate_window(model, tok, row, sequence, features, start, ref, args):
    window = _prepare_window(tok, row, sequence, start, ref, args, _is_v3(model))
    group = [(_Sample(row, sequence, 1), window)]
    _, _, result = next(_generate_batch(model, tok, features, group, args))
    return result


def decode_mask(probs, threshold=.5, offset=0, text=""):
    hit = probs >= threshold
    edges = torch.nn.functional.pad(hit.int(), (1, 1)).diff().nonzero().flatten().tolist()
    if not edges:
        return None
    spans = [[offset + a, offset + b] for a, b in zip(edges[::2], edges[1::2])]
    return dict(spans=spans, text=text, score=float(probs[hit].float().mean()))


def discovery_entries(text, masks, start, threshold):
    for match in ENTRY.finditer(text):
        # Count all preceding markers, including incomplete entries and empty masks.
        i = text.count(POSITION, 0, match.start())
        description = match[1].strip()
        if i < len(masks) and description:
            item = decode_mask(masks[i], threshold, start, description)
            if item:
                yield start, item


def deduplicate(entries):
    kept = []
    for start, item in sorted(entries, key=lambda pair: -pair[1]["score"]):
        residues = {i for a, b in item["spans"] for i in range(a, b)}
        if not any(start != other and 2 * len(residues & prev) >= len(residues | prev)
                   for other, prev, _ in kept):
            kept.append((start, residues, item))
    return sorted((item for _, _, item in kept), key=lambda x: x["spans"][0][0])


def fuse_grounding(predictions, length, threshold):
    """Max pooling commutes with thresholding, so store only hits in full coordinates."""
    single = all(len(masks) <= 1 for _, masks in predictions)
    tracks = []
    for start, masks in predictions:
        current = []
        for p in masks:
            indices = (p >= threshold).nonzero().flatten()
            current.append(dict(zip((indices + start).tolist(), p[indices].tolist())))
        # A single region can have disconnected components in distant windows.
        # For multiple regions, match shared residues one-to-one, never by slot order.
        if single:
            matches = {0: 0} if tracks else {}
        else:
            overlaps = [(len(old.keys() & new.keys()), i, j)
                        for i, old in enumerate(tracks) for j, new in enumerate(current)]
            matches = {}
            for count, i, j in sorted(overlaps, reverse=True):
                if count and j not in matches and i not in matches.values():
                    matches[j] = i
        for j, hits in enumerate(current):
            if j not in matches:
                tracks.append(hits)
            else:
                track = tracks[matches[j]]
                for k, p in hits.items():
                    track[k] = max(track.get(k, 0.), p)
    result = []
    for track in tracks:
        probs = torch.full((length,), -1.)
        probs[list(track)] = torch.tensor(list(track.values()))
        result.append(decode_mask(probs, threshold))
    return result


def _aggregate(row, outputs, threshold):
    task = row["task"]
    grounding, discovery, scores = [], [], []
    # Preserve the original overlap matching and tie-breaking order.
    for start, text, masks, score in sorted(outputs, key=lambda output: output[0]):
        if task == "referring":
            instances = [dict(spans=[], text=text, score=1.)]
        elif task == "grounding":
            valid = [] if REJECTION in " ".join(text.split()) else [
                p for p in masks if (p >= threshold).any()]
            if valid:
                grounding.append((start, valid))
            scores.append(float(not valid) if score is None else score)
        else:
            discovery.extend(discovery_entries(text, masks, start, threshold))
    if task == "grounding":
        instances = fuse_grounding(grounding, row["length"], threshold)
    elif task == "discovery":
        instances = deduplicate(discovery)
    # Only Grounding has a rejection template. One positive window suffices.
    return dict(uid=row["uid"], sample_id=row["sample_id"], task=task,
                pred_abstain=task == "grounding" and not instances,
                abstain_score=min(scores, default=0.), pred_instances=instances)


def v3_candidates(outputs, threshold):
    """Greedy NMS in full protein coordinates, including duplicates in the same window."""
    entries = []
    for start, text, masks, _ in outputs:
        entries.extend(discovery_entries(text, masks, start, threshold))
    names = {name.casefold(): name for name in FT_TYPES}
    kept = []
    for start, item in sorted(entries, key=lambda pair: -pair[1]["score"]):
        category = names.get(item["text"].casefold())
        if category is None:
            continue
        coords = {i for a, b in item["spans"] for i in range(a, b)}
        if any(other == category and 100 * len(coords & old) >= 85 * len(coords | old)
               for other, old, _, _ in kept):
            continue
        item["text"] = category
        kept.append((category, coords, start, item))
    return sorted(((start, item) for _, _, start, item in kept), key=lambda pair: pair[1]["spans"][0])


def describe_candidates(model, tok, features, completed, args):
    """Reuse the winning window for each region. Bucket across proteins for Step B."""
    pending, results = [], []
    for sample in completed:
        row = sample.row
        instances = []
        for origin, item in v3_candidates(sample.outputs, args.mask_threshold):
            instances.append(item)
            ref = local_spans(item, origin)
            request = _Sample(dict(uid=row["uid"], sample_id=row["sample_id"], task="referring"),
                              sample.sequence, window_count=1, outputs=[item])
            window = _prepare_window(tok, request.row, sample.sequence, origin, ref, args, True)
            pending.append((request, window))
        sample.outputs.clear()
        results.append(dict(uid=row["uid"], sample_id=row["sample_id"], task="discovery",
                            pred_instances=instances, pred_abstain=False, abstain_score=0.))
    pending.sort(key=lambda pair: pair[1]["prompt_length"])
    size = getattr(args, "batch_size", 1)
    for i in range(0, len(pending), size):
        for request, _, (text, _, _) in _generate_batch(model, tok, features, pending[i:i+size], args):
            # Retain the predicted category on empty generation, never substitute gold text.
            if text:
                request.outputs[0]["text"] = text
    yield from results


def _pending_windows(tok, samples, args, v3=False):
    for row, sequence in samples:
        if len(sequence) != row["length"] or not sequence:
            raise ValueError(f"Sequence length mismatch for {row['uid']}")
        sample = _Sample(row, sequence)
        for count, (start, ref) in enumerate(windows(row, args.max_seq_len), 1):
            # Referring has one crop. Other tasks slide up to the C terminus.
            # Mark the last window before sorting without buffering a long protein.
            if row["task"] == "referring" or start + args.max_seq_len >= len(sequence):
                sample.window_count = count
            yield sample, _prepare_window(tok, row, sequence, start, ref, args, v3)


@torch.inference_mode()
def predict_rows(model, tok, features, samples, args):
    """Stream completed predictions for one task, even when a sample spans buckets."""
    size = getattr(args, "batch_size", 1)
    limit = size * getattr(args, "bucket_mult", 16) if size > 1 else 1
    v3 = _is_v3(model)
    pending = _pending_windows(tok, samples, args, v3)
    while block := list(islice(pending, limit)):
        completed = []
        block.sort(key=lambda pair: pair[1]["prompt_length"])
        for i in range(0, len(block), size):
            group = block[i:i + size]
            for sample, start, result in _generate_batch(model, tok, features, group, args):
                sample.outputs.append((start, *result))
                if len(sample.outputs) == sample.window_count:
                    if v3 and sample.row["task"] == "discovery":
                        completed.append(sample)
                        continue
                    item = _aggregate(sample.row, sample.outputs, args.mask_threshold)
                    sample.outputs.clear()
                    yield item
        if completed:
            yield from describe_candidates(model, tok, features, completed, args)
        block.clear()


def predict(model, tok, features, row, sequence, args):
    return next(predict_rows(model, tok, features, [(row, sequence)], args))


def rows(args, task, split):
    path = args.data_dir / task / f"{split}.jsonl.gz"
    for row in islice(json_lines(path), args.max_samples):
        if row["task"] != task or row["split"] != split:
            raise ValueError(f"Wrong task/split in {path}: {row['sample_id']}")
        yield row


def output_path(args, task, split, rank=None):
    suffix = "" if rank is None or args.num_shards == 1 else f".rank{rank}-of-{args.num_shards}"
    return args.output_dir / f"{task}_{split}{suffix}.jsonl"


def validate(item, task):
    fields = {"uid", "sample_id", "task", "pred_abstain", "abstain_score", "pred_instances"}
    def probability(p):
        return isinstance(p, float) and 0 <= p <= 1
    if (not isinstance(item, dict) or item.keys() != fields or item["task"] != task
            or not all(isinstance(item[k], str) and item[k] for k in ("uid", "sample_id"))
            or type(item["pred_abstain"]) is not bool or not probability(item["abstain_score"])
            or not isinstance(item["pred_instances"], list)):
        raise ValueError("Invalid prediction record")
    instances = item["pred_instances"]
    if (item["pred_abstain"] != (task == "grounding" and not instances)
            or (task != "grounding" and item["abstain_score"] != 0.)
            or (task == "referring" and len(instances) != 1)):
        raise ValueError("Invalid instance count or abstention")
    for inst in instances:
        if (not isinstance(inst, dict) or inst.keys() != {"spans", "score", "text"}
                or not isinstance(inst["text"], str) or not probability(inst["score"])
                or (task == "referring" and inst["score"] != 1.)
                or (task == "grounding" and inst["text"] != "")
                or (task == "discovery" and not inst["text"].strip())
                or not isinstance(inst["spans"], list)
                or bool(inst["spans"]) != (task != "referring")):
            raise ValueError("Invalid prediction instance")
        last = -1
        for span in inst["spans"]:
            if (not isinstance(span, list) or len(span) != 2
                    or not all(type(v) is int for v in span) or not last < span[0] < span[1]):
                raise ValueError(f"Invalid span {span}")
            last = span[1]


def read_output(path, task, resume=False):
    with path.open("rb+" if resume else "rb") as f:
        for number, line in enumerate(iter(f.readline, b""), 1):
            tail = resume and not line.endswith(b"\n")
            try:
                item = json.loads(line)
            except (ValueError, UnicodeError) as exc:
                if tail:  # Interrupted write. Never ignore a malformed complete line.
                    f.truncate(f.tell() - len(line))
                    break
                raise ValueError(f"Corrupt JSON in {path}:{number}") from exc
            validate(item, task)
            if tail:
                f.write(b"\n")
            yield item


def run_shard(args, task, split, sequences, model, tok, features):
    path = output_path(args, task, split, args.shard_rank)
    done = {}
    if args.resume and path.exists():
        for item in read_output(path, task, resume=True):
            sid = item["sample_id"]
            if sid in done:
                raise ValueError(f"Duplicate sample in {path}: {sid}")
            done[sid] = item["uid"]
    count = 0

    def unfinished():
        nonlocal count
        for i, row in enumerate(rows(args, task, split)):
            if i % args.num_shards != args.shard_rank:
                continue
            count += 1
            sid, uid = row["sample_id"], row["uid"]
            if sid in done:
                if done.pop(sid) != uid:
                    raise ValueError(f"UID mismatch for {sid}")
                continue
            yield row, sequences[split, uid]

    with path.open("a" if args.resume else "w", encoding="utf-8") as f:
        for item in predict_rows(model, tok, features, unfinished(), args):
            validate(item, task)
            f.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
    if done:
        raise ValueError(f"{path} contains samples outside the requested shard")
    print(f"{path.name} rows={count}", flush=True)


def merge_shards(args, task, split):
    records = {}
    for rank in range(args.num_shards):
        path = output_path(args, task, split, rank)
        for item in read_output(path, task):
            sid = item["sample_id"]
            if records.setdefault(sid, item) != item:
                raise ValueError(f"Conflicting predictions for {sid}")
    path = output_path(args, task, split)
    tmp = path.with_suffix(".jsonl.partial")
    count = 0
    try:
        with tmp.open("w", encoding="utf-8") as f:
            for row in rows(args, task, split):
                sid = row["sample_id"]
                item = records.pop(sid, None)
                if item is None or item["uid"] != row["uid"]:
                    raise ValueError(f"Missing, duplicate or mismatched sample {sid}")
                if any(b > row["length"] for inst in item["pred_instances"] for a, b in inst["spans"]):
                    raise ValueError(f"Out-of-range span for {sid}")
                f.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
                count += 1
            if records:
                raise ValueError(f"Unexpected samples in shards: {len(records)}")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"merged {path.name} rows={count}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--merged-model", type=Path)
    source.add_argument("--checkpoint-dir", type=Path)
    p.add_argument("--merge-lora", action="store_true", help="merge checkpoint LoRA in memory before inference")
    p.add_argument("--base-model-path", type=Path, default=default_qwen_path())
    p.add_argument("--data-dir", type=Path, default=default_data_dir())
    p.add_argument("--feature-store", type=Path)
    p.add_argument("--esm-path", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    p.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS[1:])
    p.add_argument("--batch-size", type=int, default=1, help="windows per generation call")
    p.add_argument("--bucket-mult", type=int, default=16, help="batches per prompt length sort buffer")
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--ref-instruction", type=int, choices=range(len(REF_INSTRUCTIONS)), default=0)
    p.add_argument("--mask-threshold", type=float, default=.5)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-rank", type=int, default=0)
    p.add_argument("--max-samples", type=int, help="per task/split, before sharding")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--merge-shards", action="store_true")
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args(argv)
    if args.batch_size < 1 or args.bucket_mult < 1:
        p.error("--batch-size and --bucket-mult must be positive integers")
    if not 0 <= args.shard_rank < args.num_shards or not 0 <= args.mask_threshold <= 1:
        p.error("invalid shard rank/count or threshold")
    if args.max_seq_len < 2 or args.max_new_tokens < 1 or (args.max_samples is not None and args.max_samples < 1):
        p.error("invalid length or sample limit")
    if not args.merge_shards and not (args.merged_model or args.checkpoint_dir):
        p.error("provide --merged-model or --checkpoint-dir")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.merge_shards:
        for split in args.splits:
            for task in args.tasks:
                merge_shards(args, task, split)
        return
    features = Features(args)
    model, tok = load_model(args)
    sequences = {(s["split"], s["uid"]): s["sequence"]
                 for s in json_lines(args.data_dir / "sequences.jsonl.gz") if s["split"] in args.splits}
    for split in args.splits:
        for task in args.tasks:
            run_shard(args, task, split, sequences, model, tok, features)


if __name__ == "__main__":
    main()
