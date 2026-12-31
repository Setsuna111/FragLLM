"""Swiss-Prot train/val only. All intervals are zero-based and half open."""
from collections import Counter
import gzip
import json
import math
import os
from pathlib import Path
import random
import warnings

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, Sampler, WeightedRandomSampler

from models.esm_feature_store import ESMFeatureStore

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = REPO_ROOT


def default_data_dir():
    return Path(os.environ.get("FRAGLLM_DATA_DIR", REPO_ROOT / "data_v2_swissprot/05_tasks"))


def default_pretrained_dir():
    return Path(os.environ.get("FRAGLLM_PRETRAINED_DIR", REPO_ROOT.parent / "pretrained_model"))


def default_qwen_path():
    return Path(os.environ.get("FRAGLLM_QWEN_PATH", default_pretrained_dir() / "Qwen3.5-9B"))


def default_esm_path():
    return Path(os.environ.get("FRAGLLM_ESM_PATH", default_pretrained_dir() / "esm2_t36_3B_UR50D"))


def default_cache_dir():
    return Path(os.environ.get("FRAGLLM_CACHE_DIR", REPO_ROOT.parent / "cache"))


DATA = default_data_dir()
QWEN = default_qwen_path()
ESM = default_esm_path()
TASKS = ("referring", "grounding", "discovery")
SPECIAL_TOKENS = ["<protein_seq>", "<region_feat>", "<frag_position>", "<region_start>", "<region_end>"]
REF_INSTRUCTIONS = (
    "Describe the function of the indicated region.",
    "What does this protein region do?",
    "Explain the role of the marked residues.",
    "Describe the functional role of this site.",
    "What function is associated with the highlighted region?",
    "Explain the function of the selected residues.",
)
DISCOVER = "Identify functional regions and sites in N-to-C order. Describe each, then give its location."
DISCOVER_V3 = ("List all functional regions and sites in N-to-C order. Give only the broad "
               "category name and location marker for each instance.")
FT_TYPES = ("binding site", "active site", "domain", "region of interest", "site",
            "short sequence motif", "repeat", "DNA-binding region", "zinc finger region")
REJECTION = "No such functional region or site is present in this protein."


def bind_tokens(tokenizer, orig_vocab_size):
    # Qwen's embedding table includes unused rows beyond the serialized vocabulary.
    # Fill only the tokenizer ID gap, never resize the model down to len(tokenizer).
    if len(tokenizer) < orig_vocab_size:
        tokenizer.add_tokens([f"<|fragllm_unused_{i}|>" for i in range(len(tokenizer), orig_vocab_size)])
    tokenizer.add_tokens(SPECIAL_TOKENS, special_tokens=True)
    ids = [tokenizer.convert_tokens_to_ids(t) for t in SPECIAL_TOKENS]
    if ids != list(range(orig_vocab_size, orig_vocab_size + 5)) or len(tokenizer) != orig_vocab_size + 5:
        raise ValueError(f"special-token layout mismatch: {ids}, original size {orig_vocab_size}")
    return ids


def json_lines(path):
    with gzip.open(path, "rb") as f:
        for line in f:
            yield json.loads(line)


def task_rows(root, split, task):
    if split not in ("train", "val") or task not in TASKS:
        raise ValueError((split, task))
    for row in json_lines(Path(root) / task / f"{split}.jsonl.gz"):
        if row["split"] != split or row["task"] != task or row.get("is_temporal_new"):
            raise ValueError(row["sample_id"])
        yield row


def targets(row):
    return [row] if row["task"] == "referring" else row["target_instances"]


def bounds(t):
    return t["spans"][0][0], t["spans"][-1][1]


def fits(t, width):
    a, b = bounds(t)
    return b - a <= width


def weight_for(t):
    short = sum(b - a for a, b in t["spans"]) <= 5
    return (2. if short else 1.) * (2. if len(t["spans"]) > 1 else 1.)


class _EpochWeightedSampler(WeightedRandomSampler):
    def set_epoch(self, epoch):
        # Accelerate calls this on every rank, including after resuming a checkpoint.
        if self.generator is not None:
            self.generator.manual_seed(self.seed + epoch)


def _sampling_weights(rows):
    return [max(map(weight_for, targets(r)), default=1.) for r in rows]


_COMPLEX_TYPES = {"domain", "repeat", "short sequence motif", "region of interest", "zinc finger region"}


LIGAND_BANDS = ((5, 4.5), (20, 3.), (100, 2.), (500, 1.4), (math.inf, 1.1))


def norm_ligand_key(row):
    if (row["task"] != "referring" or row.get("split", "train") != "train"
            or row.get("is_temporal_new")):
        return ""
    return (row.get("ligand_id") or row.get("ligand_name") or "").strip().lower()


def ligand_band(count):
    return next(i for i, (limit, _) in enumerate(LIGAND_BANDS) if count <= limit)


def ligand_weight_report(rows, weights):
    freq = Counter(filter(None, map(norm_ligand_key, rows)))
    counts, mass = Counter(), Counter()
    for r, weight in zip(rows, weights, strict=True):
        key = norm_ligand_key(r)
        if key:
            band = ligand_band(freq[key])
            counts[band] += 1
            mass[band] += weight
    total = sum(weights)
    return {label: dict(n=counts[i], multiplier=LIGAND_BANDS[i][1], weight=mass[i],
                        share=mass[i] / total if total else 0.)
            for i, label in enumerate(("1-5", "6-20", "21-100", "101-500", ">500"))}


def compute_sample_weights(rows, *, balanced_sampling=False, task_weights=None, ligand_boost=1.0,
                           hard_neg_boost=1.0, easy_neg_boost=1.0, discovery_complex_boost=1.0,
                           max_weight=0.0, ligand_freq_weighting=False):
    """Return unnormalized per-row weights, or None for the original permutation sampler."""
    task_weights = task_weights or {}
    factors = (*task_weights.values(), ligand_boost, hard_neg_boost, easy_neg_boost, discovery_complex_boost)
    if any(not math.isfinite(x) or x <= 0 for x in factors):
        raise ValueError("task weights and boosts must be finite and positive")
    if not math.isfinite(max_weight) or max_weight < 0:
        raise ValueError("max_weight must be finite and non-negative")
    if not ligand_freq_weighting and max_weight == 0 and all(x == 1 for x in factors):
        return _sampling_weights(rows) if balanced_sampling else None

    freq = Counter(filter(None, map(norm_ligand_key, rows))) if ligand_freq_weighting else None
    weights = []
    for r in rows:
        task = r["task"]
        w = task_weights.get(task, 1.0)
        if task == "referring" and freq is not None:
            key = norm_ligand_key(r)
            if key:
                w *= LIGAND_BANDS[ligand_band(freq[key])][1]
        elif task == "referring" and (r.get("ligand_id") or r.get("ligand_name")):
            w *= ligand_boost
        elif task == "grounding" and not r.get("is_positive", True):
            w *= hard_neg_boost if r.get("negative_type") == "hard_same_family" else easy_neg_boost
        elif task == "discovery":
            items = r.get("target_instances", ())
            if len(items) >= 3 or any(t.get("ft_type") in _COMPLEX_TYPES for t in items):
                w *= discovery_complex_boost
        if balanced_sampling:
            w *= max(map(weight_for, targets(r)), default=1.)
        if max_weight > 0:
            w = min(w, max_weight)
        if not math.isfinite(w) or w <= 0:
            raise ValueError(f"invalid sample weight {w} for {r.get('sample_id', task)}")
        weights.append(w)
    return weights


def _sampler_weights(rows, balanced_sampling, sample_weights):
    if sample_weights is None or len(sample_weights) == 0:
        if not balanced_sampling:
            return None
        sample_weights = _sampling_weights(rows)
    weights = torch.as_tensor(sample_weights, dtype=torch.double, device="cpu")
    if weights.shape != (len(rows),) or not (torch.isfinite(weights) & (weights > 0)).all():
        raise ValueError("expected one finite positive weight per row")
    return weights


def weighted_sampler(rows, generator=None, *, sample_weights=None):
    weights = _sampler_weights(rows, True, sample_weights)
    sampler = _EpochWeightedSampler(weights, len(weights), replacement=True, generator=generator)
    sampler.seed = generator.initial_seed() if generator is not None else torch.initial_seed()
    return sampler


class LengthBucketSampler(Sampler[int]):
    """One global draw per epoch. Accelerate alone distributes its micro-batches."""
    def __init__(self, rows, *, max_seq_len, micro_batch, world, grad_accum,
                 length_bucket_mult, seed, balanced_sampling=False, sample_weights=None):
        if length_bucket_mult <= 0:
            raise ValueError("length_bucket_mult must be positive for bucketing")
        self.lengths = [min(max_seq_len, r["length"]) for r in rows]
        self.weights = _sampler_weights(rows, balanced_sampling, sample_weights)
        self.step_batch = micro_batch * world
        self.mega_size = self.step_batch * grad_accum * length_bucket_mult
        self.seed, self.epoch = seed, 0

    def __len__(self):
        return len(self.lengths)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        rng = torch.Generator().manual_seed(self.seed + self.epoch)
        if self.weights is None:
            draw = torch.randperm(len(self), generator=rng).tolist()
        else:
            draw = torch.multinomial(self.weights, len(self), replacement=True, generator=rng).tolist()

        groups = []
        for start in range(0, len(draw), self.mega_size):
            block = sorted(draw[start:start + self.mega_size], key=self.lengths.__getitem__)
            groups.extend(block[i:i + self.step_batch] for i in range(0, len(block), self.step_batch))
        # Only the last block can have a short group. Shuffling it into the
        # middle would shift all subsequent rank boundaries.
        tail = groups.pop() if len(draw) % self.step_batch else []
        random.Random(self.seed + self.epoch * 100003 + 7).shuffle(groups)
        for group in groups:
            yield from group
        yield from tail


class ExactBatchSampler:
    """Global stream of micro-batches. Shard once, without Accelerate tail padding.

    Equal numbers of iterations on every rank. When the tail has fewer rows
    than ranks, redistribute the last two steps instead of replaying examples.
    Sampling with replacement can of course draw the same row more than once.
    """
    batch_size = None  # dynamic batch lengths in Accelerate BatchSamplerShard
    drop_last = False

    def __init__(self, sampler, world, micro_batch):
        self.sampler, self.world, self.micro = sampler, world, micro_batch
        self.steps = math.ceil(len(sampler) / (world * micro_batch))
        if len(sampler) < self.steps * world:
            raise ValueError("too few rows for nonempty equal-step DDP without padding")

    def __len__(self):
        return self.steps * self.world

    def __iter__(self):
        draw = list(self.sampler)
        if len(draw) != len(self.sampler):
            raise ValueError("unexpected sampler length")
        start = 0
        for step in range(self.steps):
            reserve = self.world * (self.steps - step - 1)
            end = min(start + self.world * self.micro, len(draw) - reserve)
            for rank in range(self.world):
                yield draw[start + rank:end:self.world]
            start = end
        assert start == len(draw)


def choose_window(row, width, train, rng=random):
    length = row["length"]
    width = min(length, width)
    limit = length - width
    items = sorted((t for t in targets(row) if fits(t, width)), key=bounds)
    if not items:
        if targets(row) or row.get("is_positive"):
            raise ValueError("no complete target fits")
        return (rng.randint(0, limit) if train else limit // 2), []
    if not limit:
        return 0, items
    if row["task"] == "grounding":
        # A target fits for starts in [end-width, start]. A maximal overlap
        # occurs at a left endpoint; prefer a centered crop among ties.
        candidates = {max(0, bounds(t)[1] - width) for t in items}
        def covered(start):
            return [t for t in items if start <= bounds(t)[0] and bounds(t)[1] <= start + width]
        group = max((covered(x) for x in sorted(candidates)), key=len)
        lo = max(0, max(bounds(t)[1] for t in group) - width)
        hi = min(limit, min(bounds(t)[0] for t in group))
        start = rng.randint(lo, hi) if train else (lo + hi) // 2
    else:
        a, b = bounds(rng.choice(items) if train else items[0])
        lo, hi = max(0, b - width), min(a, limit)
        start = rng.randint(lo, hi) if train else (lo if row["task"] == "discovery" else (lo + hi) // 2)
    return start, [t for t in items if start <= bounds(t)[0] and bounds(t)[1] <= start + width]


def local_spans(t, offset):
    return [(a - offset, b - offset) for a, b in t["spans"]]


def jitter(spans, length):
    a, b = spans[0]
    if len(spans) != 1 or b - a < 20:
        return spans
    d = min(5, (b - a) // 20)
    return [(max(0, a + random.randint(-d, d)), min(length, b + random.randint(-d, d)))]


def mask_for(spans, width):
    mask = torch.zeros(width, dtype=torch.bool)
    for a, b in spans:
        if not 0 <= a < b <= width:
            raise ValueError((a, b, width))
        mask[a:b] = True
    return mask


def format_v3_region_hint(seq_window: str, spans: list[list[int]]) -> str:
    coords = set()
    for s, e in spans:
        if not 0 <= s < e <= len(seq_window):
            raise ValueError((s, e, len(seq_window)))
        coords.update(range(s, e))
    if not coords:
        raise ValueError("empty target region")
    indices = sorted(coords)
    n, start, end = len(indices), indices[0], indices[-1] + 1
    multiple = len(spans) > 1
    location = str(start + 1) if n == 1 else f"{start+1}-{end}"
    if n > 20:
        suffix = ", discontinuous" if multiple else ""
        return f"Target region ({n} aa, {location}{suffix})."
    if multiple:
        sites = ", ".join(f"{seq_window[i]}{i+1}" for i in indices)
        return f"Target region ({n} aa, discontinuous): {sites}."
    return f"Target region ({n} aa, {location}): {seq_window[start:end]}."


def v3_referring_prompt(sequence, spans, instruction):
    return "<region_feat>" + format_v3_region_hint(sequence, spans) + "\n" + instruction


def chat_prefix(tokenizer, user):
    return tokenizer.apply_chat_template([{"role": "user", "content": user}],
                                         add_generation_prompt=True, enable_thinking=False,
                                         tokenize=True, return_dict=True)["input_ids"]


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def grounding_answer(count):
    if not count:
        return REJECTION
    if count == 1:
        return "The corresponding functional region is located at <frag_position>."
    return f"There are {count} matching functional regions: " + ", ".join(
        f"region {i+1} at <frag_position>" for i in range(count)) + "."


def discovery_entry(index, description):
    return f"{index}. <region_start>{description} <frag_position><region_end>"


def compact(row):
    keys = ("task", "uid", "length", "sample_id", "split", "grounding_query",
            "is_positive", "instance_id", "spans", "referring_description", "ft_type",
            "negative_type", "ligand_id", "ligand_name")
    record = {k: row[k] for k in keys if k in row}
    if "target_instances" in row:
        record["target_instances"] = [compact(t) for t in row["target_instances"]]
    return record


class SwissProtV2Dataset(Dataset):
    def __init__(self, tokenizer, split="train", data_dir=None, feature_store=None,
                 tasks=TASKS, max_seq_len=2048, max_discovery_targets=0,
                 max_answer_tokens=1024, max_samples=None, rows=None, sequences=None,
                 dataset_version="v2"):
        if dataset_version not in ("v2", "v3") or max_discovery_targets < 0:
            raise ValueError((dataset_version, max_discovery_targets))
        self.dataset_version = dataset_version
        max_discovery_targets = max_discovery_targets or (64 if dataset_version == "v3" else 20)
        if split not in ("train", "val"):
            raise ValueError(split)
        if data_dir is None:
            data_dir = default_data_dir()
        self.tokenizer, self.split, self.width = tokenizer, split, max_seq_len
        self.max_targets, self.answer_budget = max_discovery_targets, max_answer_tokens
        self.store = ESMFeatureStore(feature_store) if isinstance(feature_store, (str, Path)) else feature_store
        self.rows, self.skipped = [], 0
        if rows is None:
            rows = (r for task in tasks for r in task_rows(data_dir, split, task))
        for r in rows:
            if r["split"] != split or r["task"] not in TASKS:
                raise ValueError("wrong split or task")
            if targets(r) and not any(fits(t, self.width) for t in targets(r)):
                self.skipped += 1
                continue
            self.rows.append(compact(r))
            if max_samples and len(self.rows) >= max_samples:
                break
        if self.skipped:
            warnings.warn(f"{split}: skipped {self.skipped} examples without a complete target <= {self.width}")
        if sequences is None:
            wanted = {r["uid"] for r in self.rows}
            sequences = {}
            for seq in json_lines(Path(data_dir) / "sequences.jsonl.gz"):
                if seq["split"] == split and not seq.get("is_temporal_new") and seq["uid"] in wanted:
                    sequences[seq["uid"]] = seq["sequence"]
                    if len(sequences) == len(wanted):
                        break
        self.sequences = sequences

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        train = self.split == "train"
        uid, task = r["uid"], r["task"]
        start, items = choose_window(r, self.width, train)
        sequence = self.sequences[uid]
        if len(sequence) != r["length"]:
            raise ValueError(uid)
        sequence = sequence[start:start + self.width]
        width = len(sequence)
        user = "<protein_seq>" * width + "\n"
        ref = None
        tok = self.tokenizer
        if task == "referring":
            ref = local_spans(items[0], start)
            if train:
                ref = jitter(ref, width)
            instruction = random.choice(REF_INSTRUCTIONS) if train else REF_INSTRUCTIONS[0]
            if self.dataset_version == "v3":
                user += v3_referring_prompt(sequence, ref, instruction)
            else:
                user += "<region_feat>" * 4 + "\n" + instruction
            answer = r["referring_description"]
            items = []
        elif task == "grounding":
            user += r["grounding_query"]
            if bool(items) != r["is_positive"]:
                raise ValueError("positive/negative mismatch")
            answer = grounding_answer(len(items))
        else:
            v3 = self.dataset_version == "v3"
            user += DISCOVER_V3 if v3 else DISCOVER
            lines = []
            for j, t in enumerate(items[:self.max_targets], 1):
                entry = discovery_entry(j, t["ft_type" if v3 else "referring_description"])
                if len(encode(tok, "\n".join(lines + [entry]))) + 1 > self.answer_budget:
                    break
                lines.append(entry)
            if not lines:
                raise ValueError(f"{uid}: no complete Discovery entry fits the answer budget")
            items = items[:len(lines)]
            answer = "\n".join(lines)
        masks = [mask_for(local_spans(t, start), width) for t in items]
        prompt = chat_prefix(tok, user)
        reply = encode(tok, answer) + [tok.eos_token_id]
        assert reply.count(tok.convert_tokens_to_ids("<frag_position>")) == len(masks)
        result = dict(uid=uid, sample_id=r["sample_id"], task=task, sequence=sequence,
                      window_start=start, position_ref=ref, target_masks=masks,
                      instance_ids=[t["instance_id"] for t in items], answer=answer,
                      input_ids=torch.tensor(prompt + reply), prompt_length=len(prompt),
                      labels=torch.tensor([-100] * len(prompt) + reply))
        if self.dataset_version == "v3":
            result["match_groups"] = [t["ft_type"] if task == "discovery" else "grounding" for t in items]
        if self.store is not None:
            if self.store.records[uid]["length"] != r["length"]:
                raise ValueError(f"stale ESM record {uid}")
            result["protein_features"] = self.store.get(uid, start, start + width)
        return result


class SwissProtV2Collator:
    def __init__(self, tokenizer, online_encoder=None, inference=False):
        self.pad = tokenizer.pad_token_id
        self.encoder, self.inference = online_encoder, inference

    def __call__(self, batch):
        if not batch:
            raise ValueError("empty Swiss-Prot batch")
        cached = "protein_features" in batch[0]
        if any(("protein_features" in r) != cached for r in batch):
            raise ValueError("inconsistent protein_features: expected cached features for all or none")
        lengths = torch.tensor([len(r["sequence"]) for r in batch])
        ids = [r["input_ids"][:r["prompt_length"]] if self.inference else r["input_ids"] for r in batch]
        side = "left" if self.inference else "right"
        def pad(rows, value):
            return pad_sequence(rows, batch_first=True, padding_value=value, padding_side=side)
        out = dict(input_ids=pad(ids, self.pad),
                   attention_mask=pad([torch.ones_like(i) for i in ids], 0),
                   protein_attention_mask=torch.arange(int(lengths.max())) < lengths[:, None],
                   position_refs=[r["position_ref"] for r in batch],
                   window_start=torch.tensor([r["window_start"] for r in batch]))
        if not self.inference:
            out["labels"] = pad([r["labels"] for r in batch], -100)
            out["target_masks"] = [r["target_masks"] for r in batch]
            if "match_groups" in batch[0]:
                out["match_groups"] = [r["match_groups"] for r in batch]
        if cached or self.encoder is not None:
            xs = [r["protein_features"] if cached else self.encoder(r["sequence"]) for r in batch]
            if any(x.ndim != 2 or x.shape[1] != xs[0].shape[1] or x.dtype != xs[0].dtype for x in xs):
                raise ValueError("expected [L,D] features with matching width and dtype")
            if [len(x) for x in xs] != lengths.tolist():
                raise ValueError("ESM features must contain exactly one row per residue")
            out["protein_features"] = pad_sequence(xs, batch_first=True)
        else:
            out["sequences"] = [r["sequence"] for r in batch]
        return out
