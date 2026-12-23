"""Read-only Stage 1 audit and paired interventions on Swiss-Prot val."""
import argparse
from collections import Counter, defaultdict
import time
from copy import copy
from itertools import groupby, zip_longest
import json
import math
import os
from pathlib import Path
import random
import re
from statistics import fmean, median
import sys
import tempfile

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset.swissprot_v2_dataset import (
    REJECTION, SPECIAL_TOKENS, TASKS, SwissProtV2Collator, SwissProtV2Dataset,
    choose_window, default_data_dir, default_qwen_path, task_rows, targets)
from models.protein_qwen35 import ProteinQwen35ForCausalLM
from scripts.train_fragllm_v2 import restore_trainables
from scripts.train_stage0_proteinsam_v2 import GROUPS

OVERALL, SHORT, DISC, LONG = GROUPS
REF, POS, HARD, EASY, DIS = ("Referring", "Grounding+", "hard_same_family",
                             "easy_cross_family", "Discovery")
TIERS = ("low_le30", "mid_30_50", "high_gt50")
CONDITIONS = ("real", "wrong_protein")
QUOTAS = {
    REF: {SHORT: 100, DISC: 100, LONG: 100, "other": 100},
    POS: {SHORT: 120, DISC: 120, LONG: 80, "other": 80},
    HARD: {HARD: 200}, EASY: {EASY: 200},
    DIS: {SHORT: 75, DISC: 75, LONG: 75, "multi": 75},
}
GENERATION = {REF: (96, [SHORT, DISC, LONG, "other"]), POS: (64, [SHORT, DISC, LONG, "multi"]),
              HARD: (48, [HARD] * 2), EASY: (48, [EASY] * 2), DIS: (256, [1, 2, 3, 5])}


def mean(values):
    values = [v for v in values if v is not None]
    return fmean(values) if values else None


# Trainer's progress callback prints a Python dict of quoted, rounded floats,
# usually without 'step'. Never eval a training log.
LOG_FIELD = re.compile(r"""['"](global_step|step|loss|ce_loss|position_loss|grad_norm)['"]\s*:\s*['"]?([^,'"}\s]+)""")
LOG_KEYS = ("loss", "ce_loss", "position_loss", "grad_norm")


def training_curve(path):
    summary = path.parent / "stage1_summary.json"
    total = json.loads(summary.read_bytes())["global_step"] if summary.exists() else None
    entries, sources = {}, Counter()
    progress = last = 0
    with path.open(errors="replace") as stream:
        for line in stream:  # universal newlines also split tqdm carriage returns
            for step, end in re.findall(r"\|\s*(\d+)/(\d+)\s*\[", line):
                if total and int(end) == total:
                    progress = int(step)
            if "loss" not in line:
                continue
            for block in re.findall(r"\{[^{}]*\}", line):
                fields = dict(LOG_FIELD.findall(block))
                if "loss" not in fields:
                    continue
                if not all(k in fields for k in LOG_KEYS):
                    raise ValueError(f"Incomplete training record: {block[:200]}")
                explicit = fields.get("step", fields.get("global_step"))
                if explicit is not None:
                    step, source = int(explicit), "explicit"
                elif progress > 0 and progress % 10 == 0 and progress != last:
                    step, source = progress, "progress"
                else:
                    step, source = last + 10, "interval"
                last, progress = step, 0
                sources[source] += 1
                numbers = {k: float(fields[k]) for k in LOG_KEYS}
                bad = [k for k, v in numbers.items() if not math.isfinite(v)]
                entries[step] = dict(step=step, nonfinite=bad,
                                     **{k: None if k in bad else v for k, v in numbers.items()})
    if not entries:
        raise ValueError(f"No Stage 1 training records in {path}")
    records = [entries[s] for s in sorted(entries)]
    bins = []
    for index, group in groupby(records, lambda x: (x["step"] - 1) // 1000):
        rows = list(group)
        losses = [r["loss"] for r in rows if r["loss"] is not None]
        center = median(losses) if losses else None
        spikes = [r["step"] for r in rows if r["nonfinite"] or
                  (r["step"] > 500 and r["loss"] > 2.5 * center)]
        bins.append(dict(start=index * 1000 + 1, end=(index + 1) * 1000, n=len(rows),
                         **{k: mean(r[k] for r in rows) for k in LOG_KEYS[:3]},
                         max_grad_norm=max((r["grad_norm"] for r in rows if r["grad_norm"] is not None),
                                           default=None),
                         median_loss=center, spikes=len(spikes), spike_steps=spikes,
                         nonfinite=sum(bool(r["nonfinite"]) for r in rows)))
    return dict(records=records, bins=bins, global_step=total, step_sources=dict(sources),
                duplicate_steps=sum(sources.values()) - len(entries),
                missing_steps=sorted(set(range(10, (total or max(entries)) + 1, 10)) - entries.keys()))


def sam_group(key):
    if key.startswith("esm_norm."):
        return "input_norm"
    if key.startswith("decoder.layers."):
        return "two_way"
    if key == "decoder.bg_token":
        return "bg_token"
    if key.startswith("decoder."):
        return "mask_head"
    return key.split(".")[0]


def drift(parts):
    base = math.sqrt(math.fsum(p["base_sq"] for p in parts))
    change = math.sqrt(math.fsum(p["diff_sq"] for p in parts))
    return dict(base_l2=base, delta_l2=change, relative_l2=change / base if base else None,
                max_abs=max(p["max_abs"] for p in parts))


def magnitude(parts):
    return dict(l2=math.sqrt(math.fsum(p["l2"] ** 2 for p in parts)),
                nonzero_fraction=sum(p["nonzero"] for p in parts) / sum(p["size"] for p in parts))


@torch.no_grad()
def audit_weights(model, stage0, stage1):
    """Audit raw CPU checkpoints, before inference casts can round small updates away."""
    old = torch.load(stage0, map_location="cpu", weights_only=True)["model_state_dict"]
    state = torch.load(stage1 / "non_lora_trainables.pt", map_location="cpu", weights_only=True)
    sam, layers, fragment, tables = {}, {}, {}, {}
    groups, modules = defaultdict(list), defaultdict(list)
    if set(old) != {k.removeprefix("protein_sam.") for k in state if k.startswith("protein_sam.")}:
        raise ValueError("Stage 0/1 SAM keys disagree")
    for key, tensor in state.items():
        section, name = key.split(".", 1)
        x = tensor.float()
        if section == "protein_sam":
            base = old[name].float()
            if base.shape != x.shape:
                raise ValueError(key)
            delta = x - base
            part = dict(base_sq=base.square().sum(dtype=torch.float64).item(),
                        diff_sq=delta.square().sum(dtype=torch.float64).item(),
                        max_abs=delta.abs().max().item())
            sam[name] = drift([part])
            groups[sam_group(name)].append(part)
            groups[OVERALL].append(part)
        elif section == "modality_adapter":
            layers[name] = dict(l2=x.norm().item(), std=x.std(unbiased=False).item())
        elif section == "fragment_adapter":
            # The two score biases alone have an explicit zero initialization.
            zero = name.endswith(("position_score_bias.weight", "direction_score_bias.weight"))
            part = dict(l2=x.norm().item(), size=x.numel(), nonzero=x.count_nonzero().item(),
                        zero_initialized=zero)
            part["nonzero_fraction"] = part["nonzero"] / part["size"]
            fragment[name] = part
            modules[name.split(".")[0]].append(part)
    for name, table in (("embed_tokens", model.model.embed_tokens), ("lm_head", model.lm_head)):
        base = table.base_weight
        assert len(base) == model.config.orig_vocab_size
        avg = sum(chunk.float().norm(dim=1).double().sum().item()
                  for chunk in base.split(4096)) / len(base)
        norms = state[name + ".new_rows"].float().norm(dim=1).tolist()
        tables[name] = dict(original_rows=len(base), original_mean_l2=avg,
                            new_rows={t: dict(l2=n, ratio=n / avg if avg else None)
                                      for t, n in zip(SPECIAL_TOKENS, norms, strict=True)})
    return dict(protein_sam={k: drift(v) for k, v in groups.items()}, sam_parameters=sam,
                pos_scale=[old["pos_scale"].item(), state["protein_sam.pos_scale"].item()],
                modality_adapter=layers, fragment_adapter={k: magnitude(v) for k, v in modules.items()},
                fragment_parameters=fragment, token_tables=tables)


def validation_data(tok, data_dir, store, width, split="val"):
    assert split == "val"
    metadata, lengths = {}, {}

    def rows():
        for task in TASKS:
            for row in task_rows(data_dir, "val", task):
                assert row["split"] == "val" and not row.get("is_temporal_new")
                tier = row["homology_tier"]
                if tier not in TIERS or row["sample_id"] in metadata:
                    raise ValueError(row["sample_id"])
                metadata[row["sample_id"]] = (tier, row.get("negative_type"))
                if lengths.setdefault(row["uid"], row["length"]) != row["length"]:
                    raise ValueError(row["uid"])
                yield row

    # Cached mode uses only len(sequence) and window slices. Supply the actual
    # residue indices to avoid opening the combined sequence file at all.
    sequences = {}
    ds = SwissProtV2Dataset(tok, "val", data_dir, store, max_seq_len=width,
                            rows=rows(), sequences=sequences)
    sequences.update({uid: range(n) for uid, n in lengths.items()})
    for r in ds.rows:  # compact() drops both fields
        r["homology_tier"], r["negative_type"] = metadata[r["sample_id"]]
    return ds


def target_groups(target, n=None):
    spans = target["spans"]
    if n is None:
        n = sum(b - a for a, b in spans)
    flags = (True, 1 <= n <= 5, len(spans) > 1, n >= 100 and target["ft_type"] == "domain")
    return [k for k, include in zip(GROUPS, flags) if include]


def pools_for(ds):
    assert ds.split == "val"
    pools = defaultdict(list)
    for i, row in enumerate(ds.rows):
        assert row["split"] == "val" and not row.get("is_temporal_new")
        if row["task"] == "grounding" and not row["is_positive"]:
            task = row["negative_type"]
            if task not in (HARD, EASY):
                raise ValueError(task)
            pools[task, task].append(i)
            continue
        task = {"referring": REF, "grounding": POS, "discovery": DIS}[row["task"]]
        _, visible = choose_window(row, ds.width, train=False)
        # Discovery may truncate a suffix for the answer budget. Its first
        # target is always retained. Metrics later include ALL retained targets.
        items = visible[:1] if task == DIS else visible
        groups = {g for t in items for g in target_groups(t)}
        group = next((g for g in (DISC, SHORT, LONG) if g in groups), "other")
        pools[task, group].append(i)
        if task == POS and len(visible) >= 2:
            pools[task, "multi"].append(i)
        if task == DIS:
            n = len(visible)
            pools[task, n].append(i)
            if n >= 2:
                pools[task, "multi"].append(i)
    return pools


def sample_plan(ds, rng, quotas=QUOTAS, generation=GENERATION):
    # Reuse the dataset's exact cropping and answer budget without reading
    # any cached embeddings during selection.
    ds = copy(ds)
    ds.store = None
    pools = pools_for(ds)
    selected, seen = [], set()
    for task, counts in quotas.items():
        for group, n in counts.items():
            choices = [i for i in pools[task, group] if i not in seen]
            rng.shuffle(choices)
            if task == DIS and group == "multi":
                # Balance 2, 3-5 and >=6 targets; use the actual retained count.
                buckets = [[], [], []]
                for i in choices:
                    size = len(ds[i]["target_masks"])
                    if size >= 2:
                        buckets[int(size > 2) + int(size > 5)].append(i)
                    if min(map(len, buckets)) * 3 >= n:
                        break
                choices = [i for triple in zip_longest(*buckets) for i in triple if i is not None]
            if len(choices) < n:
                raise ValueError(f"{task}/{group}: only {len(choices)} eligible for {n}")
            selected.extend((task, group, i) for i in choices[:n])
            seen.update(choices[:n])
    # Draw independently of teacher-forced outcomes. Prefer distinct proteins.
    samples, used, uids = [], set(), set()
    for task, (limit, groups) in generation.items():
        for group in groups:
            choices = [i for i in pools[task, group] if i not in used]
            rng.shuffle(choices)
            choices.sort(key=lambda i: ds.rows[i]["uid"] in uids)
            for i in choices:
                if task == DIS and len(ds[i]["target_masks"]) != group:
                    continue
                samples.append((task, group, i, limit))
                used.add(i)
                uids.add(ds.rows[i]["uid"])
                break
            else:
                raise ValueError(f"missing generation sample for {task}/{group}")
    selected.sort(key=lambda p: (p[0], min(ds.width, ds.rows[p[2]]["length"])))
    return selected, samples


def wrong_protein(store, lengths, uid, width, rng):
    """lengths is built exclusively from approved val UIDs, never store.records."""
    others = [u for u in lengths if u != uid]
    if not others:
        raise ValueError("need another val protein")
    eligible = [u for u in others if lengths[u] >= width]
    donor = rng.choice(eligible) if eligible else max(others, key=lengths.get)
    n = lengths[donor]
    assert donor != uid and store.records[donor]["length"] == n > 0
    start = max(0, (n - width) // 2)
    x = store.get(donor, start, min(start + width, n))
    if n < width:
        x = x.repeat((width + n - 1) // n, 1)[:width]
    assert len(x) == width
    return x, dict(uid=donor, length=n, start=start, tiled=n < width)


def shifted_ref(spans, length, rng):
    """Try rigid translation, then fit entire segments into free intervals."""
    spans = sorted((a, b) for a, b in spans)
    sizes = [b - a for a, b in spans]
    if 2 * sum(sizes) > length:
        return None
    offsets = list(range(-spans[0][0], length - spans[-1][1] + 1))
    rng.shuffle(offsets)
    for d in offsets:
        if all(b + d <= c or a + d >= e for a, b in spans for c, e in spans):
            return [(a + d, b + d) for a, b in spans]
    # Pack large segments first. Equal-capacity gaps are interchangeable.
    gaps = [(a, b) for a, b in zip([0] + [b for _, b in spans], [a for a, _ in spans] + [length])
            if b > a]
    sizes.sort(reverse=True)
    rng.shuffle(gaps)

    def pack(index):
        if index == len(sizes):
            return []
        size = sizes[index]
        tried = set()
        for j, (a, b) in enumerate(gaps):
            if b - a < size or b - a in tried:
                continue
            tried.add(b - a)
            gaps[j] = (a + size, b)
            rest = pack(index + 1)
            if rest is not None:
                return [(a, a + size)] + rest
            gaps[j] = (a, b)
        return None

    result = pack(0)
    return sorted(result) if result else None


@torch.no_grad()
def diagnostic_forward(model, batch):
    """Same causal shift and SAM prompts as ProteinQwen35ForCausalLM.forward."""
    features, valid = batch["protein_features"], batch["protein_attention_mask"]
    x = model.multimodal_embeddings(batch["input_ids"], features, valid, batch["position_refs"])
    hidden = model.model(inputs_embeds=x, attention_mask=batch["attention_mask"],
                         position_ids=batch.get("position_ids"), use_cache=False,
                         return_dict=True).last_hidden_state
    y, h = batch["labels"][:, 1:], hidden[:, :-1]
    supervised = y != -100
    labels = y[supervised]
    counts = supervised.sum(1)
    lengths = counts.tolist()
    if min(lengths) == 0:
        raise ValueError("empty reply")
    logits = model.lm_head(h[supervised])
    first = counts.cumsum(0) - counts
    first_logits = logits[first].float()
    # CrossEntropyLoss = log_softmax + NLLLoss. Share the expensive vocabulary
    # projection and normalization, preserving the native batch reduction.
    log_probs = F.log_softmax(logits.float(), dim=-1)
    del logits
    losses = F.nll_loss(log_probs, labels, reduction="none")
    result = dict(ce_loss=F.nll_loss(log_probs, labels),
                  sample_ce=torch.stack([v.mean() for v in losses.split(lengths)]),
                  first_logits=first_logits, first_labels=labels[first])
    del log_probs
    which = y == model.config.frag_position_id
    masks = batch["target_masks"]
    assert which.sum(1).tolist() == [len(t) for t in masks], "frag_position/target mismatch"
    rows = which.nonzero()[:, 0]
    if len(rows):
        truth = []
        for n, ts in zip(valid.sum(1).tolist(), masks):
            for t in ts:
                assert len(t) == n
                truth.append(F.pad(t, (0, valid.size(1) - n)))
        truth = torch.stack(truth).to(x.device)
        out = model.protein_sam(features[rows], valid[rows], h[which], truth)
        result.update(position_loss=out["loss"], mask_probs=out["mask_probs"],
                      valid=valid[rows].bool(), truth=truth.bool(), rows=rows)
    else:
        dummy = model.protein_sam(features[:1, :1], valid[:1, :1], hidden[:1, 0])
        result.update(position_loss=dummy["mask_logits"].float().sum() * 0.,
                      mask_probs=features.new_empty((0, valid.size(1))), rows=rows)
    return result


def answer_ids(tok):
    ids = tuple(tok.encode(w, add_special_tokens=False)[0] for w in ("No", "The", "There"))
    if len(set(ids)) != 3:
        raise ValueError("ambiguous Grounding answer tokens")
    return ids


def first_scores(out, ids, counts):
    no, the, there = ids
    expected = [ids[min(n, 2)] for n in counts]
    if out["first_labels"].tolist() != expected:
        raise ValueError(f"first supervised token mismatch: {out['first_labels'].tolist()} vs {expected}")
    logits = out["first_logits"]
    return (torch.logaddexp(logits[:, the], logits[:, there]) - logits[:, no]).tolist()


def mask_metrics(probs, valid, truth):
    """Stage 0 instance metrics on raw probabilities, before any gap closing."""
    pred = probs >= .5
    p = probs.float().masked_fill(~valid, 0)
    lengths = valid.sum(1)
    denom = lengths.clamp_min(1)
    centered = (p - (p.sum(1) / denom)[:, None]).masked_fill(~valid, 0)
    std = (centered.square().sum(1) / denom).sqrt()
    tp = (pred & truth & valid).sum(1)
    union = ((pred | truth) & valid).sum(1)
    f1 = 2 * tp / (union + tp).clamp_min(1)
    iou = tp / union.clamp_min(1)
    return [dict(F1=f, IoU=i, prob_std=s if n >= 2 else None)
            for f, i, s, n in torch.stack((f1, iou, std, lengths), dim=1).tolist()]


def to_device(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def describe(ds, i, sample, task, group):
    row = ds.rows[i]
    by_id = {t["instance_id"]: t for t in targets(row)}
    items = [by_id[key] for key in sample["instance_ids"]]
    return dict(task=task, group=group, uid=row["uid"], sample_id=row["sample_id"],
                homology_tier=row["homology_tier"], length=row["length"],
                width=len(sample["sequence"]), window_start=sample["window_start"],
                position_ref=sample["position_ref"], num_targets=len(items),
                targets=[dict(instance_id=t["instance_id"], spans=t["spans"],
                              groups=target_groups(t, int(mask.sum())))
                         for t, mask in zip(items, sample["target_masks"], strict=True)])


def record_result(out, records, condition, ids):
    scores = [None] * len(records)
    if records[0]["task"] in (POS, HARD, EASY):
        scores = first_scores(out, ids, [r["num_targets"] for r in records])
    for r, ce, score in zip(records, out["sample_ce"].tolist(), scores, strict=True):
        r[condition] = dict(ce_loss=ce)
        if score is not None:
            r[condition]["score_pos"] = score
    if len(out["rows"]):
        results = mask_metrics(out["mask_probs"], out["valid"], out["truth"])
        items = [t for r in records for t in r["targets"]]
        for target, stats in zip(items, results, strict=True):
            target[condition] = stats


def prepared_batches(tok, ds, plan, rng, batch_size):
    collate = SwissProtV2Collator(tok)
    lengths = {r["uid"]: r["length"] for r in ds.rows}
    for task, group in groupby(plan, key=lambda p: p[0]):
        items = list(group)
        for start in range(0, len(items), batch_size):
            chunk = items[start:start + batch_size]
            samples = [ds[i] for _, _, i in chunk]
            rows = [describe(ds, i, s, task, g) for (_, g, i), s in zip(chunk, samples)]
            donors = []
            for r in rows:
                x, r["donor"] = wrong_protein(ds.store, lengths, r["uid"], r["width"], rng)
                donors.append(x)
            if task == REF:
                for r in rows:
                    ref = shifted_ref(r["position_ref"], r["width"], rng)
                    if ref is not None:
                        r["shifted_ref_spans"] = ref
            yield rows, collate(samples), torch.nn.utils.rnn.pad_sequence(donors, batch_first=True)


def teacher_forced(model, tok, ds, plan, rng, batch_size, device):
    model.config.use_cache = False
    ids = answer_ids(tok)
    records = []
    total_batches = sum((len(list(g)) + batch_size - 1) // batch_size
                        for _, g in groupby(plan, key=lambda p: p[0]))
    t0 = time.monotonic()
    for b_idx, (rows, cpu_batch, wrong) in enumerate(prepared_batches(tok, ds, plan, rng, batch_size), 1):
        batch = to_device(cpu_batch, device)
        record_result(diagnostic_forward(model, batch), rows, "real", ids)
        assert wrong.shape == batch["protein_features"].shape
        record_result(diagnostic_forward(model, dict(batch, protein_features=wrong.to(device))),
                      rows, "wrong_protein", ids)
        indices = [i for i, r in enumerate(rows) if "shifted_ref_spans" in r]
        if indices:
            # Preserve even the original batch's padding and coordinates.
            subset = [rows[i] for i in indices]
            shifted = {k: v[indices] if torch.is_tensor(v) else [v[i] for i in indices]
                       for k, v in batch.items()}
            shifted["position_refs"] = [r["shifted_ref_spans"] for r in subset]
            record_result(diagnostic_forward(model, shifted), subset, "shifted_ref", ids)
        records.extend(rows)
        if b_idx in (1, 5, total_batches) or b_idx % 25 == 0:
            elapsed = time.monotonic() - t0
            print(f"[DIAG] teacher_forced {b_idx}/{total_batches} task={rows[0]['task']} "
                  f"max_w={max(r['width'] for r in rows)} elapsed={elapsed:.1f}s "
                  f"({elapsed / b_idx:.2f}s/batch)", flush=True)
    return records


def paired(rows, condition):
    paired_rows = [r for r in rows if condition in r]
    real = [r["real"]["ce_loss"] for r in paired_rows]
    alt = [r[condition]["ce_loss"] for r in paired_rows]
    delta = [b - a for a, b in zip(real, alt)]
    return dict(n=len(real), real=mean(real), ablated=mean(alt), delta=mean(delta),
                win_rate=mean(d > 0 for d in delta))


def auroc(pos, neg):
    """Mann-Whitney probability with half credit for equal scores."""
    if not pos or not neg:
        return None
    scores = [(s, 1) for s in pos] + [(s, 0) for s in neg]
    wins = below = 0
    for _, group in groupby(sorted(scores), key=lambda pair: pair[0]):
        labels = [y for _, y in group]
        p = sum(labels)
        n = len(labels) - p
        wins += p * (below + n / 2)
        below += n
    return wins / (len(pos) * len(neg))


def classification(rows, condition):
    pos, hard, easy = [[r[condition]["score_pos"] for r in rows if r["task"] == task]
                       for task in (POS, HARD, EASY)]
    recall = [s > 0 for s in pos]
    neg = [s <= 0 for s in hard + easy]
    return dict(n=len(pos) + len(neg), n_pos=len(pos), n_hard=len(hard), n_easy=len(easy),
                accuracy=mean(recall + neg), auroc=auroc(pos, hard + easy),
                auroc_hard=auroc(pos, hard), auroc_easy=auroc(pos, easy), recall=mean(recall),
                tnr_hard=mean(s <= 0 for s in hard), tnr_easy=mean(s <= 0 for s in easy))


def localization(rows, condition):
    result = {}
    for g in GROUPS:
        stats = [t[condition] for r in rows for t in r["targets"] if g in t["groups"]]
        result[g] = dict(n=len(stats), F1=mean(s["F1"] for s in stats),
                         IoU=mean(s["IoU"] for s in stats),
                         prob_std=mean(s["prob_std"] for s in stats) or 0.,
                         n_std=sum(s["prob_std"] is not None for s in stats))
    return result


def summarize(records):
    ce, decision, location = {}, {}, {}
    for task in QUOTAS:
        rows = [r for r in records if r["task"] == task]
        groups = {OVERALL: rows}
        if task in (REF, POS, DIS):
            groups.update({g: [r for r in rows if r["group"] == g] for g in QUOTAS[task]})
        ce[task] = {g: {c: paired(rs, c) for c in (("wrong_protein", "shifted_ref")
                        if task == REF else ("wrong_protein",))} for g, rs in groups.items()}
    for tier in (OVERALL, *TIERS):
        sub = [r for r in records if tier == OVERALL or r["homology_tier"] == tier]
        decision[tier] = {c: classification(sub, c) for c in CONDITIONS}
        for task in (POS, DIS):
            rows = [r for r in sub if r["task"] == task]
            location.setdefault(task, {})[tier] = {c: localization(rows, c) for c in CONDITIONS}
    return dict(ce=ce, n_shifted=ce[REF][OVERALL]["shifted_ref"]["n"],
                grounding=decision, localization=location)


def format_ok(task, text, n_pred, n_true):
    markers = re.findall(r"<(?:protein_seq|region_feat|region_start|region_end|frag_position)>", text)
    if task == REF:
        words = re.sub(r"<[^>]*>", "", text)
        return not markers and not n_pred and bool(re.search(r"[^\W\d_]", words))
    if task in (HARD, EASY):
        return not n_pred and " ".join(text.split()) == REJECTION
    if task == POS:
        return n_pred == n_true > 0 and markers == ["<frag_position>"] * n_pred
    triples = ["<region_start>", "<frag_position>", "<region_end>"] * n_pred
    entries = re.findall(r"<region_start>([^<>]+?)<frag_position>\s*<region_end>", text)
    return n_pred > 0 and markers == triples and len(entries) == n_pred and all(s.strip() for s in entries)


def generation_record(tok, info, sample, text, masks):
    # compare in reply order; unmatched or extra masks score zero
    truth = sample["target_masks"]
    f1, iou = [], []
    if truth:
        for gt, prediction in zip_longest(truth, masks):
            f = j = 0.
            if gt is not None and prediction is not None:
                pred = prediction["mask"].cpu().bool()
                tp, union = int((pred & gt).sum()), int((pred | gt).sum())
                f, j = 2 * tp / max(1, union + tp), tp / max(1, union)
            f1.append(f)
            iou.append(j)
    terminators = [s for s in (tok.eos_token, tok.pad_token) if s]
    for stop in terminators:
        text = text.split(stop, 1)[0]
    text = text.strip()
    gt_spans = [t["spans"] for t in info["targets"]]
    if sample["position_ref"] is not None:
        offset = sample["window_start"]
        gt_spans = [[(a + offset, b + offset) for a, b in sample["position_ref"]]]
    return dict(**info, gt_answer=sample["answer"], gt_spans=gt_spans, gen_text=text,
                pred_spans=[p["absolute_spans"] for p in masks], mask_f1=mean(f1), mask_iou=mean(iou),
                format_ok=format_ok(info["task"], text, len(masks), len(truth)))


def free_generation(model, tok, ds, plan, device):
    model.config.use_cache = True
    collate = SwissProtV2Collator(tok, inference=True)
    results = []
    for limit, group in groupby(plan, key=lambda x: x[3]):
        chunk = list(group)
        tg = time.monotonic()
        print(f"[DIAG] free_gen start tasks={[c[0] for c in chunk]} max_new_tokens={limit}", flush=True)
        samples = [ds[i] for _, _, i, _ in chunk]
        batch = to_device(collate(samples), device)
        assert "labels" not in batch and "target_masks" not in batch
        output = model.generate_with_grounding(tok, **batch, use_cache=True, do_sample=False,
                                               max_new_tokens=limit)
        print(f"[DIAG] free_gen done max_new_tokens={limit} elapsed={time.monotonic() - tg:.1f}s", flush=True)
        for (task, g, i, _), s, text, masks in zip(chunk, samples, output["generated_texts"],
                                                 output["per_sample_masks"], strict=True):
            info = describe(ds, i, s, task, g)
            results.append(generation_record(tok, info, s, text, masks))
    rates = {}
    for task in (OVERALL, *QUOTAS):
        flags = [r["format_ok"] for r in results if task == OVERALL or r["task"] == task]
        rates[task] = dict(n=len(flags), passed=sum(flags), rate=mean(flags))
    return dict(format=rates, samples=results)


def fmt(value):
    return "-" if value is None else f"{value:.4g}"


def columns(row, keys):
    return "/".join(fmt(row[k]) for k in keys)


def pack(items, width):
    return ["  ".join(items[i:i + width]) for i in range(0, len(items), width)]


def summary_lines(report):
    w, curve, metrics, gen = (report[k] for k in ("weights", "curve", "metrics", "generation"))
    lines = ["Stage1 val | SAM relative_L2/max_abs (input_norm=esm_norm, two_way=decoder.layers)"]
    lines.extend(pack([f"{k}={columns(v, ('relative_l2', 'max_abs'))}"
                       for k, v in w["protein_sam"].items()], 3))
    lines.append("pos_scale " + " -> ".join(map(fmt, w["pos_scale"])))
    lines.append("modality L2/std  " + "  ".join(f"{k}={columns(v, ('l2', 'std'))}"
                                              for k, v in w["modality_adapter"].items()))
    lines.append("fragment L2/nonzero_fraction (* zero initialization)")
    parts = dict(w["fragment_adapter"])
    for key, stats in w["fragment_parameters"].items():
        if stats["zero_initialized"] or key.endswith(("query_proj.weight", "key_proj.weight")):
            parts[("*" if stats["zero_initialized"] else "") + key.split(".")[-2]] = stats
    lines.extend(pack([f"{k}={columns(v, ('l2', 'nonzero_fraction'))}" for k, v in parts.items()], 3))
    lines.append("token L2 (ratio to original mean)  " + " ".join(SPECIAL_TOKENS))
    for k, v in w["token_tables"].items():
        lines.append(f"{k} base[{v['original_rows']}]={fmt(v['original_mean_l2'])}  " +
                     "  ".join(f"{fmt(r['l2'])}({fmt(r['ratio'])}x)" for r in v["new_rows"].values()))
    lines.append(f"train n={len(curve['records'])} missing={len(curve['missing_steps'])} "
                 f"duplicates={curve['duplicate_steps']} | bin_end:n/loss/ce/pos/max_grad/spikes/nonfinite")
    curve_start = len(lines)
    fields = ("n", "loss", "ce_loss", "position_loss", "max_grad_norm", "spikes", "nonfinite")
    bins = [f"{b['end']}:{columns(b, fields)}" for b in curve["bins"]]
    lines.append("sample CE n/real/ablated/delta/win | wrong_protein vs real | "
                 f"shifted_ref paired subset n_shifted={metrics['n_shifted']}")
    for task, groups in metrics["ce"].items():
        for g, tests in groups.items():
            if g != OVERALL and task != REF:
                continue
            values = [f"{c}={columns(test, ('n', 'real', 'ablated', 'delta', 'win_rate'))}"
                      for c, test in tests.items()]
            lines.append(f"{task}/{g}  " + "  ".join(values))
    lines.append("Grounding n+/hard/easy  acc/AUC/AUC_hard/AUC_easy/recall/TNR_hard/TNR_easy")
    for tier, tests in metrics["grounding"].items():
        for c, row in tests.items():
            keys = ("accuracy", "auroc", "auroc_hard", "auroc_easy", "recall", "tnr_hard", "tnr_easy")
            lines.append(f"{tier} {c} {columns(row, ('n_pos', 'n_hard', 'n_easy'))}  {columns(row, keys)}")
    lines.append("SAM per target n/F1/IoU/prob_std  " + "  ".join(GROUPS))
    for task, tiers in metrics["localization"].items():
        for tier, tests in tiers.items():
            values = []
            for c in CONDITIONS:
                stats = [columns(tests[c][g], ("n", "F1", "IoU", "prob_std")) for g in GROUPS]
                values.append(f"{c} " + "  ".join(stats))
            lines.append(f"{task}/{tier}  " + " | ".join(values))
    lines.append("greedy format " + "  ".join(f"{k}={v['passed']}/{v['n']}"
                                             for k, v in gen["format"].items()))
    for s in gen["samples"]:
        snippet = " ".join(s["gen_text"].split())[:76]
        lines.append(f"{s['task']}/{s['group']} {s['uid']} ok={int(s['format_ok'])} "
                     f"masks={len(s['pred_spans'])}/{s['num_targets']} F1={fmt(s['mask_f1'])} {snippet}")
    lines.extend(["DIAG_STAGE1_OK", "STAGE1_DIAG_DONE"])
    budget = 85 - len(lines)
    lines[curve_start:curve_start] = pack(bins, max(1, math.ceil(len(bins) / budget)))
    assert len(lines) <= 85
    return lines


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False,
                                     prefix=path.name + ".", suffix=".partial") as tmp:
        try:
            json.dump(report, tmp, ensure_ascii=False, allow_nan=False, indent=2)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def run_diagnostics(args, *, quotas=QUOTAS, generation=GENERATION):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    output = args.output_json or args.stage1 / "stage1_diagnostics.json"
    if output.suffix.lower() != ".json" or output.resolve() in {
            (root / name).resolve() for root in (args.stage1, args.model_path)
            for name in ("config.json", "stage1_summary.json", "tokenizer.json", "tokenizer_config.json")}:
        raise ValueError("expected a separate diagnostics JSON path")
    t0 = time.monotonic()
    curve = training_curve(args.stage1 / "run_stage1_align_v2.log")
    print(f"[DIAG] training_curve parsed records={len(curve['records'])} elapsed={time.monotonic()-t0:.1f}s", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = ProteinQwen35ForCausalLM.from_qwen35_pretrained(args.model_path, tok)
    restore_trainables(model, args.stage1)
    print(f"[DIAG] model loaded & restored elapsed={time.monotonic()-t0:.1f}s", flush=True)
    weights = audit_weights(model, args.stage0, args.stage1)
    print(f"[DIAG] weights audited elapsed={time.monotonic()-t0:.1f}s", flush=True)
    ds = validation_data(tok, args.data_dir, args.feature_store, args.max_seq_len)
    try:
        plan, examples = sample_plan(ds, rng, quotas, generation)
        print(f"[DIAG] val ready plan={len(plan)} examples={len(examples)} elapsed={time.monotonic()-t0:.1f}s", flush=True)
        model.eval().to(device)
        print(f"[DIAG] model on {device} elapsed={time.monotonic()-t0:.1f}s", flush=True)
        with torch.no_grad():
            records = teacher_forced(model, tok, ds, plan, rng, args.batch_size, device)
            generated = free_generation(model, tok, ds, examples, device)
    finally:
        ds.store.close()
    report = dict(split="val", seed=args.seed, batch_size=args.batch_size, max_seq_len=args.max_seq_len,
                  dtype=str(model.dtype), quotas=quotas, answer_token_ids=dict(zip(("No", "The", "There"),
                                                                                answer_ids(tok))),
                  curve=curve, weights=weights, metrics=summarize(records), samples=records,
                  generation=generated)
    lines = summary_lines(report)
    write_report(output, report)
    print("\n".join(lines), flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", type=Path, default=default_qwen_path())
    p.add_argument("--data-dir", type=Path, default=default_data_dir())
    p.add_argument("--feature-store", type=Path)
    p.add_argument("--stage0", type=Path, default=ROOT / "checkpoints/v2_stage0_proteinsam/best.pt")
    p.add_argument("--stage1", type=Path, default=ROOT / "checkpoints/v2_stage1_align")
    p.add_argument("--output-json", type=Path)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if not args.feature_store:
        args.feature_store = args.data_dir.parent / "06_esm2_3b_features"
    if args.batch_size <= 0 or not 0 < args.max_seq_len <= 2048:
        p.error("expected positive batch size and sequence length in [1, 2048]")
    run_diagnostics(args)


if __name__ == "__main__":
    main()
