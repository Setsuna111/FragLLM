"""Train and evaluate packed ProteinSAMV3 using frozen ESM and Qwen features."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import random
import sys

os.environ.setdefault("SAFETENSORS_FAST_GPU", "1")
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset.swissprot_v2_dataset import (ExactBatchSampler, FT_TYPES, LengthBucketSampler,
                                         bounds, choose_window, default_data_dir, fits, mask_for, task_rows)
from eval_v2 import quick_eval
from models.esm_feature_store import ESMFeatureStore, _publish
from model_grounding_segformer.protein_sam_v3 import ProteinSAMV3
from scripts.precompute_qwen_stage0_prompts import prompt_key
from scripts.precompute_qwen_stage0_v3_prompts import CATEGORY_DIR, load_categories
from scripts.train_stage0_proteinsam_v2 import (GROUPS, _rng_state, build_stage0_optimizer,
                                                load_resume_checkpoint, save_resume_checkpoint, lr_factor)


def _targets(items, length):
    out = []
    for t in items:
        spans = sorted(t["spans"])
        for a, b in spans:
            if not 0 <= a < b <= length:
                raise ValueError((a, b, length))
        if spans:
            out.append(dict(spans=spans, ft_type=t.get("ft_type")))
    return sorted(out, key=bounds)


def _clip(items, start, width):
    for t in items:
        spans = [[max(a - start, 0), min(b - start, width)] for a, b in t["spans"]
                 if b > start and a < start + width]
        if spans:
            yield dict(spans=spans, ft_type=t["ft_type"])


class Stage0Dataset(Dataset):
    def __init__(self, root, split, features, prompts, categories, width=2048, rows=None, seed=42):
        if split not in ("train", "val") or not 0 < width <= 2048:
            raise ValueError((split, width))
        self.features, self.prompts, self.categories = features, prompts, categories
        self.train, self.width, self.seed, self.epoch = split == "train", width, seed, 0
        self.rows = []
        if rows is None:
            rows = (r for task in ("grounding", "discovery") for r in task_rows(root, split, task))
        for r in rows:
            task, uid, length = r["task"], r["uid"], r["length"]
            if r["split"] != split or r.get("is_temporal_new") or task not in ("grounding", "discovery"):
                raise ValueError("unexpected split/task")
            if task == "grounding" and not r["is_positive"]:
                continue
            if features.records[uid]["length"] != length:
                raise ValueError(f"stale features: {uid}")
            items = _targets(r["target_instances"], length)
            if not items:
                continue
            key = None
            if task == "grounding":
                key = prompt_key(r)
                if key not in prompts:
                    raise KeyError(key)
            elif any(t["ft_type"] not in categories for t in items):
                raise ValueError(f"unknown category for {uid}")
            ignored = r.get("ignore_instances")
            if ignored is None:
                ignored = [dict(spans=[span]) for span in r.get("ignore_spans", [])]
            self.rows.append(dict(uid=uid, length=length, task=task, key=key, target_instances=items,
                                  ignore_instances=[] if self.train else _targets(ignored, length)))
        if not self.rows:
            raise ValueError(f"empty {split} split")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        width = min(row["length"], self.width)
        items = row["target_instances"]
        # Independent of worker prefetch order, including after a mid-epoch restart.
        rng = random.Random(self.seed + self.epoch * len(self) + i)
        start = 0
        if row["length"] > width:
            if any(fits(t, width) for t in items):
                start, _ = choose_window(row, width, self.train, rng=rng)
            else:
                a, b = bounds(rng.choice(items) if self.train else items[0])
                start = min(a, row["length"] - width)
        visible = sorted(_clip(items, start, width), key=bounds)
        if row["task"] == "discovery":
            visible = visible[:64]
            groups = [t["ft_type"] for t in visible]
            p = torch.stack([self.categories[name] for name in groups])
        else:
            groups = ["grounding"] * len(visible)
            p = self.prompts.get(row["key"]).expand(len(visible), -1)
        y = torch.stack([mask_for(t["spans"], width) for t in visible])
        truth = dict(length=width, task=row["task"], target_instances=visible, is_positive=True,
                     ignore_instances=list(_clip(row["ignore_instances"], start, width)))
        return self.features.get(row["uid"], start, start + width), p, y, groups, truth


def collate(batch):
    x, p, labels, groups, rows = zip(*batch)
    features = pad_sequence(x, batch_first=True)
    prompts = pad_sequence(p, batch_first=True)
    b, q, length = len(batch), prompts.size(1), features.size(1)
    y = torch.zeros(b, q, length, dtype=torch.bool)
    for i, target in enumerate(labels):
        y[i, :len(target), :target.size(1)] = target
    return dict(external_esm_embeddings=features, external_prompt_embeddings=prompts,
                residue_attention_mask=torch.arange(length) < torch.tensor(list(map(len, x)))[:, None],
                query_mask=torch.arange(q) < torch.tensor(list(map(len, p)))[:, None],
                residue_labels=y, match_groups=list(groups)), rows


def forward_batch(model, batch, device, train=True):
    inputs, _ = batch
    inputs = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in inputs.items()
              if train or k not in ("residue_labels", "match_groups")}
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return model(**inputs)


def accumulate(counts, row, probs):
    task = row["task"]
    items = row["target_instances"]
    p = probs[:len(items), :row["length"]].float()
    if not torch.isfinite(p).all():
        raise ValueError("non-finite validation probabilities")
    if p.size(1) > 1:
        counts[task + "_std"] += p.std(1, unbiased=False).sum().item()
        counts[task + "_n"] += len(p)
    pred = [set(mask.nonzero().flatten().tolist()) for mask in (p >= .5)]
    pred = [r for r in pred if r]
    if task == "grounding":
        scores = quick_eval.grounding(row, pred, False)
        size = len(set().union(*(quick_eval.residues(t, row["length"]) for t in items)))
        flags = [True, 1 <= size <= 5, any(len(t["spans"]) > 1 for t in items),
                 size >= 100 and all(t["ft_type"] == "domain" for t in items)]
        for key, include in zip(GROUPS, flags):
            if include:
                counts[key] += 1
                counts[key + "_f"] += scores["e2e_f1"]
                counts[key + "_i"] += scores["e2e_iou"]
        return
    stats, matches, exempt = quick_eval.discovery(row, pred)
    counts.update(stats)
    counts["n"] += 1
    matched = set(matches.values())
    for j, t in enumerate(items):
        counts[t["ft_type"]] += 1
        counts[t["ft_type"] + "_tp"] += int(j in matched)
    # Report both all-mask redundancy (in query order) and matched-mask
    # duplicates among non-exempt false positives. No inference NMS here.
    counts["predictions"] += len(pred)
    for i, mask in enumerate(pred):
        counts["redundant"] += int(any(quick_eval.iou(mask, earlier) >= .8 for earlier in pred[:i]))
    for i, mask in enumerate(pred):
        if i not in matches and i not in exempt:
            counts["duplicates"] += int(any(quick_eval.iou(mask, pred[j]) >= .8 for j in matches))


def summarize(counts):
    def std(task):
        return counts[task + "_std"] / max(1, counts[task + "_n"])
    ground = {k: dict(n=counts[k], F1=quick_eval.ratio(counts[k + "_f"], counts[k]),
                      IoU=quick_eval.ratio(counts[k + "_i"], counts[k])) for k in GROUPS}
    ground["prob_std"] = std("grounding")
    if not counts["n"] or not counts["Overall"]:
        raise ValueError("validation requires both tasks")
    disc = quick_eval.summarize("discovery", counts, True)
    disc.update(prob_std=std("discovery"), duplicate_fp_rate=counts["duplicates"] / max(1, counts["fp_n"]),
                duplicate_rate=counts["redundant"] / max(1, counts["predictions"]),
                recall_by_type={k: quick_eval.ratio(counts[k + "_tp"], counts[k]) for k in FT_TYPES})
    return dict(grounding=ground, discovery=disc,
                combined_f1=.5 * (ground["Overall"]["F1"] + disc["loc_disc_f1"]))


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    counts = Counter()
    for batch in loader:
        probs = forward_batch(model, batch, device, train=False)["mask_probs"].cpu()
        for row, p in zip(batch[1], probs):
            accumulate(counts, row, p)
    if dist.is_initialized():
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, counts)
        counts = sum(gathered, Counter())
    return summarize(counts)


def audit(root, total):
    last = torch.load(root / "last_checkpoint.pt", weights_only=True, map_location="cpu", mmap=True)
    assert last["epoch_completed"] and last["step"] == last["scheduler_state_dict"]["last_epoch"] == total
    assert last["optimizer_state_dict"]["state"] and last["rank_rng_states"]
    best = ProteinSAMV3.load_model(root / "best.pt")
    scores = json.loads((root / "best.json").read_text())
    assert 0 <= scores["combined_f1"] == last["best"] <= 1 and 0 < scores["step"] <= total
    for state in (last["model_state_dict"], best.state_dict()):
        assert all(torch.isfinite(v).all() for v in state.values())
    for key in GROUPS:
        group = scores["grounding"][key]
        assert group["n"] > 0 and all(0 <= group[k] <= 1 for k in ("F1", "IoU"))
    for task in ("grounding", "discovery"):
        assert 0 <= scores[task]["prob_std"] <= .500001
    assert all(0 <= scores["discovery"][k] <= 1 for k in ("loc_disc_f1", "raw_loc_disc_f1",
                                                         "duplicate_rate", "duplicate_fp_rate"))
    disc = scores["discovery"]
    print("Discovery Loc-Only F1", disc["loc_disc_f1"], "raw", disc["raw_loc_disc_f1"],
          "duplicate_rate", disc["duplicate_rate"], "prob_std", disc["prob_std"])
    print("BEST_STAGE0_V3", json.dumps(scores, allow_nan=False))
    print("AUDIT_STAGE0_V3_OK")
    print("STAGE0_PROTEINSAM_V3_DONE", flush=True)


def train_stage0(a, device, rank, world):
    torch.manual_seed(a.seed)
    model = ProteinSAMV3().to(device)
    wrapped = DistributedDataParallel(model, device_ids=[device.index]) if world > 1 else model
    features = ESMFeatureStore(a.feature_store)
    prompts = ESMFeatureStore(a.prompt_store)
    categories = load_categories(a.category_prompts)
    train, val = (Stage0Dataset(a.data_dir, split, features, prompts, categories,
                                width=a.max_seq_len, seed=a.seed) for split in ("train", "val"))
    sampler = LengthBucketSampler(train.rows, max_seq_len=train.width, micro_batch=a.batch_size,
                                  world=world, grad_accum=1, length_bucket_mult=a.length_bucket_mult,
                                  seed=a.seed)
    batches = ExactBatchSampler(sampler, world, a.batch_size)
    total = batches.steps * a.epochs
    opt = build_stage0_optimizer(model, lr=a.lr, weight_decay=.01, beta2=.98, adam_eps=1e-6)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: lr_factor(step, min(a.warmup_steps, total//2), total))
    loader_opts = dict(num_workers=a.workers, pin_memory=device.type == "cuda", collate_fn=collate,
                       generator=torch.Generator().manual_seed(a.seed + rank))
    validation = DataLoader(val, sampler=range(rank, len(val), world), batch_size=a.batch_size, **loader_opts)
    root = a.output_dir
    root.mkdir(parents=True, exist_ok=True)
    last = root / "last_checkpoint.pt"
    step, best = 0, -1.
    torch.manual_seed(a.seed + rank)
    random.seed(a.seed + rank)
    if a.resume and last.exists():
        saved = load_resume_checkpoint(last, model, opt, sched)
        for key in ("seed", "epochs", "warmup_steps", "batch_size", "lr", "length_bucket_mult", "max_seq_len"):
            if saved["train_args"][key] != getattr(a, key):
                raise ValueError(f"resume changed {key}")
        step, best = saved["step"], saved["best"]
        assert len(saved["rank_rng_states"]) == world and sched.last_epoch == step
        del saved

    def checkpoint(completed, metrics=None):
        states = [None] * world
        if world > 1:
            dist.all_gather_object(states, _rng_state(device))
        else:
            states[0] = _rng_state(device)
        try:
            if rank == 0:
                if metrics is not None:
                    tmp = root / "best.pt.partial"
                    model.save_model(tmp)
                    os.replace(tmp, root / "best.pt")
                    _publish(root / "best.json", metrics)
                save_resume_checkpoint(last, model, opt, sched, epoch, step, best, a,
                                       in_epoch_step=step - epoch * batches.steps,
                                       epoch_completed=completed, rank_rng_states=states)
                print("saved", step, "best", best, flush=True)
        finally:
            if world > 1:
                dist.barrier()

    for epoch in range(step // batches.steps, a.epochs):
        train.epoch = epoch
        sampler.set_epoch(epoch)
        offset = step % batches.steps
        indices = [b for j, b in enumerate(batches) if j % world == rank and j // world >= offset]
        wrapped.train()
        for batch in DataLoader(train, batch_sampler=indices, **loader_opts):
            opt.zero_grad(set_to_none=True)
            loss = forward_batch(wrapped, batch, device)["loss"]
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            sched.step()
            step += 1
            if rank == 0 and (step <= 5 or step % 100 == 0):
                print("step", step, "loss", loss.item(), "grad_norm", norm.item(),
                      "lr", sched.get_last_lr(), flush=True)
            if step % batches.steps and a.save_every_steps and step % a.save_every_steps == 0:
                checkpoint(False)
        metrics = dict(epoch=epoch, step=step, **evaluate(model, validation, device))
        if rank == 0:
            print("VAL_STAGE0_V3", json.dumps(metrics, allow_nan=False), flush=True)
        improved = metrics["combined_f1"] > best
        best = max(best, metrics["combined_f1"])
        checkpoint(True, metrics if improved else None)
    if rank == 0:
        audit(root, total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = default_data_dir()
    parser.add_argument("--data-dir", type=Path, default=data)
    parser.add_argument("--feature-store", type=Path, default=data.parent / "06_esm2_3b_features")
    parser.add_argument("--prompt-store", type=Path, default=data.parent / "07_stage0_qwen_prompts")
    parser.add_argument("--category-prompts", type=Path, default=CATEGORY_DIR / "category_prompts.pt")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--length-bucket-mult", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--save-every-steps", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    a = parser.parse_args()
    if (min(a.epochs, a.batch_size, a.length_bucket_mult) <= 0 or not 0 < a.lr < math.inf
            or min(a.save_every_steps, a.warmup_steps, a.workers) < 0):
        parser.error("invalid training settings")
    torch.backends.mha.set_fastpath_enabled(False)
    device = torch.device("cuda", int(os.getenv("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    world, rank = int(os.getenv("WORLD_SIZE", 1)), int(os.getenv("RANK", 0))
    if world > 1:
        dist.init_process_group("nccl")
    try:
        train_stage0(a, device, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
