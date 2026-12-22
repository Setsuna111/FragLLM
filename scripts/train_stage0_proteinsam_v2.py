"""Train only ProteinSAMV2 on frozen feature stores (single GPU or torchrun)."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import sys

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from dataset.swissprot_v2_dataset import (DATA, default_data_dir, task_rows, targets, bounds, fits, weight_for,
                                         mask_for, local_spans, choose_window)
from models.esm_feature_store import ESMFeatureStore
from model_grounding_segformer.protein_sam_v2 import ProteinSAMV2
from scripts.precompute_qwen_stage0_prompts import prompt_key

GROUPS = ("Overall", "1-5 aa", "discontinuous", "long_domain")


class Stage0Dataset(Dataset):
    def __init__(self, root, split, features, prompts, width=2048, rows=None,
                 mode="hybrid", null_position_prob=0.20, point_noise_std=20.0):
        if split not in ("train", "val"):
            raise ValueError(split)
        if mode not in ("hybrid", "point_guided", "semantic_only"):
            raise ValueError(mode)
        if not 0 < width <= 2048:
            raise ValueError("width must be in [1, 2048]")
        if not 0.0 <= null_position_prob <= 1.0:
            raise ValueError("null_position_prob must be in [0, 1]")
        if not math.isfinite(point_noise_std) or point_noise_std < 0:
            raise ValueError("point_noise_std must be finite and nonnegative")
        self.features, self.prompts, self.width = features, prompts, width
        self.train, self.mode = split == "train", mode
        self.null_position_prob, self.point_noise_std = null_position_prob, point_noise_std
        self.items, self.weights = [], []
        if rows is None:
            rows = (r for t in ("grounding", "referring") for r in task_rows(root, split, t))
        skipped = 0
        for r in rows:
            if r["split"] != split or r.get("is_temporal_new"):
                raise ValueError("split mismatch")
            if r["task"] not in ("grounding", "referring"):
                raise ValueError(r["task"])
            # Keep one shared, compact list per query, even when indexing by instance.
            row_targets = []
            for t in targets(r):
                if fits(t, width):
                    row_targets.append(dict(spans=t["spans"], ft_type=t["ft_type"]))
                else:
                    skipped += 1
            if not row_targets:
                continue
            uid, key, length = r["uid"], prompt_key(r), r["length"]
            if (uid not in features.records or features.records[uid]["length"] != length
                    or key not in prompts):
                raise ValueError(f"missing or stale feature: {uid}, {key}")
            if mode == "semantic_only":
                self.items.append((uid, key, length, None, row_targets))
                self.weights.append(1.)
            else:
                for t in row_targets:
                    self.items.append((uid, key, length, t, row_targets))
                    self.weights.append(weight_for(t))
        print(split, mode, "samples", len(self.items), "too wide", skipped)
        if not self.items:
            raise ValueError(f"empty {split} split")

    def __len__(self):
        return len(self.items)

    def _point(self, spans, width):
        if len(spans) == 1:
            a, b = spans[0]
            center = (a + b - 1) // 2
        else:
            fg = [pos for a, b in spans for pos in range(a, b)]
            center = random.choice(fg) if self.train else fg[len(fg) // 2]
        if self.train:
            center = round(center + random.gauss(0., self.point_noise_std))
        return max(0, min(width - 1, int(center)))

    def __getitem__(self, i):
        uid, key, length, t, group_targets = self.items[i]
        width = min(self.width, length)
        use_null = self.mode == "semantic_only" or (
            self.mode == "hybrid" and self.train and random.random() < self.null_position_prob)
        if self.mode == "semantic_only":
            # The grounding crop centers the largest jointly coverable set, also for a singleton.
            row = dict(task="grounding", length=length, target_instances=group_targets)
            start, in_win = choose_window(row, width, train=False)
        else:
            a, b = bounds(t)
            lo, hi = max(0, b - width), min(a, length - width)
            start = random.randint(lo, hi) if self.train else (lo + hi) // 2
            if use_null:
                in_win = [gt for gt in group_targets
                          if start <= bounds(gt)[0] and bounds(gt)[1] <= start + width]
            else:
                in_win = [t]

        spans = [span for gt in in_win for span in local_spans(gt, start)]
        truth = mask_for(spans, width)
        point_pos = -1 if use_null else self._point(spans, width)
        n = int(truth.sum())
        is_disc = any(len(gt["spans"]) > 1 for gt in in_win)
        is_long_domain = n >= 100 and all(gt["ft_type"] == "domain" for gt in in_win)
        groups = [True, 1 <= n <= 5, is_disc, is_long_domain]
        return (self.features.get(uid, start, start + width), self.prompts.get(key)[0],
                truth, groups, point_pos)


def collate(rows):
    x, p, y, groups, point_pos = zip(*rows)
    z = pad_sequence(x, batch_first=True)
    valid = torch.arange(z.size(1)) < torch.tensor(list(map(len, x)))[:, None]
    return (z, valid, torch.stack(p), pad_sequence(y, batch_first=True),
            torch.tensor(groups), torch.tensor(point_pos, dtype=torch.long))


def epoch_indices(train, a, epoch, rank, world):
    """Keep the weighted draw intact and distribute each global batch across ranks."""
    n = math.ceil(len(train) / world)
    draw = torch.multinomial(torch.tensor(train.weights), n * world, replacement=True,
                             generator=torch.Generator().manual_seed(a.seed + epoch)).tolist()
    if not a.length_bucket_mult:
        return draw[rank::world]

    global_bs = a.batch_size * world
    mega_size = global_bs * a.length_bucket_mult
    batches = []
    tail = []
    for start in range(0, len(draw), mega_size):
        mega = sorted(draw[start:start + mega_size], key=lambda i: min(train.width, train.items[i][2]))
        for offset in range(0, len(mega), global_bs):
            chunk = mega[offset:offset + global_bs]
            if len(chunk) == global_bs:
                batches.append(chunk)
            else:
                # Keep the only partial batch last so DataLoader never joins two buckets.
                tail = chunk
    random.Random(a.seed + epoch * 100003 + 7).shuffle(batches)
    indices = [i for chunk in batches for i in chunk[rank::world]]
    indices.extend(tail[rank::world])
    assert len(indices) == n
    return indices


def lr_factor(step, warmup, total):
    if step < warmup:
        return (step + 1) / max(1, warmup)
    return .5 * (1 + math.cos(math.pi * min(1., (step - warmup) / max(1, total - warmup))))


def build_stage0_optimizer(model, *, lr, weight_decay, beta2, adam_eps):
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if p.requires_grad:
            # Only linear weights are matrices. The learned background token is 3D.
            (decay if p.ndim == 2 else no_decay).append(p)
    return torch.optim.AdamW([
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=lr, betas=(0.9, beta2), eps=adam_eps)


def update(model, batch, optimizer, scheduler, device, check_grad=False, *, stats=None):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    x, valid, p, y, _, point_pos = (t.to(device) for t in batch)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        output = model(x, valid, p, y, point_positions=point_pos)
    if check_grad:
        output["mask_logits"].retain_grad()
    loss = output["loss"]
    loss.backward()
    if check_grad:
        sites = y & (y.sum(1, keepdim=True) == 1)
        assert sites.any() and output["mask_logits"].grad[sites].abs().min() > 0
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()
    if stats is not None:
        stats["gnorm"] = grad_norm.item()
    return loss.detach().item()


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    counts = torch.zeros(len(GROUPS), 3, device=device, dtype=torch.float64)
    std_stats = torch.zeros(2, device=device, dtype=torch.float64)
    for batch in loader:
        x, valid, p, y, groups, point_pos = (t.to(device) for t in batch)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            output = model(x, valid, p, point_positions=point_pos)
        pred = output["mask_predictions"]
        # Population std per sequence, excluding padding and lengths below two.
        probs = output["mask_probs"].float().masked_fill(~valid, 0)
        lengths = valid.sum(1)
        denom = lengths.clamp_min(1)
        mean = probs.sum(1) / denom
        centered = (probs - mean[:, None]).masked_fill(~valid, 0)
        std = (centered.square().sum(1) / denom).sqrt()
        eligible = lengths >= 2
        std_stats[0] += (std * eligible).sum(dtype=torch.float64)
        std_stats[1] += eligible.sum()
        tp = (pred & y & valid).sum(1)
        union = ((pred | y) & valid).sum(1)
        f1 = 2 * tp / (union + tp).clamp_min(1)
        iou = tp / union.clamp_min(1)
        counts += groups.double().T @ torch.stack((f1, iou, torch.ones_like(iou)), 1).double()
    if dist.is_initialized():
        dist.all_reduce(counts)
        dist.all_reduce(std_stats)
    result = {name: dict(n=int(n), F1=f/n if n else None, IoU=i/n if n else None)
              for name, (f, i, n) in zip(GROUPS, counts.tolist())}
    std_sum, std_cnt = std_stats.tolist()
    result["prob_std"] = std_sum / std_cnt if std_cnt else 0.
    return result


def probe_passed(metrics, a, rank):
    point, sem = metrics["point_guided"], metrics["semantic_only"]
    values = dict(prob_std=point["prob_std"], point_f1=point["Overall"]["F1"],
                  semantic_f1=sem["Overall"]["F1"], short_f1=point["1-5 aa"]["F1"],
                  disc_f1=point["discontinuous"]["F1"])
    passed = (all(v is not None and math.isfinite(v) for v in values.values())
              and values["prob_std"] > a.probe_min_prob_std
              and values["point_f1"] > values["semantic_f1"]
              and values["short_f1"] >= a.probe_min_short_f1
              and values["disc_f1"] >= a.probe_min_disc_f1)
    if rank == 0:
        print("probe_val", json.dumps(metrics), flush=True)
        print("PROBE_GATE_PASSED" if passed else "PROBE_GATE_FAILED", json.dumps(values), flush=True)
    return passed


def print_summary(metrics):
    print("Stage 0 epoch", metrics["epoch"], "step", metrics["step"])
    for mode in ("point_guided", "semantic_only"):
        scores = metrics[mode]
        print(f"{mode} prob_std={scores['prob_std']:.6f}")
        for group in GROUPS:
            entry = scores[group]
            values = " ".join(f"{k}={entry[k]:.6f}" if entry[k] is not None else f"{k}=NA"
                              for k in ("F1", "IoU"))
            print(f"  {group:<14} {values} n={entry['n']}", flush=True)


def combined_f1(point_guided, semantic_only):
    scores = [metrics["Overall"]["F1"] for metrics in (point_guided, semantic_only)]
    available = [score for score in scores if score is not None]
    return sum(available) / len(available) if available else -1.


def _rng_state(device):
    state = dict(rng_state=torch.get_rng_state(), python_rng_state=random.getstate())
    if device.type == "cuda":
        state["cuda_rng_state"] = torch.cuda.get_rng_state(device)
    return state


def save_resume_checkpoint(path, model, optimizer, scheduler, epoch, step, best, args=None, *,
                           in_epoch_step=0, epoch_completed=True, rank_rng_states=None):
    path = Path(path)
    state = dict(model_state_dict=model.state_dict(), init_args=model.init_args,
                 optimizer_state_dict=optimizer.state_dict(), scheduler_state_dict=scheduler.state_dict(),
                 epoch=epoch, step=step, best=best, in_epoch_step=in_epoch_step,
                 epoch_completed=epoch_completed)
    if rank_rng_states is None:
        state.update(_rng_state(next(model.parameters()).device))
    else:
        state.update(rank_rng_states[0])
        state["rank_rng_states"] = rank_rng_states
    if args is not None:
        options = args if isinstance(args, dict) else vars(args)
        state["train_args"] = {k: str(v) if isinstance(v, Path) else v for k, v in options.items()}
    tmp = path.with_name(path.name + ".tmp")
    try:
        torch.save(state, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_resume_checkpoint(path, model, optimizer, scheduler, map_location="cpu"):
    state = torch.load(path, map_location=map_location, weights_only=True)
    if state["init_args"] != model.init_args:
        raise ValueError("checkpoint and ProteinSAMV2 configurations differ")
    model.load_state_dict(state["model_state_dict"], strict=True)
    optimizer.load_state_dict(state["optimizer_state_dict"])
    scheduler.load_state_dict(state["scheduler_state_dict"])
    rng = state
    if "rank_rng_states" in state and dist.is_initialized() and dist.get_rank() < len(state["rank_rng_states"]):
        rng = state["rank_rng_states"][dist.get_rank()]
    torch.set_rng_state(rng["rng_state"].cpu())
    random.setstate(rng["python_rng_state"])
    device = next(model.parameters()).device
    if device.type == "cuda" and "cuda_rng_state" in rng:
        torch.cuda.set_rng_state(rng["cuda_rng_state"].cpu(), device)
    return state


def _local_device():
    device = torch.device("cuda", int(os.getenv("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    return device


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=default_data_dir())
    p.add_argument("--feature-store", required=True)
    p.add_argument("--prompt-store", required=True)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=0, help="Stop after this global step (0 disables)")
    p.add_argument("--length-bucket-mult", type=int, default=32)
    p.add_argument("--probe-at-step", type=int, default=0)
    p.add_argument("--probe-min-prob-std", type=float, default=.05)
    p.add_argument("--probe-min-short-f1", type=float, default=.15)
    p.add_argument("--probe-min-disc-f1", type=float, default=.15)
    p.add_argument("--save-every-steps", type=int, default=0,
                   help="Save every N steps within each epoch (0 saves only after validation)")
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--beta2", type=float, default=0.98)
    p.add_argument("--adam-eps", type=float, default=1e-6)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--null-position-prob", type=float, default=0.20)
    p.add_argument("--point-noise-std", type=float, default=20.0)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    for name in ("save_every_steps", "length_bucket_mult", "probe_at_step", "max_steps"):
        if getattr(a, name) < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be nonnegative")
    if not math.isfinite(a.weight_decay) or a.weight_decay < 0:
        raise ValueError("--weight-decay must be finite and nonnegative")
    if not 0 < a.beta2 < 1:
        raise ValueError("--beta2 must be in (0, 1)")
    if not math.isfinite(a.adam_eps) or a.adam_eps <= 0:
        raise ValueError("--adam-eps must be finite and positive")
    world, rank = int(os.getenv("WORLD_SIZE", 1)), int(os.getenv("RANK", 0))
    device = _local_device()
    if world > 1:
        dist.init_process_group("nccl")
    try:
        train_stage0(a, device, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def train_stage0(a, device, rank, world):
    torch.manual_seed(a.seed)
    random.seed(a.seed + rank)
    model = ProteinSAMV2().to(device)
    train_model = DistributedDataParallel(model, device_ids=[device.index]) if world > 1 else model
    features, prompts = ESMFeatureStore(a.feature_store), ESMFeatureStore(a.prompt_store)
    train = Stage0Dataset(a.data_dir, "train", features, prompts, a.max_seq_len, mode="hybrid",
                          null_position_prob=a.null_position_prob, point_noise_std=a.point_noise_std)
    val_point = Stage0Dataset(a.data_dir, "val", features, prompts, a.max_seq_len, mode="point_guided")
    val_sem = Stage0Dataset(a.data_dir, "val", features, prompts, a.max_seq_len, mode="semantic_only")

    def loader(dataset, indices, generator=None):
        return DataLoader(dataset, batch_size=a.batch_size, sampler=indices, generator=generator,
                          collate_fn=collate, num_workers=a.workers, pin_memory=device.type == "cuda")

    # Validation iterators must not consume training RNG when a probe or step limit fires.
    val_rng = torch.Generator().manual_seed(a.seed)
    val_point_loader = loader(val_point, range(rank, len(val_point), world), val_rng)
    val_sem_loader = loader(val_sem, range(rank, len(val_sem), world), val_rng)
    n = math.ceil(len(train) / world)
    steps_per_epoch = math.ceil(n / a.batch_size)
    total = steps_per_epoch * a.epochs
    # A step cap changes the stopping point, never the underlying learning rate schedule.
    stop_step = min(total, a.max_steps) if a.max_steps else total
    warm = min(a.warmup_steps, total // 2)
    opt = build_stage0_optimizer(model, lr=a.lr, weight_decay=a.weight_decay,
                                 beta2=a.beta2, adam_eps=a.adam_eps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: lr_factor(step, warm, total))
    a.output_dir.mkdir(parents=True, exist_ok=True)
    last = a.output_dir / "last_checkpoint.pt"
    start_epoch, resume_in_epoch_step, step, best = 0, 0, 0, -1.
    if a.resume and last.exists():
        ckpt = load_resume_checkpoint(last, model, opt, sched, map_location="cpu")
        step, best, saved_epoch = ckpt["step"], ckpt["best"], ckpt["epoch"]
        if ckpt.get("epoch_completed", True):
            start_epoch = ckpt["epoch"] + 1
        else:
            start_epoch = ckpt["epoch"]
            resume_in_epoch_step = int(ckpt.get("in_epoch_step", 0))
        del ckpt
    best_json = a.output_dir / "best.json"
    metrics = None

    def validate(epoch):
        point = evaluate(model, val_point_loader, device)
        sem = evaluate(model, val_sem_loader, device)
        return dict(epoch=epoch, step=step, combined_f1=combined_f1(point, sem),
                    point_guided=point, semantic_only=sem)

    def checkpoint(completed):
        options = {}
        if not completed:
            options.update(in_epoch_step=in_epoch_step, epoch_completed=False)
            if world > 1:
                states = [None] * world if rank == 0 else None
                dist.gather_object(_rng_state(device), states, dst=0)
                options["rank_rng_states"] = states
        if rank == 0:
            save_resume_checkpoint(last, model, opt, sched, epoch, step, best, a, **options)
            if not completed:
                print("checkpoint", "epoch", epoch, "in_epoch_step", in_epoch_step,
                      "step", step, flush=True)
        if world > 1:
            dist.barrier()

    # A checkpoint written at the probe step (e.g. --max-steps) cannot bypass a failed gate.
    if step == a.probe_at_step > 0:
        metrics = validate(saved_epoch)
        if not probe_passed(metrics, a, rank):
            sys.exit(2)

    for epoch in range(start_epoch, a.epochs):
        if step >= stop_step:
            break
        in_epoch_step = resume_in_epoch_step if epoch == start_epoch else 0
        loader_rng = None
        if in_epoch_step:
            # A new DataLoader iterator draws a base seed even with zero workers.
            # Isolate that extra draw from the restored dropout stream.
            loader_rng = torch.Generator().set_state(torch.get_rng_state())
        else:
            epoch_seed = a.seed + epoch * world + rank
            torch.manual_seed(epoch_seed)
            random.seed(epoch_seed)
        rank_indices = epoch_indices(train, a, epoch, rank, world)
        active_indices = rank_indices[in_epoch_step * a.batch_size:]
        for batch in loader(train, active_indices, loader_rng):
            stats = {} if rank == 0 and (step < 5 or (step + 1) % 100 == 0) else None
            loss = update(train_model, batch, opt, sched, device, stats=stats)
            step += 1
            in_epoch_step += 1
            if stats is not None:
                print("step", step, "loss", loss, "lr", sched.get_last_lr(),
                      "gnorm", stats["gnorm"], "pos_scale", model.pos_scale.item(), flush=True)
            probe = step == a.probe_at_step > 0
            completed = in_epoch_step == steps_per_epoch
            stopping = step >= stop_step
            if probe or completed or stopping:
                metrics = validate(epoch)
                failed = probe and not probe_passed(metrics, a, rank)
                if failed and step != a.max_steps:
                    sys.exit(2)
                if completed or stopping:
                    if rank == 0:
                        print("val", json.dumps(metrics), flush=True)
                    if metrics["combined_f1"] > best:
                        best = metrics["combined_f1"]
                        if rank == 0:
                            tmp = a.output_dir / "best.pt.tmp"
                            model.save_model(tmp)
                            os.replace(tmp, a.output_dir / "best.pt")
                            tmp = best_json.with_suffix(".json.tmp")
                            tmp.write_text(json.dumps(metrics, indent=2))
                            os.replace(tmp, best_json)
                    checkpoint(completed)
                    if failed:
                        sys.exit(2)
                    break
            if a.save_every_steps and in_epoch_step % a.save_every_steps == 0:
                checkpoint(False)
    if rank == 0:
        if best_json.exists():
            metrics = json.loads(best_json.read_text())
        if metrics is not None:
            print_summary(metrics)


if __name__ == "__main__":
    main()
