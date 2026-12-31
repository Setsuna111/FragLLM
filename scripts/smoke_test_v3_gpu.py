"""Single-A100 V3 acceptance and the optional 4 x 4 throughput probe."""
import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time

os.environ.setdefault("SAFETENSORS_FAST_GPU", "1")
import torch
import torch.distributed as dist
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset.swissprot_v2_dataset import (SwissProtV2Collator, SwissProtV2Dataset, bind_tokens, default_cache_dir,
                                         default_data_dir, default_qwen_path, discovery_entry, encode)
from models.esm_feature_store import ESMFeatureStore, _publish
from models.protein_qwen35 import ProteinQwen35ForCausalLM, text_config
from model_grounding_segformer.protein_sam_v3 import ProteinSAMV3
from scripts import infer_fragllm_v2 as infer
from scripts import train_stage0_proteinsam_v3 as stage0
from scripts.merge_lora_v2 import export_merged, merge_model
from scripts.precompute_qwen_stage0_v3_prompts import precompute
from scripts.smoke_test_v2_gpu import environment, release, sample_inputs
from scripts.train_fragllm_v2 import (configure_activation, configure_stage, optimizer_groups,
                                      restore_trainables, save_trainables)


def batch_to(batch, device):
    if isinstance(batch, dict):
        return {k: batch_to(v, device) for k, v in batch.items()}
    if isinstance(batch, list):
        return [batch_to(v, device) for v in batch]
    return batch.to(device) if torch.is_tensor(batch) else batch


def check_gradients(model):
    grads = []
    for key, param in model.named_parameters():
        if param.requires_grad:
            if param.grad is None:
                raise AssertionError(f"unused trainable {key}")
            grads.append(torch.isfinite(param.grad).all())
    assert grads and torch.stack(grads).all()


def make_optimizer(model, stage):
    lr, sam_lr = (1e-4, 1e-5) if stage == 1 else (7e-5, 3e-6)
    groups = optimizer_groups(model, lr, sam_lr, .01 if stage == 2 else 0.)
    return torch.optim.AdamW(groups, betas=(.9, .98), eps=1e-6, foreach=False)


def train_step(model, opt, batch, check=False):
    model.train()
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", torch.bfloat16):
        loss = model(**batch).loss
    loss.backward()
    if check:
        assert torch.isfinite(loss)
        check_gradients(model)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    return loss.detach()


def benchmark(model, batch, stage, steps):
    assert batch["protein_attention_mask"].sum(1).tolist() == [2048]*4
    params = [p for p in model.parameters() if p.requires_grad]
    snapshot = [p.detach().cpu().clone() for p in params]

    @torch.no_grad()
    def reset():
        model.zero_grad(set_to_none=True)
        for p, saved in zip(params, snapshot, strict=True):
            p.copy_(saved)
        torch.manual_seed(2026)

    results = []
    for mode in ("full", "selective", "off"):
        reset()
        release()
        configure_activation(model, mode)
        opt = make_optimizer(model, stage)
        record = dict(mode=mode, aa=2048, micro_batch=4, steps=steps)
        try:
            torch.cuda.reset_peak_memory_stats()
            record["loss"] = train_step(model, opt, batch).item()
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(steps):
                loss = train_step(model, opt, batch)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - start) / steps
            assert torch.isfinite(loss) and math.isfinite(record["loss"])
            record.update(peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
                          reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
                          seconds_per_step=dt, aa_per_second=8192 / dt)
        except torch.cuda.OutOfMemoryError:
            record["oom"] = True
        finally:
            opt.zero_grad(set_to_none=True)
            del opt
        results.append(record)
        print("BENCH", stage, record, flush=True)
    reset()
    release()
    ok = [r for r in results if not r.get("oom")]
    for r in ok:
        r["loss_abs_diff"] = abs(r["loss"] - ok[0]["loss"])
    eligible = [r for r in ok if r["peak_GiB"] < 68.]
    return dict(modes=results, fastest_under_68_GiB=min(eligible, key=lambda r: r["seconds_per_step"],
                                                       default=None))


class ForceStructure:
    """Force only the output format on a fresh, untrained LM. Step B remains greedy."""
    def __init__(self, model, tok, task):
        self.model, self.config = model, model.config
        text = discovery_entry(1, "domain") if task == "discovery" else "<frag_position>"
        self.tokens = encode(tok, text) + [tok.eos_token_id]
        self.calls = 0

    def generate_with_grounding(self, tok, **kwargs):
        self.calls += 1
        if kwargs["position_refs"][0] is None:
            # With inputs_embeds, the generated ID prefix starts empty.
            kwargs.update(prefix_allowed_tokens_fn=lambda i, ids: [self.tokens[len(ids)]],
                          max_new_tokens=len(self.tokens))
        return self.model.generate_with_grounding(tok, **kwargs)


def generation(a, model, tok, rows, seqs):
    features = infer.Features(a)
    stats = {}
    for row in rows:
        seq, task = seqs[row["uid"]]["sequence"], row["task"]
        free = infer.predict(model, tok, features, row, seq, a)
        infer.validate(free, task)
        key = row["sample_id"]
        stats[key] = dict(task=task, free_instances=len(free["pred_instances"]),
                          free_abstain=free["pred_abstain"])
        if task == "referring":
            continue
        # Do not mistake an untrained empty prediction for a tested segmentation path.
        forced = ForceStructure(model, tok, task)
        controls = argparse.Namespace(**{**vars(a), "mask_threshold": 0.})
        result = infer.predict(forced, tok, features, row, seq, controls)
        infer.validate(result, task)
        assert result["pred_instances"] and (task != "discovery" or forced.calls == 2)
        stats[key]["constrained"] = result
    return stats


def run_smoke(a, work, report, device):
    report["environment"] = environment()
    seqs, _, rows, long = sample_inputs(a.data_dir)
    store = ESMFeatureStore(a.feature_store)
    categories = precompute(work / "categories", a.model_path, device)
    release()
    prompts = ESMFeatureStore(a.data_dir.parent / "07_stage0_qwen_prompts")
    dataset = stage0.Stage0Dataset(a.data_dir, "train", store, prompts, categories, rows=rows[1:])
    batch = stage0.collate(list(dataset))
    assert len(batch[1]) == 2 and batch[0]["query_mask"].sum(1).max() >= 2
    sam = ProteinSAMV3().to(device)
    out = stage0.forward_batch(sam, batch, device)
    out["loss"].backward()
    check_gradients(sam)
    assert torch.isfinite(out["loss"])
    report["stage0"] = dict(loss=out["loss"].item(), groups=batch[0]["match_groups"])
    sam.save_model(work / "stage0.pt")
    del sam, out, dataset, prompts
    release()
    tok = AutoTokenizer.from_pretrained(a.model_path, local_files_only=True)
    bind_tokens(tok, text_config(a.model_path)["vocab_size"])

    def fresh():
        return ProteinQwen35ForCausalLM.from_qwen35_pretrained(
            a.model_path, tok, architecture_version="v3").to(device)

    ds = SwissProtV2Dataset(tok, rows=rows + [long], feature_store=store, dataset_version="v3",
                             sequences={k: v["sequence"] for k, v in seqs.items()})
    *mixed, long_item = list(ds)
    collate = SwissProtV2Collator(tok)
    long_batch = batch_to(collate([long_item]*4), device)
    for stage in (1, 2):
        model = fresh()
        if stage == 1:
            model.protein_sam.load_state_dict(ProteinSAMV3.load_model(work / "stage0.pt").state_dict())
        else:
            restore_trainables(model, work / "stage1")
        model = configure_stage(model, stage, lora_r=64, lora_alpha=128, lora_dropout=.05)
        configure_activation(model, "full")
        opt = make_optimizer(model, stage)
        losses = {}
        for name, examples in (("mixed", mixed), ("referring", [mixed[0]]), ("negative", [mixed[2]])):
            losses[name] = train_step(model, opt, batch_to(collate(examples), device), check=True).item()
        opt.zero_grad(set_to_none=True)
        del opt
        save_trainables(model, tok, work / f"stage{stage}")
        report[f"stage{stage}"] = dict(losses=losses, **benchmark(model, long_batch, stage, a.benchmark_steps))
        del model
        release()
    model = merge_model(fresh(), work / "stage2")
    report["merge"] = export_merged(model, tok, work / "merged", check=True)
    assert report["merge"]["reload_max_abs"] == 0.
    del model
    release()
    merged = ProteinQwen35ForCausalLM.from_pretrained(work / "merged", local_files_only=True,
                                                      dtype=torch.bfloat16).requires_grad_(False).eval().to(device)
    report["inference"] = generation(a, merged, tok, rows, seqs)
    for stage in ("stage1", "stage2"):
        best = report[stage]["fastest_under_68_GiB"]
        assert best is not None and best["peak_GiB"] < 68., stage
    report["passed"] = True


def elapsed_max(start, device):
    torch.cuda.synchronize()
    elapsed = torch.tensor(time.perf_counter() - start, device=device, dtype=torch.float64)
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    return elapsed.item()


def probe(a, device):
    """Measure collectives and real Stage 1 forward/backward, without writing training checkpoints."""
    start = time.perf_counter()
    dist.init_process_group("nccl")
    try:
        world, rank = dist.get_world_size(), dist.get_rank()
        assert world >= 8 and world % 4 == 0, f'unexpected world={world}'
        report = dict(world=world, bandwidth={}, training={})
        for size in (16, 64, 256):
            x = torch.ones(size * 2**19, device=device, dtype=torch.bfloat16)
            dist.all_reduce(x)
            assert (x == world).all()
            x.zero_()
            dist.all_reduce(x)
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(10):
                dist.all_reduce(x)
            dt = elapsed_max(t, device) / 10
            speed = size * 2**20 / dt / 1.e9
            report["bandwidth"][f"{size}MiB"] = dict(GB_s=speed, bus_GB_s=speed * 2 * (world-1)/world)
            del x
        if rank == 0:
            print("NCCL", report["bandwidth"], flush=True)
        tok = AutoTokenizer.from_pretrained(a.model_path, local_files_only=True)
        model = ProteinQwen35ForCausalLM.from_qwen35_pretrained(a.model_path, tok, architecture_version="v3")
        report["stage0_loaded"] = a.stage0.is_file()
        if report["stage0_loaded"]:
            model.protein_sam.load_state_dict(ProteinSAMV3.load_model(a.stage0).state_dict())
        configure_stage(model, 1)
        configure_activation(model, os.getenv("FRAGLLM_ACT_CKPT", "selective"))
        model = model.train().to(device)
        opt = make_optimizer(model, 1)
        ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index], init_sync=False, broadcast_buffers=False)
        seqs, _, rows, long = sample_inputs(a.data_dir)
        ds = SwissProtV2Dataset(tok, rows=rows + [long], feature_store=a.feature_store, dataset_version="v3",
                                 sequences={k: v["sequence"] for k, v in seqs.items()})
        examples = list(ds)
        batches = [batch_to(SwissProtV2Collator(tok)(examples[i:i+4]), device) for i in (0, 1)]
        for accum in ([1, 2] if a.probe_accum2 else [1]):
            residues = 0
            for step in range(-2, 10):
                if step == 0:
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                for micro in range(accum):
                    batch = batches[(rank + step + micro) % len(batches)]
                    with ddp.no_sync() if micro+1 < accum else nullcontext():
                        with torch.autocast("cuda", torch.bfloat16):
                            loss = ddp(**batch).loss / accum
                        loss.backward()
                    if step >= 0:
                        residues += batch["protein_attention_mask"].sum()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
            dt = elapsed_max(t, device)
            dist.all_reduce(residues)
            peak = torch.tensor(torch.cuda.max_memory_allocated()/2**30, device=device)
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            report["training"][str(accum)] = dict(steps=10, grad_accum=accum, peak_GiB=peak.item(),
                                                   seconds_per_step=dt/10, aa_per_second=residues.item()/dt,
                                                   samples_per_second=10 * accum * 4 * world/dt)
        report["elapsed_s"] = time.perf_counter() - start
        if rank == 0:
            _publish(a.work_dir / "probe.json", report)
            print(json.dumps(report), flush=True)
    finally:
        dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", type=Path, default=default_cache_dir() / "v3_smoke")
    p.add_argument("--feature-store", type=Path, default=default_data_dir().parent / "06_esm2_3b_features")
    p.add_argument("--data-dir", type=Path, default=default_data_dir())
    p.add_argument("--model-path", type=Path, default=default_qwen_path())
    p.add_argument("--benchmark-steps", type=int, default=5)
    p.add_argument("--probe", action="store_true")
    p.add_argument("--probe-accum2", action="store_true")
    p.add_argument("--stage0", type=Path, default=Path("checkpoints/v3_stage0_proteinsam/best.pt"))
    p.set_defaults(max_seq_len=2048, max_new_tokens=256, batch_size=4, mask_threshold=.5,
                   ref_instruction=0, esm_path=None)
    a = p.parse_args()
    if a.benchmark_steps < 1:
        p.error("benchmark steps must be positive")
    a.device = torch.device("cuda", int(os.getenv("LOCAL_RANK", "0")) if a.probe else 0)
    torch.cuda.set_device(a.device)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.manual_seed(42)
    random.seed(42)
    a.work_dir.mkdir(parents=True, exist_ok=True)
    if a.probe:
        return probe(a, a.device)
    report = {"passed": False}
    with tempfile.TemporaryDirectory(dir=a.work_dir, prefix="smoke_") as tmp:
        try:
            run_smoke(a, Path(tmp), report, a.device)
        except Exception as exc:
            report["error"] = repr(exc)
            raise
        finally:
            _publish(a.work_dir / "summary.json", report)
            print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
