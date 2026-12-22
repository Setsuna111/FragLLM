"""Single-A100 acceptance test. No formal training or writes to model/data directories."""
import argparse
from collections import Counter
import gc
import importlib
import inspect
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
import uuid

if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from dataset.swissprot_v2_dataset import (DATA, QWEN, ESM, default_data_dir, default_qwen_path,
                                         default_esm_path, default_cache_dir, REJECTION, SwissProtV2Dataset,
                                         SwissProtV2Collator, task_rows, chat_prefix)
from models.esm_feature_store import ESMFeatureStore
from models.protein_qwen35 import ProteinQwen35ForCausalLM
from model_grounding_segformer.protein_sam_v2 import ProteinSAMV2, decode_masks_to_spans
from scripts.extract_esm2_3b_features import extract, sequences
from scripts.precompute_qwen_stage0_prompts import precompute, prompt_key
from scripts.train_stage0_proteinsam_v2 import (Stage0Dataset, collate, update, evaluate,
                                                build_stage0_optimizer, combined_f1, lr_factor)
from scripts.train_fragllm_v2 import (configure_stage, optimizer_groups, save_trainables,
                                      restore_trainables, backbone)
from scripts.merge_lora_v2 import merge_model, export_merged, probe

DEVICE = torch.device("cuda", 0)


def environment():
    import transformers.models.qwen3_5.modeling_qwen3_5 as q
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with bfloat16 required")
    info = {"device": torch.cuda.get_device_name(), "torch": torch.__version__}
    for module in ("fla", "causal_conv1d", "flash_attn"):
        try:
            info[module] = getattr(importlib.import_module(module), "__version__", "available")
        except (ImportError, OSError, RuntimeError) as e:
            info[module] = str(e)
    for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule",
                 "causal_conv1d_fn", "causal_conv1d_update"):
        fn = getattr(q, name)
        impl = inspect.getclosurevars(fn).nonlocals.get("implementation", inspect.unwrap(fn))
        info[name] = f"{impl.__module__}.{impl.__name__}"
    return info


def sample_inputs(root):
    refs = list(islice(task_rows(root, "train", "referring"), 3000))
    pocket = next(r for r in refs if r["is_discontinuous"] and 64 <= r["length"] <= 340)
    point = next(r for r in refs if r["residue_count"] == 1 and r["length"] <= 340)
    short = next(r for r in refs if r["length"] < 140)
    long = next(r for r in refs if 2048 <= r["length"] <= 3100 and
                r["spans"][-1][1] - r["spans"][0][0] <= 1536)
    pos = neg = None
    for row in task_rows(root, "train", "grounding"):
        if row["is_positive"] and row["uid"] == pocket["uid"] and row["has_discontinuous_target"]:
            pos = row
        if not row["is_positive"] and row["length"] <= 400:
            neg = row
        if pos and neg:
            break
    assert pos and neg
    disc = next(r for r in task_rows(root, "train", "discovery")
                if 2 <= r["num_targets"] <= 5 and r["length"] <= 340)
    # Reserve two of the 16 proteins and 64 prompts for genuine held-out evaluation.
    val_rows = [next(r for r in task_rows(root, "val", task)
                     if r["length"] <= 340 and not r.get("is_temporal_new")
                     and (task == "referring" or 2 <= r["num_targets"] <= 5))
                for task in ("grounding", "referring")]
    val_uids = {r["uid"] for r in val_rows}
    selected = {r["uid"] for r in (pocket, point, short, long, pos, neg, disc)} | val_uids
    for uid, _ in Counter(r["uid"] for r in refs if r["length"] <= 2100).most_common():
        selected.add(uid)
        if len(selected) == 16:
            break
    unique = {prompt_key(r): r for r in val_rows}
    for r in [point, pos, pocket, *refs]:
        if r["uid"] in selected:
            unique.setdefault(prompt_key(r), r)
        if len(unique) == 64:
            break
    seqs = {}
    for row in sequences(root):
        split = "val" if row["uid"] in val_uids else "train"
        if row["uid"] in selected and row["split"] == split:
            seqs[row["uid"]] = row
        if len(seqs) == 16:
            break
    assert len(seqs) == 16 and len(unique) == 64
    return seqs, list(unique.values()), [pocket, pos, neg, disc], long


def stage0(a, work, store, rows):
    n = precompute(rows, work / "prompts", a.model_path, max_samples=64, device=DEVICE)
    assert n == 64
    prompts = ESMFeatureStore(work / "prompts")
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]

    # Exercise both hybrid branches without depending on a particular random draw.
    def train_data(prob):
        return Stage0Dataset(a.data_dir, "train", store, prompts, rows=train_rows,
                             mode="hybrid", null_position_prob=prob)

    guided, semantic = train_data(0.), train_data(1.)
    batch = collate([guided[0], guided[1], semantic[2], semantic[3]])
    positions = batch[-1]
    assert (positions >= 0).any() and (positions == -1).any()
    sam = ProteinSAMV2().to(DEVICE)
    opt = build_stage0_optimizer(sam, lr=2e-5, weight_decay=0.01, beta2=0.98, adam_eps=1e-6)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: lr_factor(i, 2, 5))

    @torch.no_grad()
    def fixed_loss():
        x, valid, p, y, _, points = (t.to(DEVICE) for t in batch)
        with torch.autocast("cuda", torch.bfloat16):
            return sam.eval()(x, valid, p, y, point_positions=points)["loss"].item()

    before = fixed_loss()
    losses = [update(sam, batch, opt, sched, DEVICE, check_grad=True) for _ in range(5)]
    after = fixed_loss()
    assert all(math.isfinite(loss) for loss in [before, *losses, after])
    assert after < before, (before, losses, after)

    def validate(mode):
        data = Stage0Dataset(a.data_dir, "val", store, prompts, rows=val_rows, mode=mode)
        loader = torch.utils.data.DataLoader(data, batch_size=4, collate_fn=collate)
        return evaluate(sam, loader, DEVICE)

    point, sem = validate("point_guided"), validate("semantic_only")
    assert point["Overall"]["n"] > sem["Overall"]["n"] == len(val_rows)
    sam.save_model(work / "stage0.pt")
    toy = torch.tensor([[0., 1., 0., 1., 1.]], device=DEVICE)
    assert decode_masks_to_spans(toy, torch.ones_like(toy)) == [[(1, 2), (3, 5)]]
    return dict(prompts=n, losses=losses, before=before, after=after, decreased=after < before,
                point_positions=positions.tolist(), point_guided=point["Overall"],
                semantic_only=sem["Overall"], combined_f1=combined_f1(point, sem))


def to_gpu(item):
    if isinstance(item, dict):
        return {k: to_gpu(v) for k, v in item.items()}
    if isinstance(item, list):
        return [to_gpu(v) for v in item]
    return item.to(DEVICE) if isinstance(item, torch.Tensor) else item


def release():
    gc.collect()
    torch.cuda.empty_cache()


def snapshot_tables(model, opt, stage):
    base = backbone(model)
    tables = (base.get_input_embeddings(), base.get_output_embeddings())
    params = {p for group in opt.param_groups for p in group["params"]}
    assert params == {p for p in model.parameters() if p.requires_grad}
    for layer in tables:
        assert not layer.base_weight.requires_grad and layer.base_weight not in params
        assert layer.base_weight.grad is None and layer.extra_weight in params
    assert sum(p.numel() for p in base.token_tables) == 40960
    trainable = sum(p.numel() for p in params)
    # Qwen3.5-9B with the two-way SAM, plus rank-32 LoRA in Stage 2.
    assert trainable == {1: 313_712_401, 2: 393_928_465}[stage], trainable
    # Keep the exact pre-step snapshot off GPU, outside the throughput benchmark.
    return trainable, [t.base_weight.detach().to("cpu", copy=True) for t in tables]


def verify_tables(model, opt, before):
    base = backbone(model)
    for layer, frozen in zip((base.get_input_embeddings(), base.get_output_embeddings()), before):
        w = layer.base_weight
        assert w.grad is None and w not in opt.state and frozen.shape == w.shape
        assert opt.state[layer.extra_weight]["exp_avg"].shape == (5, base.config.hidden_size)
        for chunk, saved in zip(w.detach().split(4096), frozen.split(4096)):
            assert torch.equal(chunk.cpu(), saved), "frozen vocabulary changed after update"


def grad_checks(base):
    rows = []
    for name, layer in (("embed_tokens", base.get_input_embeddings()),
                        ("lm_head", base.get_output_embeddings())):
        assert layer.base_weight.grad is None, f"{name}.base_weight has a gradient"
        grad = layer.extra_weight.grad
        assert grad is not None and torch.isfinite(grad).all(), f"{name}.extra_weight gradient"
        rows.append(grad.float().norm(dim=1))
    # Both input placeholders are exactly replaced by adapter outputs, so the
    # five row-wise signals must be checked across the two untied tables.
    assert (rows[0] + rows[1] > 0).all(), "embed_tokens/lm_head missing new token gradient"
    assert (rows[0][2:] > 0).all(), "embed_tokens missing non-placeholder gradient"
    names = (*base.extra_modules, "fragment_adapter.global_selector.query_proj",
             "fragment_adapter.global_selector.key_proj",
             "fragment_adapter.position_encoder.position_score_bias",
             "fragment_adapter.position_encoder.direction_score_bias")
    maxima = {}
    for name in names:
        grads = [p.grad.detach().abs().amax() for p in base.get_submodule(name).parameters()
                 if p.grad is not None]
        assert grads, f"{name}: missing gradients"
        peak = torch.stack(grads).amax()
        assert torch.isfinite(peak) and peak > 0, f"{name}: max |grad| = {peak.item()}"
        maxima[name] = peak.item()
    print("max |grad|", maxima, flush=True)
    return [r.tolist() for r in rows]


def train_step(model, batch, opt, check=False):
    model.train()
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", torch.bfloat16):
        loss = model(**batch).loss
    loss.backward()
    stats = grad_checks(backbone(model)) if check else None
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    return loss.detach(), stats


def optimizer(model, stage):
    return torch.optim.AdamW(optimizer_groups(model, 5e-5, 1e-5 if stage == 1 else 5e-5),
                             foreach=False)


def benchmark(model, example, tok, steps):
    results = []
    opt = optimizer(model, 2)
    for width in (1536, 2048):
        item = example(width)
        assert len(item["sequence"]) == width
        for count in (1, 2, 4):
            entry = dict(aa=width, micro_batch=count, steps=steps)
            try:
                batch = to_gpu(SwissProtV2Collator(tok)([item] * count))
                train_step(model, batch, opt)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t = time.perf_counter()
                for _ in range(steps):
                    train_step(model, batch, opt)
                torch.cuda.synchronize()
                seconds = (time.perf_counter() - t) / steps
                entry.update(peak_GiB=torch.cuda.max_memory_allocated()/2**30,
                             seconds_per_step=seconds, residues_per_second=width * count / seconds)
            except torch.cuda.OutOfMemoryError:
                entry["oom"] = True
            finally:
                opt.zero_grad(set_to_none=True)
                batch = None
                release()
            print(entry, flush=True)
            results.append(entry)
    return results


def validate_mask(item, length, offset):
    probs, mask, spans = item["probs"], item["mask"], item["spans"]
    assert probs.shape == mask.shape == (length,) and mask.dtype == torch.bool
    assert torch.isfinite(probs).all() and ((0 <= probs) & (probs <= 1)).all()
    assert item["absolute_spans"] == [(s + offset, e + offset) for s, e in spans]
    reconstructed = torch.zeros_like(mask)
    for s, e in spans:
        assert 0 <= s < e <= length
        reconstructed[s:e] = True
    assert torch.equal(reconstructed, mask)


@torch.no_grad()
def generation(model, tok, examples, report=None, max_new_tokens=320):
    model.eval()
    report = {} if report is None else report
    collator = SwissProtV2Collator(tok, inference=True)
    inputs = to_gpu(collator(examples))
    finite = []
    # Inspect raw logits before the generation processors mask disallowed tokens.
    handle = model.get_output_embeddings().register_forward_hook(
        lambda module, args, logits: finite.append(torch.isfinite(logits).all()))
    try:
        out = model.generate_with_grounding(tok, **inputs, max_new_tokens=max_new_tokens,
                                            min_new_tokens=1, do_sample=False, use_cache=True)
    finally:
        handle.remove()
    texts = out["generated_texts"]
    spans = [[m["absolute_spans"] for m in row] for row in out["per_sample_masks"]]
    assert len(texts) == len(spans) == len(examples) == 4
    checks = dict(referring=bool(texts[0].split(tok.eos_token)[0].strip()) and not spans[0],
                  positive=any(len(s) >= 2 for s in spans[1]),
                  negative=not spans[2] and REJECTION in texts[2],
                  discovery=len(spans[3]) >= 2 and texts[3].count("<region_end>") >= 2)
    report.update(free_generation=checks, texts=texts, absolute_spans=spans, interface={})
    assert finite and torch.stack(finite).all(), "non-finite free generation logits"
    assert all(t.replace(tok.eos_token, "").replace(tok.pad_token, "").strip() for t in texts)
    for example, row in zip(examples, out["per_sample_masks"]):
        for item in row:
            validate_mask(item, len(example["sequence"]), example["window_start"])
    report["interface"]["free_finite_nonempty"] = True

    # Give a single prompt a known nonzero origin so a missing offset cannot pass.
    offset = 17
    length = len(examples[1]["sequence"])
    one = to_gpu(collator([dict(examples[1], window_start=offset)]))
    position = model.config.frag_position_id

    def force(token, count, threshold=.5):
        return model.generate_with_grounding(
            tok, **one, max_new_tokens=count, do_sample=False, use_cache=True, threshold=threshold,
            prefix_allowed_tokens_fn=lambda i, ids: [token])

    # This offset-only probe deliberately includes every valid residue. An
    # untrained SAM may otherwise return [] and never exercise the coordinate map.
    first = force(position, 1, threshold=0.)["per_sample_masks"]
    assert len(first) == len(first[0]) == 1
    validate_mask(first[0][0], length, offset)
    assert first[0][0]["absolute_spans"] == [(offset, offset + length)]
    report["interface"]["forced_first_token"] = True
    report["forced_first_absolute_spans"] = first[0][0]["absolute_spans"]

    pair = force(position, 2)["per_sample_masks"]
    assert len(pair) == 1 and len(pair[0]) == 2
    for item in pair[0]:
        validate_mask(item, length, offset)
    for key in ("mask", "probs"):
        assert pair[0][0][key].data_ptr() != pair[0][1][key].data_ptr()
    report["interface"]["two_independent_masks"] = True

    plain = tok.encode("No", add_special_tokens=False)[0]
    assert plain != position
    text_only = force(plain, 1)
    assert text_only["per_sample_masks"] == [[]] and text_only["generated_texts"][0].strip()
    report["interface"]["text_only"] = True
    return report


def run(a, work, report):
    report["environment"] = environment()
    seqs, prompts, mixed, long = sample_inputs(a.data_dir)
    extract(seqs.values(), work / "esm", a.esm_path, device=DEVICE)
    store = ESMFeatureStore(work / "esm")
    for uid, row in seqs.items():
        full = store.get(uid)
        assert full.shape == (row["length"], 2560) and full.dtype == torch.bfloat16
        assert torch.equal(store.get(uid, 1, min(len(full), 17)), full[1:17])
    report["esm_lengths"] = {k: v["length"] for k, v in seqs.items()}
    release()
    tok = AutoTokenizer.from_pretrained(a.model_path, local_files_only=True)

    def fresh():
        return ProteinQwen35ForCausalLM.from_qwen35_pretrained(a.model_path, tok).to(DEVICE)

    base = fresh().eval()
    assert not base.missing_keys
    with torch.no_grad():
        for param in base.parameters():
            for piece in param.flatten().split(16 << 20):
                if not torch.isfinite(piece).all():
                    raise ValueError("non-finite weights")
        ids = torch.tensor([chat_prefix(tok, "Name a common amino acid.")], device=DEVICE)
        result = base.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                               max_new_tokens=24, do_sample=False)
        answer = tok.decode(result[0, ids.size(1):], skip_special_tokens=True)
        assert answer.strip()
    report["qwen"] = dict(missing_keys=base.missing_keys, text=answer,
                          attention=base.config._attn_implementation)
    del base
    release()
    report["stage0"] = stage0(a, work, store, prompts)
    release()

    def dataset(rows, width=2048):
        return SwissProtV2Dataset(tok, "train", feature_store=store, rows=rows,
                                  sequences={k: s["sequence"] for k, s in seqs.items()}, max_seq_len=width)

    examples = list(dataset(mixed))
    inputs = to_gpu(SwissProtV2Collator(tok)(examples))
    model = fresh()
    assert len(model.modality_adapter) == 4 and model.config.adapter_dropout == .1
    with torch.no_grad():
        features = inputs["protein_features"][inputs["protein_attention_mask"].bool()][:8]
        projected = model.eval().modality_adapter(features.to(model.modality_adapter[0].weight)).float()
        torch.testing.assert_close(projected.norm(dim=-1), torch.ones(len(projected), device=DEVICE),
                                   atol=5e-3, rtol=0.)
        assert projected.min() < 0 < projected.max()
    model.protein_sam.load_state_dict(ProteinSAMV2.load_model(work / "stage0.pt").state_dict())
    configure_stage(model, 1)
    model.activation_checkpointing_enable({"use_reentrant": False})
    opt = optimizer(model, 1)
    count, frozen = snapshot_tables(model, opt, 1)
    report["stage1"] = dict(trainable_params=count)
    losses = []
    for _ in range(5):
        loss, grads = train_step(model, inputs, opt, check=True)
        losses.append(loss.item())
    verify_tables(model, opt, frozen)
    del frozen
    report["stage1"].update(losses=losses, token_grad_norms=grads, frozen_tables_unchanged=True)
    save_trainables(model, tok, work / "stage1")
    del model, opt
    release()

    base = fresh()
    restore_trainables(base, work / "stage1")
    model = configure_stage(base, 2)
    base.activation_checkpointing_enable({"use_reentrant": False})
    opt = optimizer(model, 2)
    count, frozen = snapshot_tables(model, opt, 2)
    report["stage2"] = dict(trainable_params=count)
    loss, grads = train_step(model, inputs, opt, check=True)
    verify_tables(model, opt, frozen)
    del frozen
    report["stage2"]["frozen_tables_unchanged"] = True
    assert any("lora_B" in k and p.grad is not None and p.grad.abs().max() > 0
               for k, p in model.named_parameters())
    opt.zero_grad(set_to_none=True)
    save_trainables(model, tok, work / "stage2")
    size = (work / "stage2/non_lora_trainables.pt").stat().st_size
    assert size < base.config.orig_vocab_size * base.config.hidden_size * 2
    check_batch = {k: v for k, v in inputs.items() if k not in ("labels", "target_masks")}
    before = probe(model.eval(), check_batch)
    del model, opt, base
    release()
    model = merge_model(fresh(), work / "stage2")
    torch.testing.assert_close(probe(model, check_batch), before, atol=.02, rtol=.01)
    stats = export_merged(model, tok, work / "merged", batch=check_batch)
    report["stage2"].update(loss=loss.item(), export_bytes=size, token_grad_norms=grads, **stats)
    del model
    release()
    merged = ProteinQwen35ForCausalLM.from_pretrained(work / "merged", local_files_only=True,
                                                      dtype=torch.bfloat16).requires_grad_(False).to(DEVICE)
    report["generation"] = {}
    generation(merged, tok, examples, report["generation"])
    del merged
    release()

    base = fresh()
    model = configure_stage(base, 2)
    restore_trainables(model, work / "stage2")
    base.activation_checkpointing_enable({"use_reentrant": False})
    report["benchmark"] = benchmark(model, lambda w: dataset([long], w)[0], tok, a.benchmark_steps)
    report["passed"] = (report["stage0"]["decreased"]
                        and all(report["generation"]["interface"].values())
                        and all(not r.get("oom") for r in report["benchmark"] if r["micro_batch"] == 1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", type=Path, default=default_cache_dir() / "gpu_smoke_tmp")
    p.add_argument("--model-path", type=Path, default=default_qwen_path())
    p.add_argument("--esm-path", type=Path, default=default_esm_path())
    p.add_argument("--data-dir", type=Path, default=default_data_dir())
    p.add_argument("--benchmark-steps", type=int, default=20)
    p.add_argument("--keep", action="store_true", help="also keep intermediate checkpoints")
    a = p.parse_args()
    random.seed(42)
    torch.manual_seed(42)
    work = a.work_dir / ("run-" + uuid.uuid4().hex)
    work.mkdir(parents=True)
    report = {"passed": False}
    try:
        run(a, work, report)
    except Exception as err:
        report["error"] = repr(err)
        raise
    finally:
        summary = a.work_dir / (work.name + ".json")
        summary.write_text(json.dumps(report, indent=2))
        print(summary, flush=True)
        if not a.keep:
            shutil.rmtree(work)
    if not report["passed"]:
        raise SystemExit("Some acceptance checks failed. See summary JSON.")


if __name__ == "__main__":
    main()
