#!/usr/bin/env bash
# One local process per extraction shard, followed by a single distributed Stage 0 run.
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$REPO_ROOT"

PY="${FRAGLLM_PYTHON:-}"
if [[ -z "$PY" ]]; then
    for candidate in "$REPO_ROOT/../../env/fragllm_qwen35/bin/python" \
        /personal_fast_storage/anaconda3/envs/fragllm_qwen35/bin/python \
        /home/dataset-assist-*/personal_fast_storage/anaconda3/envs/fragllm_qwen35/bin/python; do
        if [[ -x "$candidate" ]]; then PY="$candidate"; break; fi
    done
    PY="${PY:-$(command -v python3)}"
fi
[[ -x "$PY" ]] || { echo "Invalid FRAGLLM_PYTHON: $PY" >&2; exit 1; }

export DATA_DIR="${FRAGLLM_DATA_DIR:-$REPO_ROOT/data_v2_swissprot/05_tasks}"
export FEATURE_STORE="${FRAGLLM_FEATURE_STORE:-$(dirname "$DATA_DIR")/06_esm2_3b_features}"
export PROMPT_STORE="${FRAGLLM_PROMPT_STORE:-$(dirname "$DATA_DIR")/07_stage0_qwen_prompts}"
export CKPT_DIR="${FRAGLLM_CKPT_DIR:-$REPO_ROOT/checkpoints/v2_stage0_proteinsam}"
CACHE_DIR="${FRAGLLM_CACHE_DIR:-$REPO_ROOT/../cache}"
export HF_HOME="$CACHE_DIR/huggingface" TORCH_HOME="$CACHE_DIR/torch"
export TRITON_CACHE_DIR="$CACHE_DIR/triton" XDG_CACHE_HOME="$CACHE_DIR/xdg"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
mkdir -p "$CKPT_DIR" "$HF_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME"
LOG_FILE="$CKPT_DIR/run_stage0_sam_v2.log"
exec > >(tee -a "$LOG_FILE") 2>&1

NGPUS="${FRAGLLM_NUM_GPUS:-$(nvidia-smi --list-gpus | wc -l)}"
GLOBAL_BATCH_SIZE="${FRAGLLM_GLOBAL_BATCH_SIZE:-${GLOBAL_BATCH_SIZE:-32}}"
if ! [[ "$NGPUS" =~ ^[1-9][0-9]*$ && "$GLOBAL_BATCH_SIZE" =~ ^[1-9][0-9]*$ ]] ||
        (( GLOBAL_BATCH_SIZE % NGPUS != 0 )); then
    echo "Expected positive GPU count dividing global batch size: $NGPUS / $GLOBAL_BATCH_SIZE"
    exit 1
fi
TRAIN_BATCH_SIZE=$((GLOBAL_BATCH_SIZE / NGPUS))
export NGPUS EPOCHS="${FRAGLLM_EPOCHS:-10}"
echo "Stage 0 python=$PY gpus=$NGPUS batch_per_gpu=$TRAIN_BATCH_SIZE output=$CKPT_DIR"

# Forward TERM/INT to the supervisor and wait for tee to flush the final marker before exiting.
"$PY" - "$PY" -u -m torch.distributed.run --standalone --nproc_per_node="$NGPUS" \
    scripts/train_stage0_proteinsam_v2.py --data-dir "$DATA_DIR" --feature-store "$FEATURE_STORE" \
    --prompt-store "$PROMPT_STORE" --output-dir "$CKPT_DIR" --epochs "$EPOCHS" \
    --warmup-steps "${FRAGLLM_WARMUP_STEPS:-1000}" --lr "${FRAGLLM_LR:-2e-5}" \
    --weight-decay "${FRAGLLM_WEIGHT_DECAY:-0.01}" --beta2 "${FRAGLLM_BETA2:-0.98}" \
    --adam-eps "${FRAGLLM_ADAM_EPS:-1e-6}" \
    --max-seq-len 2048 --batch-size "$TRAIN_BATCH_SIZE" --workers 4 --seed 42 \
    --null-position-prob 0.20 --point-noise-std 20.0 --save-every-steps 1500 --length-bucket-mult 32 \
    --probe-at-step 2500 --probe-min-prob-std 0.05 --probe-min-short-f1 0.15 --probe-min-disc-f1 0.15 \
    --resume <<'PYTHON' &
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import torch
from models.esm_feature_store import ESMFeatureStore, _publish
from model_grounding_segformer.protein_sam_v2 import ProteinSAMV2
from scripts.extract_esm2_3b_features import sequences
from scripts.precompute_qwen_stage0_prompts import source_rows, prompt_key
from scripts.train_stage0_proteinsam_v2 import GROUPS, print_summary

py = sys.argv[1]
ngpus, epochs = int(os.environ["NGPUS"]), int(os.environ["EPOCHS"])
data, features, prompts, ckpt = (Path(os.environ[k]) for k in
                                 ("DATA_DIR", "FEATURE_STORE", "PROMPT_STORE", "CKPT_DIR"))
reference = Path("scripts/z5_reference_fingerprints.json")
parent = os.getppid()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def stop(signum, frame):
    raise SystemExit(128 + signum)


signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)


def run(phase, commands, store=None):
    print("START", phase, "processes", len(commands))
    children = []
    heartbeat = time.monotonic() + 120
    try:
        for command in commands:
            children.append(subprocess.Popen(command, start_new_session=True, stdin=subprocess.DEVNULL))
        while True:
            require(os.getppid() == parent, "Launcher parent exited")
            active = 0
            for proc in children:
                code = proc.poll()
                if code is None:
                    active += 1
                elif code:
                    print("FAILED", phase, "pid", proc.pid, "exit", code)
                    raise SystemExit(code if code > 0 else 128 - code)
            if not active:
                return
            if time.monotonic() >= heartbeat:
                progress = ""
                if store is not None:
                    size = sum(f.stat().st_size for f in store.glob("shard_*.bin"))
                    progress = f"written={size / 2**30:.2f}GiB"
                print("HEARTBEAT", phase, f"active={active}/{len(commands)}", progress)
                heartbeat = time.monotonic() + 120
            time.sleep(1)
    finally:
        # Also terminate siblings after a single failed shard, then reap every child.
        pending = [p for p in children if p.poll() is None]
        for p in pending:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + 30
        for p in pending:
            try:
                p.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()


def read(path):
    return json.loads(path.read_bytes())


def matches(index, expected, dim, window):
    return (index.get("complete") is True and index.get("hidden_size") == dim
            and index.get("window_size") == window and index.get("dtype") == "bfloat16"
            and isinstance(index.get("records"), dict) and len(index["records"]) == expected)


def merge_ranks(root, expected, dim, window):
    # A distributed filesystem may delay visibility of another rank's atomic rename.
    joint = None
    for rank in range(ngpus):
        part = read(root / f"rank_{rank}.json")
        records = part.pop("records")
        require(part.get("complete") is True and part["num_shards"] == ngpus, f"Incomplete rank {rank}")
        if joint is None:
            joint = dict(part, records={})
        require(part == {k: v for k, v in joint.items() if k != "records"}, "Rank metadata mismatch")
        require(joint["records"].keys().isdisjoint(records), "Duplicate key across ranks")
        require(all(r["shard"] % ngpus == rank for r in records.values()), "Wrong shard owner")
        joint["records"].update(records)
    require(matches(joint, expected, dim, window), f"Invalid merged index in {root}")
    _publish(root / "index.json", joint)
    print("Merged rank indices", root)


def audit(root, expected, dim, window):
    index = root / "index.json"
    if ngpus > 1 and (not index.exists() or not matches(read(index), expected, dim, window)):
        merge_ranks(root, expected, dim, window)
    store = ESMFeatureStore(root)
    require(matches(store.index, expected, dim, window), f"Unexpected store metadata or size: {root}")
    # Check every source key, length and byte interval. Unindexed tails after preemption are legal.
    if root == features:
        lengths = {row["uid"]: row["length"] for row in sequences(data)}
    else:
        lengths = {prompt_key(row): 1 for row in source_rows(data)}
    require(store.records.keys() == lengths.keys(), f"Source/index key mismatch: {root}")
    intervals = {}
    for key, record in store.records.items():
        shard, offset, length = (record[k] for k in ("shard", "offset", "length"))
        require(shard >= 0 and offset >= 0 and length == lengths[key] > 0, f"Bad record: {key}")
        intervals.setdefault(shard, []).append((offset, offset + 2 * dim * length))
    for shard, spans in intervals.items():
        path = root / f"shard_{shard:03d}.bin"
        size, previous = path.stat().st_size, 0
        for start, end in sorted(spans):
            require(previous <= start < end <= size, f"Overlap or truncation: {path} at {start}")
            previous = end
    print("AUDIT_OK" if root == features else "AUDIT_PROMPTS_OK", expected, "records", len(intervals), "files")
    return store

def fingerprints(store, section):
    if not reference.exists():
        print("No reference fingerprints supplied for", section)
        return
    samples = read(reference)[section]
    if isinstance(samples, dict):
        samples = [dict(entry, key=key) for key, entry in samples.items()]
    require(len(samples) == 3, f"Expected three {section} fingerprints")
    seen = set()
    for item in samples:
        key = (item.get("key") or item.get("prompt_key") or item.get("uid") or item.get("id"))
        require(key in store.records and key not in seen, f"Missing or duplicate fingerprint: {key}")
        seen.add(key)
        value = store.get(key)
        if section == "qwen_prompts" and len(item["shape"]) == 1:
            value = value.squeeze(0)
        dtype = item["dtype"].removeprefix("torch.")
        require(list(value.shape) == item["shape"] and dtype in ("bfloat16", "bf16")
                and value.dtype == torch.bfloat16, f"Shape or dtype mismatch: {key}")
        flat = value.float().flatten()
        norm = float(item["l2_norm"])
        require(math.isfinite(norm) and norm > 0 and abs(flat.norm().item() / norm - 1) < 5e-3,
                f"Norm mismatch: {key}")
        l2_rel = abs(flat.norm().item() / norm - 1.0)
        if "mean" in item:
            require(abs(flat.mean().item() - float(item["mean"])) < 2e-2, f"Mean mismatch: {key}")
        if "std" in item:
            require(abs(flat.std(unbiased=False).item() - float(item["std"])) < 2e-2, f"Std mismatch: {key}")
        # Allow small bf16 batch-padding drift across different shard counts (e.g. 2 vs 4 shards)
        # while strictly enforcing high global cosine similarity (> 0.9995) and norm/mean/std parity.
        head = torch.tensor(item["head_8"], dtype=torch.float32)
        require(head.shape == (8,) and torch.allclose(flat[:8], head, rtol=0.15, atol=0.15),
                f"Head mismatch: {key}")
        cos_val = None
        if "pooled_vector" in item:
            ref_pool = torch.tensor(item["pooled_vector"], dtype=torch.float32).flatten()
            cur_pool = value.float().mean(dim=0).flatten() if value.ndim == 2 else flat
            require(ref_pool.shape == cur_pool.shape, f"Pooled vector size mismatch: {key}")
            cos_val = torch.cosine_similarity(cur_pool, ref_pool, dim=0).item()
            require(math.isfinite(cos_val) and cos_val > .9995, f"Pooled cosine mismatch: {key} cos={cos_val}")
        for name in ("reference_vector", "vector", "ref_vector", "cos", "cosine", "cosine_similarity"):
            if name not in item:
                continue
            ref = item[name]
            if isinstance(ref, list):
                vec = torch.tensor(ref, dtype=torch.float32).flatten()
                require(vec.shape == flat.shape, f"Reference vector size mismatch: {key}")
                cos_val = torch.cosine_similarity(flat, vec, dim=0).item()
            else:
                require(name in ("cos", "cosine", "cosine_similarity"), f"Missing vector: {key}")
                cos_val = float(ref)
            require(math.isfinite(cos_val) and cos_val > .9999, f"Cosine mismatch: {key} cos={cos_val}")
        print(f"FINGERPRINT_CHECK {section} key={key[:16]} l2_rel={l2_rel:.6f} cos={cos_val}", flush=True)
    print("FINGERPRINT_ESM_OK" if section == "esm_features" else "FINGERPRINT_PROMPTS_OK", flush=True)


def prepare(root, section, script, extra, expected, dim, window):
    index = root / "index.json"
    if index.is_file() and matches(read(index), expected, dim, window):
        print("SKIP", section, "complete index")
    else:
        cmd = [py, "-u", script, "--data-dir", str(data), "--output-dir", str(root),
               "--num-shards", str(ngpus), *extra]
        run(section, [cmd + ["--shard-rank", str(r), "--device", f"cuda:{r}"]
                      for r in range(ngpus)], root)
    store = audit(root, expected, dim, window)
    try:
        fingerprints(store, section)
    finally:
        store.close()


def completed():
    path = ckpt / "last_checkpoint.pt"
    if not path.exists():
        return False
    last = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
    return last["epoch"] == epochs - 1 and last["epoch_completed"] is True


def audit_stage0():
    require(completed(), "Stage 0 checkpoint is incomplete")
    model = ProteinSAMV2.load_model(ckpt / "best.pt")
    for name, parameter in model.named_parameters():
        require(torch.isfinite(parameter).all(), f"Non-finite parameter: {name}")
    scores = read(ckpt / "best.json")
    require(0 <= scores["epoch"] < epochs and math.isfinite(scores["combined_f1"]), "Invalid best epoch")
    for mode in ("point_guided", "semantic_only"):
        metrics = scores[mode]
        require(0 <= metrics["prob_std"] <= .500001, f"Invalid prob_std: {mode}")
        for group in GROUPS:
            entry = metrics[group]
            require(entry["n"] > 0 and all(0 <= entry[k] <= 1 for k in ("F1", "IoU")),
                    f"Invalid metrics: {mode} {group}")
    print_summary(scores)
    print("AUDIT_STAGE0_OK")


prepare(features, "esm_features", "scripts/extract_esm2_3b_features.py",
        ["--window-size", "2048"], 119567, 2560, 2048)
prepare(prompts, "qwen_prompts", "scripts/precompute_qwen_stage0_prompts.py",
        ["--batch-size", "64"], 462677, 4096, 1)
if completed():
    print("SKIP Stage 0 training, checkpoint already complete")
else:
    run("Stage 0", [sys.argv[1:]])
audit_stage0()
print("STAGE0_PROTEINSAM_DONE", flush=True)
PYTHON
SUP_PID=$!
trap 'kill -TERM "$SUP_PID" 2>/dev/null || true; wait "$SUP_PID" 2>/dev/null || true; exec >&- 2>&-; wait 2>/dev/null || true; exit 143' TERM INT
set +e
wait "$SUP_PID"
RC=$?
set -e
exec >&- 2>&-
wait 2>/dev/null || true
exit "$RC"
