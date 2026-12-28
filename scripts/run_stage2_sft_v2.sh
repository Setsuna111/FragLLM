#!/usr/bin/env bash
# Single-line job entrypoint: bash /path/to/fragllm/scripts/run_stage2_sft_v2.sh
set -euo pipefail
unset LOCAL_RANK RANK WORLD_SIZE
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
export STAGE1_DIR="${FRAGLLM_STAGE1_DIR:-$REPO_ROOT/checkpoints/v2_stage1_align}"
export MODEL_PATH="${FRAGLLM_QWEN_PATH:-$REPO_ROOT/../pretrained_model/Qwen3.5-9B}"
export CKPT_DIR="${FRAGLLM_CKPT_DIR:-$REPO_ROOT/checkpoints/v2_stage2_sft}"
export MERGED_DIR="${FRAGLLM_MERGED_DIR:-$REPO_ROOT/checkpoints/v2_stage2_merged}"
CACHE_DIR="${FRAGLLM_CACHE_DIR:-$REPO_ROOT/../cache}"
export HF_HOME="$CACHE_DIR/huggingface" TORCH_HOME="$CACHE_DIR/torch"
export TRITON_CACHE_DIR="${FRAGLLM_TRITON_CACHE_DIR:-/tmp/fragllm_triton_cache}" XDG_CACHE_HOME="$CACHE_DIR/xdg"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export SAFETENSORS_FAST_GPU=1 TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export DS_IGNORE_CUDA_DETECTION=1 DS_SKIP_CUDA_CHECK=1
mkdir -p "$CKPT_DIR" "$HF_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME"
export DONE_MARKER="${FRAGLLM_DONE_MARKER:-STAGE2_SFT_DONE}"
NGPUS="${FRAGLLM_NUM_GPUS:-4}"
[[ "$NGPUS" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid GPU count: $NGPUS" >&2; exit 1; }
exec > >(tee -a "$CKPT_DIR/run_stage2_sft_v2.log") 2>&1
TEE_PID=$!
echo "Stage 2 python=$PY gpus=$NGPUS output=$CKPT_DIR"

train_args=()
case "${FRAGLLM_SAVE_EVAL_MILESTONES:-0}" in
    1|true) train_args+=(--save-eval-milestones) ;;
esac

# The supervisor checks local artifacts before spawning torchrun in its own process group.
"$PY" - "$PY" -u -m torch.distributed.run --standalone --nproc_per_node="$NGPUS" \
    scripts/train_fragllm_v2.py --stage 2 --model-path "$MODEL_PATH" --data-dir "$DATA_DIR" \
    --feature-store "$FEATURE_STORE" --stage1 "$STAGE1_DIR" --output-dir "$CKPT_DIR" \
    --max-seq-len "${FRAGLLM_MAX_SEQ_LEN:-2048}" --batch-size "${FRAGLLM_BATCH_SIZE:-4}" \
    --grad-accum "${FRAGLLM_GRAD_ACCUM:-4}" --workers "${FRAGLLM_WORKERS:-4}" \
    --lr "${FRAGLLM_LR:-5e-5}" --sam-lr "${FRAGLLM_SAM_LR:-1e-5}" \
    --length-bucket-mult "${FRAGLLM_LENGTH_BUCKET_MULT:-32}" --seed "${FRAGLLM_SEED:-42}" \
    --epochs "${FRAGLLM_EPOCHS:-3}" --lora-r "${FRAGLLM_LORA_R:-32}" \
    --lora-alpha "${FRAGLLM_LORA_ALPHA:-64}" --lora-dropout "${FRAGLLM_LORA_DROPOUT:-0.1}" \
    --weight-decay "${FRAGLLM_WEIGHT_DECAY:-0.0}" --position-loss-weight "${FRAGLLM_POS_LOSS_WEIGHT:-5.0}" \
    --disjoint-mask-repulsion "${FRAGLLM_DISJOINT_MASK_REPULSION:-0.0}" \
    --patience "${FRAGLLM_PATIENCE:-2}" --save-steps "${FRAGLLM_SAVE_STEPS:-0}" \
    --save-total-limit "${FRAGLLM_SAVE_TOTAL_LIMIT:-3}" \
    --referring-weight "${FRAGLLM_REF_WEIGHT:-1.0}" --grounding-weight "${FRAGLLM_GRD_WEIGHT:-1.0}" \
    --discovery-weight "${FRAGLLM_DISC_WEIGHT:-1.0}" --ligand-boost "${FRAGLLM_LIGAND_BOOST:-1.0}" \
    --hard-neg-boost "${FRAGLLM_HARD_NEG_BOOST:-1.0}" --easy-neg-boost "${FRAGLLM_EASY_NEG_BOOST:-1.0}" \
    --discovery-complex-boost "${FRAGLLM_DISC_COMPLEX_BOOST:-1.0}" \
    --max-sample-weight "${FRAGLLM_MAX_SAMPLE_WEIGHT:-0.0}" \
    "${train_args[@]}" --resume -- \
    "$PY" -u scripts/merge_lora_v2.py --model-path "$MODEL_PATH" --checkpoint "$CKPT_DIR" \
    --output-dir "$MERGED_DIR" --device "${FRAGLLM_MERGE_DEVICE:-cuda}" --check <<'PYTHON' &
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys

from scripts.train_fragllm_v2 import audit_stage1

parent = os.getppid()
ckpt = Path(os.environ["CKPT_DIR"])
merged = Path(os.environ["MERGED_DIR"])
marker = merged / ".merge_verified"
stage2_files = ("adapter_model.safetensors", "adapter_config.json", "non_lora_trainables.pt",
                "stage2_summary.json", "config.json")


def stop(signum, frame):
    raise SystemExit(128 + signum)


signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)


def preflight():
    index_path = Path(os.environ["FEATURE_STORE"]) / "index.json"
    index = json.loads(index_path.read_bytes())
    if not (index.get("complete") is True and index.get("hidden_size") == 2560
            and index.get("window_size") == 2048 and index.get("dtype") == "bfloat16"
            and isinstance(index.get("records"), dict) and len(index["records"]) == 119567):
        raise ValueError(f"Invalid ESM feature index: {index_path}")
    config = Path(os.environ["MODEL_PATH"]) / "config.json"
    if not config.is_file():
        raise FileNotFoundError(config)
    audit_stage1(os.environ["STAGE1_DIR"])
    print("Stage 2 preflight OK", flush=True)


def nonempty(path):
    return path.is_file() and path.stat().st_size > 0


def stage2_summary():
    if not all(nonempty(ckpt / name) for name in stage2_files):
        return None
    try:
        summary = json.loads((ckpt / "stage2_summary.json").read_bytes())
    except ValueError:
        return None
    if not isinstance(summary, dict) or summary.get("stage") != 2:
        return None
    step, loss, best = (summary.get(key) for key in ("global_step", "eval_loss", "best_model_checkpoint"))
    if (type(step) is int and step > 0 and type(loss) in (float, int) and math.isfinite(loss)
            and isinstance(best, str) and best.strip()):
        return summary
    return None


def merged_weights():
    if not all(nonempty(merged / name) for name in ("config.json", "tokenizer.json")):
        return []
    single = merged / "model.safetensors"
    if nonempty(single):
        return [single]
    index = merged / "model.safetensors.index.json"
    if not nonempty(index):
        return []
    try:
        mapping = json.loads(index.read_bytes())["weight_map"]
    except (ValueError, KeyError, TypeError):
        return []
    if not isinstance(mapping, dict) or not all(isinstance(v, str) for v in mapping.values()):
        return []
    shards = [merged / name for name in sorted(set(mapping.values()))]
    return shards if all(nonempty(path) for path in shards) else []


def run(command):
    proc = subprocess.Popen(command, start_new_session=True, stdin=subprocess.DEVNULL)
    try:
        while os.getppid() == parent:
            try:
                code = proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                continue
            if code:
                raise SystemExit(code if code > 0 else 128 - code)
            return
        raise RuntimeError("Launcher parent exited")
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            except ProcessLookupError:
                proc.wait()


preflight()
separator = sys.argv.index("--")
summary = stage2_summary()
if summary is not None:
    print("SKIP Stage 2 training, checkpoint already complete", flush=True)
else:
    # A new Stage 2 export invalidates any earlier merge check.
    marker.unlink(missing_ok=True)
    run(sys.argv[1:separator])
    summary = stage2_summary()
    if summary is None:
        raise ValueError(f"Incomplete Stage 2 export: {ckpt}")

weights = merged_weights()
if nonempty(marker) and weights:
    print("SKIP LoRA merge, merged checkpoint already complete", flush=True)
else:
    marker.unlink(missing_ok=True)
    run(sys.argv[separator + 1:])
    weights = merged_weights()
    if not weights:
        raise ValueError(f"Incomplete merged export: {merged}")
    marker.write_text("verified\n")

for key in ("stage", "global_step", "best_model_checkpoint", "best_metric", "eval_loss", "eval_ce_loss",
            "eval_position_loss", "train_loss", "train_runtime", "trainable_params"):
    print(f"{key}={summary.get(key)}")
print("eval_history=" + json.dumps(summary.get("eval_history", [])))
for name in stage2_files:
    print(f"{name} bytes={(ckpt / name).stat().st_size}")
print(f"merged_dir={merged} weight_files={len(weights)} weight_bytes={sum(p.stat().st_size for p in weights)}")
for name in ("config.json", "tokenizer.json", ".merge_verified"):
    print(f"merged/{name} bytes={(merged / name).stat().st_size}")
milestones = ckpt / "milestones"
if milestones.is_dir():
    names = [p.name for p in milestones.glob("ep*_step*") if p.is_dir() and p.name.rsplit("_step", 1)[1].isdigit()]
    print("milestones=" + json.dumps(sorted(names, key=lambda name: int(name.rsplit("_step", 1)[1]))))
print(os.environ["DONE_MARKER"], flush=True)
PYTHON
SUP_PID=$!
trap 'kill -TERM "$SUP_PID" 2>/dev/null || true; wait "$SUP_PID" 2>/dev/null || true; exec >&- 2>&-; wait "$TEE_PID" 2>/dev/null || true; exit 143' TERM INT
set +e
wait "$SUP_PID"
RC=$?
set -e
exec >&- 2>&-
wait "$TEE_PID" || RC=$?
exit "$RC"
