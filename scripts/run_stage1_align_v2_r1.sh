#!/usr/bin/env bash
# Single-line job entrypoint: bash /path/to/fragllm/scripts/run_stage1_align_v2_r1.sh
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
export STAGE0_CKPT="${FRAGLLM_STAGE0_CKPT:-$REPO_ROOT/checkpoints/v2_stage0_proteinsam/best.pt}"
export MODEL_PATH="${FRAGLLM_QWEN_PATH:-$REPO_ROOT/../pretrained_model/Qwen3.5-9B}"
export CKPT_DIR="${FRAGLLM_CKPT_DIR:-$REPO_ROOT/checkpoints/v2_stage1_align_r1}"
CACHE_DIR="${FRAGLLM_CACHE_DIR:-$REPO_ROOT/../cache}"
export HF_HOME="$CACHE_DIR/huggingface" TORCH_HOME="$CACHE_DIR/torch"
export TRITON_CACHE_DIR="${FRAGLLM_TRITON_CACHE_DIR:-/tmp/fragllm_triton_cache}" XDG_CACHE_HOME="$CACHE_DIR/xdg"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export SAFETENSORS_FAST_GPU=1 TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export DS_IGNORE_CUDA_DETECTION=1 DS_SKIP_CUDA_CHECK=1
mkdir -p "$CKPT_DIR" "$HF_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME"
NGPUS="${FRAGLLM_NUM_GPUS:-4}"
[[ "$NGPUS" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid GPU count: $NGPUS" >&2; exit 1; }
exec > >(tee -a "$CKPT_DIR/run_stage1_align_v2_r1.log") 2>&1
TEE_PID=$!
echo "Stage 1 r1 python=$PY gpus=$NGPUS output=$CKPT_DIR"

# The supervisor checks local artifacts before spawning torchrun in its own process group.
"$PY" - "$PY" -u -m torch.distributed.run --standalone --nproc_per_node="$NGPUS" \
    scripts/train_fragllm_v2.py --stage 1 --fragment-adapter-arch prenorm_qknorm \
    --model-path "$MODEL_PATH" --data-dir "$DATA_DIR" \
    --feature-store "$FEATURE_STORE" --stage0 "$STAGE0_CKPT" --output-dir "$CKPT_DIR" \
    --max-seq-len "${FRAGLLM_MAX_SEQ_LEN:-2048}" --batch-size "${FRAGLLM_BATCH_SIZE:-4}" \
    --grad-accum "${FRAGLLM_GRAD_ACCUM:-4}" --workers "${FRAGLLM_WORKERS:-4}" \
    --lr "${FRAGLLM_LR:-1e-4}" --sam-lr "${FRAGLLM_SAM_LR:-1e-5}" \
    --length-bucket-mult "${FRAGLLM_LENGTH_BUCKET_MULT:-32}" \
    --save-steps "${FRAGLLM_SAVE_STEPS:-938}" --save-total-limit "${FRAGLLM_SAVE_TOTAL_LIMIT:-2}" \
    --seed "${FRAGLLM_SEED:-42}" --resume <<'PYTHON' &
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import torch
from model_grounding_segformer.protein_sam_v2 import ProteinSAMV2
from models.protein_qwen35 import ProteinQwen35Config
from scripts.train_fragllm_v2 import audit_stage1

parent = os.getppid()
ckpt = Path(os.environ["CKPT_DIR"])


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
    sam = ProteinSAMV2.load_model(Path(os.environ["STAGE0_CKPT"]), map_location="cpu")
    for name, parameter in sam.named_parameters():
        if not torch.isfinite(parameter).all():
            raise ValueError(f"Non-finite Stage 0 parameter: {name}")
    print("Stage 1 r1 preflight OK", flush=True)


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
complete = all((ckpt / name).is_file() for name in ("non_lora_trainables.pt", "stage1_summary.json", "config.json"))
if not complete:
    run(sys.argv[1:])

summary = audit_stage1(ckpt)
cfg = ProteinQwen35Config.from_pretrained(ckpt, local_files_only=True)
assert cfg.fragment_adapter_arch == "prenorm_qknorm", cfg.fragment_adapter_arch
if complete:
    print("SKIP Stage 1 r1 training, checkpoint already complete", flush=True)
print("eval_history=" + json.dumps(summary["eval_history"]))
for key in ("global_step", "best_model_checkpoint", "best_metric", "eval_loss", "eval_ce_loss",
            "eval_position_loss", "train_loss", "train_runtime", "trainable_params"):
    print(f"{key}={summary[key]}")
for name in ("non_lora_trainables.pt", "stage1_summary.json", "config.json", "tokenizer.json",
             "tokenizer_config.json", "chat_template.jinja"):
    print(f"{name} bytes={(ckpt / name).stat().st_size}")
print("AUDIT_STAGE1_R1_OK", flush=True)
print("STAGE1_ALIGN_R1_DONE", flush=True)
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
