#!/usr/bin/env bash
# Job entrypoint only needs: bash /path/to/fragllm/scripts/run_diagnose_stage1_v2.sh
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

DATA_DIR="${FRAGLLM_DATA_DIR:-$REPO_ROOT/data_v2_swissprot/05_tasks}"
FEATURE_STORE="${FRAGLLM_FEATURE_STORE:-$(dirname "$DATA_DIR")/06_esm2_3b_features}"
STAGE0_CKPT="${FRAGLLM_STAGE0_CKPT:-$REPO_ROOT/checkpoints/v2_stage0_proteinsam/best.pt}"
MODEL_PATH="${FRAGLLM_QWEN_PATH:-$REPO_ROOT/../pretrained_model/Qwen3.5-9B}"
CKPT_DIR="${FRAGLLM_CKPT_DIR:-$REPO_ROOT/checkpoints/v2_stage1_align}"
CACHE_DIR="${FRAGLLM_CACHE_DIR:-$REPO_ROOT/../cache}"
export HF_HOME="$CACHE_DIR/huggingface" TORCH_HOME="$CACHE_DIR/torch" XDG_CACHE_HOME="$CACHE_DIR/xdg"
export TRITON_CACHE_DIR="${FRAGLLM_TRITON_CACHE_DIR:-/tmp/fragllm_triton_cache}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export SAFETENSORS_FAST_GPU=1 DS_IGNORE_CUDA_DETECTION=1 DS_SKIP_CUDA_CHECK=1
mkdir -p "$HF_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME"
[[ -d "$CKPT_DIR" ]] || { echo "Missing Stage 1 directory: $CKPT_DIR" >&2; exit 1; }

# Foreground pipeline waits for tee's EOF and propagates either command's failure.
"$PY" -u scripts/diagnose_stage1_v2.py --model-path "$MODEL_PATH" --data-dir "$DATA_DIR" \
    --feature-store "$FEATURE_STORE" --stage0 "$STAGE0_CKPT" --stage1 "$CKPT_DIR" \
    --max-seq-len "${FRAGLLM_MAX_SEQ_LEN:-2048}" --batch-size "${FRAGLLM_BATCH_SIZE:-4}" \
    --seed "${FRAGLLM_SEED:-42}" --output-json "${FRAGLLM_OUTPUT_JSON:-$CKPT_DIR/stage1_diagnostics.json}" \
    "$@" 2>&1 | tee -a "$CKPT_DIR/run_diagnose_stage1_v2.log"
