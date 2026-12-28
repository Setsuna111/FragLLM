#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export FRAGLLM_MERGED_MODEL="$REPO_ROOT/checkpoints/v2_stage2_merged_s2f_lora128_lig"
export FRAGLLM_OUTPUT_DIR="$REPO_ROOT/eval_results_v2/fragllm_v2_stage2_s2f_lora128_lig"
export FRAGLLM_MODEL_NAME="FragLLM v2 Stage2-D3 (s2f_lora128_lig)"
export FRAGLLM_INFER_BATCH_SIZE="${FRAGLLM_INFER_BATCH_SIZE:-16}"
export FRAGLLM_INFER_BUCKET_MULT="${FRAGLLM_INFER_BUCKET_MULT:-16}"
export FRAGLLM_DONE_MARKER="STAGE2_V2F_QUICK_EVAL_DONE"
exec bash "$REPO_ROOT/scripts/run_stage2_quick_eval_v2_z4.sh"
