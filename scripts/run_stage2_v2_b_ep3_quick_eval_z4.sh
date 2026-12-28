#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export FRAGLLM_CKPT_DIR="$REPO_ROOT/checkpoints/v2_stage2_s2b_lora64/checkpoint-33774"
export FRAGLLM_OUTPUT_DIR="$REPO_ROOT/eval_results_v2/fragllm_v2_stage2_s2b_lora64_ep3"
export FRAGLLM_MODEL_NAME="FragLLM v2 Stage2-B ep3 (s2b_lora64)"
export FRAGLLM_INFER_BATCH_SIZE="${FRAGLLM_INFER_BATCH_SIZE:-16}"
export FRAGLLM_INFER_BUCKET_MULT="${FRAGLLM_INFER_BUCKET_MULT:-16}"
export FRAGLLM_DONE_MARKER="STAGE2_V2B_EP3_QUICK_EVAL_DONE"
exec bash "$REPO_ROOT/scripts/run_stage2_quick_eval_v2_z4.sh"
