#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
MILESTONES="$REPO_ROOT/checkpoints/v2_stage2_s2f_lora128_lig/milestones"
latest_step=-1
for path in "$MILESTONES"/ep*_step*; do
    [[ -d "$path" && "$path" =~ _step([0-9]+)$ ]] || continue
    step=$((10#${BASH_REMATCH[1]}))
    (( step > latest_step )) || continue
    for file in adapter_model.safetensors adapter_config.json non_lora_trainables.pt config.json; do
        [[ -f "$path/$file" && -s "$path/$file" ]] || continue 2
    done
    latest_step=$step
    FRAGLLM_CKPT_DIR="$path"
done
if (( latest_step < 0 )); then
    echo "No complete milestone in $MILESTONES" >&2
    exit 1
fi
export FRAGLLM_CKPT_DIR
export FRAGLLM_OUTPUT_DIR="$REPO_ROOT/eval_results_v2/fragllm_v2_stage2_s2f_lora128_lig_final"
export FRAGLLM_MODEL_NAME="FragLLM v2 Stage2-D3 (s2f_lora128_lig) final"
export FRAGLLM_INFER_BATCH_SIZE="${FRAGLLM_INFER_BATCH_SIZE:-16}"
export FRAGLLM_INFER_BUCKET_MULT="${FRAGLLM_INFER_BUCKET_MULT:-16}"
export FRAGLLM_DONE_MARKER="STAGE2_V2F_FINAL_QUICK_EVAL_DONE"
exec bash "$REPO_ROOT/scripts/run_stage2_quick_eval_v2_z4.sh"
