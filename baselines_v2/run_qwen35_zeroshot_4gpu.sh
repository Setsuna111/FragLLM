#!/usr/bin/env bash
# Zenith zone 5, one node with four A100-80GB GPUs. Safe to requeue with the same output directory.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
unset LOCAL_RANK RANK WORLD_SIZE
PY="${FRAGLLM_PYTHON:-/project/fileset/02012503/240307004/env/fragllm_qwen35/bin/python}"
OUT="${FRAGLLM_OUTPUT_DIR:-eval_results_v2/qwen35_zeroshot}"
ENTRY=baselines_v2/run_qwen35_zeroshot.py
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-4}"
IFS=, read -r -a devices <<< "${CUDA_VISIBLE_DEVICES-0,1,2,3}"
(( ${#devices[@]} >= 4 )) || { echo "Four visible GPUs required" >&2; exit 1; }

common=(--output-dir "$OUT" --tasks referring grounding discovery --splits test temporal_new)
infer=("${common[@]}" --num-shards 4 --token-budget "${TOKEN_BUDGET:-28672}"
       --max-batch-size "${MAX_BATCH_SIZE:-32}")
declare -A active=()
timer=""
stage="inference"
shutdown() {
    trap '' TERM INT
    echo "Stopping $stage. Shards will resume from complete records." >&2
    if [[ -n "$timer" ]]; then kill "$timer" 2>/dev/null || true; fi
    for pid in "${!active[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    wait || true
    exit "$1"
}
trap 'shutdown 143' TERM
trap 'shutdown 130' INT

# Only advance a stage once every child has returned success. Also supervise
# merge and evaluation so a preemption never prints a false completion marker.
wait_stage() {
    local pid rc
    sleep 60 & timer=$!
    while (( ${#active[@]} )); do
        if wait -n -p pid "$timer" "${!active[@]}"; then
            if [[ "$pid" == "$timer" ]]; then
                echo "[$(date -Is)] $stage heartbeat, active=${#active[@]}"
                sleep 60 & timer=$!
            else
                unset 'active[$pid]'
            fi
        else
            rc=$?
            echo "Failed $stage, status=$rc" >&2
            shutdown "$rc"
        fi
    done
    kill "$timer" 2>/dev/null || true
    wait "$timer" 2>/dev/null || true
    timer=""
}

for rank in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES="${devices[rank]}" "$PY" -u "$ENTRY" "${infer[@]}" \
        --shard-rank "$rank" --resume &
    active[$!]=$rank
done
wait_stage
stage=merge
"$PY" -u "$ENTRY" "${infer[@]}" --merge-shards &
active[$!]=merge
wait_stage
stage=evaluation
CUDA_VISIBLE_DEVICES="${devices[0]}" "$PY" -u eval_v2/quick_eval.py --pred-dir "$OUT" \
    --tasks referring grounding discovery --splits test temporal_new --biobert-device cuda \
    --model-name "Qwen3.5-9B Zero-Shot" &
active[$!]=evaluation
wait_stage
echo QWEN35_ZEROSHOT_DONE
