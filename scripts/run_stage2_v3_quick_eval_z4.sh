#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_z4_dist_env.sh"
enable_nfs_log "stage2_v3_quick_eval"
(( NNODES == 1 && NGPUS == 4 ))
model="${FRAGLLM_EVAL_MODEL_DIR:-$REPO/checkpoints/v3_stage2_main_merged}"
out="${FRAGLLM_EVAL_OUT_DIR:-$REPO/eval_results_v3/v3_stage2_main}"
store="$(dirname "$DATA_DIR")/06b_esm2_3b_eval_features"
biobert="${FRAGLLM_BIOBERT_PATH:-$CACHE_DIR/hf/biobert-large-cased-v1.1}"
[[ -s "$model/.merge_verified" && -s "$biobert/config.json" && -s "$store/index.json" ]]
common=(--data-dir "$DATA_DIR" --output-dir "$out" --num-shards "$NGPUS" --splits test temporal_new)
workers=()
stop_workers() {
    local pid
    for pid in "${workers[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    wait || true
}
trap stop_workers EXIT
trap 'exit 143' TERM INT
for ((rank=0; rank<NGPUS; rank++)); do
    "$PY" -m scripts.infer_fragllm_v2 "${common[@]}" --merged-model "$model" --feature-store "$store" \
        --esm-path "$ROOT/pretrained_model/esm2_t36_3B_UR50D" --device "cuda:$rank" --shard-rank "$rank" \
        --batch-size "${FRAGLLM_INFER_BATCH_SIZE:-16}" --max-new-tokens 1024 --resume &
    workers+=("$!")
done
for pid in "${workers[@]}"; do wait "$pid"; done
workers=()
"$PY" -m scripts.infer_fragllm_v2 "${common[@]}" --merge-shards
expected=(29895 5349 43211 7551 11156 1683)
i=0
for path in "$out"/{referring,grounding,discovery}_{test,temporal_new}.jsonl; do
    [[ $(wc -l < "$path") == "${expected[i]}" ]] || { echo "Wrong row count $path" >&2; exit 1; }
    ((i+=1))
done
echo "validated 6 files, 98845 predictions"
"$PY" -m eval_v2.quick_eval --data-dir "$DATA_DIR" --pred-dir "$out" --output-dir "$out" \
    --splits test temporal_new --biobert-model "$biobert" --biobert-device cuda:0 --model-name "$(basename "$model")"
[[ -s "$out/metrics.json" && -s "$out/summary.md" ]]
echo STAGE2_V3_QUICK_EVAL_DONE
