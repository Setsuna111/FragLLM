#!/usr/bin/env bash
# Zone 5, one replica with two visible A100s. Relaunch this same script after preemption.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
PY=/project/fileset/02012503/240307004/env/fragllm_qwen35/bin/python
DATA=data_v2_swissprot/05_tasks
STORE=data_v2_swissprot/06b_esm2_3b_eval_features
OUT=eval_results_v2/esm2_nn_copy
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# Run even the single-process stages in the background so wait is interruptible.
pids=()
terminate() {
    trap '' TERM INT
    if (( ${#pids[@]} )); then
        kill -TERM "${pids[@]}" 2>/dev/null || true
        wait || true
    fi
    exit "$1"
}
trap 'terminate 143' TERM
trap 'terminate 130' INT

launch() {
    "$PY" "$@" &
    pids+=("$!")
}
join_stage() {
    while (( ${#pids[@]} )); do
        wait "${pids[0]}" || terminate "$?"
        pids=("${pids[@]:1}")
    done
}

extractor=(baselines_v2/extract_eval_esm2_features.py --data-dir "$DATA" --output-dir "$STORE")
# A limited extraction also produces complete=True. Never skip on that flag alone.
if [[ -s "$STORE/index.json" ]] && "$PY" -c '
import json, sys
with open(sys.argv[1]) as f:
    index = json.load(f)
sys.exit(0 if index.get("complete") is True and len(index["records"]) == 15238 else 1)
' "$STORE/index.json"; then
    echo "Found complete evaluation index, checking coverage and tensors"
else
    echo "Extracting/resuming test + temporal_new on two GPUs"
    for rank in 0 1; do
        launch "${extractor[@]}" --num-shards 2 --shard-rank "$rank" --device "cuda:$rank"
    done
    join_stage
fi
launch "${extractor[@]}" --audit
join_stage

echo "Pooling Referring regions and retrieving nearest training descriptions"
launch baselines_v2/run_esm2_nn_copy.py --data-dir "$DATA" --output-dir "$OUT" \
    --bank-cache "$OUT/train_region_bank.pt" --device cuda:0 --batch-size 1024
join_stage

echo "Evaluating both splits with BioBERTScore"
# quick_eval prints the same table it writes to summary.md.
launch eval_v2/quick_eval.py --pred-dir "$OUT" --tasks referring --splits test temporal_new \
    --biobert-device cuda --model-name "ESM-2 3B NN-Copy"
join_stage
for file in metrics.json summary.md samples_referring_test.md samples_referring_temporal_new.md; do
    [[ -s "$OUT/$file" ]] || { echo "Missing $OUT/$file" >&2; exit 1; }
done
echo ESM2_NN_COPY_DONE
