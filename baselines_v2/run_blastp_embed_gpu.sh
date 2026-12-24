#!/usr/bin/env bash
# Zone 5. Requires completed hits_{val,test,temporal_new}.tsv.gz.
# Override WORK_DIR, DATA_DIR, NUM_SHARDS or BATCH_SIZE as needed.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=/project/fileset/02012503/240307004/env/fragllm_qwen35/bin/python
work=${WORK_DIR:-eval_results_v2/blastp}
data=${DATA_DIR:-data_v2_swissprot/05_tasks}
runner=("$PY" -u baselines_v2/run_blastp_baseline.py --work-dir "$work" --data-dir "$data")
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
visible=$("$PY" -c 'import torch; print(torch.cuda.device_count())')
n=${NUM_SHARDS:-$visible}
if [[ "$n" != 2 && "$n" != 4 ]] || (( n > visible )); then
    echo "Expected 2 or 4 available GPUs, got NUM_SHARDS=$n and visible=$visible" >&2
    exit 2
fi

"${runner[@]}" prepare-texts
pids=()
for (( rank=0; rank<n; rank++ )); do
    "${runner[@]}" encode-embeddings --num-shards "$n" --shard-rank "$rank" \
        --device "cuda:$rank" --batch-size "${BATCH_SIZE:-128}" &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if (( failed )); then
    echo "Embedding worker failed. Skipping merge and evaluation." >&2
    exit 1
fi

"${runner[@]}" merge-embeddings --num-shards "$n"
CUDA_VISIBLE_DEVICES="" "${runner[@]}" predict "$@"
"$PY" -u eval_v2/quick_eval.py --pred-dir "$work" --output-dir "$work" --data-dir "$data" \
    --splits test temporal_new --model-name BLASTp --biobert-device cuda:0
