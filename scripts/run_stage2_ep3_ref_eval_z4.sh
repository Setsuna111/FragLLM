#!/usr/bin/env bash
# Zone 4 entrypoint: bash /project_jc2610004/lfj/fragllm/scripts/run_stage2_ep3_ref_eval_z4.sh
set -euo pipefail
unset LOCAL_RANK RANK WORLD_SIZE
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
ROOT="$(dirname "$REPO")"
cd "$REPO"
PY="${FRAGLLM_PYTHON:-}"
if [[ -z "$PY" ]]; then
    for candidate in /personal_fast_storage/anaconda3/envs/fragllm_qwen35/bin/python \
        /home/dataset-assist-*/personal_fast_storage/anaconda3/envs/fragllm_qwen35/bin/python \
        "$ROOT/../env/fragllm_qwen35/bin/python"; do
        if [[ -x "$candidate" ]]; then PY="$candidate"; break; fi
    done
fi
[[ -x "$PY" ]] || { echo "Missing fragllm_qwen35 Python: $PY" >&2; exit 1; }
export SAFETENSORS_FAST_GPU=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TRITON_CACHE_DIR=/tmp/fragllm_triton_cache PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export HF_HOME="$ROOT/cache/huggingface" TORCH_HOME="$ROOT/cache/torch" XDG_CACHE_HOME="$ROOT/cache/xdg"
CKPT="$REPO/checkpoints/v2_stage2_sft/checkpoint-33774"
OUT_DIR="$REPO/eval_results_v2/fragllm_v2_stage2_ep3_ref"
DATA_DIR="$REPO/data_v2_swissprot/05_tasks"
EVAL_STORE="$REPO/data_v2_swissprot/06b_esm2_3b_eval_features"
BIOBERT_DIR="$ROOT/cache/hf/biobert-large-cased-v1.1"
NGPUS=4
require_files() {
    local file
    for file in "$@"; do
        [[ -s "$file" && -f "$file" ]] || { echo "Missing or empty: $file" >&2; exit 1; }
    done
}
require_files "$CKPT/adapter_model.safetensors" "$CKPT/non_lora_trainables.pt" \
    "$CKPT/adapter_config.json" "$EVAL_STORE/index.json" "$BIOBERT_DIR/config.json"
mkdir -p "$OUT_DIR" "$TRITON_CACHE_DIR"
exec > >(tee -a "$OUT_DIR/run_stage2_ep3_ref_eval_z4.log") 2>&1
TEE_PID=$!
workers=()
heartbeat=""
stop_workers() {
    local pid
    for pid in "$heartbeat" "${workers[@]}"; do
        if [[ -n "$pid" ]]; then kill -TERM "$pid" 2>/dev/null || true; fi
    done
    for pid in "$heartbeat" "${workers[@]}"; do
        if [[ -n "$pid" ]]; then wait "$pid" 2>/dev/null || true; fi
    done
    workers=()
    heartbeat=""
}
cleanup() {
    local rc=$?
    trap - EXIT TERM INT
    stop_workers
    exec >&- 2>&-
    wait "$TEE_PID" || rc=$?
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' TERM INT

complete_predictions() {
    local temporal="$OUT_DIR/referring_temporal_new.jsonl" test="$OUT_DIR/referring_test.jsonl"
    [[ -s "$temporal" && -s "$test" && $(wc -l < "$temporal") -eq 5349 && $(wc -l < "$test") -eq 29895 ]]
}
echo "Referring ep3 python=$PY checkpoint=$CKPT output=$OUT_DIR"
if [[ -f "$OUT_DIR/.infer_done" ]] && complete_predictions; then
    echo "SKIP completed Referring inference"
else
    common=(--data-dir "$DATA_DIR" --output-dir "$OUT_DIR" --tasks referring
            --splits temporal_new test --num-shards "$NGPUS")
    # One heartbeat process. No background shell/sleep can retain tee's input pipe.
    "$PY" - "$OUT_DIR" "$NGPUS" <<'PYTHON' &
import os
from pathlib import Path
import sys
import time

root, n = Path(sys.argv[1]), int(sys.argv[2])
parent = os.getppid()


def count(split):
    total = 0
    for rank in range(n):
        path = root / f"referring_{split}.rank{rank}-of-{n}.jsonl"
        if path.is_file():
            with path.open("rb") as f:
                total += sum(line.endswith(b"\n") for line in f)
    return total


while os.getppid() == parent:
    temporal, test = count("temporal_new"), count("test")
    print(f"referring_temporal_new={temporal}/5349 referring_test={test}/29895 "
          f"total={temporal + test}/35244", flush=True)
    time.sleep(120)
PYTHON
    heartbeat=$!
    for ((rank=0; rank<NGPUS; rank++)); do
        if ((rank > 0)); then sleep 5; fi
        CUDA_VISIBLE_DEVICES="$rank" "$PY" -u scripts/infer_fragllm_v2.py \
            --checkpoint-dir "$CKPT" --base-model-path "$ROOT/pretrained_model/Qwen3.5-9B" \
            --feature-store "$EVAL_STORE" --esm-path "$ROOT/pretrained_model/esm2_t36_3B_UR50D" \
            "${common[@]}" --max-seq-len 2048 --max-new-tokens 1024 --mask-threshold 0.5 \
            --shard-rank "$rank" --device cuda:0 --resume &
        workers+=("$!")
    done
    for i in "${!workers[@]}"; do
        wait "${workers[i]}"
        unset 'workers[i]'
    done
    stop_workers
    "$PY" -u scripts/infer_fragllm_v2.py "${common[@]}" --merge-shards
    complete_predictions || { echo "Incomplete merged predictions" >&2; exit 1; }
    touch "$OUT_DIR/.infer_done"
fi

CUDA_VISIBLE_DEVICES=0 "$PY" -u eval_v2/quick_eval.py --pred-dir "$OUT_DIR" --data-dir "$DATA_DIR" \
    --tasks referring --splits test temporal_new --output-dir "$OUT_DIR" \
    --biobert-model "$BIOBERT_DIR" --biobert-device cuda:0 --model-name "FragLLM v2 Stage2 ep3"
require_files "$OUT_DIR/metrics.json" "$OUT_DIR/summary.md" \
    "$OUT_DIR/samples_referring_test.md" "$OUT_DIR/samples_referring_temporal_new.md"
echo "=== SUMMARY_MD_BEGIN ==="
cat "$OUT_DIR/summary.md"
echo "=== SUMMARY_MD_END ==="
echo "STAGE2_EP3_REF_DONE"
sleep 1
