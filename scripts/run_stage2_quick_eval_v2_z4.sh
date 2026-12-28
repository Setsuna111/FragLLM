#!/usr/bin/env bash
set -euo pipefail
unset LOCAL_RANK RANK WORLD_SIZE
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
ROOT="$(dirname "$REPO")"
cd "$REPO"

MERGED="${FRAGLLM_MERGED_MODEL:-}"
CKPT_DIR="${FRAGLLM_CKPT_DIR:-}"
if [[ ( -z "$MERGED" && -z "$CKPT_DIR" ) || ( -n "$MERGED" && -n "$CKPT_DIR" ) ]]; then
    echo "Set exactly one of FRAGLLM_MERGED_MODEL or FRAGLLM_CKPT_DIR" >&2
    exit 1
fi
OUT_DIR="${FRAGLLM_OUTPUT_DIR:?FRAGLLM_OUTPUT_DIR is required}"
MODEL_NAME="${FRAGLLM_MODEL_NAME:?FRAGLLM_MODEL_NAME is required}"
DONE_MARKER="${FRAGLLM_DONE_MARKER:?FRAGLLM_DONE_MARKER is required}"
BATCH_SIZE="${FRAGLLM_INFER_BATCH_SIZE:-16}"
BUCKET_MULT="${FRAGLLM_INFER_BUCKET_MULT:-16}"
MAX_SEQ_LEN="${FRAGLLM_MAX_SEQ_LEN:-2048}"
MAX_NEW_TOKENS="${FRAGLLM_MAX_NEW_TOKENS:-1024}"
MASK_THRESHOLD="${FRAGLLM_MASK_THRESHOLD:-0.5}"
NGPUS="${FRAGLLM_NUM_GPUS:-4}"
[[ "$NGPUS" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid GPU count: $NGPUS" >&2; exit 1; }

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
DATA_DIR="$REPO/data_v2_swissprot/05_tasks"
EVAL_STORE="$REPO/data_v2_swissprot/06b_esm2_3b_eval_features"
BIOBERT_DIR="$ROOT/cache/hf/biobert-large-cased-v1.1"

require_files() {
    local file
    for file in "$@"; do
        [[ -s "$file" && -f "$file" ]] || { echo "Missing or empty: $file" >&2; exit 1; }
    done
}
if [[ -n "$MERGED" ]]; then
    require_files "$MERGED/config.json" "$MERGED/.merge_verified" \
        "$EVAL_STORE/index.json" "$BIOBERT_DIR/config.json"
    for weight in "$MERGED"/*.safetensors "$MERGED"/pytorch_model*.bin; do
        if [[ -f "$weight" && -s "$weight" ]]; then break; fi
    done
    [[ -f "$weight" && -s "$weight" ]] || { echo "Missing nonempty weights: $MERGED" >&2; exit 1; }
    model_args=(--merged-model "$MERGED")
    source_info="merged=$MERGED"
else
    BASE_MODEL="${FRAGLLM_QWEN_PATH:-$ROOT/pretrained_model/Qwen3.5-9B}"
    require_files "$CKPT_DIR/adapter_model.safetensors" "$CKPT_DIR/adapter_config.json" \
        "$CKPT_DIR/non_lora_trainables.pt" "$CKPT_DIR/config.json" "$BASE_MODEL/config.json" \
        "$EVAL_STORE/index.json" "$BIOBERT_DIR/config.json"
    model_args=(--checkpoint-dir "$CKPT_DIR" --base-model-path "$BASE_MODEL" --merge-lora)
    source_info="checkpoint=$CKPT_DIR base=$BASE_MODEL"
fi

mkdir -p "$OUT_DIR" "$TRITON_CACHE_DIR"
exec > >(tee -a "$OUT_DIR/run_quick_eval_z4.log") 2>&1
TEE_PID=$!
workers=()
heartbeat=""
delay=""
stop_workers() {
    local pid
    for pid in "$heartbeat" "$delay" "${workers[@]}"; do
        if [[ -n "$pid" ]]; then kill -TERM "$pid" 2>/dev/null || true; fi
    done
    for pid in "$heartbeat" "$delay" "${workers[@]}"; do
        if [[ -n "$pid" ]]; then wait "$pid" 2>/dev/null || true; fi
    done
    workers=()
    heartbeat=""
    delay=""
}
cleanup() {
    local rc=$?
    trap - EXIT TERM INT
    stop_workers
    exec >&- 2>&-
    wait "$TEE_PID" || { local tee_rc=$?; if ((rc == 0)); then rc=$tee_rc; fi; }
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' TERM INT

expected_rows=(
    referring_test=29895 referring_temporal_new=5349
    grounding_test=43211 grounding_temporal_new=7551
    discovery_test=11156 discovery_temporal_new=1683
)
complete_predictions() {
    local pair path count
    for pair in "${expected_rows[@]}"; do
        path="$OUT_DIR/${pair%%=*}.jsonl"
        [[ -f "$path" && -s "$path" ]] || return 1
        count=$(wc -l < "$path") || return 1
        ((count == ${pair#*=})) || return 1
    done
}

# Portable across Linux & Bash 4.x/5.x (handles zombies via /proc status).
child_exited() {
    local pid="$1"
    [[ ! -r "/proc/$pid/status" ]] || grep -Eq '^State:[[:space:]]*[ZX]' "/proc/$pid/status"
}
wait_for_child() {
    local pid rc=0
    while true; do
        for pid in "${workers[@]}" ${delay:+"$delay"}; do
            if child_exited "$pid"; then
                wait "$pid" || rc=$?
                if ((rc != 0)); then
                    echo "Inference failed: pid=$pid status=$rc" >&2
                    exit "$rc"
                fi
                if [[ "$pid" == "$delay" ]]; then
                    delay=""
                else
                    unset "workers[$pid]"
                fi
                return 0
            fi
        done
        sleep 1
    done
}

echo "Quick eval model=$MODEL_NAME python=$PY $source_info output=$OUT_DIR"
if [[ -f "$OUT_DIR/.infer_done" ]] && complete_predictions; then
    echo "SKIP completed inference"
else
    common=(--data-dir "$DATA_DIR" --output-dir "$OUT_DIR" --tasks referring grounding discovery
            --splits temporal_new test --num-shards "$NGPUS")
    "$PY" - "$OUT_DIR" "$NGPUS" "${expected_rows[@]}" <<'PYTHON' &
import os
from pathlib import Path
import sys
import time

root, n = Path(sys.argv[1]), int(sys.argv[2])
expected = dict(pair.split("=") for pair in sys.argv[3:])
parent = os.getppid()


def count(name):
    total = 0
    for rank in range(n):
        suffix = f".rank{rank}-of-{n}" if n > 1 else ""
        path = root / f"{name}{suffix}.jsonl"
        if path.is_file():
            with path.open("rb") as f:
                total += sum(line.endswith(b"\n") for line in f)
    return total


while os.getppid() == parent:
    counts = {name: count(name) for name in expected}
    progress = [f"{name}={value}/{expected[name]}" for name, value in counts.items()]
    print(*progress, f"total={sum(counts.values())}/98845", flush=True)
    time.sleep(120)
PYTHON
    heartbeat=$!
    for ((rank=0; rank<NGPUS; rank++)); do
        if ((rank > 0)); then
            # Monitor workers during the five-second launch interval too.
            sleep 5 &
            delay=$!
            while [[ -n "$delay" ]]; do wait_for_child; done
        fi
        CUDA_VISIBLE_DEVICES="$rank" "$PY" -u scripts/infer_fragllm_v2.py \
            "${model_args[@]}" --feature-store "$EVAL_STORE" \
            --esm-path "$ROOT/pretrained_model/esm2_t36_3B_UR50D" "${common[@]}" \
            --max-seq-len "$MAX_SEQ_LEN" --max-new-tokens "$MAX_NEW_TOKENS" \
            --batch-size "$BATCH_SIZE" --bucket-mult "$BUCKET_MULT" --mask-threshold "$MASK_THRESHOLD" \
            --shard-rank "$rank" --device cuda:0 --resume &
        workers[$!]=$!
    done
    while ((${#workers[@]} > 0)); do wait_for_child; done
    stop_workers
    "$PY" -u scripts/infer_fragllm_v2.py "${common[@]}" --merge-shards
    complete_predictions || { echo "Incomplete merged predictions" >&2; exit 1; }
    touch "$OUT_DIR/.infer_done"
fi

CUDA_VISIBLE_DEVICES=0 "$PY" -u eval_v2/quick_eval.py --pred-dir "$OUT_DIR" --data-dir "$DATA_DIR" \
    --tasks referring grounding discovery --splits test temporal_new --output-dir "$OUT_DIR" \
    --biobert-model "$BIOBERT_DIR" --biobert-device cuda:0 --model-name "$MODEL_NAME"
require_files "$OUT_DIR/metrics.json" "$OUT_DIR/summary.md" \
    "$OUT_DIR/samples_referring_test.md" "$OUT_DIR/samples_referring_temporal_new.md" \
    "$OUT_DIR/samples_discovery_test.md" "$OUT_DIR/samples_discovery_temporal_new.md"
echo "=== SUMMARY_MD_BEGIN ==="
cat "$OUT_DIR/summary.md"
echo "=== SUMMARY_MD_END ==="
echo "$DONE_MARKER"
sleep 1
