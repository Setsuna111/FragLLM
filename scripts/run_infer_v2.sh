#!/usr/bin/env bash
# Single-line entrypoint: bash /path/to/fragllm/scripts/run_infer_v2.sh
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
PRETRAINED="${FRAGLLM_PRETRAINED_DIR:-$REPO_ROOT/../pretrained_model}"
MODEL_PATH="${FRAGLLM_QWEN_PATH:-$PRETRAINED/Qwen3.5-9B}"
ESM_PATH="${FRAGLLM_ESM_PATH:-$PRETRAINED/esm2_t36_3B_UR50D}"
CKPT_DIR="${FRAGLLM_CKPT_DIR:-$REPO_ROOT/checkpoints/v2_stage2_sft}"
MERGED="${FRAGLLM_MERGED_MODEL:-}"
OUTPUT_DIR="${FRAGLLM_OUTPUT_DIR:-$REPO_ROOT/outputs/v2_infer}"
CACHE_DIR="${FRAGLLM_CACHE_DIR:-$REPO_ROOT/../cache}"
export HF_HOME="$CACHE_DIR/huggingface" TORCH_HOME="$CACHE_DIR/torch" XDG_CACHE_HOME="$CACHE_DIR/xdg"
export TRITON_CACHE_DIR="${FRAGLLM_TRITON_CACHE_DIR:-/tmp/fragllm_triton_cache}"
export DS_IGNORE_CUDA_DETECTION=1 DS_SKIP_CUDA_CHECK=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" SAFETENSORS_FAST_GPU=1

read -r -a tasks <<< "${FRAGLLM_TASKS:-referring grounding discovery}"
read -r -a splits <<< "${FRAGLLM_SPLITS:-test temporal_new}"
NGPUS="${FRAGLLM_NUM_GPUS:-$("$PY" -c 'import torch; print(torch.cuda.device_count())')}"
[[ "$NGPUS" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid GPU count: $NGPUS" >&2; exit 1; }
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=, read -r -a devices <<< "$CUDA_VISIBLE_DEVICES"
    (( ${#devices[@]} >= NGPUS )) || { echo "Too few visible devices" >&2; exit 1; }
else
    devices=()
fi

common=(--data-dir "$DATA_DIR" --output-dir "$OUTPUT_DIR" --tasks "${tasks[@]}"
        --splits "${splits[@]}" --num-shards "$NGPUS")
if [[ -n "${FRAGLLM_MAX_SAMPLES:-}" ]]; then common+=(--max-samples "$FRAGLLM_MAX_SAMPLES"); fi
infer=(--max-seq-len "${FRAGLLM_MAX_SEQ_LEN:-2048}" --max-new-tokens "${FRAGLLM_MAX_NEW_TOKENS:-1024}"
       --batch-size "${FRAGLLM_INFER_BATCH_SIZE:-1}" --bucket-mult "${FRAGLLM_INFER_BUCKET_MULT:-16}"
       --mask-threshold "${FRAGLLM_MASK_THRESHOLD:-0.5}" --esm-path "$ESM_PATH")
if [[ -f "$FEATURE_STORE/index.json" ]]; then infer+=(--feature-store "$FEATURE_STORE"); fi
if [[ "${FRAGLLM_RESUME:-0}" == 1 ]]; then infer+=(--resume); fi
if [[ -z "$MERGED" && -z "${FRAGLLM_CKPT_DIR:-}" && -s "$REPO_ROOT/checkpoints/v2_stage2_merged/.merge_verified" ]]; then
    MERGED="$REPO_ROOT/checkpoints/v2_stage2_merged"
fi
if [[ -n "$MERGED" ]]; then
    infer+=(--merged-model "$MERGED")
else
    infer+=(--base-model-path "$MODEL_PATH" --checkpoint-dir "$CKPT_DIR")
fi

pids=()
trap 'kill "${pids[@]}" 2>/dev/null || true; wait || true; exit 143' TERM INT
for ((rank=0; rank<NGPUS; rank++)); do
    CUDA_VISIBLE_DEVICES="${devices[rank]:-$rank}" "$PY" -u scripts/infer_fragllm_v2.py \
        "${common[@]}" "${infer[@]}" --shard-rank "$rank" "$@" &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
trap - TERM INT
if ((rc)); then echo "Inference failed, skipping merge" >&2; exit "$rc"; fi
"$PY" -u scripts/infer_fragllm_v2.py "${common[@]}" "$@" --merge-shards
echo "INFER_V2_DONE output=$OUTPUT_DIR"
