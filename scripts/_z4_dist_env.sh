#!/usr/bin/env bash
# Source this before modifying any platform-provided rank variables.
set -euo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$REPO"
ROOT="$(dirname "$REPO")"
NGPUS="${FRAGLLM_NUM_GPUS:-${NGPUS:-4}}"
[[ "$NGPUS" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid GPU count" >&2; exit 1; }
MASTER_ADDR="${MASTER_ADDR:-${PET_MASTER_ADDR:-}}"
MASTER_PORT="${MASTER_PORT:-${PET_MASTER_PORT:-29500}}"
NNODES="${NNODES:-${PET_NNODES:-}}"
NODE_RANK="${NODE_RANK:-${PET_NODE_RANK:-${GROUP_RANK:-${VC_TASK_INDEX:-${POD_INDEX:-}}}}}"
# Platforms can report either the number of node launchers or all worker processes.
world="${WORLD_SIZE:-1}"
[[ "$world" =~ ^[1-9][0-9]*$ ]] || world=1
if [[ -z "$NNODES" ]]; then
    if (( world > NGPUS && world % NGPUS == 0 )); then
        NNODES=$((world / NGPUS))
    elif (( world == NGPUS )) && [[ -z "$MASTER_ADDR" || "${LOCAL_RANK:-}" =~ ^[0-9]+$ ]]; then
        NNODES=1
    else
        NNODES=$world
    fi
fi
[[ "$NNODES" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid NNODES=$NNODES" >&2; exit 1; }
if [[ -z "$NODE_RANK" ]]; then
    NODE_RANK="${RANK:-}"
    if (( NNODES == 1 )); then
        NODE_RANK=0
    elif [[ "$NODE_RANK" =~ ^[0-9]+$ ]] && (( world == NNODES * NGPUS )); then
        NODE_RANK=$((NODE_RANK / NGPUS))
    fi
fi
[[ "$NODE_RANK" =~ ^[0-9]+$ ]] && (( NODE_RANK < NNODES )) ||
    { echo "Invalid node rank '${NODE_RANK}' for NNODES=$NNODES" >&2; exit 1; }
if (( NNODES > 1 )); then
    [[ -n "$MASTER_ADDR" && "$MASTER_PORT" =~ ^[1-9][0-9]*$ ]] && (( MASTER_PORT <= 65535 )) ||
        { echo "Missing multi-node rendezvous address or invalid port" >&2; exit 1; }
fi
TOTAL_GPUS=$((NGPUS * NNODES))
single_process_env() {
    unset LOCAL_RANK RANK WORLD_SIZE LOCAL_WORLD_SIZE GROUP_RANK
    unset PET_NNODES PET_NODE_RANK PET_MASTER_ADDR PET_MASTER_PORT PET_NPROC_PER_NODE
}
single_process_env
PY="${FRAGLLM_PYTHON:-}"
if [[ -z "$PY" ]]; then
    # Resolve the interpreter in the current mount namespace, ignoring stale shebangs.
    mount_root=/
    for prefix in "$REPO/../../env" "${mount_root}personal_fast_storage/anaconda3/envs" \
        "${mount_root}"home/dataset-assist-*/personal_fast_storage/anaconda3/envs; do
        if [[ -x "$prefix/fragllm_qwen35/bin/python" ]]; then
            PY="$prefix/fragllm_qwen35/bin/python"
            break
        fi
    done
fi
[[ -x "$PY" ]] || { echo "Cannot locate fragllm_qwen35 Python" >&2; exit 1; }
export SAFETENSORS_FAST_GPU=1 DS_IGNORE_CUDA_DETECTION=1 DS_SKIP_CUDA_CHECK=1
export TRITON_CACHE_DIR=/tmp/fragllm_triton_cache TORCH_NCCL_ASYNC_ERROR_HANDLING=1
if (( NNODES > 1 )); then
    if [[ -z "${NCCL_SOCKET_IFNAME:-}" ]]; then
        if [[ -d /sys/class/net/eth0 ]]; then
            export NCCL_SOCKET_IFNAME="eth0"
            export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"
        fi
    fi
    export NCCL_SOCKET_NTHREADS="${NCCL_SOCKET_NTHREADS:-4}"
    export NCCL_NSOCKS_PERTHREAD="${NCCL_NSOCKS_PERTHREAD:-4}"
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
CACHE_DIR="${FRAGLLM_CACHE_DIR:-$ROOT/cache}"
export HF_HOME="$CACHE_DIR/huggingface" TORCH_HOME="$CACHE_DIR/torch" XDG_CACHE_HOME="$CACHE_DIR/xdg"
DATA_DIR="${FRAGLLM_DATA_DIR:-$REPO/data_v2_swissprot/05_tasks}"
FEATURE_STORE="${FRAGLLM_FEATURE_STORE:-$(dirname "$DATA_DIR")/06_esm2_3b_features}"
MODEL_PATH="${FRAGLLM_QWEN_PATH:-$ROOT/pretrained_model/Qwen3.5-9B}"
STAGE0="${FRAGLLM_STAGE0_CKPT:-$REPO/checkpoints/v3_stage0_proteinsam/best.pt}"
STAGE1="${FRAGLLM_STAGE1_DIR:-$REPO/checkpoints/v3_stage1_align}"
MICRO="${FRAGLLM_BATCH_SIZE:-4}"
[[ "$MICRO" =~ ^[1-9][0-9]*$ ]] || exit 1
if [[ -n "${FRAGLLM_GRAD_ACCUM:-}" ]]; then
    GRAD_ACCUM="$FRAGLLM_GRAD_ACCUM"
elif (( 64 % (TOTAL_GPUS * MICRO) == 0 )); then
    GRAD_ACCUM=$((64 / (TOTAL_GPUS * MICRO)))
elif (( TOTAL_GPUS == 12 && MICRO == 4 )); then
    GRAD_ACCUM=2
else
    GRAD_ACCUM=0
fi


enable_nfs_log() {
    local tag="$1"
    local logdir="$REPO/checkpoints/v3_logs"
    mkdir -p "$logdir"
    local logfile="$logdir/${tag}_node${NODE_RANK}_$(date +%m%d_%H%M%S)_$$.log"
    exec > >(tee -a "$logfile") 2>&1
    echo "NFS_LOG=$logfile host=$(hostname) node=$NODE_RANK/$NNODES master=${MASTER_ADDR:-none}:${MASTER_PORT:-none} ifname=${NCCL_SOCKET_IFNAME:-auto}"
}

launch_torchrun() {
    local opts=("--nproc_per_node=$NGPUS")
    if (( NNODES == 1 )); then
        opts+=(--standalone)
    else
        opts+=("--nnodes=$NNODES" "--node_rank=$NODE_RANK" "--master_addr=$MASTER_ADDR" "--master_port=$MASTER_PORT")
    fi
    local runner=()
    if [[ -n "${FRAGLLM_LAUNCH_TIMEOUT:-}" ]]; then
        runner=(timeout --kill-after=15s "$FRAGLLM_LAUNCH_TIMEOUT")
    fi
    "${runner[@]}" "$PY" -m torch.distributed.run "${opts[@]}" "$@"
}

train_v3() {
    if [[ ! "$GRAD_ACCUM" =~ ^[1-9][0-9]*$ ]] ||
        [[ -z "${FRAGLLM_GRAD_ACCUM:-}" && $((MICRO * TOTAL_GPUS * GRAD_ACCUM)) != 64 && $((MICRO * TOTAL_GPUS * GRAD_ACCUM)) != 96 ]]; then
        echo "Invalid global batch. Set FRAGLLM_GRAD_ACCUM explicitly." >&2
        return 1
    fi
    echo "node=$NODE_RANK/$NNODES GPUs=$TOTAL_GPUS micro=$MICRO accum=$GRAD_ACCUM global=$((MICRO * TOTAL_GPUS * GRAD_ACCUM))"
    launch_torchrun -m scripts.train_fragllm_v2 --model-path "$MODEL_PATH" --data-dir "$DATA_DIR" \
        --feature-store "$FEATURE_STORE" --architecture-version v3 --dataset-version v3 \
        --max-seq-len 2048 --max-discovery-targets 64 --batch-size "$MICRO" --grad-accum "$GRAD_ACCUM" \
        --activation-checkpointing "${FRAGLLM_ACT_CKPT:-selective}" --workers "${FRAGLLM_WORKERS:-4}" \
        --referring-weight 1.0 --grounding-weight 1.0 --length-bucket-mult 32 --min-lr-ratio 0.10 \
        --save-total-limit "${FRAGLLM_SAVE_TOTAL_LIMIT:-3}" --resume "$@"
}

stage2_v3() {
    local variant=$1 rank=$2 alpha=$3 rate=$4 marker=$5
    local out="$REPO/checkpoints/v3_stage2_$variant"
    local merged="${out}_merged"
    local sam_rate="3e-6"
    if (( MICRO * TOTAL_GPUS * GRAD_ACCUM == 96 )); then
        sam_rate="3.6e-6"
        if [[ "$rate" == "7e-5" ]]; then rate="8.5e-5"; fi
        if [[ "$rate" == "6e-5" ]]; then rate="7.3e-5"; fi
    fi
    train_v3 --stage 2 --stage1 "$STAGE1" --output-dir "$out" --epochs 3.0 \
        --lora-r "$rank" --lora-alpha "$alpha" --lora-dropout 0.05 --weight-decay 0.01 \
        --lr "$rate" --sam-lr "$sam_rate" --position-loss-weight 2.0 --disjoint-mask-repulsion 0.0 \
        --lr-scheduler wsd --wsd-warmup-ratio 0.05 --wsd-stable-ratio 0.75 --discovery-weight 2.5 \
        --ligand-freq-weighting --max-sample-weight 6.0 --hard-neg-boost 2.2 --easy-neg-boost 1.4 \
        --discovery-complex-boost 1.5 --save-steps "${FRAGLLM_SAVE_STEPS:-469}" \
        --save-eval-milestones --save-plateau-checkpoint --no-load-best-at-end
    if (( NODE_RANK == 0 )); then
        single_process_env
        [[ -s "$out/stage2_summary.json" && -s "$out/plateau_checkpoint/meta.json" ]]
        if [[ ! -s "$merged/.merge_verified" ]]; then
            mkdir -p "$merged"
            rm -f -- "$merged/.merge_verified"
            "$PY" -m scripts.merge_lora_v2 --model-path "$MODEL_PATH" --checkpoint "$out" --output-dir "$merged" --check
            printf 'verified\n' > "$merged/.verified.tmp"
            mv "$merged/.verified.tmp" "$merged/.merge_verified"
        fi
        echo "$marker"
    else
        for ((_w=0; _w<180; _w++)); do
            [[ -s "$merged/.merge_verified" ]] && break
            sleep 5
        done
    fi
}
