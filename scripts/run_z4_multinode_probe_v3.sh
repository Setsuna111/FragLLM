#!/usr/bin/env bash
set -euo pipefail
env | grep -Ei '^(NNODES|.*RANK|.*WORLD_SIZE|MASTER_.*|PET_.*|VC_.*|POD_.*|NCCL_.*|GLOO_.*|UCX_.*|IB_.*|CUDA_.*|NVIDIA_.*|.*GPU.*|.*IFNAME|HOSTNAME)=' \
    | grep -Eiv '(TOKEN|SECRET|PASSWORD|KEY|CREDENTIAL)' | sort || true
ip addr || true
ibstat || true
ibv_devinfo || true
nvidia-smi || true
source "$(dirname -- "${BASH_SOURCE[0]}")/_z4_dist_env.sh"
(( TOTAL_GPUS == 16 && NNODES == 4 ))
mkdir -p "$CACHE_DIR"
work="$(mktemp -d "$CACHE_DIR/v3_probe.XXXXXXXX")"
trap 'rm -rf -- "$work"' EXIT
opts=()
if [[ "${FRAGLLM_PROBE_ACCUM2:-1}" == 1 ]]; then opts+=(--probe-accum2); fi
FRAGLLM_LAUNCH_TIMEOUT="${FRAGLLM_PROBE_TIMEOUT:-300s}" launch_torchrun -m scripts.smoke_test_v3_gpu --probe --work-dir "$work" --model-path "$MODEL_PATH" \
    --data-dir "$DATA_DIR" --feature-store "$FEATURE_STORE" --stage0 "$STAGE0" "${opts[@]}"
if (( NODE_RANK == 0 )); then
    cat "$work/probe.json"
    echo MULTINODE_PROBE_V3_DONE
fi
