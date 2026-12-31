#!/usr/bin/env bash
set -euo pipefail
REPO_EARLY="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
LOGDIR="$REPO_EARLY/checkpoints/v3_probe_logs"
mkdir -p "$LOGDIR"
LOGFILE="$LOGDIR/probe_$(hostname)_$(date +%m%d_%H%M%S)_$$.log"
exec > >(tee -a "$LOGFILE") 2>&1
echo "=== PROBE START $(date -Is) host=$(hostname) logfile=$LOGFILE ==="
env | grep -Ei '^(NNODES|.*RANK|.*WORLD_SIZE|MASTER_.*|PET_.*|VC_.*|POD_.*|NCCL_.*|GLOO_.*|UCX_.*|IB_.*|CUDA_.*|NVIDIA_.*|.*GPU.*|.*IFNAME|HOSTNAME|KUBERNETES_.*)=' \
    | grep -Eiv '(TOKEN|SECRET|PASSWORD|KEY|CREDENTIAL)' | sort || true
ls -la /dev/infiniband 2>/dev/null || echo 'NO /dev/infiniband'
for d in /sys/class/net/*; do echo "NET $(basename $d) state=$(cat $d/operstate 2>/dev/null) speed=$(cat $d/speed 2>/dev/null)"; done
ls -la /sys/class/infiniband 2>/dev/null || true
ibstat 2>/dev/null || true
ibv_devinfo 2>/dev/null || true
nvidia-smi -L || true
source "$(dirname -- "${BASH_SOURCE[0]}")/_z4_dist_env.sh"
echo "PARSED_DIST: NNODES=$NNODES NODE_RANK=$NODE_RANK NGPUS=$NGPUS TOTAL_GPUS=$TOTAL_GPUS MASTER_ADDR=${MASTER_ADDR:-} MASTER_PORT=${MASTER_PORT:-} NCCL_IF=${NCCL_SOCKET_IFNAME:-} GLOO_IF=${GLOO_SOCKET_IFNAME:-}"
getent hosts "${MASTER_ADDR:-localhost}" || true
(( NNODES >= 2 && TOTAL_GPUS >= 8 ))
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-NET}"
mkdir -p "$CACHE_DIR"
work="$(mktemp -d "$CACHE_DIR/v3_probe.XXXXXXXX")"
trap 'rm -rf -- "$work"' EXIT
opts=()
if [[ "${FRAGLLM_PROBE_ACCUM2:-1}" == 1 ]]; then opts+=(--probe-accum2); fi
FRAGLLM_LAUNCH_TIMEOUT="${FRAGLLM_PROBE_TIMEOUT:-480s}" launch_torchrun -m scripts.smoke_test_v3_gpu --probe --work-dir "$work" --model-path "$MODEL_PATH" \
    --data-dir "$DATA_DIR" --feature-store "$FEATURE_STORE" --stage0 "$STAGE0" "${opts[@]}"
if (( NODE_RANK == 0 )); then
    cat "$work/probe.json"
    cp "$work/probe.json" "$LOGDIR/last_probe.json"
    echo MULTINODE_PROBE_V3_DONE
fi
