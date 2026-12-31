#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_z4_dist_env.sh"
enable_nfs_log "stage1_align_v3"
S1_LR="1e-4"
S1_SAM_LR="1e-5"
S1_SAVE="${FRAGLLM_SAVE_STEPS:-938}"
if (( MICRO * TOTAL_GPUS * GRAD_ACCUM == 96 )); then
    S1_LR="1.2e-4"
    S1_SAM_LR="1.2e-5"
    S1_SAVE="${FRAGLLM_SAVE_STEPS:-469}"
fi
train_v3 --stage 1 --stage0 "$STAGE0" --output-dir "$STAGE1" --epochs 1.5 \
    --lr "$S1_LR" --sam-lr "$S1_SAM_LR" --position-loss-weight 5.0 --discovery-weight 2.0 \
    --lr-scheduler cosine_min_lr --save-steps "$S1_SAVE"
if (( NODE_RANK == 0 )); then
    single_process_env
    "$PY" - "$STAGE1" <<'PYTHON'
import sys
from scripts.train_fragllm_v2 import audit_stage1, ProteinQwen35Config
assert ProteinQwen35Config.from_pretrained(sys.argv[1], local_files_only=True).architecture_version == "v3"
print(audit_stage1(sys.argv[1]))
print("AUDIT_STAGE1_V3_OK")
PYTHON
    printf 'verified\n' > "$STAGE1/.audit_v3_ok"
    echo STAGE1_ALIGN_V3_DONE
else
    for ((_w=0; _w<60; _w++)); do
        [[ -s "$STAGE1/.audit_v3_ok" ]] && break
        sleep 2
    done
fi
