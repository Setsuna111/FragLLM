#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_z4_dist_env.sh"
enable_nfs_log "stage1_align_v3"
train_v3 --stage 1 --stage0 "$STAGE0" --output-dir "$STAGE1" --epochs 1.5 \
    --lr 1e-4 --sam-lr 1e-5 --position-loss-weight 5.0 --discovery-weight 2.0 \
    --lr-scheduler cosine_min_lr --save-steps "${FRAGLLM_SAVE_STEPS:-938}"
if (( NODE_RANK == 0 )); then
    single_process_env
    "$PY" - "$STAGE1" <<'PYTHON'
import sys
from scripts.train_fragllm_v2 import audit_stage1, ProteinQwen35Config
assert ProteinQwen35Config.from_pretrained(sys.argv[1], local_files_only=True).architecture_version == "v3"
print(audit_stage1(sys.argv[1]))
print("AUDIT_STAGE1_V3_OK")
PYTHON
    echo STAGE1_ALIGN_V3_DONE
fi
