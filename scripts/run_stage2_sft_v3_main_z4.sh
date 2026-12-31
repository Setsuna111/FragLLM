#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_z4_dist_env.sh"
enable_nfs_log "stage2_sft_v3_main"
stage2_v3 main 64 128 7e-5 STAGE2_SFT_V3_MAIN_DONE
