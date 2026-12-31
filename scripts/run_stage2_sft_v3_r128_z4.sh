#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_z4_dist_env.sh"
enable_nfs_log "stage2_sft_v3_r128"
stage2_v3 r128 128 256 6e-5 STAGE2_SFT_V3_R128_DONE
