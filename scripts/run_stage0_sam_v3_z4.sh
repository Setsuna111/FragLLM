#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_z4_dist_env.sh"
(( NNODES == 1 && NGPUS == 4 ))
categories="$(dirname "$DATA_DIR")/07b_stage0_v3_category_prompts"
"$PY" -m scripts.precompute_qwen_stage0_v3_prompts --model-path "$MODEL_PATH" --output-dir "$categories"
launch_torchrun -m scripts.train_stage0_proteinsam_v3 --data-dir "$DATA_DIR" --feature-store "$FEATURE_STORE" \
    --prompt-store "$(dirname "$DATA_DIR")/07_stage0_qwen_prompts" --category-prompts "$categories/category_prompts.pt" \
    --output-dir "$REPO/checkpoints/v3_stage0_proteinsam" --lr 2e-5 --batch-size 8 --epochs 10 --warmup-steps 1000 \
    --save-every-steps "${FRAGLLM_SAVE_STEPS:-1500}" --length-bucket-mult 32 --resume
