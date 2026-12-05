#!/usr/bin/env bash
set -e

# Always run from Action-slot/scripts so relative paths (../datasets/...) work
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

DATA_ROOT="${DATA_ROOT:-/content/taco_dataset}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-4}"

echo "=== [Smoke Test] Phase 3 (Causal + Diffusion, 1 epoch, BF16) ==="
echo "DATA_ROOT=${DATA_ROOT} | BATCH_SIZE=${BATCH_SIZE}"

python train_taco.py \
  --dataset taco \
  --root "${DATA_ROOT}" \
  --model_name causal_diff_action_slot \
  --backbone x3d \
  --num_slots 64 \
  --allocated_slot \
  --bg_slot \
  --bg_mask \
  --action_attn_weight 1.0 \
  --bg_attn_weight 0.5 \
  --slot_iters 3 \
  --learnable_slots \
  --loss_type asl \
  --use_ema \
  --video_aug \
  --use_causal \
  --num_confounders 32 \
  --tde_alpha 0.3 \
  --causal_inv_weight 0.15 \
  --use_diffusion \
  --diff_layers 2 \
  --diff_steps 1000 \
  --ddim_steps 6 \
  --diff_ensemble 3 \
  --diff_loss_weight 0.5 \
  --batch_size "${BATCH_SIZE}" \
  --epochs 1 \
  --val_every 1 \
  --save_every 1 \
  --lr 5e-4 \
  --backbone_lr_mult 0.2 \
  --wd 0.05 \
  --warmup_epochs 1 \
  --amp \
  --grad_clip 1.0 \
  --num_workers "${NUM_WORKERS}" \
  --exp_name smoke_phase3_l4
