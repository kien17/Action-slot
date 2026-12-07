#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

BACKBONE="${BACKBONE:-x3d}"
DATA_ROOT="${DATA_ROOT:-/content/taco_dataset}"
BATCH_SIZE="${BATCH_SIZE:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
EPOCHS="${EPOCHS:-60}"
VAL_EVERY="${VAL_EVERY:-5}"
NUM_WORKERS="${NUM_WORKERS:-10}"
DIFF_LAYERS="${DIFF_LAYERS:-2}"
MIXUP_ALPHA="${MIXUP_ALPHA:-0.25}"
LABEL_SMOOTH="${LABEL_SMOOTH:-0.05}"
PAIR_LOSS_W="${PAIR_LOSS_W:-0.20}"
TDE_ALPHA="${TDE_ALPHA:-0.1}"
MULTI_CLIP="${MULTI_CLIP:-1}"
TS="$(date +%d%m%Y_%H%M)"
EXP_NAME="${EXP_NAME:-phase3_factorized6x20_${BACKBONE}_L${DIFF_LAYERS}_64c_${TS}}"
RESUME_ARG=""
if [ -n "${RESUME_PATH:-}" ]; then
  RESUME_ARG="--resume ${RESUME_PATH}"
fi
FPN_ARG=""
if [[ "${BACKBONE}" == x3d* ]]; then
  FPN_ARG="--use_fpn"
fi

echo "=== [Phase 3 Factorized] ${BACKBONE} + Factorized(6 Obj x 20 Act) + Causal-v3 + Masked-Slot Diffusion ==="
python train_taco.py \
  --dataset taco \
  --root "${DATA_ROOT}" \
  --model_name causal_diff_action_slot \
  --backbone "${BACKBONE}" \
  ${FPN_ARG} \
  --factorized_slots \
  --num_slots 64 \
  --allocated_slot \
  --bg_slot \
  --bg_mask \
  --action_attn_weight 0.0 \
  --bg_attn_weight 0.2 \
  --ego_loss_weight 0.1 \
  --slot_iters 3 \
  --learnable_slots \
  --loss_type asl \
  --pair_loss_weight "${PAIR_LOSS_W}" \
  --use_ema \
  --video_aug \
  --mixup_alpha "${MIXUP_ALPHA}" \
  --label_smooth "${LABEL_SMOOTH}" \
  --use_causal \
  --num_confounders 32 \
  --tde_alpha "${TDE_ALPHA}" \
  --causal_inv_weight 0.15 \
  --use_diffusion \
  --diff_layers "${DIFF_LAYERS}" \
  --diff_steps 1000 \
  --ddim_steps 6 \
  --diff_ensemble 3 \
  --diff_loss_weight 0.15 \
  --multi_clip_eval "${MULTI_CLIP}" \
  --batch_size "${BATCH_SIZE}" \
  --grad_accum "${GRAD_ACCUM}" \
  --epochs "${EPOCHS}" \
  --val_every "${VAL_EVERY}" \
  --save_every 5 \
  --lr 5e-4 \
  --backbone_lr_mult 1.0 \
  --wd 0.08 \
  --warmup_epochs 5 \
  --amp \
  --grad_clip 1.0 \
  --num_workers "${NUM_WORKERS}" \
  --exp_name "${EXP_NAME}" \
  ${RESUME_ARG}
