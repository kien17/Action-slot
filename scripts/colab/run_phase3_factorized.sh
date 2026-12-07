#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

BACKBONE="${BACKBONE:-x3d}"
DATA_ROOT="${DATA_ROOT:-/content/taco_dataset}"
if [ "${BACKBONE}" = "x3d_l" ]; then
  DEFAULT_BS=14
  DEFAULT_EPOCHS=36
  DEFAULT_VAL_EVERY=2
  DEFAULT_MIXUP=0.25
  DEFAULT_BB_LR_MULT=1.0
  DEFAULT_WD=0.10
  DEFAULT_EGO_W=0.3
else
  DEFAULT_BS=8
  DEFAULT_EPOCHS=60
  DEFAULT_VAL_EVERY=5
  DEFAULT_MIXUP=0.25
  DEFAULT_BB_LR_MULT=1.0
  DEFAULT_WD=0.08
  DEFAULT_EGO_W=0.3
fi
BATCH_SIZE="${BATCH_SIZE:-${DEFAULT_BS}}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
EPOCHS="${EPOCHS:-${DEFAULT_EPOCHS}}"
VAL_EVERY="${VAL_EVERY:-${DEFAULT_VAL_EVERY}}"
NUM_WORKERS="${NUM_WORKERS:-10}"
DIFF_LAYERS="${DIFF_LAYERS:-2}"
LR="${LR:-5e-4}"
BACKBONE_LR_MULT="${BACKBONE_LR_MULT:-${DEFAULT_BB_LR_MULT}}"
WD="${WD:-${DEFAULT_WD}}"
WARMUP_EPOCHS="${WARMUP_EPOCHS:-5}"
MIXUP_ALPHA="${MIXUP_ALPHA:-${DEFAULT_MIXUP}}"
LABEL_SMOOTH="${LABEL_SMOOTH:-0.05}"
PAIR_LOSS_W="${PAIR_LOSS_W:-0.20}"
EGO_LOSS_W="${EGO_LOSS_W:-${DEFAULT_EGO_W}}"
BG_ATTN_W="${BG_ATTN_W:-0.2}"
TDE_ALPHA="${TDE_ALPHA:-0.1}"
MULTI_CLIP="${MULTI_CLIP:-1}"
HIER_HEAD="${HIER_HEAD:-1}"
TS="$(date +%d%m%Y_%H%M)"
EXP_NAME="${EXP_NAME:-phase3_hier_fact6x20_${BACKBONE}_L${DIFF_LAYERS}_64c_${TS}}"
RESUME_ARG=""
if [ -n "${RESUME_PATH:-}" ]; then
  RESUME_ARG="--resume ${RESUME_PATH}"
fi
FPN_ARG=""
if [[ "${BACKBONE}" == x3d* ]]; then
  FPN_ARG="--use_fpn"
fi
HIER_ARG=""
if [ "${HIER_HEAD}" = "1" ]; then
  HIER_ARG="--hierarchical_head"
fi

echo "=== [Phase 3 Tri-Factorized] ${BACKBONE} + Factorized(6x20) + Hierarchical(32x2) + Causal-v3 + Masked-Slot Diffusion ==="
python train_taco.py \
  --dataset taco \
  --root "${DATA_ROOT}" \
  --model_name causal_diff_action_slot \
  --backbone "${BACKBONE}" \
  ${FPN_ARG} \
  --factorized_slots \
  ${HIER_ARG} \
  --num_slots 64 \
  --allocated_slot \
  --bg_slot \
  --bg_mask \
  --action_attn_weight 0.0 \
  --bg_attn_weight "${BG_ATTN_W}" \
  --ego_loss_weight "${EGO_LOSS_W}" \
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
  --lr "${LR}" \
  --backbone_lr_mult "${BACKBONE_LR_MULT}" \
  --wd "${WD}" \
  --warmup_epochs "${WARMUP_EPOCHS}" \
  --amp \
  --grad_clip 1.0 \
  --num_workers "${NUM_WORKERS}" \
  --exp_name "${EXP_NAME}" \
  ${RESUME_ARG}
