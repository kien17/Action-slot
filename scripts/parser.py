import argparse
import os
import re


def _sanitize_name(name: str) -> str:
    """Make a filesystem-safe directory name (Windows/Drive friendly)."""
    if name is None:
        return ""
    # Replace path separators and illegal Windows chars, collapse whitespace.
    name = str(name).strip()
    name = re.sub(r"[\\/:*?\"<>|\n\r\t]+", "_", name)
    name = re.sub(r"\s+", "_", name)
    name = re.sub(r"_+", "_", name).strip("._")
    return name


def get_parser():
    parser = argparse.ArgumentParser()

    # dataset
    parser.add_argument('--dataset', type=str, default='taco', choices=['taco', 'oats', 'nuscenes'])
    parser.add_argument('--oats_test_split', type=str, default='0', choices=['s1', 's2', 's3'])
    parser.add_argument('--root', type=str, help='dataset path')

    # model
    parser.add_argument('--model_name', type=str, help='Unique experiment identifier.')
    parser.add_argument('--backbone', type=str, default="x3d")
    parser.add_argument('--num_slots', type=int, default=64, help='')
    parser.add_argument('--seq_len', type=int, default=16, help='')
    parser.add_argument('--allocated_slot', help="", action="store_true")
    parser.add_argument('--channel', type=int, default=256, help='')
    parser.add_argument('--box', help="", action="store_true")

    # attention
    parser.add_argument('--bg_slot', help="", action="store_true")
    parser.add_argument('--action_attn_weight', type=float, default=0., help='')
    parser.add_argument('--bg_attn_weight', type=float, default=0., help='')
    parser.add_argument('--bg_mask', help="", action="store_true")
    parser.add_argument('--mask_every_frame', type=int, default=4, help='')
    parser.add_argument('--bg_upsample', type=int, default=4, help='')
    parser.add_argument('--obj_mask', help="", action="store_true")
    parser.add_argument('--flow', help="", action="store_true")

    # action loss
    parser.add_argument('--bce_pos_weight', type=float, default=10, help='')
    parser.add_argument('--ce_pos_weight', type=float, default=1, help='')
    parser.add_argument('--ce_neg_weight', type=float, default=0.05, help='')
    parser.add_argument('--ego_loss_weight', type=float, default=0.5, help='')

    # training
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    parser.add_argument('--pretrain', type=str, default='', choices=['taco', 'oats'])
    parser.add_argument('--epochs', type=int, default=100, help='Number of train epochs.')
    parser.add_argument('--wd', type=float, default=0.07, help='')
    parser.add_argument('--lr', type=float, default=5e-4, help='Learning rate.')
    parser.add_argument('--scheduler', help="", action="store_true")
    parser.add_argument('--val_every', type=int, default=10, help='Validation frequency (epochs).')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--num_workers', type=int, default=8, help='Number of train epochs.')
    parser.add_argument('--parallel', help="", action="store_true")
    parser.add_argument('--tune_block_idx', type=int, default=[0, 1, 2, -3, -2, -1], nargs='+')

    # Phase 0 infra
    parser.add_argument('--amp', action='store_true', help='Enable BF16/FP16 autocast on CUDA')
    parser.add_argument('--grad_accum', type=int, default=1, help='Gradient accumulation steps')
    parser.add_argument('--grad_clip', type=float, default=1.0, help='Gradient clipping max norm (<=0 disables)')
    parser.add_argument('--resume', type=str, default='', help='Path to last_checkpoint.pth to resume from')
    parser.add_argument('--save_every', type=int, default=5, help='Save last_checkpoint.pth every N epochs')
    parser.add_argument('--exp_name', type=str, default='', help='Clean experiment folder name (no newlines/colons)')

    # Phase 1 recipe / slot attention
    parser.add_argument('--slot_iters', type=int, default=1, help='Number of slot-attention iterations')
    parser.add_argument('--learnable_slots', action='store_true', help='Use learnable slot initializations')
    parser.add_argument('--loss_type', type=str, default='bce', choices=['bce', 'asl'], help='Actor loss type')
    parser.add_argument('--use_ema', action='store_true', help='Track EMA weights for validation')
    parser.add_argument('--video_aug', action='store_true', help='Apply consistent video augmentation on train split')
    parser.add_argument('--backbone_lr_mult', type=float, default=0.2, help='LR multiplier for backbone params')
    parser.add_argument('--warmup_epochs', type=int, default=5, help='Linear warmup epochs before cosine decay')

    # Phase 2 causal
    parser.add_argument('--use_causal', action='store_true', help='Enable causal deconfounding + TDE head')
    parser.add_argument('--num_confounders', type=int, default=32, help='Number of confounder prototypes')
    parser.add_argument('--tde_alpha', type=float, default=0.3, help='Initial alpha for TDE counterfactual subtraction')
    parser.add_argument('--causal_inv_weight', type=float, default=0.15, help='Weight for causal invariance loss')

    # Phase 3 diffusion
    parser.add_argument('--use_diffusion', action='store_true', help='Enable latent slot diffusion refiner')
    parser.add_argument('--diff_layers', type=int, default=2, help='Number of DiT blocks in diffusion refiner')
    parser.add_argument('--diff_steps', type=int, default=1000, help='Diffusion training timesteps')
    parser.add_argument('--ddim_steps', type=int, default=6, help='DDIM sampling steps at eval')
    parser.add_argument('--diff_ensemble', type=int, default=1, help='Number of diffusion trajectories to ensemble at eval')
    parser.add_argument('--diff_loss_weight', type=float, default=0.5, help='Weight for diffusion MSE loss')

    # Phase 4 backbone & anti-overfitting
    parser.add_argument('--use_fpn', action='store_true', help='Enable Down-FPN (Stage4 16x48 -> 8x24) on X3D')
    parser.add_argument('--factorized_slots', action='store_true', help='Enable Factorized Object(6) x Action(20) Slot Attention -> 64')
    parser.add_argument('--hierarchical_head', action='store_true', help='Enable Hierarchical Presence(32) x Ego-Interaction(2) conditional head')
    parser.add_argument('--pair_loss_weight', type=float, default=0.0, help='Weight for PairwiseInteractionLoss separating (x, x+) pairs')
    parser.add_argument('--dino_unfreeze_blocks', type=int, default=0, help='Number of last DINOv3/v2 blocks to unfreeze (0=frozen)')
    parser.add_argument('--mixup_alpha', type=float, default=0.0, help='Video Mixup Beta(alpha, alpha) parameter (0 disables)')
    parser.add_argument('--label_smooth', type=float, default=0.0, help='Multi-label smoothing epsilon (0 disables)')

    # eval
    parser.add_argument('--model_index', type=int, default=-1)
    parser.add_argument('--cp', type=str, default='best_model.pth')
    parser.add_argument('--plot', help="", action="store_true")
    parser.add_argument('--plot_threshold', type=float, default=0, help='')
    parser.add_argument('--plot_mode', type=str, default='both')
    parser.add_argument('--val_confusion', help="", action="store_true")
    parser.add_argument('--ego_motion', type=int, default=-1)
    parser.add_argument('--scale', type=float, default=-1.0)
    parser.add_argument('--multi_clip_eval', type=int, default=1, help='Number of temporal clips to average at eval')

    # others
    parser.add_argument('--test', help="", action="store_true")
    parser.add_argument('--gt', help="", action="store_true")

    args = parser.parse_args()

    if not args.bg_mask:
        args.bg_attn_weight = 0.

    if args.pretrain == '':
        if args.dataset == 'oats' and args.oats_test_split != '0':
            based_log = args.dataset + '_' + args.oats_test_split + '_log'
        else:
            based_log = args.dataset + '_log'
    else:
        if args.dataset == 'oats':
            if args.oats_test_split == '0':
                # Keep legacy behavior but avoid returning None; fall back to default log.
                based_log = args.dataset + '_pretrained_' + args.pretrain + '_log'
            else:
                based_log = args.dataset + '_' + '_pretrained_' + args.pretrain + args.oats_test_split + '_log'
        else:
            based_log = args.dataset + '_pretrained_' + args.pretrain

    if not os.path.isdir(based_log):
        os.makedirs(based_log, exist_ok=True)
    based_log = os.path.join(based_log, args.model_name)
    if not os.path.isdir(based_log):
        os.makedirs(based_log, exist_ok=True)

    # Clean logdir naming (no newlines/colons) to be Windows/Drive safe.
    if args.exp_name:
        exp_folder = _sanitize_name(args.exp_name)
    else:
        # Compact, readable default name.
        parts = [
            f"slots{args.num_slots}",
            f"alloc{int(args.allocated_slot)}",
            _sanitize_name(args.backbone),
            f"ch{args.channel}",
            f"it{getattr(args, 'slot_iters', 1)}",
            f"asl{int(getattr(args, 'loss_type', 'bce') == 'asl')}",
            f"ema{int(getattr(args, 'use_ema', False))}",
            f"causal{int(getattr(args, 'use_causal', False))}",
            f"diff{int(getattr(args, 'use_diffusion', False))}",
            f"ep{args.epochs}",
            f"lr{args.lr:g}",
            f"wd{args.wd:g}",
        ]
        if args.model_index != -1:
            parts.append(f"idx{args.model_index}")
        exp_folder = "_".join(parts)

    logdir = os.path.join(based_log, exp_folder)
    return args, logdir
