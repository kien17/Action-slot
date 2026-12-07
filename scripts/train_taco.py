import os
import sys
_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_SCRIPTS_DIR, '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(1, _SCRIPTS_DIR)

import argparse
import json
from tqdm import tqdm
from PIL import Image
import numpy as np
from parser import get_parser
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.metrics import average_precision_score

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import torch.nn.functional as F
import torch.nn as nn

torch.backends.cudnn.benchmark = True
try:
    torch.cuda.empty_cache()
except Exception:
    pass

from datasets.taco import TACO
from model import generate_model
from loss import ActionSlotLoss
from losses_advanced import AsymmetricLoss, CausalInvarianceLoss, PairwiseInteractionLoss, ModelEMA
from utils import AverageMeter


def plot_result(result, args, logdir):
    """Save training curves instead of showing them (headless-safe)."""
    if result is None or len(result) == 0:
        return
    text = ["mAP", "loss"]
    x = [i + 1 for i in range(0, args.epochs, args.val_every)]
    x = x if len(x) > 0 and x[-1] == args.epochs else x + [args.epochs]
    x = x[: len(result)]
    fig, ax = plt.subplots(2, 1, figsize=(10, 6))
    for i in range(2):
        ax[i].plot(x, result[:len(x), i])
        ax[i].set_title(text[i])
    fig.tight_layout()
    out = os.path.join(logdir, 'curve.png')
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved training curve to {out}")


def _unwrap_model(model):
    return model.module if isinstance(model, nn.DataParallel) else model


def _get_amp_dtype(device, enabled):
    if not enabled:
        return torch.float32
    if isinstance(device, str):
        device_type = device
    else:
        device_type = device.type
    if device_type != 'cuda' or not torch.cuda.is_available():
        return torch.float32
    # Prefer BF16 only on Ampere+ (sm_80+, native BF16 Tensor Cores like L4/A100).
    # Turing GPUs (T4, sm_75) emulate BF16 slowly; use hardware FP16 + GradScaler instead.
    major, _ = torch.cuda.get_device_capability()
    if major >= 8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def build_optimizer(model, args):
    """Differential LR: backbone gets backbone_lr_mult * lr, rest gets lr."""
    backbone_mult = float(getattr(args, 'backbone_lr_mult', 1.0))
    base_lr = float(args.lr)
    wd = float(args.wd)

    backbone_params = []
    other_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # Heuristic: pretrained backbone gets backbone_lr_mult * lr,
        # while the newly-initialized DinoTemporalBackbone 3D neck gets full lr.
        if name.startswith('resnet.vit.'):
            backbone_params.append(param)
        elif (name.startswith('resnet.') and not name.startswith(('resnet.stem.', 'resnet.temporal_blocks.', 'resnet.diff_proj.'))) or name.startswith('model.'):
            backbone_params.append(param)
        else:
            other_params.append(param)

    param_groups = []
    if backbone_params:
        param_groups.append({'params': backbone_params, 'lr': base_lr * backbone_mult, 'name': 'backbone'})
    if other_params:
        param_groups.append({'params': other_params, 'lr': base_lr, 'name': 'head'})
    if not param_groups:
        param_groups = [{'params': [p for p in model.parameters() if p.requires_grad], 'lr': base_lr}]
    optimizer = optim.AdamW(param_groups, lr=base_lr, weight_decay=wd)
    return optimizer


def build_scheduler(optimizer, args, steps_per_epoch):
    """Linear warmup + cosine annealing. Scheduler is stepped per optimizer update."""
    warmup_epochs = max(0, int(getattr(args, 'warmup_epochs', 5)))
    total_epochs = max(1, int(args.epochs))
    total_steps = max(1, total_epochs * max(1, steps_per_epoch))
    warmup_steps = min(warmup_epochs * max(1, steps_per_epoch), total_steps - 1)

    def lr_lambda(step):
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        # Cosine decay from 1.0 to 0.01
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _format_metrics(mAP, c_mAP, b_mAP, p_mAP, group_c_mAP, group_b_mAP, group_p_mAP):
    return [
        f'(val) mAP: {mAP}',
        f'(val) mAP of the c: {c_mAP}',
        f'(val) mAP of the b: {b_mAP}',
        f'(val) mAP of the p: {p_mAP}',
        f'(val) mAP of the c+: {group_c_mAP}',
        f'(val) mAP of the b+: {group_b_mAP}',
        f'(val) mAP of the p+: {group_p_mAP}',
    ]


class Engine(object):
    """Training/inference engine with AMP, EMA, resume, and causal/diff losses."""

    def __init__(self, args, model, optimizer, num_actor_class, scheduler=None, device='cuda'):
        self.args = args
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.num_actor_class = num_actor_class
        self.device = device

        if hasattr(self.model, 'resolution'):
            attention_res = (self.model.resolution[0] * args.bg_upsample, self.model.resolution[1] * args.bg_upsample)
        else:
            attention_res = None
        self.criterion = ActionSlotLoss(args, num_actor_class, attention_res).to(self.device)

        # Actor loss selection (ASL supported for allocated-slot multi-label setup)
        self.use_asl = (getattr(args, 'loss_type', 'bce') == 'asl') and (self.criterion.actor_loss_type == 0)
        self.asl = AsymmetricLoss(gamma_neg=2.0, gamma_pos=0.0, clip=0.05).to(self.device) if self.use_asl else None
        if self.use_asl:
            print('[Loss] Using AsymmetricLoss for actor classification (allocated slot mode).')
        else:
            print('[Loss] Using default ActionSlotLoss actor criterion.')

        # Causal invariance loss
        self.use_causal = bool(getattr(args, 'use_causal', False))
        self.causal_inv_weight = float(getattr(args, 'causal_inv_weight', 0.15))
        self.causal_inv = CausalInvarianceLoss(weight=1.0).to(self.device) if self.use_causal else None

        # Diffusion loss weight
        self.diff_loss_weight = float(getattr(args, 'diff_loss_weight', 0.5))

        # Phase 4 anti-overfitting: Mixup, Label Smoothing & Pairwise (x, x+) separation
        self.mixup_alpha = float(getattr(args, 'mixup_alpha', 0.0))
        self.label_smooth = float(getattr(args, 'label_smooth', 0.0))
        self.pair_loss_weight = float(getattr(args, 'pair_loss_weight', 0.0))
        self.pair_loss = PairwiseInteractionLoss(margin=1.0).to(self.device) if self.pair_loss_weight > 0.0 else None

        # AMP / grad accumulation
        self.grad_accum = max(1, int(getattr(args, 'grad_accum', 1)))
        self.grad_clip = float(getattr(args, 'grad_clip', 1.0))
        self.amp_enabled = bool(getattr(args, 'amp', False)) and str(self.device).startswith('cuda') and torch.cuda.is_available()
        self.amp_dtype = _get_amp_dtype(self.device, self.amp_enabled)
        use_scaler = self.amp_enabled and (self.amp_dtype == torch.float16)
        self.scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)
        if self.amp_enabled:
            print(f'[AMP] enabled dtype={self.amp_dtype} scaler={use_scaler} grad_accum={self.grad_accum} grad_clip={self.grad_clip}')

        # EMA
        self.ema = None
        if bool(getattr(args, 'use_ema', False)):
            self.ema = ModelEMA(_unwrap_model(self.model), decay=0.99)
            self.ema.to(self.device)
            print('[EMA] enabled (decay=0.99 with warmup)')

        self.cur_epoch = 0
        self.train_loss = []
        self.val_loss = []
        self.bestval = 1e10
        self.best_mAP = 1e-5
        self.best_log = []
        self.global_step = 0
        self.reset_log()

    def reset_log(self):
        self.loss_epoch = 0.
        self.ego_loss_epoch = 0.
        self.attn_loss_epoch = 0.
        self.action_attn_loss_epoch = 0.
        self.bg_attn_loss_epoch = 0.
        self.actor_loss_epoch = 0.
        self.diff_loss_epoch = 0.
        self.causal_inv_epoch = 0.
        self.correct_ego = 0
        self.total_ego = 0
        self.label_actor_list = []
        self.map_pred_actor_list = []
        self.action_inter = AverageMeter()
        self.action_union = AverageMeter()
        self.bg_inter = AverageMeter()
        self.bg_union = AverageMeter()

    def _forward_model(self, model, inputs, batch):
        """Call model with targets when supported (needed for diffusion training)."""
        # The causal-diff model accepts targets=...; the original does not.
        model_unwrapped = _unwrap_model(model)
        if getattr(self.args, 'use_diffusion', False) and model_unwrapped.__class__.__name__ == 'CAUSAL_DIFF_ACTION_SLOT':
            try:
                return model(inputs, targets=batch['actor'])
            except TypeError:
                return model(inputs)
        return model(inputs)

    def _compute_actor_loss(self, pred_actor, actor_gt, is_train=False):
        tgt = actor_gt
        if is_train and self.label_smooth > 0.0 and self.criterion.actor_loss_type == 0:
            tgt = actor_gt * (1.0 - self.label_smooth) + 0.5 * self.label_smooth
        if self.use_asl and self.asl is not None:
            return self.asl(pred_actor, tgt)
        return self.criterion.actor_loss(pred_actor, tgt)

    def step(self, batch, mode='train'):
        is_train = (mode == 'train')
        for k in batch:
            if isinstance(batch[k], torch.Tensor):
                batch[k] = batch[k].to(self.device, non_blocking=True)

        video_in = batch['videos']
        if self.args.box:
            box_in = batch['box']
            if isinstance(box_in, np.ndarray):
                boxes = torch.from_numpy(box_in).to(self.device, dtype=torch.float32)
            else:
                boxes = box_in.to(self.device, dtype=torch.float32)
        else:
            boxes = None

        inputs = []
        for i in range(seq_len):
            inputs.append(video_in[i].to(self.device, dtype=torch.float32))

        # Optional Video Mixup during training (fights overfitting on 2,753 videos)
        use_mixup = is_train and self.mixup_alpha > 0.0 and inputs[0].size(0) > 1
        mix_lam = 1.0
        ego_b = None
        if use_mixup:
            mix_lam = float(np.random.beta(self.mixup_alpha, self.mixup_alpha))
            perm = torch.randperm(inputs[0].size(0), device=self.device)
            inputs = [mix_lam * fr + (1.0 - mix_lam) * fr[perm] for fr in inputs]
            batch['actor'] = mix_lam * batch['actor'] + (1.0 - mix_lam) * batch['actor'][perm]
            ego_b = batch['ego'][perm]
            if 'bg_seg' in batch and isinstance(batch['bg_seg'], list) and len(batch['bg_seg']) > 0:
                batch['bg_seg'] = [
                    (mix_lam * bg.to(self.device) + (1.0 - mix_lam) * bg.to(self.device)[perm])
                    for bg in batch['bg_seg']
                ]

        attn = None
        with torch.amp.autocast('cuda', dtype=self.amp_dtype, enabled=self.amp_enabled):
            if self.args.box:
                pred_ego, pred_actor = self.model(inputs, boxes)
            else:
                pred_ego, pred_actor, attn = self._forward_model(self.model, inputs, batch)

            # Base losses (ego + attn) from criterion; actor handled separately to allow ASL/TDE.
            if use_mixup and ego_b is not None and pred_ego is not None:
                ego_loss = (
                    mix_lam * self.criterion.ego_loss(pred_ego.float(), batch['ego'])
                    + (1.0 - mix_lam) * self.criterion.ego_loss(pred_ego.float(), ego_b)
                )
            else:
                ego_loss = self.criterion.ego_loss(pred_ego.float(), batch['ego'])
            if ego_loss is None:
                ego_loss = torch.zeros((), device=self.device)

            actor_loss_main = self._compute_actor_loss(pred_actor, batch['actor'], is_train=is_train)

        # nn.BCELoss inside attn_loss is unsafe under CUDA autocast -> compute in FP32 outside autocast.
        with torch.amp.autocast('cuda', enabled=False):
            attn_fp32 = attn.float().clamp(1e-6, 1.0 - 1e-6) if attn is not None else None
            attn_losses = self.criterion.attn_loss(attn_fp32, batch, pred_actor.float(), False if mode == 'train' else True)
            action_attn_loss = attn_losses.get('attn_loss', None)
            bg_attn_loss = attn_losses.get('bg_attn_loss', None)

            attn_loss = torch.zeros((), device=self.device, dtype=torch.float32)
            if self.criterion.attn_loss_type == 1 and action_attn_loss is not None:
                attn_loss = action_attn_loss
            elif self.criterion.attn_loss_type == 2 and action_attn_loss is not None:
                attn_loss = action_attn_loss * self.args.action_attn_weight
                self.action_attn_loss_epoch += float(action_attn_loss.detach().item())
            elif self.criterion.attn_loss_type == 3:
                if action_attn_loss is not None:
                    attn_loss = attn_loss + self.args.action_attn_weight * action_attn_loss
                    self.action_attn_loss_epoch += float(action_attn_loss.detach().item())
                if bg_attn_loss is not None:
                    attn_loss = attn_loss + self.args.bg_attn_weight * bg_attn_loss
                    self.bg_attn_loss_epoch += float(bg_attn_loss.detach().item())
            elif self.criterion.attn_loss_type == 4 and bg_attn_loss is not None:
                attn_loss = self.args.bg_attn_weight * bg_attn_loss
                self.bg_attn_loss_epoch += float(bg_attn_loss.detach().item())

            loss = actor_loss_main.float() + self.args.ego_loss_weight * ego_loss.float()
            if is_train and self.pair_loss is not None:
                loss = loss + self.pair_loss_weight * self.pair_loss(pred_actor, batch['actor'])
            if 'slot' in self.args.model_name and (self.args.action_attn_weight > 0. or self.args.bg_attn_weight > 0. or self.args.obj_mask):
                loss = loss + attn_loss

            # Causal auxiliary losses + invariance + factorized marginal supervision
            model_unwrapped = _unwrap_model(self.model)
            aux = getattr(model_unwrapped, 'last_aux', None)
            if is_train and self.use_causal and isinstance(aux, dict) and aux:
                cf = aux.get('cf', None)
                direct_tde = aux.get('direct_tde', None)
                ortho_loss = aux.get('ortho_loss', None)
                obj_logits = aux.get('obj_logits', None)
                act_logits = aux.get('act_logits', None)
                if direct_tde is not None:
                    loss = loss + 0.5 * self._compute_actor_loss(direct_tde, batch['actor'], is_train=True)
                if cf is not None:
                    # Auxiliary Town/background bias estimator (detached S_bg)
                    loss = loss + 0.3 * self._compute_actor_loss(cf, batch['actor'], is_train=True)
                if obj_logits is not None and act_logits is not None and batch['actor'].size(-1) == 64:
                    y64 = batch['actor']
                    # Marginal object targets [B, 6]: c, c+, b, b+, p, p+
                    y_obj = torch.stack([
                        y64[:, 0:12].max(dim=-1).values,
                        y64[:, 12:24].max(dim=-1).values,
                        y64[:, 24:36].max(dim=-1).values,
                        y64[:, 36:48].max(dim=-1).values,
                        y64[:, 48:56].max(dim=-1).values,
                        y64[:, 56:64].max(dim=-1).values,
                    ], dim=-1)
                    # Marginal trajectory targets [B, 20]: 12 vehicle + 8 pedestrian
                    y_veh = torch.stack([y64[:, 0:12], y64[:, 12:24], y64[:, 24:36], y64[:, 36:48]], dim=1).max(dim=1).values
                    y_ped = torch.stack([y64[:, 48:56], y64[:, 56:64]], dim=1).max(dim=1).values
                    y_act = torch.cat([y_veh, y_ped], dim=-1)
                    loss = loss + 0.35 * self._compute_actor_loss(obj_logits, y_obj, is_train=True)
                    loss = loss + 0.35 * self._compute_actor_loss(act_logits, y_act, is_train=True)
                    # Factorized negative-slot attention supervision (FP32, outside autocast):
                    # suppresses ONLY truly absent objects (y_obj==0) & absent trajectories (y_act==0).
                    attn_obj = aux.get('attn_obj', None)
                    attn_act = aux.get('attn_act', None)
                    if attn_obj is not None and attn_act is not None:
                        neg_obj = (y_obj == 0.0)
                        neg_act = (y_act == 0.0)
                        fac_attn_loss = torch.zeros((), device=self.device, dtype=torch.float32)
                        if neg_obj.any():
                            ao = attn_obj.float().clamp(1e-6, 1.0 - 1e-6)[neg_obj]
                            fac_attn_loss = fac_attn_loss + F.binary_cross_entropy(ao, torch.zeros_like(ao))
                        if neg_act.any():
                            aa = attn_act.float().clamp(1e-6, 1.0 - 1e-6)[neg_act]
                            fac_attn_loss = fac_attn_loss + F.binary_cross_entropy(aa, torch.zeros_like(aa))
                        loss = loss + 0.5 * fac_attn_loss
                        self.action_attn_loss_epoch += float((0.5 * fac_attn_loss).detach().item())
                pres_logits = aux.get('pres_logits', None)
                inter_logits = aux.get('inter_logits', None)
                if pres_logits is not None and inter_logits is not None and batch['actor'].size(-1) == 64:
                    y64_h = batch['actor']
                    y_non = torch.cat([y64_h[:, 0:12], y64_h[:, 24:36], y64_h[:, 48:56]], dim=-1)
                    y_int = torch.cat([y64_h[:, 12:24], y64_h[:, 36:48], y64_h[:, 56:64]], dim=-1)
                    y_pres = torch.maximum(y_non, y_int)
                    loss = loss + 0.30 * self._compute_actor_loss(pres_logits, y_pres, is_train=True)
                    y_inter = (y_int / (y_non + y_int + 1e-6)).clamp(0.0, 1.0)
                    pres_mask = (y_pres > 0.1).float()
                    inter_bce = F.binary_cross_entropy_with_logits(
                        inter_logits.float(), y_inter.float(), reduction='none'
                    )
                    inter_loss = (inter_bce * pres_mask).sum() / pres_mask.sum().clamp(min=1.0)
                    loss = loss + 0.35 * inter_loss
                if ortho_loss is not None:
                    # Inter-agent slot disentanglement (keeps c/b/p slots orthogonal)
                    ortho_w = self.causal_inv_weight * ortho_loss.float()
                    loss = loss + ortho_w
                    self.causal_inv_epoch += float(ortho_w.detach().item())

            # Diffusion MSE loss (model stores it during forward_train)
            diff_loss = getattr(model_unwrapped, 'last_diff_loss', None)
            if is_train and diff_loss is not None:
                if not torch.is_tensor(diff_loss):
                    diff_loss = torch.tensor(float(diff_loss), device=self.device)
                diff_w = self.diff_loss_weight * diff_loss.float()
                loss = loss + diff_w
                self.diff_loss_epoch += float(diff_w.detach().item())

            loss_to_backprop = loss / self.grad_accum

        # Metrics / logging accumulators (detach)
        self.loss_epoch += float(loss.detach().item())
        self.actor_loss_epoch += float(actor_loss_main.detach().item())
        self.ego_loss_epoch += float(ego_loss.detach().item())
        if torch.is_tensor(attn_loss):
            self.attn_loss_epoch += float(attn_loss.detach().item())

        with torch.no_grad():
            _, pred_ego_idx = torch.max(pred_ego.data, 1)
            ego = batch['ego']
            self.total_ego += ego.size(0)
            self.correct_ego += (pred_ego_idx == ego).sum().item()

            if ('slot' in args.model_name and not args.allocated_slot) or args.box:
                pred_actor_soft = torch.nn.functional.softmax(pred_actor, dim=-1)
                _, pred_actor_idx = torch.max(pred_actor_soft.data, -1)
                pred_actor_idx = pred_actor_idx.detach().cpu().numpy().astype(int)
                map_batch_new_pred_actor = []
                for i, b in enumerate(pred_actor_idx):
                    map_new_pred = np.zeros(num_actor_class, dtype=np.float32) + 1e-5
                    for j, pred in enumerate(b):
                        if pred != num_actor_class:
                            if pred_actor_soft[i, j, pred] > map_new_pred[pred]:
                                map_new_pred[pred] = float(pred_actor_soft[i, j, pred].detach().cpu())
                    map_batch_new_pred_actor.append(map_new_pred)
                self.map_pred_actor_list.append(np.array(map_batch_new_pred_actor))
                self.label_actor_list.append(batch['slot_eval_gt'].detach().cpu().numpy())
            else:
                pred_actor_sig = torch.sigmoid(pred_actor.float())
                self.map_pred_actor_list.append(pred_actor_sig.detach().cpu().numpy())
                self.label_actor_list.append(batch['actor'].detach().float().cpu().numpy())

        if is_train:
            self.scaler.scale(loss_to_backprop).backward()
            self.global_step += 1
            do_step = (self.global_step % self.grad_accum) == 0
            if do_step:
                if self.grad_clip and self.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                if self.scheduler is not None:
                    self.scheduler.step()
                if self.ema is not None:
                    self.ema.update(_unwrap_model(self.model))
        else:
            if attn_losses.get('action_inter', None) is not None:
                self.action_inter.update(attn_losses['action_inter'])
                self.action_union.update(attn_losses['action_union'])
            if attn_losses.get('bg_inter', None) is not None:
                self.bg_inter.update(attn_losses['bg_inter'])
                self.bg_union.update(attn_losses['bg_union'])

    def train(self):
        self.reset_log()
        if self.scheduler is not None:
            try:
                lr0 = self.scheduler.get_last_lr()[0]
            except Exception:
                lr0 = self.args.lr
            print(f"Current epoch: {self.cur_epoch}, lr: {lr0:.6g}")
        else:
            print(f"Current epoch: {self.cur_epoch}")

        self.model.train()
        self.num_batches = len(dataloader_train)
        self.optimizer.zero_grad(set_to_none=True)
        for data in tqdm(dataloader_train):
            self.step(data, 'train')

        # Flush leftover grads if grad_accum didn't land on boundary
        if (self.global_step % self.grad_accum) != 0:
            if self.grad_clip and self.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            if self.scheduler is not None:
                self.scheduler.step()
            if self.ema is not None:
                self.ema.update(_unwrap_model(self.model))

        map_pred_actor_list = np.concatenate(self.map_pred_actor_list, axis=0)
        label_actor_list = np.concatenate(self.label_actor_list, axis=0)

        # Skip train mAP computation when soft Mixup labels are active (sklearn requires binary labels)
        if self.mixup_alpha > 0.0:
            label_bin = (label_actor_list >= 0.5).astype(np.float32)
        else:
            label_bin = label_actor_list
        try:
            mAP = average_precision_score(label_bin, map_pred_actor_list.astype(np.float32))
        except Exception:
            mAP = float('nan')

        loss_epoch = self.loss_epoch / max(1, self.num_batches)
        actor_loss_epoch = self.actor_loss_epoch / max(1, self.num_batches)
        ego_loss_epoch = self.ego_loss_epoch / max(1, self.num_batches)

        print(f'acc of the ego: {self.correct_ego / max(1, self.total_ego)}')
        print('total loss')
        print(loss_epoch)
        if self.diff_loss_epoch > 0:
            print('diff loss (weighted):')
            print(self.diff_loss_epoch / max(1, self.num_batches))
        if self.causal_inv_epoch > 0:
            print('causal inv loss (weighted):')
            print(self.causal_inv_epoch / max(1, self.num_batches))

        if self.args.action_attn_weight > 0 or self.args.bg_attn_weight > 0:
            attn_loss_epoch = self.attn_loss_epoch / max(1, self.num_batches)
            print('attn loss:')
            print(attn_loss_epoch)
            if self.args.action_attn_weight > 0:
                print('action_attn_loss')
                print(self.action_attn_loss_epoch / max(1, self.num_batches))
            if args.bg_attn_weight > 0:
                print('bg_attn_loss_epoch')
                print(self.bg_attn_loss_epoch / max(1, self.num_batches))

        print('-' * 20)
        print('actor loss:')
        print(actor_loss_epoch)
        print('ego loss:')
        print(ego_loss_epoch)
        print(f'(train) mAP of the actor: {mAP}')
        self.train_loss.append(loss_epoch)
        self.cur_epoch += 1

    def _evaluate_model(self, model, dataloader):
        """Run validation on a specific model (used for EMA)."""
        was_training = model.training
        model.eval()
        self.reset_log()
        self.num_batches = len(dataloader)
        with torch.no_grad():
            for data in tqdm(dataloader):
                # temporarily point self.model to the eval model
                old = self.model
                self.model = model
                try:
                    self.step(data, 'val')
                finally:
                    self.model = old
        if was_training:
            model.train()

    def validate(self, dataloader):
        eval_model = self.ema.module if (self.ema is not None) else self.model
        if self.ema is not None:
            print('[Eval] using EMA weights')

        n_clips = max(1, int(getattr(self.args, 'multi_clip_eval', 1)))
        if n_clips == 1:
            if hasattr(dataloader.dataset, '_eval_clip_pos'):
                dataloader.dataset._eval_clip_pos = None
            self._evaluate_model(eval_model, dataloader)
            map_pred_actor_list = np.concatenate(self.map_pred_actor_list, axis=0)
            label_actor_list = np.concatenate(self.label_actor_list, axis=0)
        else:
            clip_positions = np.linspace(0.2, 0.8, n_clips).tolist()
            print(f'[Eval] Multi-clip averaging across {n_clips} clips: {[round(c, 2) for c in clip_positions]}')
            preds_accum = None
            label_actor_list = None
            for pos in clip_positions:
                dataloader.dataset._eval_clip_pos = pos
                self._evaluate_model(eval_model, dataloader)
                cur_pred = np.concatenate(self.map_pred_actor_list, axis=0)
                preds_accum = cur_pred if preds_accum is None else (preds_accum + cur_pred)
                if label_actor_list is None:
                    label_actor_list = np.concatenate(self.label_actor_list, axis=0)
            dataloader.dataset._eval_clip_pos = None
            map_pred_actor_list = preds_accum / float(n_clips)

        save_cp = False
        if args.action_attn_weight > 0. or args.bg_attn_weight > 0.:
            attn_loss_epoch = self.attn_loss_epoch / max(1, self.num_batches)
            print('attn loss:')
            print(attn_loss_epoch)
            if args.action_attn_weight > 0.:
                print('action_attn_loss')
                print(self.action_attn_loss_epoch / max(1, self.num_batches))
            if args.bg_attn_weight > 0.:
                print('bg_attn_loss_epoch')
                print(self.bg_attn_loss_epoch / max(1, self.num_batches))

        if args.action_attn_weight > 0 and args.bg_attn_weight > 0 and self.action_union.sum is not None:
            iou = self.action_inter.sum / (self.action_union.sum + 1e-10)
            for i, val in enumerate(iou):
                print('Action IoU {0}: {1:.2f}'.format(i, val * 100))
            iou = self.bg_inter.sum / (self.bg_union.sum + 1e-10)
            for i, val in enumerate(iou):
                print('BG IoU {0}: {1:.2f}'.format(i, val * 100))

        map_pred_actor_list = map_pred_actor_list.reshape((map_pred_actor_list.shape[0], num_actor_class))
        label_actor_list = label_actor_list.reshape((label_actor_list.shape[0], num_actor_class))

        mAP = average_precision_score(label_actor_list, map_pred_actor_list.astype(np.float32))
        c_mAP = average_precision_score(label_actor_list[:, :12], map_pred_actor_list[:, :12].astype(np.float32))
        b_mAP = average_precision_score(label_actor_list[:, 24:36], map_pred_actor_list[:, 24:36].astype(np.float32))
        p_mAP = average_precision_score(label_actor_list[:, 48:56], map_pred_actor_list[:, 48:56].astype(np.float32))
        group_c_mAP = average_precision_score(label_actor_list[:, 12:24], map_pred_actor_list[:, 12:24].astype(np.float32))
        group_b_mAP = average_precision_score(label_actor_list[:, 36:48], map_pred_actor_list[:, 36:48].astype(np.float32))
        group_p_mAP = average_precision_score(label_actor_list[:, 56:64], map_pred_actor_list[:, 56:64].astype(np.float32))
        mAP_per_class = average_precision_score(label_actor_list, map_pred_actor_list.astype(np.float32), average=None)

        print(f'(val) mAP: {mAP}')
        print(f'(val) mAP of the c: {c_mAP}')
        print(f'(val) mAP of the b: {b_mAP}')
        print(f'(val) mAP of the p: {p_mAP}')
        print(f'(val) mAP of the c+: {group_c_mAP}')
        print(f'(val) mAP of the b+: {group_b_mAP}')
        print(f'(val) mAP of the p+: {group_p_mAP}')

        print(f'acc of the ego: {self.correct_ego / max(1, self.total_ego)}')
        writer.add_scalar('mAP/val', mAP, self.cur_epoch)
        writer.add_scalar('ego/val_acc', self.correct_ego / max(1, self.total_ego), self.cur_epoch)

        if mAP > self.best_mAP:
            self.best_mAP = mAP
            self.best_log = _format_metrics(mAP, c_mAP, b_mAP, p_mAP, group_c_mAP, group_b_mAP, group_p_mAP)
            save_cp = True
        print(f'best mAP : {self.best_mAP}')

        with open(os.path.join(logdir, 'mAP.txt'), 'a') as f:
            f.write('epoch: ' + str(self.cur_epoch) + '\n')
            f.write('best mAP: %.4f\n' % self.best_mAP)
            f.write('mAP: %.4f\n' % mAP)
            f.write('mAP of c: %.4f\n' % c_mAP)
            f.write('mAP of b: %.4f\n' % b_mAP)
            f.write('mAP of p: %.4f\n' % p_mAP)
            f.write('mAP of c+: %.4f\n' % group_c_mAP)
            f.write('mAP of b+: %.4f\n' % group_b_mAP)
            f.write('mAP of p+: %.4f\n' % group_p_mAP)
            f.write('c per class: + \n')
            for ap in mAP_per_class[:12].tolist():
                f.write('%.4f ' % ap)
            f.write('\n')
            f.write('b per class: \n')
            for ap in mAP_per_class[12:24].tolist():
                f.write('%.4f ' % ap)
            f.write('\n')
            f.write('c+ per class: \n')
            for ap in mAP_per_class[24:36].tolist():
                f.write('%.4f ' % ap)
            f.write('\n')
            f.write('b+ per class: \n')
            for ap in mAP_per_class[36:48].tolist():
                f.write('%.4f ' % ap)
            f.write('\n')
            f.write('p per class: \n')
            for ap in mAP_per_class[48:56].tolist():
                f.write('%.4f ' % ap)
            f.write('\n')
            f.write('p+ per class: \n')
            for ap in mAP_per_class[56:64].tolist():
                f.write('%.4f ' % ap)
            f.write('\n')
            f.write('*' * 15 + '\n')

        total_loss = self.loss_epoch / float(max(1, self.num_batches))
        tqdm.write(f'Epoch {self.cur_epoch:03d} Loss: {total_loss:3.3f}')
        self.val_loss.append(total_loss)
        return save_cp, [mAP, total_loss]

    def save(self, is_best):
        os.makedirs(logdir, exist_ok=True)
        model_to_save = _unwrap_model(self.model)
        if is_best:
            self.bestval = self.val_loss[-1] if self.val_loss else self.bestval
            self.bestval_epoch = self.cur_epoch
            torch.save(model_to_save.state_dict(), os.path.join(logdir, 'best_model.pth'))
            if self.ema is not None:
                torch.save(self.ema.state_dict(), os.path.join(logdir, 'best_model_ema.pth'))
            tqdm.write('====== Overwrote best model ======>')

        # Periodic / rolling checkpoint for resume
        if is_best or (self.args.save_every > 0 and (self.cur_epoch % self.args.save_every == 0)):
            ckpt = {
                'epoch': self.cur_epoch,
                'model': model_to_save.state_dict(),
                'optimizer': self.optimizer.state_dict(),
                'scheduler': self.scheduler.state_dict() if self.scheduler is not None else None,
                'ema': self.ema.state_dict() if self.ema is not None else None,
                'best_mAP': self.best_mAP,
                'best_log': self.best_log,
                'scaler': self.scaler.state_dict() if self.scaler is not None else None,
                'args': vars(self.args),
            }
            torch.save(ckpt, os.path.join(logdir, 'last_checkpoint.pth'))

    def load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=self.device)
        model_to_load = _unwrap_model(self.model)
        if isinstance(ckpt, dict) and 'model' in ckpt:
            model_to_load.load_state_dict(ckpt['model'], strict=False)
            if self.optimizer is not None and ckpt.get('optimizer') is not None:
                try:
                    self.optimizer.load_state_dict(ckpt['optimizer'])
                except Exception as e:
                    print(f'[Resume] optimizer state not loaded: {e}')
            if self.scheduler is not None and ckpt.get('scheduler') is not None:
                try:
                    self.scheduler.load_state_dict(ckpt['scheduler'])
                except Exception as e:
                    print(f'[Resume] scheduler state not loaded: {e}')
            if self.ema is not None and ckpt.get('ema') is not None:
                try:
                    self.ema.load_state_dict(ckpt['ema'])
                except Exception as e:
                    print(f'[Resume] EMA state not loaded: {e}')
            if self.scaler is not None and ckpt.get('scaler') is not None:
                try:
                    self.scaler.load_state_dict(ckpt['scaler'])
                except Exception as e:
                    print(f'[Resume] scaler state not loaded: {e}')
            self.cur_epoch = int(ckpt.get('epoch', 0))
            self.best_mAP = float(ckpt.get('best_mAP', 1e-5))
            self.best_log = ckpt.get('best_log', [])
            print(f'[Resume] loaded {path} (epoch={self.cur_epoch}, best_mAP={self.best_mAP:.4f})')
        else:
            # Plain state dict
            model_to_load.load_state_dict(ckpt, strict=False)
            print(f'[Resume] loaded model weights from {path} (no optimizer/scheduler state)')

if __name__ == '__main__':
    args, logdir = get_parser()
    os.makedirs(logdir, exist_ok=True)
    print(args)
    print(f'Checkpoint path: {logdir}')
    writer = SummaryWriter(log_dir=logdir)
    seq_len = args.seq_len

    device = args.device if (args.device != 'cuda' or torch.cuda.is_available()) else 'cpu'
    if device != args.device:
        print(f'[Device] CUDA not available, falling back to {device}')

    num_ego_class = 4
    num_actor_class = 64

    print('initialize train set')
    train_set = TACO(args=args, split='train')
    print('initialize val set')
    val_set = TACO(args=args, split='val')

    dataloader_train = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=(4 if args.num_workers > 0 else None),
    )
    # Use batch_size=min(8, args.batch_size) & drop_last=False on val (5-8x faster than batch_size=1!)
    val_bs = max(1, min(8, args.batch_size))
    dataloader_val = DataLoader(
        val_set, batch_size=val_bs, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, drop_last=False,
        persistent_workers=False,
        prefetch_factor=(4 if args.num_workers > 0 else None),
    )

    # Model
    model = generate_model(args, num_ego_class, num_actor_class).to(device)

    optimizer = build_optimizer(_unwrap_model(model), args)
    # steps_per_epoch counts optimizer updates (after grad accumulation)
    updates_per_epoch = math.ceil(len(dataloader_train) / max(1, int(getattr(args, 'grad_accum', 1))))
    scheduler = build_scheduler(optimizer, args, updates_per_epoch)
    print(f'[Scheduler] warmup_epochs={getattr(args, "warmup_epochs", 5)} total_epochs={args.epochs} updates_per_epoch={updates_per_epoch}')

    trainer = Engine(args, model, optimizer, num_actor_class, scheduler, device=device)

    # Resume
    if getattr(args, 'resume', ''):
        resume_path = args.resume
        if os.path.isdir(resume_path):
            resume_path = os.path.join(resume_path, 'last_checkpoint.pth')
        if os.path.isfile(resume_path):
            trainer.load_checkpoint(resume_path)
        else:
            print(f'[Resume] checkpoint not found: {resume_path}')

    result_list = []
    for epoch in range(trainer.cur_epoch, args.epochs):
        trainer.train()
        if (epoch % args.val_every == 0 or epoch == args.epochs - 1):
            is_best, res = trainer.validate(dataloader_val)
            trainer.save(is_best)
            result_list.append(res)
        elif args.save_every > 0 and (trainer.cur_epoch % args.save_every == 0):
            trainer.save(is_best=False)

    if trainer.best_log:
        print('********** Best model **********')
        for s in trainer.best_log:
            print(s)
    if result_list:
        plot_result(np.array(result_list), args, logdir)
    writer.close()
