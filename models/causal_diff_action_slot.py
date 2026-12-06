"""
CAUSAL_DIFF_ACTION_SLOT: X3D + multi-iter Slot Attention + optional causal
deconfounding + optional latent slot diffusion + optional counterfactual TDE head.

This model is designed as a drop-in extension of the original ACTION_SLOT for
TACO 64-class. It keeps backward-compatible defaults while exposing Phase 1-3
features behind flags.

Forward returns (ego_logits, actor_logits, attn_masks) to match train_taco.py.
Extra training signals are exposed via attributes:
  - self.last_diff_loss: scalar tensor (0 if diffusion disabled)
  - self.last_aux: dict with optional keys: fac, cf, tde, causal_inv_term inputs
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from classifier import Allocated_Head, Head
from causal_module import (
    BackdoorDeconfounder,
    ContextFusion,
    CounterfactualTDEHead,
    EgoFiLMConditioner,
    slot_orthogonality_loss,
)
from slot_diffusion import SlotDiffusionRefiner
try:
    from dino_backbone import DinoTemporalBackbone
except Exception:
    DinoTemporalBackbone = None


class SlotAttention(nn.Module):
    """Multi-iteration slot attention with optional learnable slots.

    Returns:
        slots_act: [B, num_actor_class, D] (or num_slots when not allocated)
        bg_slot:   [B, 1, D] (only when return_bg_slot=True)
        attn_ori:  [B, N_total, L] attention weights from the final iteration
    """

    def __init__(
        self,
        num_slots: int,
        dim: int,
        num_actor_class: int = 64,
        eps: float = 1e-8,
        input_dim: int = 64,
        resolution=(16, 8, 24),
        allocated_slot: bool = True,
        slot_iters: int = 1,
        learnable_slots: bool = False,
        return_bg_slot: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.num_slots = num_slots
        self.num_actor_class = num_actor_class
        self.allocated_slot = allocated_slot
        self.eps = eps
        self.scale = dim ** -0.5
        self.resolution = list(resolution)
        self.slot_iters = max(1, int(slot_iters))
        self.learnable_slots = bool(learnable_slots)
        self.return_bg_slot = bool(return_bg_slot)

        # Gaussian init parameters (kept for compatibility / extension)
        self.slots_mu = nn.Parameter(torch.randn(1, 1, dim))
        self.slots_sigma = nn.Parameter(torch.randn(1, 1, dim).abs())

        self.FC1 = nn.Linear(dim, dim)
        self.FC2 = nn.Linear(dim, dim)
        self.LN = nn.LayerNorm(dim)

        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)

        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.gru = nn.GRUCell(dim, dim)

        self.norm_input = nn.LayerNorm(dim)
        self.norm_slots = nn.LayerNorm(dim)
        self.norm_pre_ff = nn.LayerNorm(dim)

        self.pe = SoftPositionEmbed3D(dim, self.resolution)

        if self.learnable_slots:
            self.slots = nn.Parameter(torch.randn(1, self.num_slots, dim) * 0.02)
        else:
            mu = self.slots_mu.expand(1, self.num_slots, -1)
            sigma = self.slots_sigma.expand(1, self.num_slots, -1)
            slots = torch.normal(mu, sigma).contiguous()
            self.register_buffer("slots", slots)

    def _get_slots(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        slots = self.slots.expand(batch_size, -1, -1)
        # keep slots in module dtype for GRU stability; cast later if needed
        return slots

    def _project_inputs(self, inputs: torch.Tensor) -> torch.Tensor:
        b, l, h, w, d = inputs.shape
        x = self.pe(inputs)
        x = torch.reshape(x, (b, -1, d))
        x = self.LN(x)
        x = self.FC1(x)
        x = F.relu(x)
        x = self.FC2(x)
        return self.norm_input(x)

    def get_3d_slot(self, slots: torch.Tensor, inputs: torch.Tensor):
        b = inputs.shape[0]
        inputs = self._project_inputs(inputs)
        k, v = self.to_k(inputs), self.to_v(inputs)
        n_in = inputs.shape[1]

        attn_ori = None
        for _ in range(self.slot_iters):
            slots_prev = slots
            slots_norm = self.norm_slots(slots)
            q = self.to_q(slots_norm)
            dots = torch.einsum("bid,bjd->bij", q, k) * self.scale
            attn_ori = dots.softmax(dim=1) + self.eps
            attn = attn_ori / (attn_ori.sum(dim=-1, keepdim=True) + self.eps)
            updates = torch.einsum("bjd,bij->bid", v, attn)

            # GRUCell is not autocast-friendly; run in its own weight dtype.
            gru_dtype = next(self.gru.parameters()).dtype
            gru_out = self.gru(
                updates.reshape(-1, self.dim).to(gru_dtype),
                slots_prev.reshape(-1, self.dim).to(gru_dtype),
            ).reshape(b, -1, self.dim)
            slots = gru_out.to(updates.dtype)
            slots = slots + self.fc2(F.relu(self.fc1(self.norm_pre_ff(slots))))

        # Fallback for slot_iters < 1 (shouldn't happen) to keep type checkers calm.
        if attn_ori is None:
            attn_ori = torch.zeros(
                b, slots.shape[1], n_in, device=slots.device, dtype=slots.dtype
            )
        return slots, attn_ori

    def forward(self, inputs: torch.Tensor):
        b = inputs.shape[0]
        slots = self._get_slots(b, inputs.device, inputs.dtype)
        slots, attn = self.get_3d_slot(slots, inputs)

        if self.allocated_slot:
            slots_act = slots[:, : self.num_actor_class, :]
        else:
            slots_act = slots[:, : self.num_slots, :]

        if self.return_bg_slot:
            bg_slot = slots[:, -1:, :]
            return slots_act, bg_slot, attn
        return slots_act, attn


def build_3d_grid(resolution):
    ranges = [torch.linspace(0.0, 1.0, steps=res) for res in resolution]
    grid = torch.meshgrid(*ranges, indexing="ij")
    grid = torch.stack(grid, dim=-1)
    grid = torch.reshape(grid, [resolution[0], resolution[1], resolution[2], -1])
    grid = grid.unsqueeze(0)
    return torch.cat([grid, 1.0 - grid], dim=-1)


class SoftPositionEmbed3D(nn.Module):
    def __init__(self, hidden_size: int, resolution):
        super().__init__()
        self.embedding = nn.Linear(6, hidden_size, bias=True)
        self.register_buffer("grid", build_3d_grid(resolution), persistent=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        grid = self.embedding(self.grid.to(inputs.device, inputs.dtype))
        return inputs + grid
class CAUSAL_DIFF_ACTION_SLOT(nn.Module):
    """Phase 3 model: causal deconfounding + latent slot diffusion refiner.

    Args (from argparse): uses args fields with safe getattr defaults.
    """

    def __init__(self, args, num_ego_class, num_actor_class, num_slots=64, box=False):
        super().__init__()
        self.args = args
        self.num_ego_class = num_ego_class
        self.num_actor_class = num_actor_class
        self.hidden_dim = getattr(args, "channel", 256)
        self.slot_dim = self.hidden_dim
        self.ego_c = 128

        # Config
        self.use_causal = bool(getattr(args, "use_causal", False))
        self.use_diffusion = bool(getattr(args, "use_diffusion", False))
        self.use_fpn = bool(getattr(args, "use_fpn", False))
        self.slot_iters = int(getattr(args, "slot_iters", 1))
        self.learnable_slots = bool(getattr(args, "learnable_slots", False))
        self.diff_ensemble = int(getattr(args, "diff_ensemble", 1))
        self.diff_layers = int(getattr(args, "diff_layers", 2))
        self.diff_steps = int(getattr(args, "diff_steps", 1000))
        self.ddim_steps = int(getattr(args, "ddim_steps", 6))

        # Backbone selection: x3d (X3D-M), x3d_l (X3D-L), dinov3_b/s, dinov2_b/s
        backbone = getattr(args, "backbone", "x3d")
        self.backbone_name = backbone
        self.is_dino_backbone = backbone.startswith("dinov")

        # TACO resolution defaults (matches original action_slot for x3d+taco;
        # FPN fuses Stage 4 16x48 + Stage 5 8x24 for 4x sharper small-object pixels)
        if (getattr(args, "dataset", "taco") == "oats" or getattr(args, "pretrain", "") == "oats") and getattr(args, "pretrain", "") != "taco":
            self.resolution = (7, 7)
            self.resolution3d = (16, 7, 7)
            self.use_fpn = False
        elif self.use_fpn and not self.is_dino_backbone:
            self.resolution = (16, 48)
            self.resolution3d = (16, 16, 48)
        else:
            self.resolution = (8, 24)
            self.resolution3d = (16, 8, 24)

        if self.is_dino_backbone:
            if DinoTemporalBackbone is None:
                raise ImportError("dino_backbone.py could not be imported")
            unfreeze = int(getattr(args, "dino_unfreeze_blocks", 0))
            self.resnet = DinoTemporalBackbone(
                backbone_name=backbone,
                out_c=self.hidden_dim,
                target_hw=self.resolution,
                unfreeze_blocks=unfreeze,
                neck_dropout=0.15,
            )
            self.in_c = self.hidden_dim
        elif backbone == "x3d_l":
            self.resnet = torch.hub.load("facebookresearch/pytorchvideo:main", "x3d_l", pretrained=True)
            self.resnet = self.resnet.blocks[:-1]
            self.in_c = 192
        else:
            self.backbone_name = "x3d"
            self.resnet = torch.hub.load("facebookresearch/pytorchvideo:main", "x3d_m", pretrained=True)
            self.resnet = self.resnet.blocks[:-1]
            self.in_c = 192

        # Ego branch (kept even if ego head unused) to match original feature flow
        if self.num_ego_class != 0:
            self.conv3d_ego = nn.Sequential(
                nn.ReLU(),
                nn.BatchNorm3d(self.in_c),
                nn.Conv3d(self.in_c, self.ego_c, (1, 1, 1), stride=1),
            )
        else:
            self.conv3d_ego = None

        # Actor feature projection (+ optional Multi-Scale FPN Stage4 16x48 + Stage5 8x24)
        self.conv3d = nn.Sequential(
            nn.ReLU(),
            nn.BatchNorm3d(self.in_c),
            nn.Conv3d(self.in_c, self.hidden_dim, (1, 1, 1), stride=1),
            nn.ReLU(),
        )
        if self.use_fpn and not self.is_dino_backbone:
            # X3D-M / X3D-L Stage 4 outputs 96 channels at [T=16, H=16, W=48].
            # Zero-initialized residual gate ensures Epoch 0 starts with 100%
            # pretrained Stage 5 semantics upsampled to 16x48, then smoothly
            # injects fine-grained Stage 4 detail for small bikes (b) & peds (p).
            self.fpn_lat4 = nn.Sequential(
                nn.ReLU(),
                nn.BatchNorm3d(96),
                nn.Conv3d(96, self.hidden_dim, (1, 1, 1), stride=1, bias=False),
                nn.BatchNorm3d(self.hidden_dim),
                nn.ReLU(),
                nn.Conv3d(
                    self.hidden_dim,
                    self.hidden_dim,
                    kernel_size=(1, 3, 3),
                    padding=(0, 1, 1),
                    bias=False,
                ),
                nn.BatchNorm3d(self.hidden_dim),
            )
            self.fpn_gate = nn.Parameter(torch.zeros(1, self.hidden_dim, 1, 1, 1))
        else:
            self.fpn_lat4 = None
            self.fpn_gate = None

        # Slot attention
        n_slots = (num_slots + 1) if getattr(args, "bg_slot", False) else num_slots
        # Need bg slot output whenever causal is on OR bg_slot is requested.
        need_bg = bool(getattr(args, "bg_slot", False) or self.use_causal)
        self.slot_attention = SlotAttention(
            num_slots=n_slots,
            dim=self.slot_dim,
            eps=1e-8,
            input_dim=self.hidden_dim,
            resolution=self.resolution3d,
            num_actor_class=num_actor_class,
            allocated_slot=bool(getattr(args, "allocated_slot", True)),
            slot_iters=self.slot_iters,
            learnable_slots=self.learnable_slots,
            return_bg_slot=need_bg,
        )

        # Heads
        allocated = bool(getattr(args, "allocated_slot", True))
        if allocated:
            self.head = Allocated_Head(self.slot_dim, num_ego_class, num_actor_class, self.ego_c)
        else:
            self.head = Head(self.slot_dim, num_ego_class, num_actor_class + 1, self.ego_c)

        # Causal modules (v2: Ego FiLM conditioning + S_bg-only Backdoor + Fixed-alpha TDE)
        if self.use_causal:
            num_confounders = int(getattr(args, "num_confounders", 32))
            tde_alpha = float(getattr(args, "tde_alpha", 0.2))
            self.ego_film = EgoFiLMConditioner(ego_dim=self.ego_c, slot_dim=self.slot_dim)
            self.deconfounder = BackdoorDeconfounder(
                dim=self.slot_dim,
                num_heads=4,
                num_prototypes=num_confounders,
                momentum=0.99,
            )
            self.tde_head = CounterfactualTDEHead(
                dim=self.slot_dim,
                num_actor_class=num_actor_class,
                init_alpha=tde_alpha,
                mean_momentum=0.99,
            )
        else:
            self.ego_film = None
            self.deconfounder = None
            self.tde_head = None

        # Diffusion refiner
        if self.use_diffusion:
            self.diffuser = SlotDiffusionRefiner(
                dim=self.slot_dim,
                num_slots=num_actor_class,
                num_layers=self.diff_layers,
                num_heads=4,
                ffn_ratio=2.0,
                timesteps=self.diff_steps,
                ddim_steps=self.ddim_steps,
                ensemble=self.diff_ensemble,
                dropout=0.2,
            )
        else:
            self.diffuser = None

        self.drop = nn.Dropout(p=0.5)
        self.pool = nn.AdaptiveAvgPool3d(output_size=1)

        # Training-time outputs populated during forward (for loss composition)
        self.last_diff_loss = None
        self.last_aux = {}

        # Param report
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(
            f"[CAUSAL_DIFF_ACTION_SLOT] params total={total/1e6:.3f}M ({total}) "
            f"trainable={trainable/1e6:.3f}M ({trainable}) | "
            f"causal={self.use_causal} diffusion={self.use_diffusion} "
            f"slot_iters={self.slot_iters} learnable_slots={self.learnable_slots} "
            f"diff_layers={self.diff_layers}"
        )

    def _forward_backbone(self, x):
        """x: list[T] of [B,3,H,W] or tensor [B,3,T,H,W].
        Returns (feat5, feat4) when use_fpn=True (X3D), else (feat5, None).
        """
        if isinstance(x, list):
            x = torch.stack(x, dim=0)  # [T,B,3,H,W]
            x = x.permute(1, 2, 0, 3, 4).contiguous()  # [B,3,T,H,W]
        if self.is_dino_backbone:
            return self.resnet(x), None
        feat4 = None
        num_blks = len(self.resnet)
        for idx, blk in enumerate(self.resnet):
            x = blk(x)
            if self.use_fpn and idx == num_blks - 2:
                feat4 = x
        return x, feat4

    def _build_attn_masks(self, attn, batch_size: int, new_seq_len: int, seq_len: int):
        # attn: [B, N_slots, thw]
        b, n, thw = attn.shape
        attn_masks = attn.reshape(b, n, new_seq_len, self.resolution[0], self.resolution[1])
        attn_masks = attn_masks.unsqueeze(-1)  # [B,N,T,H,W,1]
        attn_masks = attn_masks.reshape(b, n, -1)
        attn_masks = attn_masks.view(b, n, new_seq_len, self.resolution[0], self.resolution[1])
        attn_masks = attn_masks.unsqueeze(-1)
        attn_masks = attn_masks.view(b * n, 1, new_seq_len, attn_masks.shape[3], attn_masks.shape[4])
        if seq_len > new_seq_len:
            attn_masks = F.interpolate(attn_masks, size=(seq_len, self.resolution[0], self.resolution[1]), mode="trilinear")
        attn_masks = torch.reshape(attn_masks, (b, n, seq_len, self.resolution[0], self.resolution[1]))
        attn_masks = attn_masks.permute(0, 2, 1, 3, 4)  # [B,T,N,H,W]
        return attn_masks

    def forward(self, x, box=False, targets=None):
        self.last_diff_loss = None
        self.last_aux = {}

        seq_len = len(x) if isinstance(x, list) else x.shape[2]
        batch_size = x[0].shape[0] if isinstance(x, list) else x.shape[0]

        # Backbone
        feat, feat4 = self._forward_backbone(x)  # feat5: [B, 192, T, 8, 24], feat4: [B, 96, T, 16, 48] or None
        feat = self.drop(feat)

        # Ego feature
        ego_feat = None
        if self.num_ego_class != 0 and self.conv3d_ego is not None:
            ego_feat = self.conv3d_ego(feat)
            ego_feat = self.pool(ego_feat)
            ego_feat = torch.reshape(ego_feat, (batch_size, self.ego_c))

        new_seq_len = feat.shape[2]

        # Actor spatial-temporal features (+ Multi-Scale FPN 16x48 when enabled)
        x_actor = self.conv3d(feat)  # [B, D, T, 8, 24]
        if self.use_fpn and feat4 is not None and self.fpn_lat4 is not None:
            x_actor_up = F.interpolate(
                x_actor, size=feat4.shape[2:], mode="trilinear", align_corners=False
            )
            x_actor = F.relu(x_actor_up + self.fpn_gate * self.fpn_lat4(feat4))  # [B, D, T, 16, 48]
        f_3d = x_actor.permute(0, 2, 3, 4, 1).contiguous()  # [B,T,H,W,D]
        x_flat = torch.reshape(f_3d, (batch_size, new_seq_len, self.resolution[0], self.resolution[1], -1))

        # Slot attention
        slot_out = self.slot_attention(x_flat)
        if isinstance(slot_out, tuple) and len(slot_out) == 3:
            slots_act, bg_slot, attn = slot_out
        else:
            slots_act, attn = slot_out
            bg_slot = None

        attn_masks = self._build_attn_masks(attn, batch_size, new_seq_len, seq_len)

        slots_for_head = slots_act
        z_ctx = None
        tde_out = None

        # Causal v2: Ego FiLM conditioning (good physical reference) + S_bg-only Backdoor deconfounding
        if self.use_causal:
            if bg_slot is None:
                bg_slot = slots_act.mean(dim=1, keepdim=True)
            if ego_feat is None:
                ego_feat = torch.zeros(batch_size, self.ego_c, device=slots_act.device, dtype=slots_act.dtype)
            slots_ego = self.ego_film(slots_act, ego_feat)           # [B,N,D] — condition on ego motion
            z_ctx = bg_slot.squeeze(1)                               # [B,D]   — pure Town/road background confounder
            slots_for_head = self.deconfounder(slots_ego, z_ctx)     # [B,N,D] — remove Town appearance bias

        # Save pre-diffusion causal slots for dual supervision (guarantees strong backbone/causal gradients).
        slots_pre_diff = slots_for_head

        # Diffusion refiner (leak-free feature-space diffusion conditioned on causal slots & video)
        if self.use_diffusion and self.diffuser is not None:
            if self.training:
                s_refined, diff_loss = self.diffuser.forward_train(slots_for_head, f_3d, targets=None)
                self.last_diff_loss = diff_loss
                slots_for_head = s_refined
            else:
                preds = self.diffuser.forward_eval(slots_for_head, f_3d)
                # Ensemble: average refined slots then classify once.
                slots_for_head = torch.stack(preds, dim=0).mean(dim=0)
                self.last_diff_loss = slots_for_head.new_zeros(())

        # Classification
        if self.use_causal and self.tde_head is not None and z_ctx is not None:
            tde_out = self.tde_head(slots_for_head, z_ctx)
            actor_logits = tde_out["tde"]
            direct_tde = None
            if self.training and self.use_diffusion and self.diffuser is not None:
                direct_tde = self.tde_head(slots_pre_diff, z_ctx)["tde"]
            self.last_aux = {
                "fac": tde_out["fac"],
                "cf": tde_out["cf"],
                "tde": tde_out["tde"],
                "direct_tde": direct_tde,
                "ortho_loss": slot_orthogonality_loss(slots_for_head) if self.training else None,
                "z_ctx": z_ctx,
                "s_causal": slots_for_head,
            }
        else:
            slots_for_head = self.drop(slots_for_head)
            if self.num_ego_class != 0:
                ego_feat_d = self.drop(ego_feat) if ego_feat is not None else None
                ego_logits, actor_logits = self.head(slots_for_head, ego_feat_d)
            else:
                actor_logits = self.head(slots_for_head)
                ego_logits = None
            # For the causal-disabled path, we already produced ego_logits above when head expects ego.
            if self.num_ego_class != 0:
                # head() returned (ego, actor)
                return ego_logits, actor_logits, attn_masks
            return actor_logits, attn_masks

        # Ego logits (separate head path) when using TDE actor head
        if self.num_ego_class != 0:
            ego_feat_d = self.drop(ego_feat) if ego_feat is not None else None
            # Reuse original allocated/non-allocated head for ego prediction only.
            # Head expects (slots, ego_x) and returns (ego, actor); call but ignore actor.
            ego_logits, _ = self.head(slots_act if not self.training else slots_act.detach(), ego_feat_d)
        else:
            ego_logits = None

        if self.num_ego_class != 0:
            return ego_logits, actor_logits, attn_masks
        return actor_logits, attn_masks
