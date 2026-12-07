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
class CrossModalFactorizedComposer(nn.Module):
    """Factorized Object (6) x Action (20) Cross-Modal Fusion -> 64 Composed Slots.

    TACO 64-class exact Cartesian factorization:
      - 4 vehicle object types (0:c, 1:c+, 2:b, 3:b+) x 12 vehicle trajectories (0..11) = 48 classes
      - 2 pedestrian object types (4:p, 5:p+) x 8 pedestrian trajectories (12..19) = 16 classes
      Total = 64 classes.

    Provides:
      1. Bidirectional Cross-Modal Attention (Object <-> Action)
      2. Auxiliary marginal logits (obj_logits [B,6], act_logits [B,20]) for dense supervision
      3. Shared compositional composer [o_k, a_k, o_k * a_k] -> [B, 64, D]
      4. Shared factorized classifier head for zero-shot / rare-class transfer (e.g., b+:z1-z3)
    """

    def __init__(self, dim: int = 256, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.dim = dim

        obj_idx = (
            [0] * 12 + [1] * 12 + [2] * 12 + [3] * 12 + [4] * 8 + [5] * 8
        )
        act_idx = (
            list(range(0, 12)) * 4 + list(range(12, 20)) * 2
        )
        self.register_buffer("obj_idx", torch.tensor(obj_idx, dtype=torch.long), persistent=False)
        self.register_buffer("act_idx", torch.tensor(act_idx, dtype=torch.long), persistent=False)

        # Bidirectional Cross-Modal Attention: Object identity <-> Action trajectory
        self.norm_obj1 = nn.LayerNorm(dim)
        self.norm_act1 = nn.LayerNorm(dim)
        self.act_to_obj = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.obj_to_act = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_obj2 = nn.LayerNorm(dim)
        self.norm_act2 = nn.LayerNorm(dim)

        # Auxiliary marginal heads (6 object types, 20 trajectories)
        self.obj_head = nn.Sequential(nn.ReLU(inplace=False), nn.Linear(dim, 1))
        self.act_head = nn.Sequential(nn.ReLU(inplace=False), nn.Linear(dim, 1))

        # Shared compositional fusion MLP: [o_k, a_k, o_k * a_k] -> [B, 64, D]
        self.compose_mlp = nn.Sequential(
            nn.Linear(dim * 3, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

        # Shared factorized classifier (weight-shared across all 64 pairs for compositional transfer)
        self.shared_cls = nn.Sequential(
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )

    def compose_attn(self, attn_obj: torch.Tensor, attn_act: torch.Tensor) -> torch.Tensor:
        """Combine [B, 7, L] and [B, 21, L] into [B, 65, L] for ActionSlotLoss compatibility."""
        obj_idx = self.obj_idx.to(attn_obj.device)
        act_idx = self.act_idx.to(attn_act.device)
        a_obj_64 = attn_obj[:, obj_idx, :]   # [B, 64, L]
        a_act_64 = attn_act[:, act_idx, :]   # [B, 64, L]
        # Geometric mean stays cleanly in [0, 1] and localizes object ∩ trajectory
        a_64 = torch.sqrt((a_obj_64 * a_act_64).clamp(min=1e-12))
        a_bg = 0.5 * (attn_obj[:, -1:, :] + attn_act[:, -1:, :])
        return torch.cat([a_64, a_bg], dim=1)  # [B, 65, L]

    def forward(self, s_obj: torch.Tensor, s_act: torch.Tensor):
        """s_obj: [B, 6, D], s_act: [B, 20, D] -> s_composed [B, 64, D], obj_logits [B, 6], act_logits [B, 20]."""
        o_n = self.norm_obj1(s_obj)
        a_n = self.norm_act1(s_act)

        a_ctx, _ = self.act_to_obj(a_n, o_n, o_n, need_weights=False)
        o_ctx, _ = self.obj_to_act(o_n, a_n, a_n, need_weights=False)

        s_act_enh = self.norm_act2(s_act + a_ctx)
        s_obj_enh = self.norm_obj2(s_obj + o_ctx)

        obj_logits = self.obj_head(s_obj_enh).squeeze(-1)  # [B, 6]
        act_logits = self.act_head(s_act_enh).squeeze(-1)  # [B, 20]

        obj_idx = self.obj_idx.to(s_obj.device)
        act_idx = self.act_idx.to(s_act.device)
        o_64 = s_obj_enh[:, obj_idx, :]  # [B, 64, D]
        a_64 = s_act_enh[:, act_idx, :]  # [B, 64, D]

        s_composed = self.compose_mlp(torch.cat([o_64, a_64, o_64 * a_64], dim=-1))
        return s_composed, obj_logits, act_logits

    def shared_logits(
        self,
        s_64: torch.Tensor,
        obj_logits: torch.Tensor,
        act_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Shared factorized scorer + soft marginal prior [B, 64]."""
        obj_idx = self.obj_idx.to(s_64.device)
        act_idx = self.act_idx.to(s_64.device)
        base = self.shared_cls(s_64).squeeze(-1)  # [B, 64]
        prior = 0.25 * (obj_logits[:, obj_idx] + act_logits[:, act_idx])
        return base + prior


class HierarchicalInteractionHead(nn.Module):
    """Hierarchical Presence(32) x Conditional Ego-Interaction(2) Head -> 64 Logits.

    Decomposes the 64 TACO classes into 32 mutually-exclusive (x, x+) trajectory pairs:
      1. Presence branch (32): P(present_{o,a}) pools (s_x + s_{x+}) so rare ego-interactive
         classes (e.g., p+: 548 samples) share visual evidence with non-interactive (p: 1,465).
      2. Conditional Ego-Interaction branch (32): P(inter | present, ego_feat) takes
         [s_{x+} - s_x, 0.5*(s_x + s_{x+}), ego_proj] to separate x vs x+.
      3. Exact Bayesian composition in logit space:
           p_{x+} = p_pres * p_inter,   p_{x} = p_pres * (1 - p_inter)
         returned as a bounded, learnably-scaled residual to add onto the 64 main logits.
    """

    def __init__(self, dim: int = 256, ego_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        non_idx = list(range(0, 12)) + list(range(24, 36)) + list(range(48, 56))
        int_idx = list(range(12, 24)) + list(range(36, 48)) + list(range(56, 64))
        self.register_buffer("non_idx", torch.tensor(non_idx, dtype=torch.long), persistent=False)
        self.register_buffer("int_idx", torch.tensor(int_idx, dtype=torch.long), persistent=False)

        ego_h = dim // 4  # 64
        self.ego_proj = nn.Sequential(
            nn.LayerNorm(ego_dim),
            nn.Linear(ego_dim, ego_h),
            nn.GELU(),
        )
        # Shared presence scorer across all 32 (object, trajectory) pairs + per-pair bias
        self.pres_mlp = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, 1),
        )
        self.pres_bias = nn.Parameter(torch.zeros(1, 32))

        # Conditional ego-interaction scorer: [s_{x+} - s_x, h_pres, ego_proj] -> logit(x+ | present)
        self.inter_mlp = nn.Sequential(
            nn.LayerNorm(dim * 2 + ego_h),
            nn.Linear(dim * 2 + ego_h, dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, 1),
        )
        self.inter_bias = nn.Parameter(torch.zeros(1, 32))

        # Learnable residual scale (starts at 0.25 to blend smoothly with main TDE + shared head)
        self.hier_scale = nn.Parameter(torch.tensor(0.25))

    def forward(self, s_64: torch.Tensor, ego_feat: torch.Tensor | None):
        """Returns (hier_residual_64 [B,64], pres_logits [B,32], inter_logits [B,32])."""
        B = s_64.size(0)
        device = s_64.device
        non_idx = self.non_idx.to(device)
        int_idx = self.int_idx.to(device)

        s_non = s_64[:, non_idx, :]  # [B, 32, D]
        s_int = s_64[:, int_idx, :]  # [B, 32, D]
        h_pres = 0.5 * (s_non + s_int)

        pres_logits = self.pres_mlp(h_pres).squeeze(-1) + self.pres_bias  # [B, 32]

        if ego_feat is None:
            ego_h = s_64.new_zeros((B, 32, self.ego_proj[1].out_features))
        else:
            ego_h = self.ego_proj(ego_feat).unsqueeze(1).expand(-1, 32, -1)

        inter_in = torch.cat([s_int - s_non, h_pres, ego_h], dim=-1)
        inter_logits = self.inter_mlp(inter_in).squeeze(-1) + self.inter_bias  # [B, 32]

        # Exact conditional probabilities in FP32 -> logit space (numerically stable under BF16)
        p_pres = torch.sigmoid(pres_logits.float())
        p_inter = torch.sigmoid(inter_logits.float())
        p_int_joint = (p_pres * p_inter).clamp(1e-4, 1.0 - 1e-4)
        p_non_joint = (p_pres * (1.0 - p_inter)).clamp(1e-4, 1.0 - 1e-4)

        z_int_hier = torch.logit(p_int_joint)
        z_non_hier = torch.logit(p_non_joint)

        hier_64 = s_64.new_zeros((B, 64), dtype=torch.float32)
        hier_64[:, non_idx] = z_non_hier
        hier_64[:, int_idx] = z_int_hier
        hier_res = (self.hier_scale.float() * hier_64).to(dtype=s_64.dtype)
        return hier_res, pres_logits, inter_logits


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
        self.factorized_slots = bool(getattr(args, "factorized_slots", False)) and (num_actor_class == 64)
        self.hierarchical_head = bool(getattr(args, "hierarchical_head", False)) and (num_actor_class == 64)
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

        # TACO resolution defaults: keep (8, 24) for SlotAttention (3,072 tokens, no bg dilution).
        # When use_fpn=True, Stage 4 (16x48) is down-fused into (8, 24) via stride-2 Conv3d.
        if (getattr(args, "dataset", "taco") == "oats" or getattr(args, "pretrain", "") == "oats") and getattr(args, "pretrain", "") != "taco":
            self.resolution = (7, 7)
            self.resolution3d = (16, 7, 7)
            self.use_fpn = False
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
            # Down-FPN: fold high-res X3D Stage 4 [B, 96, 16, 16, 48] into [B, 256, 16, 8, 24]
            # via stride-(1,2,2) Conv3d + zero-init residual gate. Preserves fine small-object
            # cues (bikes b, peds p) without diluting SlotAttention with 4x background tokens.
            self.fpn_lat4 = nn.Sequential(
                nn.ReLU(),
                nn.BatchNorm3d(96),
                nn.Conv3d(
                    96,
                    self.hidden_dim,
                    kernel_size=(1, 3, 3),
                    stride=(1, 2, 2),
                    padding=(0, 1, 1),
                    bias=False,
                ),
                nn.BatchNorm3d(self.hidden_dim),
                nn.ReLU(),
                nn.Conv3d(self.hidden_dim, self.hidden_dim, (1, 1, 1), stride=1, bias=False),
                nn.BatchNorm3d(self.hidden_dim),
            )
            self.fpn_gate = nn.Parameter(torch.zeros(1, self.hidden_dim, 1, 1, 1))
        else:
            self.fpn_lat4 = None
            self.fpn_gate = None

        # Slot attention (flat 64+1 OR factorized 6+1 Object x 20+1 Action)
        n_slots = (num_slots + 1) if getattr(args, "bg_slot", False) else num_slots
        need_bg = bool(getattr(args, "bg_slot", False) or self.use_causal)
        if self.factorized_slots:
            self.slot_attention = None
            self.obj_slot_attention = SlotAttention(
                num_slots=7,  # 6 object types (c, c+, b, b+, p, p+) + 1 bg
                dim=self.slot_dim,
                eps=1e-8,
                input_dim=self.hidden_dim,
                resolution=self.resolution3d,
                num_actor_class=6,
                allocated_slot=True,
                slot_iters=self.slot_iters,
                learnable_slots=self.learnable_slots,
                return_bg_slot=True,
            )
            self.act_slot_attention = SlotAttention(
                num_slots=21,  # 20 trajectories (12 veh + 8 ped) + 1 bg
                dim=self.slot_dim,
                eps=1e-8,
                input_dim=self.hidden_dim,
                resolution=self.resolution3d,
                num_actor_class=20,
                allocated_slot=True,
                slot_iters=self.slot_iters,
                learnable_slots=self.learnable_slots,
                return_bg_slot=True,
            )
            self.factor_composer = CrossModalFactorizedComposer(
                dim=self.slot_dim, num_heads=4, dropout=0.15
            )
        else:
            self.obj_slot_attention = None
            self.act_slot_attention = None
            self.factor_composer = None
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

        # Hierarchical Presence(32) x Conditional Ego-Interaction(2) head
        if self.hierarchical_head:
            self.hier_head = HierarchicalInteractionHead(
                dim=self.slot_dim,
                ego_dim=self.ego_c,
                dropout=0.1,
            )
        else:
            self.hier_head = None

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

        # Actor spatial-temporal features (+ Down-FPN Stage4 16x48 -> 8x24 when enabled)
        x_actor = self.conv3d(feat)  # [B, D, T, 8, 24]
        if self.use_fpn and feat4 is not None and self.fpn_lat4 is not None:
            x_actor = F.relu(x_actor + self.fpn_gate * self.fpn_lat4(feat4))  # [B, D, T, 8, 24]
        f_3d = x_actor.permute(0, 2, 3, 4, 1).contiguous()  # [B,T,H,W,D]
        x_flat = torch.reshape(f_3d, (batch_size, new_seq_len, self.resolution[0], self.resolution[1], -1))

        # Slot attention (flat 64+1 OR factorized 6+1 Object x 20+1 Action -> 64)
        obj_logits = None
        act_logits = None
        s_obj_raw = None
        s_act20_raw = None
        attn_obj_raw = None
        attn_act_raw = None
        if self.factorized_slots and self.factor_composer is not None:
            s_obj_raw, bg_obj, attn_obj = self.obj_slot_attention(x_flat)   # [B,6,D], [B,1,D], [B,7,L]
            s_act20_raw, bg_act, attn_act = self.act_slot_attention(x_flat) # [B,20,D], [B,1,D], [B,21,L]
            attn_obj_raw = attn_obj[:, :6, :]
            attn_act_raw = attn_act[:, :20, :]
            slots_act, obj_logits, act_logits = self.factor_composer(s_obj_raw, s_act20_raw)
            bg_slot = 0.5 * (bg_obj + bg_act)
            attn = self.factor_composer.compose_attn(attn_obj, attn_act)  # [B, 65, L]
        else:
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
        pres_logits = None
        inter_logits = None
        if self.use_causal and self.tde_head is not None and z_ctx is not None:
            tde_out = self.tde_head(slots_for_head, z_ctx)
            actor_logits = tde_out["tde"]
            if self.factorized_slots and self.factor_composer is not None and obj_logits is not None:
                shared_res = self.factor_composer.shared_logits(slots_for_head, obj_logits, act_logits)
                actor_logits = actor_logits + shared_res
            if self.hierarchical_head and self.hier_head is not None:
                hier_res, pres_logits, inter_logits = self.hier_head(slots_for_head, ego_feat)
                actor_logits = actor_logits + hier_res
            direct_tde = None
            if self.training and self.use_diffusion and self.diffuser is not None:
                direct_tde = self.tde_head(slots_pre_diff, z_ctx)["tde"]
                if self.factorized_slots and self.factor_composer is not None and obj_logits is not None:
                    direct_tde = direct_tde + self.factor_composer.shared_logits(slots_pre_diff, obj_logits, act_logits)
                if self.hierarchical_head and self.hier_head is not None:
                    hier_pre, _, _ = self.hier_head(slots_pre_diff, ego_feat)
                    direct_tde = direct_tde + hier_pre
            if self.training:
                if self.factorized_slots and s_obj_raw is not None and s_act20_raw is not None:
                    # Apply orthogonality ONLY within the 6 Object slots & within the 20 Action slots
                    # (never on the 64 composed slots which intentionally share object/action vectors!).
                    ortho_val = 0.5 * (slot_orthogonality_loss(s_obj_raw) + slot_orthogonality_loss(s_act20_raw))
                else:
                    ortho_val = slot_orthogonality_loss(slots_for_head)
            else:
                ortho_val = None
            self.last_aux = {
                "fac": tde_out["fac"],
                "cf": tde_out["cf"],
                "tde": actor_logits,
                "direct_tde": direct_tde,
                "obj_logits": obj_logits,
                "act_logits": act_logits,
                "pres_logits": pres_logits,
                "inter_logits": inter_logits,
                "attn_obj": attn_obj_raw if self.training else None,
                "attn_act": attn_act_raw if self.training else None,
                "ortho_loss": ortho_val,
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
