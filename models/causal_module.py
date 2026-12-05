"""Causal inference modules for the Causal-Diff Action-Slot model.

This module implements the Phase 2 building blocks:

    S_bg, F_ego --> ContextFusion --> Z_ctx
    Z_ctx        --> ConfounderBank (EMA prototype memory)
    S_act, Z_ctx --> BackdoorDeconfounder --> S_causal
    S, Z_ctx     --> CounterfactualTDEHead --> {tde, fac, cf}

The implementation is device agnostic (no hard-coded ``.cuda()``) and keeps
the trainable buffers/parameters in FP32 while accepting BF16 activations.
All tensor layout follows the shared interface contract:

    B : batch size
    N : number of action slots (``num_actor_class``, usually 64)
    D : feature dimension (usually 256)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


__all__ = [
    "ContextFusion",
    "ConfounderBank",
    "BackdoorDeconfounder",
    "CounterfactualTDEHead",
]


class ContextFusion(nn.Module):
    """Fuse the background slot and the ego-motion feature into Z_ctx.

    Args:
        bg_dim: Dimension of the background slot ``S_bg``.
        ego_dim: Dimension of the ego-motion feature ``F_ego``.
        out_dim: Dimension of the fused context vector ``Z_ctx``.
    """

    def __init__(self, bg_dim: int = 256, ego_dim: int = 128, out_dim: int = 256):
        super().__init__()
        self.bg_dim = bg_dim
        self.ego_dim = ego_dim
        self.out_dim = out_dim

        self.proj = nn.Sequential(
            nn.Linear(bg_dim + ego_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, s_bg: torch.Tensor, f_ego: torch.Tensor) -> torch.Tensor:
        """Return ``z_ctx`` of shape ``[B, out_dim]``.

        ``s_bg`` may be provided as ``[B, 1, bg_dim]`` or ``[B, bg_dim]``.
        """
        if s_bg.dim() == 3:
            if s_bg.size(1) != 1:
                raise ValueError(
                    f"s_bg is expected to have shape [B, 1, {self.bg_dim}], "
                    f"got {tuple(s_bg.shape)}"
                )
            s_bg = s_bg.squeeze(1)
        elif s_bg.dim() != 2:
            raise ValueError(
                f"s_bg must be [B, 1, D] or [B, D], got {tuple(s_bg.shape)}"
            )

        if f_ego.dim() != 2:
            raise ValueError(f"f_ego must be [B, {self.ego_dim}], got {tuple(f_ego.shape)}")

        x = torch.cat([s_bg, f_ego], dim=-1)
        return self.proj(x)


class ConfounderBank(nn.Module):
    """EMA memory of context prototypes used as causal confounders.

    The prototype matrix is a non-trainable buffer. During training each
    context vector ``z_ctx`` is softly/hard assigned to its nearest prototype
    (cosine similarity) and the assigned prototype is updated with an
    exponential moving average. Updates are skipped in eval mode.
    """

    def __init__(
        self,
        num_prototypes: int = 32,
        dim: int = 256,
        momentum: float = 0.99,
    ):
        super().__init__()
        if not 0.0 <= momentum <= 1.0:
            raise ValueError(f"momentum must be in [0, 1], got {momentum}")

        self.num_prototypes = num_prototypes
        self.dim = dim
        self.momentum = momentum

        prototypes = F.normalize(torch.randn(num_prototypes, dim), dim=-1)
        self.register_buffer("prototypes", prototypes)

    def get_prototypes(
        self,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Return a (normalized) view of the prototype buffer.

        The buffer is kept in FP32 and only cast at use time so that it stays
        numerically stable under BF16 autocast.
        """
        prototypes = self.prototypes
        if device is not None and prototypes.device != device:
            prototypes = prototypes.to(device)
        if dtype is not None and prototypes.dtype != dtype:
            prototypes = prototypes.to(dtype)
        return prototypes

    @torch.no_grad()
    def update(self, z_ctx: torch.Tensor) -> None:
        """EMA-update the prototypes with a batch of context vectors.

        The assignment uses cosine similarity. Prototypes that receive no
        assignment in the current batch are left unchanged.
        """
        if not self.training:
            return

        # The memory is updated in FP32 even when the model runs in BF16.
        z = F.normalize(z_ctx.detach().float(), dim=-1)
        prototypes = self.prototypes
        if prototypes.device != z.device:
            prototypes = prototypes.to(z.device)
            self.prototypes = prototypes
        prototypes = prototypes.float()

        similarity = z @ prototypes.t()          # [B, K]
        assignment = similarity.argmax(dim=-1)    # [B]

        counts = torch.zeros(
            self.num_prototypes, device=z.device, dtype=torch.float32
        )
        sums = torch.zeros(
            self.num_prototypes, self.dim, device=z.device, dtype=torch.float32
        )
        counts.index_add_(0, assignment, torch.ones_like(assignment, dtype=torch.float32))
        sums.index_add_(0, assignment, z)

        occupied = counts > 0
        if not occupied.any():
            return

        batch_mean = sums[occupied] / counts[occupied].unsqueeze(-1)
        batch_mean = F.normalize(batch_mean, dim=-1)

        updated = prototypes.clone()
        updated[occupied] = (
            self.momentum * updated[occupied]
            + (1.0 - self.momentum) * batch_mean
        )
        updated = F.normalize(updated, dim=-1)
        self.prototypes.copy_(updated)

    def forward(self, z_ctx: torch.Tensor) -> torch.Tensor:
        """Update the bank (training only) and return the current prototypes."""
        self.update(z_ctx)
        return self.get_prototypes(z_ctx.device, z_ctx.dtype)


class BackdoorDeconfounder(nn.Module):
    """Approximate backdoor adjustment via NWGM cross-attention.

    The action slots query a bank of context prototypes. The resulting
    context expectation is used as a gate to subtract the confounded
    component from the action representation:

        S_causal = norm(S_act + g * proj(S_act - ctx_expectation))
    """

    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 4,
        num_prototypes: int = 32,
        momentum: float = 0.99,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(
                f"dim ({dim}) must be divisible by num_heads ({num_heads})"
            )

        self.dim = dim
        self.num_heads = num_heads

        self.confounder_bank = ConfounderBank(
            num_prototypes=num_prototypes,
            dim=dim,
            momentum=momentum,
        )

        self.norm_s = nn.LayerNorm(dim)
        self.norm_d = nn.LayerNorm(dim)
        self.norm_out = nn.LayerNorm(dim)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            batch_first=True,
        )

        # Per-channel gate from [S_act, ctx_expectation].
        self.gate = nn.Linear(2 * dim, dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, s_act: torch.Tensor, z_ctx: torch.Tensor) -> torch.Tensor:
        """Return de-confounded slots ``s_causal`` of shape ``[B, N, dim]``."""
        if s_act.dim() != 3 or s_act.size(-1) != self.dim:
            raise ValueError(
                f"s_act must be [B, N, {self.dim}], got {tuple(s_act.shape)}"
            )
        if z_ctx.dim() != 2 or z_ctx.size(-1) != self.dim:
            raise ValueError(
                f"z_ctx must be [B, {self.dim}], got {tuple(z_ctx.shape)}"
            )

        batch_size = s_act.size(0)

        # Update the causal memory before querying it (training only).
        self.confounder_bank.update(z_ctx)
        prototypes = self.confounder_bank.get_prototypes(s_act.device, s_act.dtype)

        query = self.norm_s(s_act)                              # [B, N, D]
        key_value = self.norm_d(prototypes).unsqueeze(0)        # [1, K, D]
        key_value = key_value.expand(batch_size, -1, -1).contiguous()

        context_expectation, _ = self.cross_attn(
            query,
            key_value,
            key_value,
            need_weights=False,
        )                                                        # [B, N, D]

        gate = torch.sigmoid(
            self.gate(torch.cat([s_act, context_expectation], dim=-1))
        )                                                        # [B, N, D]
        delta = self.proj(s_act - context_expectation)           # [B, N, D]
        s_causal = self.norm_out(s_act + gate * delta)
        return s_causal


class _AllocatedSlotHead(nn.Module):
    """Per-slot binary classifier (the standard allocated head).

    Each action slot ``i`` has its own linear projection to one logit, which
    keeps the classification heads aligned with the slot-to-class assignment.
    """

    def __init__(self, dim: int, num_slots: int):
        super().__init__()
        self.num_slots = num_slots
        self.slot_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.ReLU(inplace=False),
                    nn.Linear(dim, 1),
                )
                for _ in range(num_slots)
            ]
        )

    def forward(self, slots: torch.Tensor) -> torch.Tensor:
        if slots.size(1) != self.num_slots:
            raise ValueError(
                f"Expected {self.num_slots} slots, got {slots.size(1)}"
            )
        logits = [
            head(slots[:, index, :]) for index, head in enumerate(self.slot_heads)
        ]
        return torch.cat(logits, dim=-1)   # [B, N]


class CounterfactualTDEHead(nn.Module):
    """Counterfactual Total Direct Effect (TDE) classification head.

    ``fac`` is the factual logits, ``cf`` is the counterfactual logits computed
    with a batch/EMA mean slot, and ``tde = fac - alpha * cf``.

    During evaluation the mean slot comes from an EMA buffer, which makes the
    head stable even with ``batch_size == 1``.
    """

    def __init__(
        self,
        dim: int = 256,
        num_actor_class: int = 64,
        init_alpha: float = 0.3,
        mean_momentum: float = 0.99,
        ctx_hidden: int | None = None,
    ):
        super().__init__()
        if not 0.0 <= mean_momentum <= 1.0:
            raise ValueError(
                f"mean_momentum must be in [0, 1], got {mean_momentum}"
            )

        self.dim = dim
        self.num_actor_class = num_actor_class
        self.mean_momentum = mean_momentum

        hidden = dim // 2 if ctx_hidden is None else ctx_hidden
        if hidden <= 0:
            raise ValueError(f"ctx_hidden must be positive, got {hidden}")

        # Standard allocated head: one logit per action slot.
        self.slot_head = _AllocatedSlotHead(dim, num_actor_class)

        # Compact context bias branch: Z_ctx -> [B, N].
        self.ctx_mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, num_actor_class),
        )

        # Learnable intervention strength, clamped to [0, 1] at use time.
        self.alpha = nn.Parameter(torch.tensor(float(init_alpha)))

        # FP32 running mean slot (averaged over the batch); used for
        # counterfactual inference in eval, where B may be 1.
        self.register_buffer(
            "ema_mean_slot",
            torch.zeros(1, num_actor_class, dim, dtype=torch.float32),
        )

    def _update_mean_slot(self, slots: torch.Tensor) -> None:
        with torch.no_grad():
            batch_mean = slots.detach().float().mean(dim=0, keepdim=True)
            running = self.ema_mean_slot.float().mul(self.mean_momentum)
            running = running.add(batch_mean, alpha=1.0 - self.mean_momentum)
            # ``copy_`` casts back to the buffer dtype (BF16-safe).
            self.ema_mean_slot.copy_(running)

    def forward(
        self,
        s: torch.Tensor,
        z_ctx: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return a dict with ``tde``, ``fac`` and ``cf`` logits.

        Each returned tensor has shape ``[B, num_actor_class]``.
        """
        if s.dim() != 3 or s.size(-1) != self.dim:
            raise ValueError(
                f"s must be [B, N, {self.dim}], got {tuple(s.shape)}"
            )
        if s.size(1) != self.num_actor_class:
            raise ValueError(
                f"s must contain {self.num_actor_class} slots, got {s.size(1)}"
            )
        if z_ctx.dim() != 2 or z_ctx.size(-1) != self.dim:
            raise ValueError(
                f"z_ctx must be [B, {self.dim}], got {tuple(z_ctx.shape)}"
            )

        y_slot = self.slot_head(s)                  # [B, N]
        y_ctx = self.ctx_mlp(z_ctx)                 # [B, N]

        y_fac = y_slot + y_ctx                      # [B, N]

        if self.training:
            self._update_mean_slot(s)
            mean_slot = s.detach().mean(dim=0, keepdim=True)
        else:
            mean_slot = self.ema_mean_slot.to(
                device=s.device, dtype=s.dtype
            )

        y_cf = self.slot_head(mean_slot) + y_ctx     # [1, N] + [B, N]
        y_cf = y_cf.expand_as(y_fac)

        alpha = self.alpha.clamp(0.0, 1.0).to(dtype=y_fac.dtype)
        y_tde = y_fac - alpha * y_cf

        return {"tde": y_tde, "fac": y_fac, "cf": y_cf}
