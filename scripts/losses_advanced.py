"""Advanced training losses and utilities for Causal-Diff Action-Slot.

This module contains the pieces introduced in Phase 1 of the plan:

* :class:`AsymmetricLoss` -- a numerically safe (FP32) implementation of
  asymmetric loss (ASL) for multi-label classification.
* :class:`CausalInvarianceLoss` -- discourages the causal head from relying on
  the spurious context representation ``Z_ctx`` (Phase 2).
* :class:`ModelEMA` -- exponential moving average of a model, used for stable
  validation and checkpointing.

All losses perform their arithmetic in FP32 even when the surrounding model is
running under BF16 autocast.  This avoids underflow in ``log``/``pow`` and keeps
the gradient signal well conditioned.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "AsymmetricLoss",
    "CausalInvarianceLoss",
    "PairwiseInteractionLoss",
    "ModelEMA",
]


class AsymmetricLoss(nn.Module):
    """Asymmetric Loss for multi-label classification (Ben-Baruch et al.).

    Args:
        gamma_neg: Focusing parameter applied to the negative (easy) samples.
            A larger value down-weights the overwhelming number of negatives.
        gamma_pos: Focusing parameter applied to the positive samples.
        clip: Probability margin used to clip the negative branch.  ``0``
            disables clipping.
        eps: Small constant used to keep the logarithms finite.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.
        disable_torch_grad_focal_loss: If ``True`` the focal modulation is
            computed with ``torch.no_grad()`` to save memory.

    The computation is always carried out in FP32 (``logits.float()``) so the
    loss stays stable when the model runs under BF16 autocast.
    """

    def __init__(
        self,
        gamma_neg: float = 2.0,
        gamma_pos: float = 0.0,
        clip: float = 0.05,
        eps: float = 1e-8,
        reduction: str = "mean",
        disable_torch_grad_focal_loss: bool = False,
    ) -> None:
        super().__init__()
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"Unsupported reduction: {reduction!r}")
        if gamma_neg < 0 or gamma_pos < 0:
            raise ValueError("gamma_neg and gamma_pos must be non-negative")
        if clip < 0 or clip >= 1:
            raise ValueError("clip must be in [0, 1)")

        self.gamma_neg = float(gamma_neg)
        self.gamma_pos = float(gamma_pos)
        self.clip = float(clip)
        self.eps = float(eps)
        self.reduction = reduction
        self.disable_torch_grad_focal_loss = bool(disable_torch_grad_focal_loss)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute the asymmetric loss.

        Args:
            logits: Raw model outputs of shape ``[B, N]`` (or any shape).
            targets: Binary targets with the same shape as ``logits``.

        Returns:
            Scalar loss (unless ``reduction="none"``).
        """
        # Always compute the loss in FP32, regardless of the incoming dtype.
        logits = logits.float()
        targets = targets.to(dtype=logits.dtype, device=logits.device)

        # Standard ASL: use the sigmoid probabilities and clip the negative part.
        x_sigmoid = torch.sigmoid(logits)
        xs_pos = x_sigmoid
        xs_neg = 1.0 - x_sigmoid
        if self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        los_pos = targets * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1.0 - targets) * torch.log(xs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg

        if self.gamma_pos > 0 or self.gamma_neg > 0:
            with torch.set_grad_enabled(not self.disable_torch_grad_focal_loss):
                pt = xs_pos * targets + xs_neg * (1.0 - targets)
                one_sided_gamma = self.gamma_pos * targets + self.gamma_neg * (
                    1.0 - targets
                )
                one_sided_w = torch.pow(1.0 - pt, one_sided_gamma)
            if self.disable_torch_grad_focal_loss:
                one_sided_w = one_sided_w.detach()
            loss = loss * one_sided_w

        loss = -loss

        if self.reduction == "mean":
            # Official ASL: sum over classes, mean over batch so actor_loss scale (~0.5-1.5)
            # is not drowned out by ego_loss and attn_loss.
            if loss.dim() >= 2:
                return loss.sum(dim=-1).mean()
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss

    def extra_repr(self) -> str:
        return (
            f"gamma_neg={self.gamma_neg}, gamma_pos={self.gamma_pos}, "
            f"clip={self.clip}, reduction={self.reduction!r}"
        )


class PairwiseInteractionLoss(nn.Module):
    """Pairwise margin loss separating mutually exclusive (x, x+) actor pairs in TACO.

    In TACO 64-class, non-interactive vs ego-interactive trajectories
    (c/c+: 0..11 vs 12..23, b/b+: 24..35 vs 36..47, p/p+: 48..55 vs 56..63)
    are ~99% mutually exclusive on the same trajectory. This loss enforces a
    logit margin whenever one side is active and its counterpart is inactive,
    directly curing b <-> b+ confusion.
    """

    def __init__(self, margin: float = 1.0) -> None:
        super().__init__()
        self.margin = float(margin)
        non_int = list(range(0, 12)) + list(range(24, 36)) + list(range(48, 56))
        inter = list(range(12, 24)) + list(range(36, 48)) + list(range(56, 64))
        self.register_buffer("idx_non", torch.tensor(non_int, dtype=torch.long), persistent=False)
        self.register_buffer("idx_int", torch.tensor(inter, dtype=torch.long), persistent=False)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.size(-1) != 64:
            return logits.new_zeros((), dtype=torch.float32)
        logits = logits.float()
        targets = targets.to(device=logits.device, dtype=torch.float32)
        idx_non = self.idx_non.to(logits.device)
        idx_int = self.idx_int.to(logits.device)

        l_non = logits[:, idx_non]   # [B, 32]
        l_int = logits[:, idx_int]   # [B, 32]
        y_non = targets[:, idx_non]
        y_int = targets[:, idx_int]

        # Pure non-interactive (y_non > 0.5 and y_int < 0.5): push l_non > l_int + margin
        mask_non = (y_non > 0.5) & (y_int < 0.5)
        # Pure interactive (y_int > 0.5 and y_non < 0.5): push l_int > l_non + margin
        mask_int = (y_int > 0.5) & (y_non < 0.5)

        loss_non = F.softplus(l_int - l_non + self.margin) * mask_non.float()
        loss_int = F.softplus(l_non - l_int + self.margin) * mask_int.float()
        denom = (mask_non.float().sum() + mask_int.float().sum()).clamp(min=1.0)
        return (loss_non.sum() + loss_int.sum()) / denom


class CausalInvarianceLoss(nn.Module):
    """Context-shuffling invariance regulariser.

    The causal counterfactual head should produce the same prediction when the
    context representation ``Z_ctx`` is permuted across the batch, because the
    action logits must be explained by the agent slots rather than by the
    spurious context.  This module implements the MSE penalty described in the
    plan::

        L_inv = MSE(sigmoid(Y_tde_shuffled), sigmoid(Y_tde).detach())

    The module can either receive the two logits directly or compute the
    shuffled logits itself from the counterfactual head.
    """

    def __init__(self, weight: float = 1.0) -> None:
        super().__init__()
        self.weight = float(weight)

    @staticmethod
    def shuffle_context(
        z_ctx: torch.Tensor, perm: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``z_ctx`` with its batch dimension permuted."""
        if perm is None:
            perm = torch.randperm(z_ctx.shape[0], device=z_ctx.device)
        return z_ctx[perm], perm

    def forward(
        self,
        y_tde: torch.Tensor | None = None,
        y_tde_shuf: torch.Tensor | None = None,
        tde_head: nn.Module | None = None,
        s_causal: torch.Tensor | None = None,
        z_ctx: torch.Tensor | None = None,
        perm: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute the invariance loss.

        Two calling conventions are supported:

        1. ``loss(y_tde, y_tde_shuf)`` -- both logits are already available.
        2. ``loss(tde_head=head, s_causal=s, z_ctx=z)`` -- the shuffled logits
           are produced internally by permuting ``z_ctx`` across the batch.
        """
        # Allow the compact positional form ``loss(tde_head, s_causal, z_ctx)``.
        if isinstance(y_tde, nn.Module):
            tde_head, s_causal, z_ctx = y_tde, y_tde_shuf, tde_head
            y_tde, y_tde_shuf = None, None

        if z_ctx is not None and tde_head is not None:
            z_ctx_shuf, perm = self.shuffle_context(z_ctx, perm=perm)
            if y_tde is None:
                out = tde_head(s_causal, z_ctx)
                y_tde = out["tde"] if isinstance(out, dict) else out
            if y_tde_shuf is None:
                out_shuf = tde_head(s_causal, z_ctx_shuf)
                y_tde_shuf = (
                    out_shuf["tde"] if isinstance(out_shuf, dict) else out_shuf
                )

        if y_tde is None or y_tde_shuf is None:
            raise ValueError(
                "CausalInvarianceLoss requires either (y_tde, y_tde_shuf) or "
                "(tde_head, s_causal, z_ctx)."
            )

        # Keep the regulariser stable under BF16 autocast.
        prob = torch.sigmoid(y_tde.float()).detach()
        prob_shuf = torch.sigmoid(y_tde_shuf.float())
        return self.weight * F.mse_loss(prob_shuf, prob)

    def extra_repr(self) -> str:
        return f"weight={self.weight}"


class ModelEMA:
    """Exponential moving average of a model's parameters and buffers.

    Args:
        model: Model to track.
        decay: EMA decay factor (``0.999`` by default).
        updates: Initial number of updates (useful when resuming training).

    The averaged model is available as ``ema.module``; it is kept in ``eval``
    mode and has gradients disabled.
    """

    def __init__(self, model: nn.Module, decay: float = 0.99, updates: int = 0) -> None:
        if not (0.0 < decay <= 1.0):
            raise ValueError("decay must be in (0, 1]")

        self.module = copy.deepcopy(model)
        self.module.eval()
        for param in self.module.parameters():
            param.requires_grad_(False)

        self.decay = float(decay)
        self.updates = int(updates)
        # Keep a reference so ``update()`` can also be called without an
        # explicit model argument.
        self._source_model = model

    @torch.no_grad()
    def update(self, model: nn.Module | None = None) -> None:
        """Update the EMA weights from the current model weights."""
        if model is None:
            model = self._source_model
        self.updates += 1
        # Warmup EMA decay so early random weights do not drag EMA down
        decay = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))

        model_state = model.state_dict()
        for key, ema_value in self.module.state_dict().items():
            src = model_state[key].detach()
            if ema_value.dtype.is_floating_point:
                ema_value.mul_(decay).add_(src.to(ema_value.dtype), alpha=1.0 - decay)
            else:
                ema_value.copy_(src)

    def state_dict(self):
        """Return the EMA model state dict."""
        return self.module.state_dict()

    def load_state_dict(self, state_dict) -> None:
        """Load an EMA model state dict."""
        self.module.load_state_dict(state_dict)

    def to(self, device) -> "ModelEMA":
        """Move the EMA model to ``device``."""
        self.module.to(device)
        return self

    def eval(self) -> "ModelEMA":
        """Set the EMA model to evaluation mode."""
        self.module.eval()
        return self

    def __call__(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def extra_repr(self) -> str:
        return f"decay={self.decay}, updates={self.updates}"
