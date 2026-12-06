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
    "EgoFiLMConditioner",
    "ConfounderBank",
    "BackdoorDeconfounder",
    "CounterfactualTDEHead",
    "slot_orthogonality_loss",
]


class EgoFiLMConditioner(nn.Module):
    """Condition 64 action slots on ego-vehicle motion as physical reference frame.

    Uses zero-initialized FiLM (gamma, beta) so training starts as identity and
    smoothly injects camera-motion context without subtracting ego cues as noise.
    """

    def __init__(self, ego_dim: int = 128, slot_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ego_dim, slot_dim),
            nn.LayerNorm(slot_dim),
            nn.GELU(),
            nn.Linear(slot_dim, slot_dim * 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, s_act: torch.Tensor, f_ego: torch.Tensor) -> torch.Tensor:
        gb = self.net(f_ego).unsqueeze(1)  # [B, 1, 2*D]
        gamma, beta = gb.chunk(2, dim=-1)
        return s_act * (1.0 + gamma) + beta


def slot_orthogonality_loss(slots: torch.Tensor) -> torch.Tensor:
    """Inter-agent disentanglement loss: penalizes off-diagonal cosine similarity
    between the N action slots so different agent classes (c/b/p) stay separated.
    """
    s_norm = F.normalize(slots.float(), dim=-1)  # [B, N, D]
    gram = torch.bmm(s_norm, s_norm.transpose(1, 2))  # [B, N, N]
    n = gram.size(1)
    eye = torch.eye(n, device=gram.device, dtype=gram.dtype).unsqueeze(0)
    off_diag = (gram - eye) * (1.0 - eye)
    return (off_diag ** 2).sum(dim=(1, 2)).mean() / max(1, n * (n - 1))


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
    """EMA memory of context prototypes used as causal confounders (v3).

    Fixes the v2 dead-prototype collapse (where hard argmax left 31/32 prototypes
    unused) by combining:
      1. Temperature-scaled soft assignment (`softmax(sim / tau)`) so all prototypes
         receive smooth EMA updates proportional to cosine affinity.
      2. Dead-prototype revival: any prototype whose EMA usage falls below
         `1 / (4 * K)` is gently re-seeded toward random context vectors in the
         batch so all K=32 Town/background confounders stay active and diverse.
    """

    def __init__(
        self,
        num_prototypes: int = 32,
        dim: int = 256,
        momentum: float = 0.99,
        temperature: float = 0.15,
    ):
        super().__init__()
        if not 0.0 <= momentum <= 1.0:
            raise ValueError(f"momentum must be in [0, 1], got {momentum}")

        self.num_prototypes = num_prototypes
        self.dim = dim
        self.momentum = momentum
        self.temperature = float(temperature)

        prototypes = F.normalize(torch.randn(num_prototypes, dim), dim=-1)
        self.register_buffer("prototypes", prototypes)
        self.register_buffer(
            "usage_ema",
            torch.full((num_prototypes,), 1.0 / max(1, num_prototypes), dtype=torch.float32),
        )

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
        """Soft-EMA update + dead-prototype revival in FP32."""
        if not self.training:
            return

        z = F.normalize(z_ctx.detach().float(), dim=-1)  # [B, D]
        prototypes = self.prototypes
        if prototypes.device != z.device:
            prototypes = prototypes.to(z.device)
            self.prototypes = prototypes
            self.usage_ema = self.usage_ema.to(z.device)
        prototypes = prototypes.float()

        # Temperature-scaled soft assignment: [B, K]
        similarity = z @ prototypes.t()
        weights = F.softmax(similarity / self.temperature, dim=-1)  # [B, K]
        mass = weights.sum(dim=0)  # [K]
        batch_usage = mass / max(1, z.size(0))

        # Update usage EMA
        self.usage_ema.mul_(self.momentum).add_(batch_usage, alpha=1.0 - self.momentum)

        # Soft weighted mean per prototype
        weighted_sum = weights.t() @ z  # [K, D]
        active = mass > 1e-4
        updated = prototypes.clone()
        if active.any():
            proto_mean = F.normalize(
                weighted_sum[active] / mass[active].unsqueeze(-1).clamp(min=1e-6),
                dim=-1,
            )
            updated[active] = (
                self.momentum * updated[active]
                + (1.0 - self.momentum) * proto_mean
            )

        # Revive dead prototypes (usage < 1 / (4*K)) with perturbed batch samples
        dead_thresh = 0.25 / max(1, self.num_prototypes)
        dead_idx = torch.nonzero(self.usage_ema < dead_thresh, as_tuple=False).squeeze(-1)
        if dead_idx.numel() > 0 and z.size(0) > 0:
            rand_src = torch.randint(0, z.size(0), (dead_idx.numel(),), device=z.device)
            noise = torch.randn(dead_idx.numel(), self.dim, device=z.device) * 0.05
            revived = F.normalize(z[rand_src] + noise, dim=-1)
            updated[dead_idx] = revived
            self.usage_ema[dead_idx] = 1.0 / max(1, self.num_prototypes)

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

        # Per-channel gate and NWGM fusion projection from [S_act, E[C]].
        self.gate = nn.Linear(2 * dim, dim)
        self.proj = nn.Linear(2 * dim, dim)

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

        fused = torch.cat([s_act, context_expectation], dim=-1)  # [B, N, 2*D]
        gate = torch.sigmoid(self.gate(fused))                   # [B, N, D]
        delta = self.proj(fused)                                 # [B, N, D]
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
    """Counterfactual Total Direct Effect (TDE) head (v2: fixed-alpha, zero shortcut stealing).

    Fixes the v1 failure mode where learnable alpha collapsed to 0 and ctx_mlp stole
    classification work from slot_head:
      - Primary branch `y_slot = slot_head(s)` is trained directly with NO ctx_mlp added,
        forcing the 64 action slots to learn 100% of visual recognition.
      - Auxiliary branch `y_bg_bias = ctx_mlp(z_bg.detach())` estimates the pure
        Town/background shortcut without corrupting S_bg or stealing gradients.
      - At eval time, centered TDE subtraction uses a FIXED intervention strength `alpha`:
          y_tde = y_slot - alpha * (y_bg_bias - ema_bg_bias)
    """

    def __init__(
        self,
        dim: int = 256,
        num_actor_class: int = 64,
        init_alpha: float = 0.2,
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
        # Fixed intervention strength (NOT a trainable nn.Parameter so training bias
        # cannot push alpha to 0).
        self.alpha = float(max(0.0, min(1.0, init_alpha)))

        hidden = dim // 2 if ctx_hidden is None else ctx_hidden
        if hidden <= 0:
            raise ValueError(f"ctx_hidden must be positive, got {hidden}")

        # Standard allocated head: one logit per action slot (PRIMARY branch).
        self.slot_head = _AllocatedSlotHead(dim, num_actor_class)

        # Compact background-only bias estimator: S_bg.detach() -> [B, N].
        self.ctx_mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, num_actor_class),
        )

        # FP32 running mean of background bias logits for centered TDE subtraction at eval.
        self.register_buffer(
            "ema_bg_bias",
            torch.zeros(1, num_actor_class, dtype=torch.float32),
        )
        self.register_buffer("bias_initialized", torch.tensor(False))

    def _update_bg_bias(self, y_bg: torch.Tensor) -> None:
        with torch.no_grad():
            batch_mean = y_bg.detach().float().mean(dim=0, keepdim=True)
            if not bool(self.bias_initialized.item()):
                self.ema_bg_bias.copy_(batch_mean)
                self.bias_initialized.fill_(True)
            else:
                running = self.ema_bg_bias.float().mul(self.mean_momentum)
                running = running.add(batch_mean, alpha=1.0 - self.mean_momentum)
                self.ema_bg_bias.copy_(running)

    def forward(
        self,
        s: torch.Tensor,
        z_bg: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return dict with `tde`, `fac` (== y_slot), and `cf` (== y_bg_bias)."""
        if s.dim() != 3 or s.size(-1) != self.dim:
            raise ValueError(
                f"s must be [B, N, {self.dim}], got {tuple(s.shape)}"
            )
        if s.size(1) != self.num_actor_class:
            raise ValueError(
                f"s must contain {self.num_actor_class} slots, got {s.size(1)}"
            )
        if z_bg.dim() == 3 and z_bg.size(1) == 1:
            z_bg = z_bg.squeeze(1)
        if z_bg.dim() != 2 or z_bg.size(-1) != self.dim:
            raise ValueError(
                f"z_bg must be [B, {self.dim}], got {tuple(z_bg.shape)}"
            )

        y_slot = self.slot_head(s)                 # [B, N] — primary visual logits
        y_bg_bias = self.ctx_mlp(z_bg.detach())    # [B, N] — pure Town/background bias

        if self.training:
            self._update_bg_bias(y_bg_bias)
            # During training, train y_slot directly so ctx_mlp can NEVER steal gradients.
            y_tde = y_slot
        else:
            centered_bias = y_bg_bias - self.ema_bg_bias.to(device=y_slot.device, dtype=y_slot.dtype)
            y_tde = y_slot - self.alpha * centered_bias

        return {"tde": y_tde, "fac": y_slot, "cf": y_bg_bias}
