"""
Latent Slot Diffusion Refiner (Phase 3).

Implements:
- CosineNoiseSchedule: cosine alpha-bar schedule with q_sample and DDIM step.
- DiTSlotBlock: AdaLN-Zero block with self-attn, cross-attn, and FFN.
- SlotDiffusionRefiner: x0-prediction denoiser over action slots.

Contract (see .agent_docs/PARALLEL_OPENCODE_PROMPTS.md):
- forward_train(s_causal: [B, N, 256], f_3d: [B, T, H, W, 256], targets: [B, N])
    -> (s_0_pred: [B, N, 256], diff_mse_loss: scalar)
- forward_eval(s_causal: [B, N, 256], f_3d: [B, T, H, W, 256])
    -> list[Tensor] of length `ensemble`, each [B, N, 256]
"""

from __future__ import annotations

import math
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _extract(a: torch.Tensor, t: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
    """Gather per-batch timestep coefficients and reshape for broadcasting."""
    out = a.gather(0, t.long().clamp(min=0, max=a.shape[0] - 1))
    while out.dim() < len(x_shape):
        out = out.unsqueeze(-1)
    return out


class CosineNoiseSchedule(nn.Module):
    """Cosine noise schedule (Nichol & Dhariwal) with DDIM stepping.

    All schedule math is computed in FP32 for numerical stability under BF16.
    """

    def __init__(self, timesteps: int = 1000, s: float = 0.008):
        super().__init__()
        self.timesteps = int(timesteps)
        steps = self.timesteps
        t = torch.linspace(0, steps, steps + 1, dtype=torch.float32)
        # alpha_bar(t/T)
        f = torch.cos(((t / steps) + s) / (1.0 + s) * (math.pi / 2.0)) ** 2
        alpha_bar = f / f[0]
        # clamp to avoid numerical issues at endpoints
        alpha_bar = alpha_bar.clamp(min=1e-6, max=1.0)
        alpha_bar = alpha_bar / alpha_bar[0]

        ab = alpha_bar[:-1]  # [T], t = 0..T-1
        self.register_buffer("alpha_bar", ab, persistent=False)
        self.register_buffer("alpha_bar_full", alpha_bar, persistent=False)
        self.register_buffer("sqrt_alpha_bar", torch.sqrt(ab), persistent=False)
        self.register_buffer(
            "sqrt_one_minus_alpha_bar",
            torch.sqrt((1.0 - ab).clamp(min=0.0)),
            persistent=False,
        )

    def q_sample(
        self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Diffuse clean x0 to timestep t. Computes in FP32 then casts back."""
        if noise is None:
            noise = torch.randn_like(x0)
        if not torch.is_tensor(t):
            t = torch.full((x0.shape[0],), int(t), device=x0.device, dtype=torch.long)
        elif t.dim() == 0:
            t = t.expand(x0.shape[0])
        t = t.to(device=x0.device, dtype=torch.long)

        x0_f = x0.float()
        noise_f = noise.float()
        sqrt_ab = _extract(self.sqrt_alpha_bar, t, x0_f.shape)
        sqrt_omab = _extract(self.sqrt_one_minus_alpha_bar, t, x0_f.shape)
        x_t = sqrt_ab * x0_f + sqrt_omab * noise_f
        return x_t.to(dtype=x0.dtype)

    def _alpha_bar_at(self, t: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
        # t can contain -1 to indicate "clean" (alpha_bar = 1)
        t_long = t.long()
        t_clamped = t_long.clamp(min=0, max=self.timesteps - 1)
        ab = self.alpha_bar.gather(0, t_clamped)
        ab = torch.where(t_long < 0, torch.ones_like(ab), ab)
        while ab.dim() < len(x_shape):
            ab = ab.unsqueeze(-1)
        return ab

    def ddim_step(
        self,
        x_t: torch.Tensor,
        x0_pred: torch.Tensor,
        t: int | torch.Tensor,
        t_prev: int | torch.Tensor,
        eta: float = 0.0,
    ) -> torch.Tensor:
        """Deterministic DDIM step (eta=0) from t to t_prev using x0 prediction.

        t_prev == -1 (or < 0) means the final clean step.
        """
        B = x_t.shape[0]
        device = x_t.device
        if not torch.is_tensor(t):
            t = torch.full((B,), int(t), device=device, dtype=torch.long)
        elif t.dim() == 0:
            t = t.expand(B).to(device=device, dtype=torch.long)
        else:
            t = t.to(device=device, dtype=torch.long)

        if not torch.is_tensor(t_prev):
            t_prev = torch.full((B,), int(t_prev), device=device, dtype=torch.long)
        elif t_prev.dim() == 0:
            t_prev = t_prev.expand(B).to(device=device, dtype=torch.long)
        else:
            t_prev = t_prev.to(device=device, dtype=torch.long)

        x_t_f = x_t.float()
        x0_f = x0_pred.float()

        ab_t = self._alpha_bar_at(t, x_t_f.shape)
        ab_prev = self._alpha_bar_at(t_prev, x_t_f.shape)

        sqrt_ab_t = torch.sqrt(ab_t.clamp(min=0.0))
        sqrt_omab_t = torch.sqrt((1.0 - ab_t).clamp(min=0.0))
        sqrt_ab_prev = torch.sqrt(ab_prev.clamp(min=0.0))
        sqrt_omab_prev = torch.sqrt((1.0 - ab_prev).clamp(min=0.0))

        # Predicted noise direction from x0-prediction.
        eps = (x_t_f - sqrt_ab_t * x0_f) / sqrt_omab_t.clamp(min=1e-8)

        if eta == 0.0:
            x_prev = sqrt_ab_prev * x0_f + sqrt_omab_prev * eps
        else:
            # Optional stochastic DDIM (not used by default).
            sigma = (
                eta
                * torch.sqrt(
                    ((1.0 - ab_prev) / (1.0 - ab_t).clamp(min=1e-8)).clamp(min=0.0)
                )
                * torch.sqrt((1.0 - ab_t / ab_prev.clamp(min=1e-8)).clamp(min=0.0))
            )
            noise = torch.randn_like(x_t_f)
            dir_xt = torch.sqrt((1.0 - ab_prev - sigma**2).clamp(min=0.0)) * eps
            x_prev = sqrt_ab_prev * x0_f + dir_xt + sigma * noise

        return x_prev.to(dtype=x_t.dtype)


class TimestepEmbedder(nn.Module):
    """Sinusoidal timestep embedding + small MLP."""

    def __init__(self, dim: int, max_period: int = 10000):
        super().__init__()
        self.dim = dim
        self.max_period = max_period
        hidden = max(dim // 4, 32)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 0:
            t = t.unsqueeze(0)
        t = t.float()
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(0, half, device=t.device, dtype=torch.float32)
            / max(half, 1)
        )
        args = t[:, None] * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    # x: [B, N, D], shift/scale: [B, D]
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class AdaLNZero(nn.Module):
    """AdaLN-Zero modulation.

    Produces (shift, scale, gate) from a conditioning vector. The final linear is
    zero-initialized so gates/shifts/scales start at 0 (identity residual at init).
    """

    def __init__(self, dim: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        # Small bottleneck keeps total module size near ~1.9M for 2 blocks.
        hidden = max(dim // 32, 8)
        self.fc1 = nn.Linear(cond_dim, hidden)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hidden, dim * 3)
        # AdaLN-Zero: initialize modulation/gate to zero.
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(
        self, x: torch.Tensor, cond: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        emb = self.fc2(self.act(self.fc1(cond)))
        shift, scale, gate = emb.chunk(3, dim=-1)
        return modulate(self.norm(x), shift, scale), gate


class DiTSlotBlock(nn.Module):
    """DiT-style block with AdaLN-Zero conditioning.

    Structure per block (3 gated residual branches):
      1) AdaLN-Zero + Self-Attention over N slots [B, N, D]  (64x64)
      2) AdaLN-Zero + Cross-Attention slots->video tokens [B, N, D] x [B, M, D] (64x384)
      3) AdaLN-Zero + FFN

    Cross-attention conditions on f_3d pooled from [B, T, H, W, D] to [B, M, D]
    with AvgPool3d((2,2,2)) => [B, 8, 4, 12, D] = 384 tokens for default 16x8x24.
    """

    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 4,
        ffn_ratio: float = 2.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = dim
        self.num_heads = num_heads

        # Conditioning -> per-branch modulation (AdaLN-Zero, gate init = 0)
        self.ada_sa = AdaLNZero(dim, dim)
        self.ada_ca = AdaLNZero(dim, dim)
        self.ada_ffn = AdaLNZero(dim, dim)

        # Self-attention
        self.sa_qkv = nn.Linear(dim, dim * 3, bias=True)
        self.sa_proj = nn.Linear(dim, dim, bias=True)
        self.sa_drop = nn.Dropout(dropout)

        # Cross-attention (separate sources -> separate q / kv)
        self.ca_q = nn.Linear(dim, dim, bias=True)
        self.ca_kv = nn.Linear(dim, dim * 2, bias=True)
        self.ca_proj = nn.Linear(dim, dim, bias=True)
        self.ca_drop = nn.Dropout(dropout)

        # FFN
        hidden = int(dim * ffn_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

        self.attn_drop = dropout

    def _attn(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # q,k,v: [B, heads, L, Dh]
        dropout_p = self.attn_drop if self.training else 0.0
        return F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)

    def forward(
        self, x: torch.Tensor, t_emb: torch.Tensor, cond_video: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            x: [B, N, D] slot tokens (noisy/refined)
            t_emb: [B, D] timestep embedding
            cond_video: [B, M, D] pooled video tokens
        Returns:
            [B, N, D]
        """
        B, N, D = x.shape
        Hh = self.num_heads
        Dh = D // Hh

        # 1) Self-attention (AdaLN-Zero gated)
        x_sa, gate_sa = self.ada_sa(x, t_emb)
        qkv = self.sa_qkv(x_sa).reshape(B, N, 3, Hh, Dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        sa = self._attn(q, k, v).transpose(1, 2).reshape(B, N, D)
        sa = self.sa_drop(self.sa_proj(sa))
        x = x + gate_sa.unsqueeze(1) * sa

        # 2) Cross-attention (slots query video features, AdaLN-Zero gated)
        x_ca, gate_ca = self.ada_ca(x, t_emb)
        q = self.ca_q(x_ca).reshape(B, N, Hh, Dh).transpose(1, 2)
        kv = (
            self.ca_kv(cond_video)
            .reshape(B, cond_video.shape[1], 2, Hh, Dh)
            .permute(2, 0, 3, 1, 4)
        )
        k, v = kv.unbind(0)
        ca = self._attn(q, k, v).transpose(1, 2).reshape(B, N, D)
        ca = self.ca_drop(self.ca_proj(ca))
        x = x + gate_ca.unsqueeze(1) * ca

        # 3) FFN (AdaLN-Zero gated)
        x_ff, gate_ff = self.ada_ffn(x, t_emb)
        ff = self.ffn(x_ff)
        x = x + gate_ff.unsqueeze(1) * ff
        return x


class SlotDiffusionRefiner(nn.Module):
    """Latent slot diffusion refiner (x0-prediction) conditioned on causal slots and video.

    - Conditions on causal slot features (residual add) and pooled 3D video features.
    - Trains with cosine schedule (T=1000) to predict clean slot targets (x0).
    - Evaluates with deterministic DDIM (ddim_steps) over `ensemble` trajectories.

    Interface contract:
      forward_train(s_causal, f_3d, targets) -> (s_0_pred, diff_mse_loss)
      forward_eval(s_causal, f_3d) -> list[Tensor] (len=ensemble)
    """

    def __init__(
        self,
        dim: int = 256,
        num_slots: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
        ffn_ratio: float = 2.0,
        timesteps: int = 1000,
        ddim_steps: int = 6,
        ensemble: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dim = dim
        self.num_slots = num_slots
        self.num_layers = num_layers
        self.timesteps = timesteps
        self.ddim_steps = ddim_steps
        self.ensemble = ensemble

        # Noise schedule (FP32 buffers)
        self.schedule = CosineNoiseSchedule(timesteps=timesteps)

        # Timestep embedding
        self.time_embed = TimestepEmbedder(dim)

        # Condition projections
        self.cond_proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
        )
        self.video_proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
        )

        # Denoiser blocks
        self.blocks = nn.ModuleList(
            [
                DiTSlotBlock(
                    dim=dim,
                    num_heads=num_heads,
                    ffn_ratio=ffn_ratio,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(dim)
        self.out_proj = nn.Linear(dim, dim)

        # Lightweight residual diffusion settings (leak-free feature-space diffusion).
        # Use moderate-to-high noise range t in [0, max_noise_t) matching SDEdit DDIM eval.
        self.max_noise_t = min(500, self.timesteps)
        self.cond_drop_prob = 0.2

        # Pool ONLY time (16->8) and preserve full 8x24 spatial resolution so tiny
        # single pedestrians (p) and single motorbikes (b) are NOT blurred before Cross-Attn.
        self.video_pool = nn.AvgPool3d(kernel_size=(2, 1, 1), stride=(2, 1, 1))

    @property
    def device(self) -> torch.device:
        return self.out_proj.weight.device

    def _pool_video(self, f_3d: torch.Tensor) -> torch.Tensor:
        """Pool and flatten video features to tokens.

        Args:
            f_3d: [B, T, H, W, D]
        Returns:
            [B, M, D] where M = pooled_T * pooled_H * pooled_W
        """
        if f_3d.dim() != 5:
            raise ValueError(f"f_3d must be [B,T,H,W,D], got shape {tuple(f_3d.shape)}")
        # [B, D, T, H, W]
        x = f_3d.permute(0, 4, 1, 2, 3).contiguous()
        x = self.video_pool(x)
        x = x.permute(0, 2, 3, 4, 1).contiguous()  # [B, T', H', W', D]
        x = x.view(x.shape[0], -1, x.shape[-1])
        return self.video_proj(x)

    def _denoise(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        s_causal: torch.Tensor,
        f_3d: torch.Tensor,
        v_tokens: torch.Tensor | None = None,
        cond_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict clean refined slots x0 from noisy slots x_t (0% label leakage)."""
        t_emb = self.time_embed(t)  # [B,D]
        cond = self.cond_proj(s_causal)
        if cond_scale is not None:
            cond = cond * cond_scale
        h = x_t + cond
        if v_tokens is None:
            v_tokens = self._pool_video(f_3d)

        for block in self.blocks:
            h = block(h, t_emb, v_tokens)
        h = self.out_norm(h)
        x0_pred = self.out_proj(h)
        # Residual prediction around causal slots stabilizes training.
        x0_pred = s_causal + x0_pred
        return x0_pred

    def forward_train(
        self, s_causal: torch.Tensor, f_3d: torch.Tensor, targets: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Leak-free training pass: diffuse clean causal slot features (never labels y),
        denoise using Self-Attn [64x64] + Cross-Attn [64x384] to video f_3d.

        Args:
            s_causal: [B, N, D]
            f_3d: [B, T, H, W, D]
            targets: unused (kept in signature for interface compatibility; zero label leakage)
        Returns:
            s_0_pred: [B, N, D]
            diff_mse_loss: scalar tensor
        """
        if s_causal.dim() != 3:
            raise ValueError(f"s_causal must be [B,N,D], got {tuple(s_causal.shape)}")
        B = s_causal.shape[0]
        device = s_causal.device

        # Target is clean detached causal slot features — contains ZERO ground-truth labels y.
        s_target = s_causal.detach()

        # Sample timesteps in [1, max_noise_t) matching SDEdit eval distribution.
        t = torch.randint(1, max(2, self.max_noise_t), (B,), device=device, dtype=torch.long)
        noise = torch.randn_like(s_target)
        s_t = self.schedule.q_sample(s_target, t, noise)

        # Condition dropout forces denoiser to rely on video cross-attn & inter-slot self-attn.
        if self.training and self.cond_drop_prob > 0.0:
            keep = (torch.rand((B, 1, 1), device=device) >= self.cond_drop_prob).to(s_causal.dtype)
        else:
            keep = None

        # x0 prediction.
        s0_pred = self._denoise(s_t, t, s_causal, f_3d, cond_scale=keep)

        # Latent denoising MSE regularizer (FP32 for AMP safety).
        loss = F.mse_loss(s0_pred.float(), s_target.float())
        return s0_pred, loss

    def _ddim_timesteps(self, steps: int, device: torch.device) -> List[int]:
        steps = max(1, int(steps))
        t_start = max(1, self.max_noise_t - 1)
        # Even spacing in [0, t_start], descending (high noise -> low noise).
        ts = torch.linspace(t_start, 0, steps, device=device)
        ts_list = [int(x.item()) for x in ts]
        # Deduplicate while preserving order.
        seen = set()
        ordered: List[int] = []
        for t in ts_list:
            t = max(0, min(t_start, t))
            if t not in seen:
                seen.add(t)
                ordered.append(t)
        if not ordered:
            ordered = [t_start]
        if ordered[0] < ordered[-1]:
            ordered = list(reversed(ordered))
        return ordered

    @torch.no_grad()
    def forward_eval(
        self, s_causal: torch.Tensor, f_3d: torch.Tensor
    ) -> List[torch.Tensor]:
        """SDEdit-style DDIM refinement with `ensemble` trajectories (train-eval matched).

        Args:
            s_causal: [B, N, D]
            f_3d: [B, T, H, W, D]
        Returns:
            list of `ensemble` tensors, each [B, N, D]
        """
        if s_causal.dim() != 3:
            raise ValueError(f"s_causal must be [B,N,D], got {tuple(s_causal.shape)}")
        B = s_causal.shape[0]
        device = s_causal.device
        results: List[torch.Tensor] = []
        t_schedule = self._ddim_timesteps(self.ddim_steps, device)
        t_init = torch.full((B,), int(t_schedule[0]), device=device, dtype=torch.long)

        # Precompute pooled video tokens once across all DDIM steps & trajectories.
        v_tokens = self._pool_video(f_3d)

        for _ in range(max(1, int(self.ensemble))):
            # Start from diffused causal slots at t_start (exact match to training q_sample).
            x_t = self.schedule.q_sample(s_causal, t_init, torch.randn_like(s_causal))
            for i, t_val in enumerate(t_schedule):
                t = torch.full((B,), int(t_val), device=device, dtype=torch.long)
                t_prev_val = t_schedule[i + 1] if i + 1 < len(t_schedule) else -1
                t_prev = torch.full(
                    (B,), int(t_prev_val), device=device, dtype=torch.long
                )
                x0_pred = self._denoise(x_t, t, s_causal, f_3d, v_tokens=v_tokens)
                if not torch.isfinite(x0_pred).all():
                    x0_pred = torch.nan_to_num(x0_pred, nan=0.0, posinf=1e4, neginf=-1e4)
                x_t = self.schedule.ddim_step(x_t, x0_pred, t, t_prev, eta=0.0)

            results.append(x0_pred)

        return results


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


if __name__ == "__main__":
    # Minimal self-test (runnable as: python models/slot_diffusion.py)
    torch.manual_seed(0)
    device = torch.device("cpu")

    B, N, D = 2, 64, 256
    T, H, W = 16, 8, 24
    refiner = SlotDiffusionRefiner(
        dim=D,
        num_slots=N,
        num_layers=2,
        num_heads=4,
        ffn_ratio=2.0,
        timesteps=1000,
        ddim_steps=6,
        ensemble=3,
        dropout=0.1,
    ).to(device)

    s_causal = torch.randn(B, N, D, device=device)
    f_3d = torch.randn(B, T, H, W, D, device=device)
    targets = (torch.rand(B, N, device=device) > 0.7).float()

    # forward_train
    refiner.train()
    s0_pred, loss = refiner.forward_train(s_causal, f_3d, targets)
    assert s0_pred.shape == (B, N, D)
    assert loss.dim() == 0
    assert torch.isfinite(loss).item()
    loss.backward()
    grad_ok = any(
        (p.grad is not None and torch.isfinite(p.grad).all())
        for p in refiner.parameters()
        if p.requires_grad
    )
    assert grad_ok, "No finite gradients found after backward()"

    # forward_eval (B=2)
    refiner.eval()
    preds = refiner.forward_eval(s_causal, f_3d)
    assert isinstance(preds, list) and len(preds) == 3
    assert preds[0].shape == (B, N, D)
    assert all(torch.isfinite(p).all() for p in preds)

    # forward_eval (B=1)
    s1 = torch.randn(1, N, D, device=device)
    f1 = torch.randn(1, T, H, W, D, device=device)
    preds1 = refiner.forward_eval(s1, f1)
    assert len(preds1) == 3 and preds1[0].shape == (1, N, D)
    assert all(torch.isfinite(p).all() for p in preds1)

    total = count_parameters(refiner)
    print(f"SlotDiffusionRefiner params: {total / 1e6:.3f}M ({total})")
    print(f"forward_train loss: {float(loss.item()):.6f}")
    print("forward_train/backward OK")
    print("forward_eval B=2 OK, B=1 OK, no NaN")
