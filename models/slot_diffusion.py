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


class TokenLearner3D(nn.Module):
    """Spatial-Temporal TokenLearner (adapted from Ryoo et al., NeurIPS 2021).

    Pools time 16->8 while preserving full high-res spatial grid (e.g. 16x48),
    then learns `num_tokens` spatial attention maps per frame to select sharp
    foreground/object tokens instead of blurring tiny bikes (b) and pedestrians (p)
    into empty road via blind spatial pooling.
    """

    def __init__(self, dim: int = 256, num_tokens: int = 32):
        super().__init__()
        self.dim = dim
        self.num_tokens = num_tokens
        self.time_pool = nn.AvgPool3d(kernel_size=(2, 1, 1), stride=(2, 1, 1))
        hidden = max(64, dim // 4)
        self.attn_net = nn.Sequential(
            nn.Conv2d(dim, hidden, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, num_tokens, kernel_size=1, bias=True),
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
        )

    def forward(self, f_3d: torch.Tensor) -> torch.Tensor:
        """f_3d: [B, T, H, W, D] -> returns [B, T' * num_tokens, D]."""
        if f_3d.dim() != 5:
            raise ValueError(f"f_3d must be [B,T,H,W,D], got shape {tuple(f_3d.shape)}")
        b, t, h, w, d = f_3d.shape
        # [B, D, T, H, W] -> temporal pool [B, D, T', H, W]
        x = f_3d.permute(0, 4, 1, 2, 3).contiguous()
        x = self.time_pool(x)
        _, _, tp, hp, wp = x.shape
        # Per-frame spatial TokenLearner: [B*T', D, H, W]
        x_2d = x.permute(0, 2, 1, 3, 4).reshape(b * tp, d, hp, wp)
        attn_logits = self.attn_net(x_2d).flatten(2)          # [B*T', S, H*W]
        attn = F.softmax(attn_logits, dim=-1)                 # [B*T', S, H*W]
        feats = x_2d.flatten(2).transpose(1, 2)               # [B*T', H*W, D]
        tokens = torch.bmm(attn, feats)                       # [B*T', S, D]
        tokens = tokens.reshape(b, tp * self.num_tokens, d)   # [B, T'*S, D]
        return self.out_proj(tokens)


class SlotDiffusionRefiner(nn.Module):
    """Latent slot diffusion refiner (v3: TokenLearner3D + Masked-Slot Denoising).

    Fixes v2 identity-shortcut collapse (where adding unmasked s_causal at the
    output allowed out_proj(h)->0 to achieve ~0 MSE):
      - Randomly masks 40% of slots in BOTH `s_cond` AND the residual skip during
        training, replacing them with a learnable `[MASK]` slot token.
      - Uses TokenLearner3D to extract 32 sharp adaptive foreground tokens per
        pooled frame from high-res (16x48) video features.
      - Evaluates with gentle SDEdit DDIM (t_start=250, 6 steps x 3 ensemble).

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
        num_video_tokens: int = 32,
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

        # Condition projection + learnable masked-slot token
        self.cond_proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
        )
        self.mask_slot = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

        # Adaptive high-res video tokenizer (TokenLearner3D)
        self.token_learner = TokenLearner3D(dim=dim, num_tokens=num_video_tokens)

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

        # Masked-slot diffusion settings
        self.max_noise_t = min(500, self.timesteps)
        self.eval_start_t = min(250, self.max_noise_t - 1)
        self.slot_mask_prob = 0.40
        self.cond_drop_prob = 0.15

    @property
    def device(self) -> torch.device:
        return self.out_proj.weight.device

    def _pool_video(self, f_3d: torch.Tensor) -> torch.Tensor:
        """Extract adaptive foreground tokens via TokenLearner3D: [B, T'*S, D]."""
        return self.token_learner(f_3d)

    def _denoise(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        s_cond: torch.Tensor,
        f_3d: torch.Tensor,
        v_tokens: torch.Tensor | None = None,
        cond_keep_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict clean refined slots x0 from noisy slots x_t (0% identity shortcut)."""
        t_emb = self.time_embed(t)  # [B, D]
        if cond_keep_mask is not None:
            mask_tok = self.mask_slot.to(device=s_cond.device, dtype=s_cond.dtype)
            s_base = s_cond * cond_keep_mask + mask_tok * (1.0 - cond_keep_mask)
        else:
            s_base = s_cond

        cond = self.cond_proj(s_base)
        h = x_t + cond
        if v_tokens is None:
            v_tokens = self._pool_video(f_3d)

        for block in self.blocks:
            h = block(h, t_emb, v_tokens)
        h = self.out_norm(h)
        # Residual around s_base (masked slots have NO shortcut to s_target!).
        x0_pred = s_base + self.out_proj(h)
        return x0_pred

    def forward_train(
        self, s_causal: torch.Tensor, f_3d: torch.Tensor, targets: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Two-pass leak-free diffusion training (shared TokenLearner3D video tokens):
          1. Clean-conditioned refinement pass -> s0_refined for main ASL classification
             (0% blindfolded slots corrupting slot_head / SlotAttention gradients).
          2. Masked-slot reconstruction pass (40% slots masked on BOTH s_cond & residual
             skip) -> diff_mse_loss only (eliminates identity shortcut and forces DiT +
             TokenLearner3D to genuinely attend to high-res video features).
        """
        if s_causal.dim() != 3:
            raise ValueError(f"s_causal must be [B,N,D], got {tuple(s_causal.shape)}")
        B, N, _ = s_causal.shape
        device = s_causal.device

        s_target = s_causal.detach()
        v_tokens = self._pool_video(f_3d)

        # Pass 1: Clean-conditioned refinement (gentle noise t in [1, eval_start_t]) for main ASL.
        t_ref = torch.randint(1, max(2, self.eval_start_t + 1), (B,), device=device, dtype=torch.long)
        s_t_ref = self.schedule.q_sample(s_target, t_ref, torch.randn_like(s_target))
        s0_refined = self._denoise(s_t_ref, t_ref, s_causal, f_3d, v_tokens=v_tokens, cond_keep_mask=None)

        # Pass 2: Masked-slot denoising (40% per-slot mask + 15% sample drop) for diff_loss ONLY.
        t_mask = torch.randint(1, max(2, self.max_noise_t), (B,), device=device, dtype=torch.long)
        s_t_mask = self.schedule.q_sample(s_target, t_mask, torch.randn_like(s_target))
        if self.training:
            slot_keep = (torch.rand((B, N, 1), device=device) >= self.slot_mask_prob)
            sample_keep = (torch.rand((B, 1, 1), device=device) >= self.cond_drop_prob)
            keep_mask = (slot_keep & sample_keep).to(s_causal.dtype)
        else:
            keep_mask = None

        s0_masked = self._denoise(
            s_t_mask, t_mask, s_causal.detach(), f_3d, v_tokens=v_tokens, cond_keep_mask=keep_mask
        )
        if keep_mask is not None:
            w = 1.0 + (1.0 - keep_mask.float())  # 2x weight on masked slots
            loss = ((s0_masked.float() - s_target.float()) ** 2 * w).mean()
        else:
            loss = F.mse_loss(s0_masked.float(), s_target.float())
        return s0_refined, loss

    def _ddim_timesteps(self, steps: int, device: torch.device) -> List[int]:
        steps = max(1, int(steps))
        t_start = max(1, self.eval_start_t)
        ts = torch.linspace(t_start, 0, steps, device=device)
        ts_list = [int(x.item()) for x in ts]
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
