"""DINOv3 / DINOv2 Spatial-Temporal Backbone for Causal-Diff Action-Slot.

Extracts dense 2D patch features per frame with a frozen (or partially unfrozen)
DINOv3 / DINOv2 ViT, then applies a lightweight Temporal 3D Residual Neck to
capture motion trajectories across 16 frames and output [B, out_c, T, 8, 24].

Supported backbone names:
  - 'dinov3_b': facebook/dinov3-vitb16-pretrain-lvd1689m (HuggingFace / timm, dim=768)
  - 'dinov3_s': facebook/dinov3-vits16-pretrain-lvd1689m (HuggingFace / timm, dim=384)
  - 'dinov2_b': vit_base_patch14_reg4_dinov2.lvd142m (timm, free no-token, dim=768)
  - 'dinov2_s': vit_small_patch14_reg4_dinov2.lvd142m (timm, free no-token, dim=384)
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


_HF_DINOV3_IDS = {
    "dinov3_b": "facebook/dinov3-vitb16-pretrain-lvd1689m",
    "dinov3_s": "facebook/dinov3-vits16-pretrain-lvd1689m",
}

_TIMM_DINO_IDS = {
    "dinov3_b": "vit_base_patch16_dinov3.lvd1689m",
    "dinov3_s": "vit_small_patch16_dinov3.lvd1689m",
    "dinov2_b": "vit_base_patch14_reg4_dinov2.lvd142m",
    "dinov2_s": "vit_small_patch14_reg4_dinov2.lvd142m",
}


class TemporalResBlock3D(nn.Module):
    """Lightweight 3D residual block focusing on temporal-spatial motion."""

    def __init__(self, channels: int, dropout: float = 0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=(3, 3, 3), padding=(1, 1, 1), bias=False),
            nn.BatchNorm3d(channels),
            nn.GELU(),
            nn.Dropout3d(dropout),
            nn.Conv3d(channels, channels, kernel_size=(3, 1, 1), padding=(1, 0, 0), bias=False),
            nn.BatchNorm3d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class DinoTemporalBackbone(nn.Module):
    """DINOv3 / DINOv2 2D encoder + Temporal 3D Neck -> [B, out_c, T, 8, 24].

    Note on normalization:
      TACO dataloader normalizes RGB with mean=[0.45]*3, std=[0.225]*3.
      This wrapper converts back to ImageNet mean/std internally so DINOv3/v2
      receives its exact pretraining pixel distribution.
    """

    def __init__(
        self,
        backbone_name: str = "dinov3_b",
        out_c: int = 256,
        target_hw: tuple[int, int] = (8, 24),
        unfreeze_blocks: int = 0,
        neck_dropout: float = 0.15,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.out_c = out_c
        self.target_hw = target_hw
        self.unfreeze_blocks = max(0, int(unfreeze_blocks))
        self.backend = None
        self.patch_size = 16 if "dinov3" in backbone_name else 14

        self.vit, self.embed_dim = self._load_vit(backbone_name)
        self._configure_freeze(self.unfreeze_blocks)

        # Re-normalization buffers (TACO [0.45, 0.225] -> ImageNet)
        self.register_buffer("taco_mean", torch.tensor([0.45, 0.45, 0.45]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("taco_std", torch.tensor([0.225, 0.225, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("imnet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("imnet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

        # Lightweight Temporal 3D Neck: [B, embed_dim, T, H', W'] -> [B, out_c, T, 8, 24]
        self.stem = nn.Sequential(
            nn.Conv3d(self.embed_dim, out_c, kernel_size=(1, 1, 1), bias=False),
            nn.BatchNorm3d(out_c),
            nn.GELU(),
        )
        self.temporal_blocks = nn.Sequential(
            TemporalResBlock3D(out_c, dropout=neck_dropout),
            TemporalResBlock3D(out_c, dropout=neck_dropout),
        )
        # Temporal difference enhancer: injects frame-to-frame motion cues explicitly
        self.diff_proj = nn.Sequential(
            nn.Conv3d(out_c, out_c, kernel_size=(1, 1, 1), bias=False),
            nn.BatchNorm3d(out_c),
            nn.GELU(),
        )

    def _load_vit(self, name: str):
        # 1. For DINOv3, try HuggingFace transformers first (supports HF_TOKEN cleanly), then timm.
        if name in _HF_DINOV3_IDS:
            try:
                from transformers import AutoModel
                hf_id = _HF_DINOV3_IDS[name]
                model = AutoModel.from_pretrained(hf_id)
                embed_dim = int(model.config.hidden_size)
                self.patch_size = int(getattr(model.config, "patch_size", 16))
                self.num_register_tokens = int(getattr(model.config, "num_register_tokens", 4))
                self.backend = "hf"
                print(f"[DinoTemporalBackbone] Loaded HF {hf_id} (dim={embed_dim}, patch={self.patch_size})")
                return model, embed_dim
            except Exception as hf_err:
                print(f"[DinoTemporalBackbone] HF load failed ({hf_err}), trying timm...")

        # 2. timm backend (works for dinov2_b/s free without token, and dinov3 if timm >= 1.0.20)
        import timm
        timm_id = _TIMM_DINO_IDS.get(name, name)
        model = timm.create_model(
            timm_id,
            pretrained=True,
            num_classes=0,
            dynamic_img_size=True,
        )
        embed_dim = int(model.num_features)
        ps = getattr(model.patch_embed, "patch_size", (14, 14))
        self.patch_size = int(ps[0] if isinstance(ps, (tuple, list)) else ps)
        self.num_register_tokens = int(getattr(model, "num_reg_tokens", 0))
        self.backend = "timm"
        print(f"[DinoTemporalBackbone] Loaded timm {timm_id} (dim={embed_dim}, patch={self.patch_size})")
        return model, embed_dim

    def _configure_freeze(self, unfreeze_blocks: int):
        for p in self.vit.parameters():
            p.requires_grad = False
        if unfreeze_blocks <= 0:
            self.vit.eval()
            return
        # Unfreeze last N transformer blocks
        blocks = None
        if self.backend == "hf":
            if hasattr(self.vit, "layer"):
                blocks = self.vit.layer
            elif hasattr(self.vit, "encoder") and hasattr(self.vit.encoder, "layer"):
                blocks = self.vit.encoder.layer
        else:
            if hasattr(self.vit, "blocks"):
                blocks = self.vit.blocks
        if blocks is not None:
            for blk in blocks[-unfreeze_blocks:]:
                for p in blk.parameters():
                    p.requires_grad = True
            print(f"[DinoTemporalBackbone] Unfroze last {unfreeze_blocks} ViT blocks.")

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep completely frozen ViT in eval mode so dropout/BN stay deterministic
        if self.unfreeze_blocks <= 0:
            self.vit.eval()
        return self

    def _renorm_and_pad(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        # x: [BT, 3, H, W] normalized with TACO mean/std -> ImageNet mean/std
        x_raw = x * self.taco_std.to(x.dtype) + self.taco_mean.to(x.dtype)
        x_im = (x_raw - self.imnet_mean.to(x.dtype)) / self.imnet_std.to(x.dtype)
        _, _, h, w = x_im.shape
        ps = self.patch_size
        # Resize smoothly to exact multiple of patch_size (e.g. 256x768 -> 252x756 for patch 14, unchanged for patch 16)
        nh = max(ps, (h // ps) * ps)
        nw = max(ps, (w // ps) * ps)
        if nh != h or nw != w:
            x_im = F.interpolate(x_im, size=(nh, nw), mode="bilinear", align_corners=False)
        return x_im, nh // ps, nw // ps

    def _extract_2d_patches(self, x_im: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
        if self.backend == "hf":
            out = self.vit(pixel_values=x_im)
            tokens = out.last_hidden_state  # [BT, 1 + reg + gh*gw, D]
            n_patches = gh * gw
            patch_tokens = tokens[:, -n_patches:, :]
        else:
            feats = self.vit.forward_features(x_im)
            n_patches = gh * gw
            if feats.dim() == 3:
                patch_tokens = feats[:, -n_patches:, :]
            else:
                # Already [BT, D, gh, gw]
                return feats
        return patch_tokens.transpose(1, 2).reshape(x_im.shape[0], self.embed_dim, gh, gw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, 3, T, H, W] -> returns [B, out_c, T, target_h, target_w]."""
        b, c, t, h, w = x.shape
        x_2d = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        x_im, gh, gw = self._renorm_and_pad(x_2d)

        if self.unfreeze_blocks <= 0:
            with torch.no_grad():
                f_2d = self._extract_2d_patches(x_im, gh, gw)
        else:
            f_2d = self._extract_2d_patches(x_im, gh, gw)

        # Downsample/align spatial grid cleanly to target_hw=(8, 24) before 3D convs
        if (f_2d.shape[-2], f_2d.shape[-1]) != self.target_hw:
            f_2d = F.interpolate(f_2d, size=self.target_hw, mode="bilinear", align_corners=False)

        # [B, D, T, 8, 24]
        f_3d = f_2d.reshape(b, t, self.embed_dim, self.target_hw[0], self.target_hw[1]).permute(0, 2, 1, 3, 4).contiguous()

        # Temporal 3D Neck + explicit temporal difference motion cue
        feat = self.stem(f_3d)
        feat = self.temporal_blocks(feat)
        # Temporal motion difference: feat[:, :, t] - feat[:, :, t-1]
        t_diff = torch.zeros_like(feat)
        t_diff[:, :, 1:] = feat[:, :, 1:] - feat[:, :, :-1]
        feat = feat + self.diff_proj(t_diff)
        return feat
