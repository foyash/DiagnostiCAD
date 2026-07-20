"""Full model: encoders → two cross-attention passes → two heads.

Heads:
  - Localization: layout-side tokens upsampled to (H, W) heatmap logits.
  - Type: tester-side tokens pooled, MLP → K-way logits.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import config
from .encoders import LayoutEncoder, TesterEncoder
from .fusion import CrossAttentionBlock


class DiagnosticNet(nn.Module):
    def __init__(self, dim: int = 128, n_defect_types: int = len(config.DEFECT_TYPES)):
        super().__init__()
        self.layout_enc = LayoutEncoder(dim=dim)
        self.tester_enc = TesterEncoder(dim=dim)

        # Layout tokens attend to tester tokens (drives localization).
        self.layout_x_tester = CrossAttentionBlock(dim)
        # Tester tokens attend to layout tokens (drives type classification).
        self.tester_x_layout = CrossAttentionBlock(dim)

        # Heatmap head: 1x1 conv on the reshaped tokens, then upsample to full res.
        self.heatmap_head = nn.Sequential(
            nn.Conv2d(dim, 64, 3, padding=1), nn.GELU(),
            nn.Conv2d(64, 32, 3, padding=1), nn.GELU(),
            nn.Conv2d(32, 1, 1),
        )
        self.type_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim), nn.GELU(),
            nn.Linear(dim, n_defect_types),
        )

    def forward(self, layout_img: torch.Tensor, tester: torch.Tensor):
        layout_tokens, (h, w) = self.layout_enc(layout_img)   # (B, N_L, D)
        tester_tokens = self.tester_enc(tester)               # (B, N_T, D)

        # Fusion.
        layout_fused = self.layout_x_tester(layout_tokens, tester_tokens)
        tester_fused = self.tester_x_layout(tester_tokens, layout_tokens)

        # Localization head — reshape layout tokens back to a spatial map.
        B, N, D = layout_fused.shape
        assert N == h * w
        feat_map = layout_fused.transpose(1, 2).reshape(B, D, h, w)
        heat_low = self.heatmap_head(feat_map)                # (B, 1, h, w)
        heat = F.interpolate(heat_low, size=(config.LAYOUT_RES, config.LAYOUT_RES),
                             mode="bilinear", align_corners=False).squeeze(1)  # (B, H, W)

        # Type head — pool tester tokens.
        type_logits = self.type_head(tester_fused.mean(dim=1))  # (B, K)
        return heat, type_logits
