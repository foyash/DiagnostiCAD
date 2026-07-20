"""Per-modality encoders.

Both return a token sequence, not just a global vector, so cross-attention has
something spatial/temporal to work with.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .. import config


class LayoutEncoder(nn.Module):
    """CNN over the rasterized multi-layer layout.

    Returns tokens shaped (B, N_tokens, D) where N_tokens = (H/8)*(W/8) — one
    token per spatial patch of the final feature map. That gives cross-attention
    a spatial vocabulary to map tester-log features onto.
    """

    def __init__(self, in_channels: int = config.LAYOUT_LAYERS, dim: int = 128):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1, stride=2), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, 3, padding=1, stride=2), nn.BatchNorm2d(96), nn.ReLU(inplace=True),
            nn.Conv2d(96, dim, 3, padding=1, stride=2), nn.BatchNorm2d(dim), nn.ReLU(inplace=True),
        )
        self.dim = dim
        # Learnable positional embedding — position matters for localization.
        toks = (config.LAYOUT_RES // 8) ** 2
        self.pos = nn.Parameter(torch.randn(1, toks, dim) * 0.02)

    def forward(self, layout_img: torch.Tensor) -> torch.Tensor:
        # layout_img: (B, C, H, W)
        feat = self.stem(layout_img)          # (B, D, H/8, W/8)
        B, D, h, w = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)   # (B, N, D)
        return tokens + self.pos, (h, w)


class TesterEncoder(nn.Module):
    """1-D CNN over the P × F tester log."""

    def __init__(self, in_features: int = config.FEATURES_PER_PATTERN, dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_features, 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.Conv1d(64, dim, 3, padding=1), nn.BatchNorm1d(dim), nn.ReLU(inplace=True),
        )
        self.dim = dim
        self.pos = nn.Parameter(torch.randn(1, config.N_TEST_PATTERNS, dim) * 0.02)

    def forward(self, tester: torch.Tensor) -> torch.Tensor:
        # tester: (B, P, F) → conv1d expects (B, F, P)
        x = tester.transpose(1, 2)
        feat = self.net(x)                    # (B, D, P)
        tokens = feat.transpose(1, 2)         # (B, P, D)
        return tokens + self.pos
