"""Cross-attention fusion: layout tokens attend to tester tokens.

Q comes from layout (spatial vocabulary), K/V come from tester log (temporal).
This asks: for each spatial location on the die, which patterns' evidence is
relevant to it? The output tokens live in layout space, so upsampling them back
to (H, W) yields a defect-location heatmap.

A second attention direction (tester attending to layout) feeds the type head.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class CrossAttentionBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_out = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, q_tokens: torch.Tensor, kv_tokens: torch.Tensor) -> torch.Tensor:
        q = self.norm_q(q_tokens)
        kv = self.norm_kv(kv_tokens)
        attn_out, _ = self.attn(q, kv, kv, need_weights=False)
        x = q_tokens + attn_out
        x = x + self.ff(self.norm_out(x))
        return x
