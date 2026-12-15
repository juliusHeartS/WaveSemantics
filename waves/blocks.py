"""Shared convolution, multi-head attention and clock embeddings."""

import math

import torch
from torch import nn


class ConformerBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.ff1 = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.SiLU(),
            nn.Linear(2 * width, width),
        )
        self.norm = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, 4, batch_first=True)
        self.convnorm = nn.LayerNorm(width)
        self.conv = nn.Sequential(
            nn.Conv1d(width, 2 * width, 1),
            nn.GLU(1),
            nn.Conv1d(width, width, 7, padding=3, groups=width),
            nn.SiLU(),
            nn.Conv1d(width, width, 1),
        )
        self.ff2 = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.SiLU(),
            nn.Linear(2 * width, width),
        )
        self.out = nn.LayerNorm(width)

    def forward(self, x):
        x = x + 0.5 * self.ff1(x)
        v = self.norm(x)
        x = x + self.attn(v, v, v, need_weights=False)[0]
        x = x + self.conv(self.convnorm(x).transpose(1, 2)).transpose(1, 2)
        return self.out(x + 0.5 * self.ff2(x))


def physical_position(t):
    f = torch.tensor([1.0, 2.0, 4.0, 8.0, 16.0, 32.0], device=t.device)
    angle = 2 * math.pi * t[:, None] * f
    return torch.cat([t[:, None], angle.sin(), angle.cos()], -1)
