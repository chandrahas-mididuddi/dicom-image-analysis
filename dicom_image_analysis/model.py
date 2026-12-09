"""A tiny UNet for segmenting the synthetic shapes.

Two downsampling levels, base width 8 channels, about 30k parameters.
It runs on CPU in milliseconds on 64x64 images. It is a demo model
trained on synthetic geometric shapes only — it segments circles and
rectangles in made-up images and nothing else.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _double_conv(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
    )


class TinyUNet(nn.Module):
    """Small UNet: 1 input channel -> 1 output channel (logits)."""

    def __init__(self, base_channels: int = 8) -> None:
        super().__init__()
        b = base_channels
        self.enc1 = _double_conv(1, b)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = _double_conv(b, b * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.bottleneck = _double_conv(b * 2, b * 4)
        self.up2 = nn.ConvTranspose2d(b * 4, b * 2, kernel_size=2, stride=2)
        self.dec2 = _double_conv(b * 4, b * 2)
        self.up1 = nn.ConvTranspose2d(b * 2, b, kernel_size=2, stride=2)
        self.dec1 = _double_conv(b * 2, b)
        self.out = nn.Conv2d(b, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        bottleneck = self.bottleneck(self.pool2(e2))
        d2 = self.dec2(torch.cat([self.up2(bottleneck), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
