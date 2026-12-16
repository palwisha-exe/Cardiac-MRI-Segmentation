"""Configurable compact 2D U-Net for four-class cardiac MRI segmentation."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _group_count(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class UNet2D(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = 4, base_channels: int = 16, depth: int = 4):
        super().__init__()
        if in_channels < 1 or num_classes < 2 or base_channels < 4 or depth < 1:
            raise ValueError("Require in_channels>=1, num_classes>=2, base_channels>=4 and depth>=1")
        self.in_channels, self.num_classes, self.base_channels, self.depth = in_channels, num_classes, base_channels, depth
        channels = [base_channels * (2**level) for level in range(depth + 1)]
        self.encoders = nn.ModuleList()
        previous = in_channels
        for channel in channels:
            self.encoders.append(ConvBlock(previous, channel))
            previous = channel
        self.pool = nn.MaxPool2d(2)
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for level in range(depth - 1, -1, -1):
            self.upconvs.append(nn.Conv2d(channels[level + 1], channels[level], kernel_size=1))
            self.decoders.append(ConvBlock(channels[level] * 2, channels[level]))
        self.head = nn.Conv2d(base_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(f"Expected BCHW input with {self.in_channels} channel(s), got {tuple(x.shape)}")
        skips = []
        for level, encoder in enumerate(self.encoders):
            x = encoder(x)
            if level < self.depth:
                skips.append(x)
                x = self.pool(x)
        for upconv, decoder, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = upconv(x)
            x = decoder(torch.cat((skip, x), dim=1))
        return self.head(x)
