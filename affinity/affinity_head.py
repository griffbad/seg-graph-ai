# -*- coding: utf-8 -*-
"""
AffinityHead: small conv head that predicts short-range affinities from FPN features.

Taps the fused FPN feature map (B, 256, H/4, W/4) that is already computed
inside Sam.forward() — no extra backbone passes needed.

Output shape: (B, n_dirs, H/4, W/4) logits, where:
  channel 0 = affinity in +X  (pixel → pixel+1 in X)
  channel 1 = affinity in +Y  (pixel → pixel+1 in Y)
  channel 2 = affinity in +Z  (current slice → next slice, same XY position)

Affinity = 1 means "same object", 0 means "different object / membrane".
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(channels)

    def forward(self, x):
        r = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)), inplace=True)))
        return F.relu(x + r, inplace=True)


class AffinityHead(nn.Module):
    def __init__(self, in_channels: int = 256, mid_channels: int = 128, n_dirs: int = 3):
        super().__init__()
        self.n_dirs = n_dirs
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )
        self.res1 = _ResBlock(mid_channels)
        self.res2 = _ResBlock(mid_channels)
        self.head = nn.Conv2d(mid_channels, n_dirs, 1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        nn.init.constant_(self.head.bias, 0)

    def forward(self, fpn_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            fpn_features: (B, 256, H/4, W/4) — fused FPN output from FPNFusionResidual
        Returns:
            (B, n_dirs, H/4, W/4) logits (no sigmoid — caller applies it or uses BCEWithLogits)
        """
        x = self.proj(fpn_features)
        x = self.res1(x)
        x = self.res2(x)
        return self.head(x)
