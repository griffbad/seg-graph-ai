"""
model.py — anisotropic 3D CNN + transformer bottleneck for supervoxel
merge/split classification. Identical to v5 except channel count.

Architecture
────────────
Input: (B, C, Z, Y, X)   default crop (13, 128, 128) for v6
  C=4 base: raw EM + mask_u + mask_v + contact_zone
  + 1 SAM4EM channel  (USE_SAM4EM=True)
  + 3 affinity channels (USE_AFFINITY=True)

  stage1  AnisoBlock(C→16)   (1,3,3) kernels + SE + spatial attn  MaxPool(1,2,2)
  stage2  AnisoBlock(16→32)  (1,3,3) kernels + SE + spatial attn  MaxPool(1,2,2)
  stage3  IsoBlock(32→64)    (3,3,3) kernels + SE + spatial attn  MaxPool(2,2,2)
  stage4  IsoBlock(64→128)   (3,3,3) kernels + SE + spatial attn
     ↓
  TransformerBottleneck  — flatten spatial → tokens, N×MHSA+FFN, CLS token
     ↓
  head: Linear(128→1) → scalar logit

With (13, 128, 128) input:
  After pool1: (13, 64, 64)
  After pool2: (13, 32, 32)
  After pool3: ( 6, 16, 16)   → 1536 spatial tokens in transformer
  Stage4 output: same

Deep supervision: auxiliary logit from stage2 and stage4 during training.
"""

import math
import sys
from pathlib import Path
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from config import USE_SAM4EM, USE_AFFINITY, USE_GRAPH_FEATURES, GRAPH_FEATURE_DIM, TOTAL_GRAPH_FEATURE_DIM

_IN_CHANNELS   = 6 + int(USE_SAM4EM) + (3 if USE_AFFINITY else 0)
_GRAPH_EMBED   = 32   # output dim of GraphFeatureMLP
_HEAD_IN       = 128 + (_GRAPH_EMBED if USE_GRAPH_FEATURES else 0)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CNN building blocks
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class ConvBnRelu(nn.Module):
    def __init__(self, in_ch, out_ch, kernel, stride=1, padding=None):
        super().__init__()
        if padding is None:
            padding = tuple(k // 2 for k in kernel) if not isinstance(kernel, int) \
                      else kernel // 2
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel, stride=stride, padding=padding, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(channels, max(channels // reduction, 4)),
            nn.ReLU(inplace=True),
            nn.Linear(max(channels // reduction, 4), channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.se(x).view(x.shape[0], -1, 1, 1, 1)


class SpatialAttention3d(nn.Module):
    def __init__(self, aniso: bool = False):
        super().__init__()
        # aniso=True  (stages 1-2, Z unchanged): (1,7,7) — no Z mixing, large XY field
        # aniso=False (stages 3-4, Z=6→3):       (3,7,7) — Z kernel matches actual data depth;
        #   a full (7,7,7) kernel would be wider in Z than the feature map after pool3
        kernel  = (1, 7, 7) if aniso else (3, 7, 7)
        padding = (0, 3, 3) if aniso else (1, 3, 3)
        self.conv = nn.Conv3d(2, 1, kernel_size=kernel, padding=padding, bias=False)

    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        mx  = x.max(dim=1,  keepdim=True).values
        return x * torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class AnisoBlock(nn.Module):
    """Two (1,3,3) convs + SE + spatial attention + residual skip."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1   = ConvBnRelu(in_ch,  out_ch, kernel=(1, 3, 3))
        self.conv2   = ConvBnRelu(out_ch, out_ch, kernel=(1, 3, 3))
        self.se      = SEBlock(out_ch)
        self.spatial = SpatialAttention3d(aniso=True)
        self.skip    = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch \
                       else nn.Identity()

    def forward(self, x):
        out = self.spatial(self.se(self.conv2(self.conv1(x))))
        return F.relu(out + self.skip(x), inplace=True)


class IsoBlock(nn.Module):
    """Two (3,3,3) convs + SE + spatial attention + residual skip."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1   = ConvBnRelu(in_ch,  out_ch, kernel=3)
        self.conv2   = ConvBnRelu(out_ch, out_ch, kernel=3)
        self.se      = SEBlock(out_ch)
        self.spatial = SpatialAttention3d(aniso=False)
        self.skip    = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch \
                       else nn.Identity()

    def forward(self, x):
        out = self.spatial(self.se(self.conv2(self.conv1(x))))
        return F.relu(out + self.skip(x), inplace=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Transformer bottleneck
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TransformerBottleneck(nn.Module):
    """
    Flattens (B, C, D, H, W) → token sequence, prepends CLS, runs MHSA+FFN,
    returns the CLS token as a global feature vector (B, C).
    """

    def __init__(self, channels: int, n_heads: int = 8, n_layers: int = 2,
                 ffn_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, channels))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.dropout = nn.Dropout(dropout)
        self._channels = channels
        self.register_buffer("_pos_cache", torch.zeros(0, channels), persistent=False)

        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "norm1": nn.LayerNorm(channels),
                "attn":  nn.MultiheadAttention(channels, n_heads,
                                               dropout=dropout, batch_first=True),
                "norm2": nn.LayerNorm(channels),
                "ffn":   nn.Sequential(
                    nn.Linear(channels, channels * ffn_mult),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(channels * ffn_mult, channels),
                    nn.Dropout(dropout),
                ),
            })
            for _ in range(n_layers)
        ])
        self.norm_out = nn.LayerNorm(channels)

    @staticmethod
    def _sinpos(seq_len: int, dim: int, device) -> torch.Tensor:
        pos = torch.arange(seq_len, device=device).unsqueeze(1).float()
        i   = torch.arange(0, dim, 2, device=device).float()
        div = torch.exp(i * (-math.log(10000.0) / dim))
        pe  = torch.zeros(seq_len, dim, device=device)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, *spatial = x.shape
        tokens = x.flatten(2).permute(0, 2, 1)          # (B, N, C)
        seq_len = tokens.shape[1]
        if self._pos_cache.shape[0] != seq_len:
            self._pos_cache = self._sinpos(seq_len, self._channels, x.device)
        tokens = tokens + self._pos_cache
        tokens = self.dropout(tokens)

        cls    = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)

        for layer in self.layers:
            t2 = layer["norm1"](tokens)
            t2, _ = layer["attn"](t2, t2, t2)
            tokens = tokens + t2
            tokens = tokens + layer["ffn"](layer["norm2"](tokens))

        return self.norm_out(tokens[:, 0])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Optional graph-feature MLP side-branch
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class GraphFeatureMLP(nn.Module):
    """
    Small MLP that encodes scalar graph features (degree, size asymmetry,
    merge score) into a fixed-length embedding that is concatenated with the
    CNN's CLS token before the classification head.

    Disabled entirely when USE_GRAPH_FEATURES=False — no parameters added.
    """

    def __init__(self, in_dim: int = TOTAL_GRAPH_FEATURE_DIM,
                 hidden: int = 32, out_dim: int = _GRAPH_EMBED):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Main model
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class MergeSplitNet(nn.Module):
    """
    CNN encoder + transformer bottleneck for binary merge/split classification.

    in_channels: default derived from config (4 base + optional channels)
    ds_weight:   weight for deep-supervision auxiliary losses
    """

    def __init__(self, in_channels: int = _IN_CHANNELS,
                 n_heads: int = 8, n_layers: int = 2,
                 ds_weight: float = 0.3):
        super().__init__()
        self.ds_weight = ds_weight

        self.stage1 = AnisoBlock(in_channels, 16)
        self.pool1  = nn.MaxPool3d(kernel_size=(1, 2, 2))

        self.stage2 = AnisoBlock(16, 32)
        self.pool2  = nn.MaxPool3d(kernel_size=(1, 2, 2))

        self.stage3 = IsoBlock(32, 64)
        self.pool3  = nn.MaxPool3d(kernel_size=2)

        self.stage4 = IsoBlock(64, 128)

        self.transformer = TransformerBottleneck(
            channels=128, n_heads=n_heads, n_layers=n_layers,
        )

        self.graph_mlp = GraphFeatureMLP() if USE_GRAPH_FEATURES else None
        self.head      = nn.Linear(_HEAD_IN, 1)

        self.aux_head2 = nn.Sequential(
            nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(32, 1)
        )
        self.aux_head4 = nn.Sequential(
            nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(128, 1)
        )

    def forward(self, x: torch.Tensor,
                graph_feats: Optional[torch.Tensor] = None) -> torch.Tensor:
        x1 = self.pool1(self.stage1(x))
        x2 = self.pool2(self.stage2(x1))
        x3 = self.pool3(self.stage3(x2))
        x4 = self.stage4(x3)

        cls = self.transformer(x4)

        if self.graph_mlp is not None and graph_feats is not None:
            cls = torch.cat([cls, self.graph_mlp(graph_feats)], dim=1)

        logit = self.head(cls).squeeze(1)

        if self.training and self.ds_weight > 0:
            aux2 = self.aux_head2(x2).squeeze(1)
            aux4 = self.aux_head4(x4).squeeze(1)
            return logit, [aux2, aux4]

        return logit

    def predict_proba(self, x: torch.Tensor,
                      graph_feats: Optional[torch.Tensor] = None) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            return torch.sigmoid(self.forward(x, graph_feats))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Loss
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def weighted_bce_loss(logits, labels, weights):
    loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    return (loss * weights).mean()


def weighted_bce_loss_ds(logits, labels, weights, ds_weight=0.3):
    if isinstance(logits, tuple):
        main_logit, aux_logits = logits
        loss = weighted_bce_loss(main_logit, labels, weights)
        for aux in aux_logits:
            loss = loss + ds_weight * weighted_bce_loss(aux, labels, weights)
        return loss
    return weighted_bce_loss(logits, labels, weights)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Smoke test
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    from config import CROP_SHAPE_VX

    model = MergeSplitNet()
    total = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total:,}  (in_channels={_IN_CHANNELS}  "
          f"USE_GRAPH_FEATURES={USE_GRAPH_FEATURES}  head_in={_HEAD_IN})")
    print(f"CROP_SHAPE_VX={CROP_SHAPE_VX}")

    x = torch.randn(2, _IN_CHANNELS, *CROP_SHAPE_VX)
    gf = torch.randn(2, TOTAL_GRAPH_FEATURE_DIM) if USE_GRAPH_FEATURES else None
    print(f"Input crop: {tuple(x.shape)}  graph_feats: {tuple(gf.shape) if gf is not None else None}")

    model.train()
    out = model(x, gf)
    main, auxs = out
    print(f"Train: main={tuple(main.shape)}  aux={[tuple(a.shape) for a in auxs]}")

    labels  = torch.randint(0, 2, (2,)).float()
    weights = torch.ones(2)
    loss = weighted_bce_loss_ds(out, labels, weights, ds_weight=model.ds_weight)
    print(f"Loss: {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        logit = model(x, gf)
    print(f"Eval: {tuple(logit.shape)}  range=[{logit.min():.2f}, {logit.max():.2f}]")
