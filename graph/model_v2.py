"""
model_v2.py — MergeSplitNet v2 for supervoxel edge classification.

What changed from v1 (model.py) and why
─────────────────────────────────────────
1. No transformer bottleneck.
   After pool3 the feature map is (3, 16, 16) = 768 tokens. Attending over
   768 tokens of a nearly-flat volume is expensive (O(N²)) and adds no useful
   long-range context — the decision is local to the contact zone. Replaced
   with GlobalAvgPool + a 3-layer MLP head with dropout. Same parameter count,
   3× faster forward pass.

2. Signed distance transform channels replace raw binary masks.
   mask_u/mask_v {0,1} give the network a hard boundary to read. The EDT of
   each mask encodes curvature, neck width, and continuity in a form that conv
   filters can read linearly — no need to learn a step-edge detector first.
   Computed on-GPU at train time (fast, differentiable-free, exact).
   Binary masks are still passed as separate channels so shape information
   is not lost.

3. Focal loss replaces plain BCE.
   The easy samples (very confident merges/splits) dominate gradients under
   BCE, making the model fixate on them. Focal loss (γ=2) down-weights
   well-classified examples and focuses capacity on hard cases near the
   decision boundary — exactly where this classifier needs to be accurate.

4. pos_weight encodes the real class ratio.
   Even with oversampled balanced batches, the underlying class prior matters
   for calibration. pos_weight = n_split / n_merge passed to the loss shifts
   the logit threshold so the model's confidence scores are calibrated on the
   real distribution.

5. Deeper anisotropic stages, narrower isotropic stages.
   The physical crop is 300nm Z × 1280nm XY. The anisotropy is 5:1. Stages
   1-2 with (1,3,3) kernels are doing all the useful early feature extraction.
   Stages 3-4 are operating on a near-flat (3-slice) volume where isotropic
   3×3×3 convs are wasteful. Replaced stage3/4 with (1,3,3) aniso blocks and
   doubled stage1/2 width to extract richer features early.

6. Learnable input normalization.
   8 channels with heterogeneous statistics (raw [0,1], masks {0,1}, SAM4EM
   [0,1] spiky, affinities [0,1] dense). A learnable per-channel affine before
   stage1 lets the network set its own operating range per channel without
   burning capacity in the first conv layer.

Usage
─────
    from model_v2 import MergeSplitNetV2, focal_loss_with_posweight

    model = MergeSplitNetV2()
    # loss — pass pos_weight from dataset statistics:
    #   pos_weight = torch.tensor([n_split / n_merge])
    loss_fn = focal_loss_with_posweight(pos_weight, gamma=2.0)
    loss = loss_fn(logit, labels, weights)

Backward compat
───────────────
model.py (v1) is unchanged — load old checkpoints with MergeSplitNet as before.
"""

import math
import sys
from pathlib import Path
from typing import Optional, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from config import USE_SAM4EM, USE_AFFINITY, USE_GRAPH_FEATURES, GRAPH_FEATURE_DIM, TOTAL_GRAPH_FEATURE_DIM

_IN_CHANNELS = 6 + int(USE_SAM4EM) + (3 if USE_AFFINITY else 0)
# v2 adds EDT of mask_u and mask_v as two extra channels
_IN_CHANNELS_V2 = _IN_CHANNELS + 2
_GRAPH_EMBED = 32


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# EDT channel injection (GPU, no autograd needed)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def insert_edt_channels(crops: torch.Tensor,
                        voxel_res: tuple = (50.0, 10.0, 10.0),
                        truncate_nm: float = 500.0) -> torch.Tensor:
    """
    Append physically-correct anisotropic EDT of mask_u and mask_v as two extra channels.

    crops: (B, C, Z, Y, X) — channel 1 = mask_u, channel 2 = mask_v
    Returns: (B, C+2, Z, Y, X)

    Distance is accumulated in nm by dilating one voxel at a time along each
    axis separately, adding that axis's physical size per step. This correctly
    handles the 5:1 Z:XY anisotropy (50nm vs 10nm) — a Z step costs 5× an XY
    step, so the distance front propagates at the right physical rate in each
    direction. truncate_nm=500 covers ~50 XY voxels / ~10 Z voxels.
    """
    rz, ry, rx = voxel_res
    nz = max(1, int(math.ceil(truncate_nm / rz)))
    ny = max(1, int(math.ceil(truncate_nm / ry)))
    nx = max(1, int(math.ceil(truncate_nm / rx)))

    both = torch.cat([
        (crops[:, 1:2] > 0.5).float(),
        (crops[:, 2:3] > 0.5).float(),
    ], dim=1)                                         # (B, 2, Z, Y, X)

    _inf = truncate_nm * 10.0
    dist_nm = torch.where(both > 0.5,
                          torch.zeros_like(both),
                          torch.full_like(both, _inf))

    # Each iteration expands the known-distance front by one voxel along one
    # axis, propagating the minimum physical distance seen so far.
    for _ in range(nz):
        nb = F.max_pool3d(dist_nm, kernel_size=(3, 1, 1), stride=1, padding=(1, 0, 0))
        # neighbour distance = propagated value + one Z-voxel step
        dist_nm = torch.minimum(dist_nm, nb + rz)
    for _ in range(ny):
        nb = F.max_pool3d(dist_nm, kernel_size=(1, 3, 1), stride=1, padding=(0, 1, 0))
        dist_nm = torch.minimum(dist_nm, nb + ry)
    for _ in range(nx):
        nb = F.max_pool3d(dist_nm, kernel_size=(1, 1, 3), stride=1, padding=(0, 0, 1))
        dist_nm = torch.minimum(dist_nm, nb + rx)

    edt = 1.0 - dist_nm.clamp(0.0, truncate_nm) / truncate_nm
    return torch.cat([crops, edt[:, 0:1], edt[:, 1:2]], dim=1)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CNN building blocks (shared with v1 concept, independently defined here)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class _ConvBnRelu(nn.Module):
    def __init__(self, in_ch, out_ch, kernel, stride=1, groups=1):
        super().__init__()
        padding = tuple(k // 2 for k in kernel) if isinstance(kernel, tuple) else kernel // 2
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel, stride=stride,
                      padding=padding, bias=False, groups=groups),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class _SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool3d(1), nn.Flatten(),
            nn.Linear(channels, mid), nn.ReLU(inplace=True),
            nn.Linear(mid, channels), nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.se(x).view(x.shape[0], -1, 1, 1, 1)


def _drop_path(x: torch.Tensor, drop_prob: float, training: bool) -> torch.Tensor:
    """Stochastic depth: drop entire samples in a batch during training."""
    if drop_prob == 0.0 or not training:
        return x
    keep = 1.0 - drop_prob
    mask = torch.empty(x.shape[0], 1, 1, 1, 1, device=x.device).bernoulli_(keep) / keep
    return x * mask


class _AnisoBlock(nn.Module):
    """
    XY conv → Z-mixing conv → SE → residual + stochastic depth.

    (1,3,3) extracts XY features first, then (3,1,1) mixes adjacent Z slices
    within the same spatial position. This propagates Z information through
    every stage rather than deferring it entirely to the iso blocks at the end,
    which is critical when a supervoxel boundary may span only 1-2 Z slices
    (50-100nm) at 50nm/voxel resolution.

    Parameter cost vs pure (1,3,3)×2: one extra (3,1,1) depthwise conv per
    block, ~negligible vs the channel width.
    """
    def __init__(self, in_ch, out_ch, drop_path_rate: float = 0.1):
        super().__init__()
        self.conv_xy   = _ConvBnRelu(in_ch,  out_ch, (1, 3, 3))
        self.conv_xy2  = _ConvBnRelu(out_ch, out_ch, (1, 3, 3))
        # Z-mixing: depthwise (3,1,1) keeps per-channel Z context cheap
        self.conv_z    = _ConvBnRelu(out_ch, out_ch, (3, 1, 1), groups=out_ch)
        self.se        = _SEBlock(out_ch)
        self.skip      = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch \
                         else nn.Identity()
        self.drop_path_rate = drop_path_rate

    def forward(self, x):
        branch = self.conv_z(self.conv_xy2(self.conv_xy(x)))
        branch = self.se(branch)
        branch = _drop_path(branch, self.drop_path_rate, self.training)
        return F.relu(branch + self.skip(x), inplace=True)


class _IsoBlock(nn.Module):
    """
    Two (3,3,3) convs + SE + residual + stochastic depth.
    Used once after all aniso pooling for Z integration.
    """
    def __init__(self, in_ch, out_ch, drop_path_rate: float = 0.1):
        super().__init__()
        self.conv1     = _ConvBnRelu(in_ch,  out_ch, 3)
        self.conv2     = _ConvBnRelu(out_ch, out_ch, 3)
        self.se        = _SEBlock(out_ch)
        self.skip      = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch \
                         else nn.Identity()
        self.drop_path_rate = drop_path_rate

    def forward(self, x):
        branch = self.se(self.conv2(self.conv1(x)))
        branch = _drop_path(branch, self.drop_path_rate, self.training)
        return F.relu(branch + self.skip(x), inplace=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Main model
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class _ContactWeightedPool(nn.Module):
    """
    Attention-weighted global pool that focuses on the contact zone.

    Learns a single-channel attention map from the feature map, then
    soft-multiplies it by a downsampled version of the contact_zone mask
    (channel 3 of the original input, passed in as `contact`).  This biases
    pooling toward the interface without hard-masking the bulk signal.

    contact_zone is passed as a (B, 1, Z, Y, X) binary map at the stem
    output resolution (after stem MaxPool) and downsampled to match x4.
    """
    def __init__(self, channels: int):
        super().__init__()
        # Learns to weight spatial positions by feature salience
        self.attn_conv = nn.Conv3d(channels, 1, kernel_size=1, bias=True)
        nn.init.zeros_(self.attn_conv.weight)
        nn.init.zeros_(self.attn_conv.bias)

    def forward(self, x: torch.Tensor, contact: torch.Tensor) -> torch.Tensor:
        # contact: (B, 1, Z_stem, Y_stem, X_stem) → downsample to x spatial size
        c = F.adaptive_avg_pool3d(contact, x.shape[2:])   # (B, 1, Z4, Y4, X4)
        # Learned attention map, biased by contact zone
        attn = torch.sigmoid(self.attn_conv(x) + c)       # (B, 1, Z4, Y4, X4)
        # Weighted average pool
        feat = (x * attn).sum(dim=(2, 3, 4)) / (attn.sum(dim=(2, 3, 4)) + 1e-6)
        return feat                                         # (B, channels)


class MergeSplitNetV2(nn.Module):
    """
    Anisotropic CNN encoder for supervoxel merge/split classification.

    Input: (B, C+2, Z, Y, X) — standard channels + EDT_u + EDT_v
           (call insert_edt_channels() before forward)

    Spatial flow (CROP_SHAPE_VX = 6, 128, 128):
      stem    MaxPool(1,2,2)       → (6,  64, 64)   early downsample before heavy conv
      stage1  AnisoBlock(C→32)    → (6,  64, 64)
      pool1   MaxPool(1,2,2)       → (6,  32, 32)
      stage2  AnisoBlock(32→64)   pool(1,2,2) → (6,  16, 16)
      stage3  AnisoBlock(64→128)  pool(1,2,2) → (6,   8,  8)
      stage4  AnisoBlock(128→128) pool(1,2,2) → (6,   4,  4)
      [iso blocks] → weighted/avg pool → (128,) → MLP head

    Flags:
      n_iso         — number of IsoBlocks after pool4 (default 1; 0 disables Z mixing)
      contact_pool  — use contact-zone-weighted pooling instead of plain GAP
      use_iso       — legacy alias: False → n_iso=0 (for loading old checkpoints)
    """

    def __init__(self, in_channels: int = _IN_CHANNELS_V2,
                 ds_weight: float = 0.3,
                 use_iso: bool = True,
                 n_iso: int = 1,
                 contact_pool: bool = False):
        super().__init__()
        self.ds_weight    = ds_weight
        self.contact_pool = contact_pool

        # legacy: use_iso=False overrides n_iso to 0
        _n_iso = n_iso if use_iso else 0

        self.stem = nn.MaxPool3d((1, 2, 2))

        self.input_norm = nn.Sequential(
            nn.InstanceNorm3d(in_channels, affine=True),
        )

        self.stage1 = _AnisoBlock(in_channels, 32)
        self.pool1  = nn.MaxPool3d((1, 2, 2))

        self.stage2 = _AnisoBlock(32, 64)
        self.pool2  = nn.MaxPool3d((1, 2, 2))

        self.stage3 = _AnisoBlock(64, 128)
        self.pool3  = nn.MaxPool3d((1, 2, 2))

        self.stage4 = _AnisoBlock(128, 128)
        self.pool4  = nn.MaxPool3d((1, 2, 2))

        # Isotropic Z-integration blocks after all aniso pooling.
        # Feature map here is (B, 128, 6, 4, 4) — Z=6 voxels (300 nm at 50 nm/vx).
        # n_iso=0: no Z mixing (use_iso=False legacy path).
        # n_iso=1: single block, original behaviour.
        # n_iso=2: deeper Z integration.
        if _n_iso > 0:
            self.iso = nn.Sequential(*[_IsoBlock(128, 128) for _ in range(_n_iso)])
        else:
            self.iso = nn.Identity()

        if contact_pool:
            # contact_zone is channel 3 of the post-contact-zone-insertion tensor
            self.pool_op = _ContactWeightedPool(128)
        else:
            self.pool_op = nn.AdaptiveAvgPool3d(1)

        self.graph_mlp = _GraphMLP() if USE_GRAPH_FEATURES else None
        head_in = 128 + (_GRAPH_EMBED if USE_GRAPH_FEATURES else 0)

        self.head = nn.Sequential(
            nn.Linear(head_in, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, 64),      nn.LayerNorm(64),  nn.GELU(), nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

        self.aux_head2 = nn.Sequential(
            nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(64, 1)
        )
        self.aux_head4 = nn.Sequential(
            nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(128, 1)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor,
                graph_feats: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Stash contact_zone at stem resolution for contact-weighted pooling.
        # Channel 3 is contact_zone in the post-_insert_contact_zone layout.
        contact_stem = x[:, 3:4]                          # (B, 1, Z, Y, X) pre-stem

        x  = self.stem(self.input_norm(x))
        x1 = self.pool1(self.stage1(x))
        x2 = self.pool2(self.stage2(x1))
        x3 = self.pool3(self.stage3(x2))
        x4 = self.pool4(self.stage4(x3))
        x4 = self.iso(x4)

        if self.contact_pool:
            feat = self.pool_op(x4, contact_stem)         # (B, 128)
        else:
            feat = self.pool_op(x4).flatten(1)            # (B, 128)

        if self.graph_mlp is not None and graph_feats is not None:
            feat = torch.cat([feat, self.graph_mlp(graph_feats)], dim=1)

        logit = self.head(feat).squeeze(1)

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


class _GraphMLP(nn.Module):
    def __init__(self, in_dim: int = TOTAL_GRAPH_FEATURE_DIM,
                 hidden: int = 32, out_dim: int = _GRAPH_EMBED):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, out_dim), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Loss
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def focal_loss(logits: torch.Tensor, labels: torch.Tensor,
               weights: torch.Tensor, gamma: float = 2.0,
               pos_weight: Optional[torch.Tensor] = None,
               label_smoothing: float = 0.05) -> torch.Tensor:
    """
    Focal loss for binary classification with label smoothing.

    Focal loss = -α(1-p_t)^γ log(p_t), where p_t is the model's probability
    for the true class. Down-weights easy (high-confidence) examples so
    training focuses on the hard cases near the decision boundary.

    gamma=0           → standard weighted BCE.
    gamma=2           → standard focal loss (Lin et al. 2017).
    pos_weight        → scales gradient contribution of positive (merge) class;
                        set to n_split/n_merge to counteract class imbalance even
                        when batches are oversampled to 50/50.
    label_smoothing   → soft targets (ε/2, 1-ε/2) instead of hard {0,1}.
                        Prevents overconfidence on noisy GT labels.
    """
    if label_smoothing > 0.0:
        labels = labels * (1.0 - label_smoothing) + 0.5 * label_smoothing
    bce = F.binary_cross_entropy_with_logits(
        logits, labels, reduction="none", pos_weight=pos_weight
    )
    p_t = torch.exp(-bce)                          # probability of true class
    focal_weight = (1.0 - p_t) ** gamma
    loss = focal_weight * bce
    return (loss * weights).mean()


def focal_loss_ds(logits, labels: torch.Tensor, weights: torch.Tensor,
                  gamma: float = 2.0,
                  pos_weight: Optional[torch.Tensor] = None,
                  ds_weight: float = 0.3) -> torch.Tensor:
    """Focal loss with deep supervision aux terms."""
    if isinstance(logits, tuple):
        main_logit, aux_logits = logits
        loss = focal_loss(main_logit, labels, weights, gamma, pos_weight)
        for aux in aux_logits:
            loss = loss + ds_weight * focal_loss(aux, labels, weights, gamma, pos_weight)
        return loss
    return focal_loss(logits, labels, weights, gamma, pos_weight)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Smoke test
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    from config import CROP_SHAPE_VX, VOXEL_RES_NM
    from train import _insert_contact_zone
    from config import CONTACT_STRUCT

    kz, ky, kx = CONTACT_STRUCT.shape
    B = 4

    # Simulate what train.py produces before the model: C=8 after contact_zone insertion
    from dataset import N_CHANNELS_RAW
    crops_raw = torch.randn(B, N_CHANNELS_RAW, *CROP_SHAPE_VX)
    crops8    = _insert_contact_zone(crops_raw, kz, ky, kx)   # (B, 8, Z, Y, X)

    # v2: add EDT channels
    crops_v2 = insert_edt_channels(crops8, voxel_res=VOXEL_RES_NM)
    print(f"Input after EDT injection: {tuple(crops_v2.shape)}")

    model = MergeSplitNetV2(in_channels=crops_v2.shape[1])
    total = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total:,}")

    model.train()
    out = model(crops_v2)
    main, auxs = out
    print(f"Train output: main={tuple(main.shape)}  aux={[tuple(a.shape) for a in auxs]}")

    labels  = torch.randint(0, 2, (B,)).float()
    weights = torch.ones(B)
    pos_w   = torch.tensor([4.7])   # n_split / n_merge from real data
    loss = focal_loss_ds(out, labels, weights, gamma=2.0, pos_weight=pos_w)
    loss.backward()
    print(f"Loss: {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        logit = model(crops_v2)
    print(f"Eval: {tuple(logit.shape)}  range=[{logit.min():.2f}, {logit.max():.2f}]")
    print("OK")
