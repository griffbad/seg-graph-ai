"""
train.py — training pipeline for MergeSplitNet.

Base channel layout: raw, mask_u, mask_v, contact_zone, raw_sv, raw_contact.
Optional extra channels: sam4em, aff_x/y/z, aff_contact_x/y/z, sam_contact.
See README for full flag reference.

Usage:
    python train.py --model v2 --n-iters 50000 --device cuda:0
    python train.py --model v2 --no-sam4em --no-affinity --device cuda:1
    python train.py --checkpoint runs/best.pt --resume --n-iters 100000
"""

import sys
import argparse
import time
import csv
import random
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

sys.path.insert(0, str(Path(__file__).parent))
from config import OUTPUT_DIR, USE_SAM4EM, USE_AFFINITY, USE_GRAPH_FEATURES
from dataset import EdgeCropDataset, ChunkBufferedDataset, sort_by_chunk, N_CHANNELS, CHANNEL_NAMES
from augment import augment_crop
from model import MergeSplitNet, weighted_bce_loss, weighted_bce_loss_ds
from model_v2 import (MergeSplitNetV2, focal_loss_ds, insert_edt_channels,
                      _IN_CHANNELS_V2)

try:
    from torch.utils.tensorboard import SummaryWriter as _SummaryWriter
except ImportError:
    _SummaryWriter = None


def _worker_init(worker_id):
    pass   # zarr volumes opened lazily per worker


def _insert_contact_zone(crops: torch.Tensor, kz: int, ky: int, kx: int,
                         aff_contact: bool = False,
                         sam_contact: bool = False) -> torch.Tensor:
    """
    Compute contact_zone, raw_sv, raw_contact on GPU and insert after channel 2.
    Optionally appends masked variants at the end:
      aff_contact=True: aff_contact_x/y/z (last 3 aff channels * contact_zone)
      sam_contact=True: sam_contact (sam4em channel * contact_zone)

    Input layout:  [raw, mask_u, mask_v, (sam4em)?, (aff_x, aff_y, aff_z)?]
    Output layout: [raw, mask_u, mask_v, contact_zone, raw_sv, raw_contact,
                    (sam4em)?, (aff_x, aff_y, aff_z)?,
                    (aff_contact_x/y/z)?, (sam_contact)?]
    """
    import torch.nn.functional as F
    raw  = crops[:, 0:1]
    both = crops[:, 1:3]
    pad  = (kz // 2, ky // 2, kx // 2)
    d    = F.max_pool3d(both, (kz, ky, kx), stride=1, padding=pad)
    contact  = ((d[:, 0:1] > 0.5) & (d[:, 1:2] > 0.5)).float()
    sv_union = ((both[:, 0:1] > 0.5) | (both[:, 1:2] > 0.5)).float()
    raw_sv      = raw * sv_union
    raw_contact = raw * contact
    out = torch.cat([crops[:, :3], contact, raw_sv, raw_contact, crops[:, 3:]], dim=1)
    # out layout: [raw, mask_u, mask_v, contact_zone, raw_sv, raw_contact, (sam4em)?, (aff x3)?]
    if aff_contact and out.shape[1] >= 9:
        aff = out[:, -3:]                       # last 3 = aff_x, aff_y, aff_z
        out = torch.cat([out, aff * contact], dim=1)
    if sam_contact and out.shape[1] >= 7:
        sam = out[:, 6:7]                       # channel 6 = sam4em
        out = torch.cat([out, sam * contact], dim=1)
    return out


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# TensorBoard helpers
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _confusion_matrix_image(tp, fp, tn, fn):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import io
    from PIL import Image

    mat = np.array([[tn, fp], [fn, tp]], dtype=np.float32)
    fig, ax = plt.subplots(figsize=(3, 3))
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred Split", "Pred Merge"])
    ax.set_yticklabels(["True Split", "True Merge"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{int(mat[i,j])}", ha="center", va="center",
                    color="white" if mat[i,j] > mat.max() * 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=80)
    plt.close(fig)
    buf.seek(0)
    img = np.array(Image.open(buf)).astype(np.float32) / 255.0
    return torch.from_numpy(img[..., :3]).permute(2, 0, 1)


def _log_crop_images(writer, crops, labels, preds, step, n=8):
    """
    Log mid-Z slices for the first n crops.
    Row = sample (GT label + confidence), Column = channel.
    mask_u, mask_v, contact_zone shown in 'hot' colourmap; raw in grey;
    probability maps (sam4em, aff) in RdYlGn.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    import io
    from PIL import Image

    crops  = crops[:n].cpu().float()
    labels = labels[:n].cpu().float()
    preds  = preds[:n].cpu().float()

    n_actual = crops.shape[0]
    n_ch     = crops.shape[1]
    mid_z    = crops.shape[2] // 2
    rdylgn   = cm.get_cmap("RdYlGn")

    fig, axes = plt.subplots(n_actual, n_ch,
                             figsize=(2.2 * n_ch, 2.2 * n_actual),
                             squeeze=False)

    for row in range(n_actual):
        gt   = int(labels[row].item())
        conf = preds[row].item()
        gt_str    = "MERGE" if gt == 1 else "SPLIT"
        pred_str  = f"p={conf:.2f}"
        correct   = (conf > 0.5) == (gt == 1)
        row_color = "green" if correct else "red"

        for col in range(n_ch):
            ax      = axes[row][col]
            sl      = crops[row, col, mid_z].numpy()
            import dataset as _ds_rt2
            ch_name = _ds_rt2.CHANNEL_NAMES[col] if col < len(_ds_rt2.CHANNEL_NAMES) else f"ch{col}"

            if ch_name in ("raw", "raw_sv", "raw_contact"):
                ax.imshow(sl, cmap="gray", vmin=0, vmax=1)
            elif ch_name in ("mask_u", "mask_v", "contact_zone"):
                ax.imshow(sl, cmap="hot", vmin=0, vmax=1)
            else:
                ax.imshow(rdylgn(sl))

            if col == 0:
                ax.set_ylabel(f"{gt_str} {pred_str}", color=row_color, fontsize=7)
            if row == 0:
                ax.set_title(ch_name, fontsize=7)
            ax.axis("off")

    fig.tight_layout(pad=0.3)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=80)
    plt.close(fig)
    buf.seek(0)
    img = np.array(Image.open(buf)).astype(np.float32) / 255.0
    writer.add_image("val/crops", torch.from_numpy(img[..., :3]).permute(2, 0, 1), step)


def _log_alignment_images(writer, crops, labels, step, n=8):
    """
    Log RGB overlay images to verify spatial alignment between raw EM and masks.

    Each row is one sample (labelled MERGE/SPLIT).  Columns:
      0  raw grey                    — the EM image as-is
      1  raw + mask_u (red)          — does the red blob sit on a supervoxel?
      2  raw + mask_v (blue)         — same for the other supervoxel
      3  raw + contact_zone (green)  — does green land at the interface?
      4  composite overlay           — all three masks on raw simultaneously

    Shows every Z-slice as a filmstrip within each column so you can see
    whether the mask tracks the cell through depth, not just at mid-Z.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import io
    from PIL import Image

    crops  = crops[:n].cpu().float().numpy()   # (n, C, Z, Y, X)
    labels = labels[:n].cpu().float().numpy()

    n_actual = min(n, crops.shape[0])
    nz       = crops.shape[2]
    n_cols   = 5          # raw | +u | +v | +contact | composite
    n_rows   = n_actual * nz   # one strip of Z-slices per sample

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(2.5 * n_cols, 1.6 * n_rows),
        squeeze=False,
    )

    for si in range(n_actual):
        raw     = crops[si, 0]              # (Z, Y, X)
        mask_u  = crops[si, 1]
        mask_v  = crops[si, 2]
        contact = crops[si, 3]
        gt_str  = "MERGE" if labels[si] == 1 else "SPLIT"

        for zi in range(nz):
            row_idx = si * nz + zi
            r = raw[zi]

            def _rgb(grey, r_mask=None, g_mask=None, b_mask=None, alpha=0.55):
                """Blend binary masks onto a greyscale slice as RGB."""
                rgb = np.stack([r, r, r], axis=-1)
                if r_mask is not None:
                    rgb[..., 0] = np.clip(r + alpha * r_mask, 0, 1)
                    rgb[..., 1] = np.clip(r - alpha * r_mask * 0.5, 0, 1)
                    rgb[..., 2] = np.clip(r - alpha * r_mask * 0.5, 0, 1)
                if b_mask is not None:
                    rgb[..., 2] = np.clip(rgb[..., 2] + alpha * b_mask, 0, 1)
                    rgb[..., 0] = np.clip(rgb[..., 0] - alpha * b_mask * 0.5, 0, 1)
                    rgb[..., 1] = np.clip(rgb[..., 1] - alpha * b_mask * 0.5, 0, 1)
                if g_mask is not None:
                    rgb[..., 1] = np.clip(rgb[..., 1] + alpha * g_mask, 0, 1)
                    rgb[..., 0] = np.clip(rgb[..., 0] - alpha * g_mask * 0.3, 0, 1)
                    rgb[..., 2] = np.clip(rgb[..., 2] - alpha * g_mask * 0.3, 0, 1)
                return np.clip(rgb, 0, 1)

            imgs = [
                np.stack([r, r, r], axis=-1),           # raw
                _rgb(r, r_mask=mask_u[zi]),              # + u (red)
                _rgb(r, b_mask=mask_v[zi]),              # + v (blue)
                _rgb(r, g_mask=contact[zi]),             # + contact (green)
                _rgb(r, r_mask=mask_u[zi],               # composite
                        b_mask=mask_v[zi],
                        g_mask=contact[zi]),
            ]
            titles = ["raw", "+u (red)", "+v (blue)", "+contact (grn)", "composite"]

            for col, (im, title) in enumerate(zip(imgs, titles)):
                ax = axes[row_idx][col]
                ax.imshow(im, interpolation="nearest")
                ax.axis("off")
                if zi == 0 and col == 0:
                    ax.set_ylabel(f"{gt_str}\nz=0", fontsize=6, color="white",
                                  labelpad=2)
                    ax.yaxis.label.set_backgroundcolor("black")
                elif col == 0:
                    ax.set_ylabel(f"z={zi}", fontsize=5, color="gray", labelpad=1)
                if row_idx == 0:
                    ax.set_title(title, fontsize=7)

    fig.tight_layout(pad=0.2)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=72)
    plt.close(fig)
    buf.seek(0)
    img = np.array(Image.open(buf)).astype(np.float32) / 255.0
    writer.add_image("train/alignment", torch.from_numpy(img[..., :3]).permute(2, 0, 1), step)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Augmentation wrapper
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class EdgeAugment:
    def __call__(self, crop: torch.Tensor) -> torch.Tensor:
        arr = augment_crop(crop.numpy())
        return torch.from_numpy(arr)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Train / val loop
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def run_epoch(model, loader, device, optimizer=None, max_batches=None,
              model_version="v1", pos_weight=None):
    training = optimizer is not None
    model.train(training)

    from config import CONTACT_STRUCT as _CS, USE_AFF_CONTACT as _aff_contact, USE_SAM_CONTACT as _sam_contact
    _cz, _cy, _cx = _CS.shape

    total_loss = 0.0
    n_correct  = 0
    n_total    = 0
    tp = fp = tn = fn = 0

    amp_enabled = device.type == "cuda"
    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for n_batch, batch in enumerate(loader):
            if max_batches is not None and n_batch >= max_batches:
                break
            crops, labels, weights = batch[0], batch[1], batch[2]
            gfeats = batch[3].to(device, non_blocking=True) if USE_GRAPH_FEATURES else None
            crops   = crops.to(device,  non_blocking=True)
            labels  = labels.to(device, non_blocking=True)
            weights = weights.to(device, non_blocking=True)
            crops = _insert_contact_zone(crops, _cz, _cy, _cx, aff_contact=_aff_contact, sam_contact=_sam_contact)
            if model_version == "v2":
                crops = insert_edt_channels(crops)

            with torch.autocast(device.type, enabled=amp_enabled):
                out  = model(crops, gfeats)
                if model_version == "v2":
                    loss = focal_loss_ds(out, labels, weights, gamma=2.0,
                                         pos_weight=pos_weight,
                                         ds_weight=model.ds_weight)
                else:
                    loss = weighted_bce_loss_ds(out, labels, weights,
                                                ds_weight=model.ds_weight)

            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            logits = out[0] if isinstance(out, tuple) else out
            total_loss += loss.item() * len(labels)
            preds = (torch.sigmoid(logits.float()) > 0.5).float()
            n_correct += (preds == labels).sum().item()
            n_total   += len(labels)

            tp += ((preds == 1) & (labels == 1)).sum().item()
            fp += ((preds == 1) & (labels == 0)).sum().item()
            tn += ((preds == 0) & (labels == 0)).sum().item()
            fn += ((preds == 0) & (labels == 1)).sum().item()

    precision = tp / max(tp + fp, 1)
    recall    = tp / max(tp + fn, 1)
    f1        = 2 * precision * recall / max(precision + recall, 1e-9)

    return {
        "loss":      total_loss / max(n_total, 1),
        "acc":       n_correct  / max(n_total, 1),
        "precision": precision,
        "recall":    recall,
        "f1":        f1,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Main
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def train(
    n_iters:       int   = 10_000,
    val_every:     int   = 500,
    log_every:     int   = 10,
    val_batches:   int   = 64,
    batch_size:    int   = 16,
    grad_accum:    int   = 1,
    lr:            float = 3e-4,
    val_frac:      float = 0.15,
    num_workers:   int   = 8,
    prefetch_factor: int = 4,
    seed:          int   = 42,
    checkpoint:    str   = None,
    resume:        bool  = False,
    device:        str   = None,
    model_version: str   = "v1",   # "v1" = MergeSplitNet, "v2" = MergeSplitNetV2
    use_compile:   bool  = True,
    merge_ratio:   float = 1.0,    # merges per split in each chunk group (1.0=50/50)
    pos_weight:    "float | None" = None,   # BCE/focal pos_weight; None = 1.0 (balanced loader)
    # ── v2-specific architecture flags ────────────────────────────────────────
    sym_swap:      bool  = True,   # swap u↔v channels during training (symmetry aug)
    n_iso:         int   = 1,      # number of isotropic Z-integration blocks (0=none)
    contact_pool:  bool  = False,  # contact-zone-weighted pooling instead of GAP
):
    if seed is not None:
        torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # Turing Tensor Cores (RTX 2080 Ti / SM 7.5) run TF32 at ~3x matmul throughput
    # vs FP32, with precision well within tolerances for classification training.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True
    # cuDNN autotuner: fixed input shape (CROP_SHAPE_VX is constant) means the
    # first few batches pay to find the fastest conv algorithm, then it's cached.
    torch.backends.cudnn.benchmark = True

    _device = torch.device(device) if device else \
              torch.device("cuda" if torch.cuda.is_available() else "cpu")
    import config as _cfg_rt; import dataset as _ds_rt
    print(f"Device: {_device}  USE_SAM4EM={_cfg_rt.USE_SAM4EM}  USE_AFFINITY={_cfg_rt.USE_AFFINITY}  "
          f"USE_GRAPH_FEATURES={_cfg_rt.USE_GRAPH_FEATURES}")
    print(f"N_CHANNELS={_ds_rt.N_CHANNELS}  channels={_ds_rt.CHANNEL_NAMES}")

    from config import CONTACT_STRUCT, USE_AFF_CONTACT as _use_aff_contact, USE_SAM_CONTACT as _use_sam_contact
    _ck_z, _ck_y, _ck_x = CONTACT_STRUCT.shape   # kernel size for GPU dilation

    run_dir = OUTPUT_DIR / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run dir: {run_dir}")

    parquet_path        = OUTPUT_DIR / "edges_labeled.parquet"
    sorted_parquet_path = OUTPUT_DIR / "edges_labeled_sorted.parquet"

    labeled = pd.read_parquet(parquet_path)
    print(f"Labeled edges: {len(labeled):,}  "
          f"(merge={(labeled['label']==1).sum():,}  "
          f"split={(labeled['label']==0).sum():,})")

    sorted_stale = (
        not sorted_parquet_path.exists() or
        sorted_parquet_path.stat().st_mtime < parquet_path.stat().st_mtime
    )
    if sorted_stale:
        print("Sorting edges by zarr chunk (one-off, saving to disk)…", flush=True)
        labeled_sorted = sort_by_chunk(labeled)
        labeled_sorted.to_parquet(sorted_parquet_path, index=False)
        print(f"Saved sorted parquet → {sorted_parquet_path}")
    else:
        labeled_sorted = pd.read_parquet(sorted_parquet_path)

    # Val split: stratified by label, drawn from unsorted df so val indices are
    # random w.r.t. spatial position (avoids a spatially-biased val set).
    rng   = np.random.default_rng(seed)
    idx   = np.arange(len(labeled))
    m_idx = idx[labeled["label"].values == 1]
    s_idx = idx[labeled["label"].values == 0]
    rng.shuffle(m_idx); rng.shuffle(s_idx)

    n_val_m = max(1, int(len(m_idx) * val_frac))
    n_val_s = max(1, int(len(s_idx) * val_frac))
    val_idx_set = set(np.concatenate([m_idx[:n_val_m], s_idx[:n_val_s]]).tolist())

    # Train df: rows from sorted parquet whose original index is NOT in val set.
    # We need to match on (sv_u, sv_v) since sorted parquet lost original indices.
    val_df = labeled.iloc[list(val_idx_set)].reset_index(drop=True)

    val_df["_is_val"] = True
    # Drop duplicates on the key before merging so the result has the same length
    # as labeled_sorted even when identical (sv_u, sv_v) pairs appear more than once.
    val_keys = val_df[["sv_u", "sv_v", "_is_val"]].drop_duplicates(subset=["sv_u", "sv_v"])
    merged = labeled_sorted.merge(val_keys, on=["sv_u", "sv_v"], how="left")
    train_df = labeled_sorted[merged["_is_val"].isna()].reset_index(drop=True)
    val_df   = val_df.drop(columns=["_is_val"])
    # Sort val by chunk so ChunkBufferedDataset amortises zarr I/O the same way
    # as training — eliminates ~1024 random zarr reads per val pass.
    val_df_sorted = sort_by_chunk(val_df)
    print(f"Train: {len(train_df):,}  Val: {len(val_df):,}")

    aug      = EdgeAugment()
    # ChunkBufferedDataset amortises zarr I/O by reading a full chunk block into
    # RAM and serving all crops from it. Its __iter__ handles prefetch internally
    # via a background thread — DataLoader workers would just add GIL contention
    # and redundant zarr reads, so we use num_workers=0 for the train loader.
    print(f"merge_ratio={merge_ratio:.2f}  "
          f"(effective merges per split in each chunk group; 1.0=50/50)")
    train_ds = ChunkBufferedDataset(train_df, transform=aug, merge_ratio=merge_ratio)
    # No augmentation for val; ChunkBufferedDataset amortises zarr I/O the same
    # way as training — avoids 1024 independent random zarr reads per val pass.
    val_ds   = ChunkBufferedDataset(val_df_sorted, transform=None)

    _pin       = _device.type == "cuda"
    _n_workers = min(num_workers, 16)
    n_merge = (train_df["label"].values == 1).sum()
    n_split = (train_df["label"].values == 0).sum()
    if n_merge > 0 and n_split > 0 and n_merge != n_split:
        print(f"Chunk-buffered train set: merge={n_merge:,}  split={n_split:,}  "
              f"ratio={n_split/n_merge:.1f}:1  (balance handled inside dataset)")
    # num_workers=0: ChunkBufferedDataset.__iter__ prefetches in its own thread.
    # pin_memory on a num_workers=0 loader still pins the tensors on the main thread.
    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=False,    # ordering managed by ChunkBufferedDataset
                              num_workers=0,
                              pin_memory=_pin)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                              num_workers=0,
                              pin_memory=_pin)

    _pw = pos_weight if pos_weight is not None else 1.0
    _pos_weight = torch.tensor([_pw], dtype=torch.float32, device=_device)

    if model_version == "v2":
        import model_v2 as _m2_mod
        model = MergeSplitNetV2(
            in_channels=_m2_mod._IN_CHANNELS_V2,
            n_iso=n_iso, contact_pool=contact_pool,
        ).to(_device)
        print(f"  n_iso={n_iso}  contact_pool={contact_pool}  sym_swap={sym_swap}")
    else:
        import model as _m1_mod
        model = MergeSplitNet(in_channels=_m1_mod._IN_CHANNELS).to(_device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {model_version}  Parameters: {total_params:,}")
    if use_compile and _device.type == "cuda" and hasattr(torch, "compile"):
        model = torch.compile(model, mode="default")
        print("torch.compile enabled (default)")
    elif not use_compile:
        print("torch.compile disabled")

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=n_iters, eta_min=lr / 20)
    scaler    = torch.amp.GradScaler(_device.type, enabled=_device.type == "cuda")

    start_iter    = 0
    best_val_loss = float("inf")

    if checkpoint is not None:
        ckpt = torch.load(checkpoint, map_location=_device, weights_only=False)
        # Strip torch.compile prefix so weights load into an uncompiled model too
        sd = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
        # Remap old single iso block → new Sequential iso.0.* when n_iso >= 1
        # Old key: "iso.conv1.*"  New key: "iso.0.conv1.*"
        sd = {(k.replace("iso.", "iso.0.", 1) if k.startswith("iso.") and not k.startswith("iso.0.") else k): v
              for k, v in sd.items()}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        new_keys = [k for k in missing if any(k.startswith(p) for p in ("iso.1.", "pool_op."))]
        real_missing = [k for k in missing if k not in new_keys]
        if real_missing:
            raise RuntimeError(f"Unexpected missing keys: {real_missing}")
        if unexpected:
            raise RuntimeError(f"Unexpected keys in checkpoint: {unexpected}")
        if new_keys:
            print(f"  New keys initialised from scratch: {new_keys}")
        if resume:
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            if "scaler" in ckpt:
                scaler.load_state_dict(ckpt["scaler"])
            start_iter    = ckpt["iteration"] + 1
            best_val_loss = ckpt.get("best_val_loss", float("inf"))
            print(f"Resumed from iteration {start_iter}  best_val_loss={best_val_loss:.4f}")
        else:
            print(f"Loaded weights from {checkpoint}")

    log_path   = run_dir / "log.csv"
    log_fields = ["iteration", "train_loss", "train_acc",
                  "val_loss", "val_acc", "val_f1",
                  "val_precision", "val_recall", "lr", "elapsed_secs"]
    with open(log_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=log_fields).writeheader()

    writer = None
    if _SummaryWriter is not None:
        tb_dir = run_dir / "tensorboard"
        tb_dir.mkdir(exist_ok=True)
        writer = _SummaryWriter(str(tb_dir))
        print(f"TensorBoard: {tb_dir}")

    # matplotlib figure rendering is CPU-bound and slow (~200ms per call).
    # Submit renders to a background thread so the GPU isn't stalled waiting.
    _tb_pool = ThreadPoolExecutor(max_workers=1)

    print(f"\n{'Iter':>6}  {'TrainLoss':>10} {'TrainAcc':>9} {'ValLoss':>9} "
          f"{'ValAcc':>8} {'ValF1':>7} {'LR':>8}")
    print("─" * 72)

    train_iter      = iter(train_loader)
    val_iter        = iter(val_loader)
    running_loss    = 0.0
    running_correct = 0
    running_total   = 0
    t_window        = time.time()
    _align_logged   = False   # log alignment image once from the first train batch

    for iteration in range(start_iter, n_iters):
        model.train()
        optimizer.zero_grad()
        accum_total   = 0
        # Accumulate metrics on GPU; defer .item() until after optimizer step
        # to avoid a CUDA sync inside the inner loop.
        accum_loss_t    = torch.zeros(1, device=_device)
        accum_correct_t = torch.zeros(1, device=_device)

        for accum_step in range(grad_accum):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)

            crops, labels_b, weights_b = batch[0], batch[1], batch[2]
            gfeats_b = batch[3].to(_device, non_blocking=True) if USE_GRAPH_FEATURES else None
            crops     = crops.to(_device,    non_blocking=True)
            labels_b  = labels_b.to(_device, non_blocking=True)
            weights_b = weights_b.to(_device, non_blocking=True)
            crops     = _insert_contact_zone(crops, _ck_z, _ck_y, _ck_x, aff_contact=_use_aff_contact, sam_contact=_use_sam_contact)
            if model_version == "v2":
                crops = insert_edt_channels(crops)
                # Symmetry augmentation: the merge/split decision is invariant to
                # which supervoxel is called u vs v.  Randomly swap all u↔v channel
                # pairs (mask_u/mask_v at 1/2, EDT_u/EDT_v at -2/-1) so the model
                # cannot rely on consistent u/v ordering.
                # augment.py already swaps mask_u/mask_v in CPU space; this swap
                # handles the EDT channels added on-GPU after augmentation.
                if sym_swap:
                    swap = torch.rand(crops.shape[0], device=_device) < 0.5
                    if swap.any():
                        tmp = crops[swap, -2].clone()
                        crops[swap, -2] = crops[swap, -1]
                        crops[swap, -1] = tmp

            # Log alignment check once — render off the main thread to avoid
            # blocking the GPU during torch.compile warmup on iteration 0.
            if writer and not _align_logged:
                _crops_align = crops.cpu()
                _lbls_align  = labels_b.cpu()
                _step_align  = iteration + 1
                _tb_pool.submit(
                    lambda c=_crops_align, l=_lbls_align, s=_step_align:
                        _log_alignment_images(writer, c, l, s)
                )
                _align_logged = True

            with torch.autocast(_device.type, enabled=_device.type == "cuda"):
                out  = model(crops, gfeats_b)
                if model_version == "v2":
                    loss = focal_loss_ds(out, labels_b, weights_b, gamma=2.0,
                                         pos_weight=_pos_weight,
                                         ds_weight=model.ds_weight) / grad_accum
                else:
                    loss = weighted_bce_loss_ds(out, labels_b, weights_b,
                                                ds_weight=model.ds_weight) / grad_accum

            scaler.scale(loss).backward()

            with torch.no_grad():
                logits = out[0] if isinstance(out, tuple) else out
                preds  = (torch.sigmoid(logits.float()) > 0.5).float()
                accum_loss_t    += loss.detach() * grad_accum * len(labels_b)
                accum_correct_t += (preds == labels_b).sum()
                accum_total     += len(labels_b)

        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        # Single CUDA sync per optimizer step (not per accum micro-batch)
        running_loss    += accum_loss_t.item()
        running_correct += int(accum_correct_t.item())
        running_total   += accum_total

        if log_every and (iteration + 1) % log_every == 0:
            _loss = running_loss    / max(running_total, 1)
            _acc  = running_correct / max(running_total, 1)
            _lr   = scheduler.get_last_lr()[0]
            print(f"  iter {iteration+1:5d}  loss={_loss:.4f}  acc={_acc:.3f}"
                  f"  lr={_lr:.2e}  {time.time()-t_window:.0f}s", flush=True)
            if writer:
                writer.add_scalar("train/loss", _loss, iteration + 1)
                writer.add_scalar("train/acc",  _acc,  iteration + 1)
                writer.add_scalar("train/lr",   _lr,   iteration + 1)

        is_val_step = (iteration + 1) % val_every == 0 or iteration == n_iters - 1
        if not is_val_step:
            continue

        train_loss = running_loss    / max(running_total, 1)
        train_acc  = running_correct / max(running_total, 1)
        running_loss = running_correct = running_total = 0

        val_m      = run_epoch(model, val_loader, _device, optimizer=None,
                               max_batches=val_batches,
                               model_version=model_version,
                               pos_weight=_pos_weight)
        current_lr = scheduler.get_last_lr()[0]
        elapsed    = time.time() - t_window
        t_window   = time.time()

        print(f"{iteration+1:6d}  {train_loss:10.4f} {train_acc:9.3f} "
              f"{val_m['loss']:9.4f} {val_m['acc']:8.3f} {val_m['f1']:7.3f} "
              f"{current_lr:8.2e}  {elapsed:.0f}s")

        if writer:
            writer.add_scalar("val/loss",      val_m["loss"],      iteration + 1)
            writer.add_scalar("val/acc",       val_m["acc"],       iteration + 1)
            writer.add_scalar("val/f1",        val_m["f1"],        iteration + 1)
            writer.add_scalar("val/precision", val_m["precision"], iteration + 1)
            writer.add_scalar("val/recall",    val_m["recall"],    iteration + 1)
            # Render confusion matrix off the main thread to avoid stalling the GPU
            _step = iteration + 1
            _tb_pool.submit(
                lambda tp=val_m["tp"], fp=val_m["fp"], tn=val_m["tn"], fn=val_m["fn"], s=_step:
                    writer.add_image("val/confusion_matrix",
                                     _confusion_matrix_image(tp, fp, tn, fn), s)
            )
            model.eval()
            with torch.no_grad():
                try:
                    _batch = next(val_iter)
                except StopIteration:
                    val_iter = iter(val_loader)
                    _batch   = next(val_iter)
                _crops  = _batch[0].to(_device)
                _crops  = _insert_contact_zone(_crops, _ck_z, _ck_y, _ck_x, aff_contact=_use_aff_contact, sam_contact=_use_sam_contact)
                if model_version == "v2":
                    _crops = insert_edt_channels(_crops)
                _lbls   = _batch[1]
                _gfeats = _batch[3].to(_device) if USE_GRAPH_FEATURES else None
                with torch.autocast(_device.type, enabled=_device.type == "cuda"):
                    _logits = model(_crops, _gfeats)
                _logits = _logits[0] if isinstance(_logits, tuple) else _logits
                _probs  = torch.sigmoid(_logits.float()).cpu()
            # Render crop image grid off the main thread
            _crops_cpu = _crops.cpu()
            _tb_pool.submit(
                lambda c=_crops_cpu, l=_lbls, p=_probs, s=_step:
                    _log_crop_images(writer, c, l, p, s)
            )

        model.train()

        row = {
            "iteration":     iteration + 1,
            "train_loss":    round(train_loss,         6),
            "train_acc":     round(train_acc,          4),
            "val_loss":      round(val_m["loss"],      6),
            "val_acc":       round(val_m["acc"],       4),
            "val_f1":        round(val_m["f1"],        4),
            "val_precision": round(val_m["precision"], 4),
            "val_recall":    round(val_m["recall"],    4),
            "lr":            current_lr,
            "elapsed_secs":  round(elapsed, 1),
        }
        with open(log_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=log_fields).writerow(row)

        ckpt = {
            "iteration":     iteration,
            "model":         model.state_dict(),
            "optimizer":     optimizer.state_dict(),
            "scheduler":     scheduler.state_dict(),
            "scaler":        scaler.state_dict(),
            "best_val_loss": best_val_loss,
            "val_metrics":   val_m,
            "n_channels":    _ds_rt.N_CHANNELS,
            "channel_names": _ds_rt.CHANNEL_NAMES,
            "model_version": model_version,
            "n_iso":         n_iso,
            "contact_pool":  contact_pool,
        }
        torch.save(ckpt, run_dir / "last.pt")

        if val_m["loss"] < best_val_loss:
            best_val_loss = val_m["loss"]
            torch.save(ckpt, run_dir / "best.pt")
            print(f"         ↑ best val loss")

    print(f"\nDone. Best val loss: {best_val_loss:.4f}")
    print(f"Checkpoints: {run_dir}")
    _tb_pool.shutdown(wait=True)   # flush any pending image renders before closing
    if writer:
        writer.close()
    return run_dir


def _patch_channel_flags(
    no_sam4em: bool = False,
    no_affinity: bool = False,
    use_graph_features: bool = False,
    use_skeleton_features: bool = False,
    contact_dilation_nm: "int | None" = None,
    crop_nm: "tuple | None" = None,
    aff_contact: bool = False,
    sam_contact: bool = False,
):
    """
    Patch module-level channel/geometry flags before dataset and model are imported.

    USE_SAM4EM / USE_AFFINITY / USE_GRAPH_FEATURES / USE_SKELETON_FEATURES are
    constants derived at config import time.  Patching them here (and propagating
    into already-imported modules) lets the CLI override them without editing config.py.
    """
    import config as _cfg
    import dataset as _ds
    import model   as _m1
    import model_v2 as _m2
    import numpy as np

    if no_sam4em:
        _cfg.USE_SAM4EM = False
        for ds in _cfg.DATASTACKS:
            ds.sam4em_zarr_path = None
    if no_affinity:
        _cfg.USE_AFFINITY = False
        for ds in _cfg.DATASTACKS:
            ds.aff_zarr_path = None
    if aff_contact:
        _cfg.USE_AFF_CONTACT = True
    if sam_contact:
        _cfg.USE_SAM_CONTACT = True
    if use_graph_features:
        _cfg.USE_GRAPH_FEATURES = True
    if use_skeleton_features:
        _cfg.USE_SKELETON_FEATURES = True
        _cfg.TOTAL_GRAPH_FEATURE_DIM = _cfg.GRAPH_FEATURE_DIM + _cfg.SKELETON_FEATURE_DIM

    if contact_dilation_nm is not None:
        _cfg.CONTACT_DILATION_NM = contact_dilation_nm
        _dz  = max(1, int(np.round(contact_dilation_nm / _cfg.VOXEL_RES_NM[0])))
        _dxy = max(1, int(np.round(contact_dilation_nm / _cfg.VOXEL_RES_NM[1])))
        _sz, _sxy = 2 * _dz + 1, 2 * _dxy + 1
        struct = np.zeros((_sz, _sxy, _sxy), dtype=bool)
        for _iz in range(_sz):
            for _iy in range(_sxy):
                for _ix in range(_sxy):
                    if ((_iz-_dz)/_dz)**2 + ((_iy-_dxy)/_dxy)**2 + ((_ix-_dxy)/_dxy)**2 <= 1.0:
                        struct[_iz, _iy, _ix] = True
        _cfg.CONTACT_STRUCT = struct

    if crop_nm is not None:
        _cfg.PHYSICAL_CROP_NM = crop_nm
        _cfg.CROP_SHAPE_VX = tuple(
            int(np.round(p / r)) for p, r in zip(crop_nm, _cfg.VOXEL_RES_NM))

    # Propagate into already-imported modules
    for mod in (_ds, _m1, _m2):
        for attr in ("USE_SAM4EM", "USE_AFFINITY", "USE_AFF_CONTACT", "USE_SAM_CONTACT",
                     "USE_GRAPH_FEATURES", "USE_SKELETON_FEATURES", "CONTACT_STRUCT", "CROP_SHAPE_VX"):
            if hasattr(mod, attr):
                setattr(mod, attr, getattr(_cfg, attr))

    # Recompute N_CHANNELS / CHANNEL_NAMES / _IN_CHANNELS in dataset + models
    _aff_c = _cfg.USE_AFFINITY and _cfg.USE_AFF_CONTACT
    _sam_c = _cfg.USE_SAM4EM  and _cfg.USE_SAM_CONTACT
    _ds.N_CHANNELS     = (6 + int(_cfg.USE_SAM4EM) + (3 if _cfg.USE_AFFINITY else 0)
                          + (3 if _aff_c else 0) + (1 if _sam_c else 0))
    _ds.N_CHANNELS_RAW = 3 + int(_cfg.USE_SAM4EM) + (3 if _cfg.USE_AFFINITY else 0)
    _ds.CHANNEL_NAMES  = ["raw", "mask_u", "mask_v", "contact_zone", "raw_sv", "raw_contact"]
    if _cfg.USE_SAM4EM:
        _ds.CHANNEL_NAMES.append("sam4em")
    if _cfg.USE_AFFINITY:
        _ds.CHANNEL_NAMES += ["aff_x", "aff_y", "aff_z"]
    if _aff_c:
        _ds.CHANNEL_NAMES += ["aff_contact_x", "aff_contact_y", "aff_contact_z"]
    if _sam_c:
        _ds.CHANNEL_NAMES.append("sam_contact")

    _in = (6 + int(_cfg.USE_SAM4EM) + (3 if _cfg.USE_AFFINITY else 0)
           + (3 if _aff_c else 0) + (1 if _sam_c else 0))
    _m1._IN_CHANNELS    = _in
    _m2._IN_CHANNELS    = _in
    _m2._IN_CHANNELS_V2 = _in + 2   # v2 adds EDT_u, EDT_v


if __name__ == "__main__":
    import json as _json

    p = argparse.ArgumentParser()
    p.add_argument("--config",       type=str,   default=None,
                   help="JSON file with default flag values; CLI flags override it.")
    # ── training loop ─────────────────────────────────────────────────────────
    p.add_argument("--n-iters",      type=int,   default=None,
                   help="Total training iterations (default: 10000).")
    p.add_argument("--val-every",    type=int,   default=None,
                   help="Run validation every N iterations (default: 500).")
    p.add_argument("--val-batches",  type=int,   default=None,
                   help="Batches per validation pass (default: 64).")
    p.add_argument("--log-every",    type=int,   default=None,
                   help="Log training loss every N iterations (default: 10).")
    p.add_argument("--batch-size",   type=int,   default=None,
                   help="Batch size (default: 16).")
    p.add_argument("--grad-accum",   type=int,   default=None,
                   help="Gradient accumulation steps (default: 1).")
    p.add_argument("--lr",           type=float, default=None,
                   help="Peak learning rate; decays to lr/20 via CosineAnnealingLR (default: 3e-4).")
    p.add_argument("--val-frac",     type=float, default=None,
                   help="Fraction of data held out for validation (default: 0.15).")
    p.add_argument("--num-workers",  type=int,   default=None,
                   help="DataLoader worker processes (default: 8).")
    p.add_argument("--prefetch-factor", type=int, default=None,
                   help="Batches prefetched per worker (default: 4).")
    p.add_argument("--seed",         type=int,   default=None,
                   help="Random seed (default: 42).")
    p.add_argument("--device",       type=str,   default=None,
                   help="PyTorch device, e.g. cuda:0 (default: auto-detect).")
    p.add_argument("--merge-ratio",  type=float, default=None,
                   help="Merges per split in each chunk group (1.0=50/50)")
    p.add_argument("--pos-weight",   type=float, default=None,
                   help="BCE/focal pos_weight (default 1.0 with balanced loader; "
                        "set to n_split/n_merge ~4.7 to calibrate for real prior)")
    # ── checkpoint ────────────────────────────────────────────────────────────
    p.add_argument("--checkpoint",   type=str,   default=None,
                   help="Path to a .pt checkpoint to load weights from.")
    p.add_argument("--resume",       action="store_true", default=False,
                   help="Resume training state (optimizer, scheduler, iteration) from checkpoint.")
    # ── model architecture ────────────────────────────────────────────────────
    p.add_argument("--model",        type=str,   default=None,
                   choices=["v1", "v2"], help="v1=MergeSplitNet  v2=MergeSplitNetV2")
    p.add_argument("--no-compile",   action="store_true", default=False,
                   help="Disable torch.compile (faster startup, slower steady-state)")
    p.add_argument("--no-sym-swap",  action="store_true", default=False,
                   help="Disable u↔v symmetry augmentation (v2 only)")
    p.add_argument("--iso-blocks",   type=int,   default=None,
                   help="Isotropic Z-integration blocks in v2 (default 1; 0=none)")
    p.add_argument("--contact-pool", action="store_true", default=False,
                   help="Contact-zone-weighted pooling instead of GAP (v2 only)")
    # ── input channels ────────────────────────────────────────────────────────
    p.add_argument("--no-sam4em",    action="store_true", default=False,
                   help="Disable SAM4EM probability channel")
    p.add_argument("--no-affinity",  action="store_true", default=False,
                   help="Disable affinity channels (aff_x, aff_y, aff_z)")
    p.add_argument("--aff-contact",  action="store_true", default=False,
                   help="Append affinity channels masked to contact zone (aff_contact_x/y/z); requires affinity on")
    p.add_argument("--sam-contact",  action="store_true", default=False,
                   help="Append SAM4EM channel masked to contact zone (sam_contact); requires sam4em on")
    p.add_argument("--use-graph-features", action="store_true", default=False,
                   help="Enable scalar graph-feature MLP branch (degree, size, merge score)")
    p.add_argument("--use-skeleton-features", action="store_true", default=False,
                   help="Enable skeleton tangent features (requires edges_skeleton_feats.parquet)")
    # ── geometry ──────────────────────────────────────────────────────────────
    p.add_argument("--contact-dilation-nm", type=int, default=None,
                   help="Contact zone dilation radius in nm (default 50)")
    p.add_argument("--crop-nm",      type=int,   nargs=3, metavar=("Z", "Y", "X"),
                   default=None,
                   help="Crop size in nm, e.g. --crop-nm 300 1280 1280")
    args = p.parse_args()

    cfg = {
        "n_iters": 10_000, "val_every": 500, "val_batches": 64,
        "log_every": 10, "batch_size": 16, "grad_accum": 1,
        "lr": 3e-4, "val_frac": 0.15, "num_workers": 8, "prefetch_factor": 4,
        "seed": 42, "device": None, "checkpoint": None, "resume": False,
        "model_version": "v1", "use_compile": True, "merge_ratio": 1.0,
        "sym_swap": True, "n_iso": 1, "contact_pool": False,
        "pos_weight": None,
    }
    if args.config is not None:
        raw = _json.loads(Path(args.config).read_text())
        cfg.update({k: v for k, v in raw.items() if not k.startswith("_")})

    for cli_key, cfg_key in [
        ("n_iters", "n_iters"), ("val_every", "val_every"),
        ("val_batches", "val_batches"), ("log_every", "log_every"),
        ("batch_size", "batch_size"), ("grad_accum", "grad_accum"),
        ("lr", "lr"), ("val_frac", "val_frac"), ("num_workers", "num_workers"),
        ("prefetch_factor", "prefetch_factor"),
        ("seed", "seed"), ("device", "device"), ("checkpoint", "checkpoint"),
        ("model", "model_version"), ("merge_ratio", "merge_ratio"),
        ("iso_blocks", "n_iso"), ("pos_weight", "pos_weight"),
    ]:
        v = getattr(args, cli_key.replace("-", "_"), None)
        if v is not None:
            cfg[cfg_key] = v
    if args.resume:
        cfg["resume"] = True
    if args.no_compile:
        cfg["use_compile"] = False
    if args.no_sym_swap:
        cfg["sym_swap"] = False
    if args.contact_pool:
        cfg["contact_pool"] = True

    _patch_channel_flags(
        no_sam4em            = args.no_sam4em,
        no_affinity          = args.no_affinity,
        use_graph_features   = args.use_graph_features,
        use_skeleton_features= args.use_skeleton_features,
        contact_dilation_nm  = args.contact_dilation_nm,
        crop_nm              = tuple(args.crop_nm) if args.crop_nm else None,
        aff_contact          = args.aff_contact,
        sam_contact          = args.sam_contact,
    )

    train(**cfg)
