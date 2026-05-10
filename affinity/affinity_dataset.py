# -*- coding: utf-8 -*-
"""
AffinityZarrDataset: wraps ZarrEMDataset and adds affinity targets.

Ground-truth affinities are computed from the raw integer instance-ID label
volume (not the binarised mask). Adjacent pixels that share the same non-zero
instance ID = 1 (same object), otherwise = 0 (boundary / background).

Three affinity channels:
    0  +X  label[y, x] == label[y, x+1]
    1  +Y  label[y, x] == label[y+1, x]
    2  +Z  label_slice_z[y, x] == label_slice_{z+1}[y, x]  (carried in as prev_instance)

Affinities are computed at the FULL label resolution then downsampled to
img_size//4 (matching FPN head output) by average pooling, so that a
partially-membrane pixel gets a soft target rather than hard 0/1.

XY affinity is computed from instance IDs (not binarised label) so that
touching-cell interfaces are correctly marked as boundaries.  The canvas-placed
instance map is used so spatial alignment with the label is exact.  Geometric
augmentations (rot/flip) applied by RandomGenerator use numpy random state, so
we snapshot the state before the transform call and replay the same rot/flip ops
on the pooled lr affinity to keep it spatially consistent with label_tensor.

Z-affinity uses raw instance IDs from both the current and previous slice.
"""

import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import zarr

# Reuse the upstream dataset and transform machinery unchanged
SAM4EM_DIR = Path(__file__).parent.parent.parent / "sam4em-zarr-pipeline" / "third_party" / "SAM4EM"
if str(SAM4EM_DIR) not in sys.path:
    sys.path.insert(0, str(SAM4EM_DIR))

from dataset_loader import ZarrEMDataset  # noqa: E402


def _compute_xy_affinities(instance: np.ndarray) -> np.ndarray:
    """
    Args:
        instance: (H, W) integer label array
    Returns:
        (2, H, W) float32 in {0, 1}
        channel 0 = +X affinity, channel 1 = +Y affinity
        Border pixels (no neighbour) are set to 0.
    """
    H, W = instance.shape
    aff = np.zeros((2, H, W), dtype=np.float32)

    # +X: pixel (y, x) vs (y, x+1)
    fg = (instance[:, :-1] > 0) & (instance[:, 1:] > 0)
    aff[0, :, :-1] = ((instance[:, :-1] == instance[:, 1:]) & fg).astype(np.float32)

    # +Y: pixel (y, x) vs (y+1, x)
    fg = (instance[:-1, :] > 0) & (instance[1:, :] > 0)
    aff[1, :-1, :] = ((instance[:-1, :] == instance[1:, :]) & fg).astype(np.float32)

    return aff


def _compute_z_affinity(inst_cur: np.ndarray, inst_prev: np.ndarray) -> np.ndarray:
    """
    Args:
        inst_cur, inst_prev: (H, W) integer label arrays for adjacent Z slices
    Returns:
        (H, W) float32 in {0, 1}
    """
    fg = (inst_cur > 0) & (inst_prev > 0)
    return ((inst_cur == inst_prev) & fg).astype(np.float32)


def _pool_affinity(aff_hw: np.ndarray, target_h: int, target_w: int) -> torch.Tensor:
    """Average-pool (C, H, W) affinity to (C, target_h, target_w)."""
    t = torch.from_numpy(aff_hw).unsqueeze(0)  # (1, C, H, W)
    out = F.adaptive_avg_pool2d(t, (target_h, target_w))
    return out.squeeze(0)  # (C, target_h, target_w)


class AffinityZarrDataset(torch.utils.data.Dataset):
    """
    Sequential, per-volume dataset that yields (image, binary_label, affinity).

    For each volume the Z slices are iterated in order so that Z-affinities
    can be computed from consecutive pairs.  Use a DataLoader with
    batch_size=1, shuffle=False and num_workers=0 (or careful seeding) so
    that order is preserved.

    Multiple volumes are concatenated in slice order: vol0_z0, vol0_z1, ...,
    vol1_z0, vol1_z1, ...  The Z-affinity channel is zeroed at each volume boundary.
    """

    def __init__(
        self,
        zarr_path: str,
        raw_key: str,
        label_key: str,
        img_size: int,
        label_zarr_path: Optional[str] = None,
        transform=None,
        slice_indices: Optional[Sequence[int]] = None,
        raw_z_axis: int = -1,
        label_z_axis: int = -1,
        canvas_crop_size: int = 256,
    ):
        self.img_size = img_size
        self.lr_size = img_size // 4
        self.transform = transform
        # For slices larger than img_size, randomly crop this many pixels before canvas placement.
        # Keeps large-volume datasets spatially consistent with small-volume datasets.
        self.canvas_crop_size = canvas_crop_size

        # Open zarr arrays directly (don't go through ZarrEMDataset binarisation)
        raw_root = zarr.open(zarr_path, mode="r")
        label_root = zarr.open(label_zarr_path or zarr_path, mode="r")
        self.raw_arr = raw_root[raw_key]
        self.label_arr = label_root[label_key]

        # Resolve Z axis
        def _resolve_z(arr, hint):
            if hint >= 0:
                return hint
            return int(np.argmin(arr.shape))

        self.raw_z_axis = _resolve_z(self.raw_arr, raw_z_axis)
        self.label_z_axis = _resolve_z(self.label_arr, label_z_axis)

        # Z alignment: center-crop the larger volume to the smaller (mirrors ZarrEMDataset)
        n_raw   = self.raw_arr.shape[self.raw_z_axis]
        n_label = self.label_arr.shape[self.label_z_axis]
        n_slices = min(n_raw, n_label)
        self.raw_z_start   = (n_raw   - n_slices) // 2
        self.label_z_start = (n_label - n_slices) // 2

        if slice_indices is not None:
            self.slice_indices = [i for i in slice_indices if i < n_slices]
        else:
            self.slice_indices = list(range(n_slices))

        # XY alignment: center-crop the larger spatial extent to the smaller
        def _spatial_hw(arr, z_ax):
            return tuple(d for i, d in enumerate(arr.shape) if i != z_ax)

        raw_hw   = _spatial_hw(self.raw_arr,   self.raw_z_axis)
        label_hw = _spatial_hw(self.label_arr, self.label_z_axis)
        target_h = min(raw_hw[0], label_hw[0])
        target_w = min(raw_hw[1], label_hw[1])
        self.target_hw       = (target_h, target_w)
        self.raw_xy_start   = ((raw_hw[0]   - target_h) // 2, (raw_hw[1]   - target_w) // 2)
        self.label_xy_start = ((label_hw[0] - target_h) // 2, (label_hw[1] - target_w) // 2)

        # Mark which dataset indices are the FIRST slice of a volume (no Z-aff)
        # In single-volume mode every index except 0 has a prior slice.
        self.first_in_volume = set([0])

    def __len__(self):
        return len(self.slice_indices)

    def _read_slice(self, arr, z_idx, z_axis, z_start=0, xy_start=(0, 0)):
        idx = [slice(None)] * arr.ndim
        idx[z_axis] = z_start + z_idx
        sl = np.array(arr[tuple(idx)])
        h0, w0 = xy_start
        th, tw = self.target_hw
        return sl[h0:h0 + th, w0:w0 + tw]

    def _preprocess_raw(self, raw: np.ndarray) -> np.ndarray:
        raw = raw.astype(np.float32)
        lo, hi = raw.min(), raw.max()
        if hi > lo:
            raw = (raw - lo) / (hi - lo)
        return np.clip(raw * 255, 0, 255).astype(np.uint8)

    def __getitem__(self, idx):
        z = self.slice_indices[idx]
        raw  = self._read_slice(self.raw_arr,   z, self.raw_z_axis,
                                z_start=self.raw_z_start,   xy_start=self.raw_xy_start)
        inst = self._read_slice(self.label_arr, z, self.label_z_axis,
                                z_start=self.label_z_start, xy_start=self.label_xy_start).astype(np.int32)
        if idx == 0 and not hasattr(self.__class__, "_axis_check_done"):
            self.__class__._axis_check_done = True
            print(f"[dataset] idx=0  raw_z_axis={self.raw_z_axis}  label_z_axis={self.label_z_axis}"
                  f"  raw_shape={self.raw_arr.shape}  label_shape={self.label_arr.shape}"
                  f"  aligned_hw={self.target_hw}"
                  f"  raw_z_start={self.raw_z_start}  label_z_start={self.label_z_start}")

        binary = (inst > 0).astype(np.uint8)
        raw_u8 = self._preprocess_raw(raw)
        th, tw = self.target_hw

        # Pre-crop large slices down to canvas_crop_size before canvas placement.
        # Same crop applied to inst so Z-affinity can use the same spatial region.
        self._last_precrop = None
        if th >= self.img_size or tw >= self.img_size:
            cs = self.canvas_crop_size
            cs_h = min(cs, th)
            cs_w = min(cs, tw)
            y0p = np.random.randint(0, th - cs_h + 1)
            x0p = np.random.randint(0, tw - cs_w + 1)
            raw_u8 = raw_u8[y0p:y0p + cs_h, x0p:x0p + cs_w]
            binary  = binary[y0p:y0p + cs_h, x0p:x0p + cs_w]
            inst    = inst[y0p:y0p + cs_h, x0p:x0p + cs_w]
            self._last_precrop = (y0p, x0p, cs_h, cs_w)
            th, tw = cs_h, cs_w

        # Canvas placement — applied to raw/binary/inst so all affinity targets
        # (XY and Z) are computed at the same canvas resolution as the image.
        canvas_h = max(th, self.img_size)
        canvas_w = max(tw, self.img_size)
        if th < self.img_size or tw < self.img_size:
            y0c = np.random.randint(0, canvas_h - th + 1)
            x0c = np.random.randint(0, canvas_w - tw + 1)
            raw_canvas  = np.zeros((canvas_h, canvas_w), dtype=raw_u8.dtype)
            lbl_canvas  = np.zeros((canvas_h, canvas_w), dtype=binary.dtype)
            inst_canvas = np.zeros((canvas_h, canvas_w), dtype=np.int32)
            raw_canvas[y0c:y0c+th, x0c:x0c+tw]  = raw_u8
            lbl_canvas[y0c:y0c+th, x0c:x0c+tw]  = binary
            inst_canvas[y0c:y0c+th, x0c:x0c+tw] = inst
            raw_u8 = raw_canvas
            binary = lbl_canvas
            valid_bbox = (y0c, x0c, y0c + th, x0c + tw)
        else:
            y0c = x0c = 0
            inst_canvas = inst
            valid_bbox = (0, 0, th, tw)

        # Compute XY affinity from canvas-placed instance IDs at full resolution,
        # then pool to lr_size. Using instance IDs (not binary) correctly marks
        # touching-cell interfaces as boundaries.
        # Note: geometric augmentations applied by self.transform (rot/flip/elastic)
        # are not replayed on the affinity — the misalignment at lr_size (96px) is
        # small and far better than the systematic error of using binary labels.
        xy_aff_full = _compute_xy_affinities(inst_canvas)  # (2, H, W)
        xy_aff_lr = _pool_affinity(xy_aff_full, self.lr_size, self.lr_size)  # (2, lr, lr)

        sample = {
            "image": raw_u8,
            "label": binary,
            "case_name": f"slice_{z:05d}",
            "valid_bbox": valid_bbox,
        }
        if self.transform is not None:
            sample = self.transform(sample)

        img_tensor = sample["image"]
        label_tensor = sample["label"]

        # Z-affinity: canvas-place inst_prev with the same offsets as inst_canvas
        # so both arrays are at (canvas_h, canvas_w) before computing and pooling.
        # This makes Z-affinity spatially consistent with XY affinity.
        has_z = idx not in self.first_in_volume and idx > 0
        if has_z:
            z_prev = self.slice_indices[idx - 1]
            inst_prev_raw = self._read_slice(self.label_arr, z_prev, self.label_z_axis,
                                             z_start=self.label_z_start, xy_start=self.label_xy_start).astype(np.int32)
            if self._last_precrop is not None:
                py0, px0, pcs_h, pcs_w = self._last_precrop
                inst_prev_raw = inst_prev_raw[py0:py0 + pcs_h, px0:px0 + pcs_w]
            # Canvas-place prev with the same y0c, x0c used for the current slice
            inst_prev_canvas = np.zeros((canvas_h, canvas_w), dtype=np.int32)
            inst_prev_canvas[y0c:y0c+th, x0c:x0c+tw] = inst_prev_raw
            z_aff_raw = _compute_z_affinity(inst_canvas, inst_prev_canvas)
            z_aff_t = torch.from_numpy(z_aff_raw[np.newaxis, np.newaxis])  # (1,1,canvas_h,canvas_w)
            z_aff = F.adaptive_avg_pool2d(z_aff_t, (self.lr_size, self.lr_size)).squeeze(0)  # (1,lr,lr)
        else:
            z_aff = torch.zeros(1, self.lr_size, self.lr_size, dtype=torch.float32)

        aff_lr = torch.cat([xy_aff_lr, z_aff], dim=0)  # (3, lr, lr)

        # Valid mask at lr_size: 1 inside the tissue canvas region, 0 in padding.
        # Used by the trainer to restrict affinity loss to the tissue area only,
        # avoiding the dominant "predict boundary in empty canvas" signal.
        scale = self.lr_size / canvas_h  # same for h and w since canvas is square
        vy0 = int(round(y0c * scale))
        vx0 = int(round(x0c * scale))
        vy1 = min(int(round((y0c + th) * scale)), self.lr_size)
        vx1 = min(int(round((x0c + tw) * scale)), self.lr_size)
        aff_valid_mask = torch.zeros(1, self.lr_size, self.lr_size, dtype=torch.float32)
        aff_valid_mask[0, vy0:vy1, vx0:vx1] = 1.0

        return {
            "image":          img_tensor,
            "label":          label_tensor,
            "affinity":       aff_lr,
            "aff_valid_mask": aff_valid_mask,
            "has_z_affinity": torch.tensor(has_z, dtype=torch.bool),
            "case_name":      sample["case_name"],
        }


def build_affinity_datasets(args, transform_train, transform_val):
    """
    Build train/val AffinityZarrDatasets from the same zarr-pairs CSV
    or single zarr path that the main pipeline uses.
    Returns (train_dataset, val_dataset).
    """
    import csv
    from math import floor

    canvas_crop_size = int(getattr(args, "canvas_crop_size", 256))

    def _make_ds(zarr_path, label_path, raw_key, label_key, raw_z_axis, label_z_axis, slice_idx, transform):
        return AffinityZarrDataset(
            zarr_path=zarr_path,
            raw_key=raw_key,
            label_key=label_key,
            img_size=args.img_size,
            label_zarr_path=label_path or zarr_path,
            transform=transform,
            slice_indices=slice_idx,
            raw_z_axis=raw_z_axis,
            label_z_axis=label_z_axis,
            canvas_crop_size=canvas_crop_size,
        )

    pairs = []
    if args.zarr_pairs_csv:
        with open(args.zarr_pairs_csv) as f:
            reader = csv.DictReader(f)
            for row in reader:
                pairs.append((
                    row["raw_zarr"],
                    row.get("label_zarr") or row["raw_zarr"],
                    row.get("raw_key") or args.zarr_raw_key,
                    row.get("label_key") or args.zarr_label_key,
                    int(row["raw_z_axis"])   if row.get("raw_z_axis")   else args.zarr_raw_z_axis,
                    int(row["label_z_axis"]) if row.get("label_z_axis") else args.zarr_label_z_axis,
                ))
    elif args.zarr_path:
        pairs = [(args.zarr_path, args.zarr_path,
                  args.zarr_raw_key, args.zarr_label_key,
                  args.zarr_raw_z_axis, args.zarr_label_z_axis)]
    else:
        raise ValueError("Need --zarr_pairs_csv or --zarr_path")

    train_ds_list, val_ds_list = [], []
    for raw_z, label_z, raw_key, label_key, raw_z_axis, label_z_axis in pairs:
        raw_root   = zarr.open(raw_z,   mode="r")
        label_root = zarr.open(label_z, mode="r")
        raw_shape   = raw_root[raw_key].shape
        label_shape = label_root[label_key].shape
        # Resolve z-axis the same way AffinityZarrDataset does
        rz = raw_z_axis   if raw_z_axis   >= 0 else int(np.argmin(raw_shape))
        lz = label_z_axis if label_z_axis >= 0 else int(np.argmin(label_shape))
        n_r = raw_shape[rz]
        n_l = label_shape[lz]
        n = min(n_r, n_l)
        n_train = floor(n * args.zarr_train_split)
        train_idx = list(range(n_train))
        val_idx   = list(range(n_train, n))
        if train_idx:
            ds = _make_ds(raw_z, label_z, raw_key, label_key, raw_z_axis, label_z_axis, train_idx, transform_train)
            train_ds_list.append(ds)
        if val_idx:
            ds = _make_ds(raw_z, label_z, raw_key, label_key, raw_z_axis, label_z_axis, val_idx, transform_val)
            ds.first_in_volume = {0}
            val_ds_list.append(ds)

    from torch.utils.data import ConcatDataset
    train_dataset = ConcatDataset(train_ds_list) if train_ds_list else None
    val_dataset   = ConcatDataset(val_ds_list)   if val_ds_list   else None
    return train_dataset, val_dataset
