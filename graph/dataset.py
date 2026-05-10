from __future__ import annotations

"""
dataset.py — supervoxel edge crop dataset for v6.

Channel layout:
  base (4 ch): raw EM + mask_u + mask_v + contact_zone
  + SAM4EM  (USE_SAM4EM=True):   +1 ch  p_interior float32 [0,1]
  + Affinity (USE_AFFINITY=True): +3 ch  aff_x, aff_y, aff_z float32 [0,1]

Total channels: 4, 5, 7, or 8.

mask_u / mask_v:
  Binary float32 {0, 1} volumes. Voxel = 1 where the supervoxel's ID
  matches sv_u (or sv_v) in the seg zarr frag array.
  Provides the true 3D shape of each supervoxel in the crop — far more
  informative than Gaussian blob position hints used in v4/v5.

contact_zone:
  Binary float32 {0, 1}. = binary_dilation(mask_u) & binary_dilation(mask_v),
  using an anisotropic ellipsoidal structuring element (CONTACT_STRUCT from
  config.py). Marks voxels within CONTACT_DILATION_NM of both supervoxels
  simultaneously — i.e., the interface / neck region between them.
  This is the most decision-relevant part of the crop and receives no
  augmentation distortion since it is recomputed from warped masks.

Multi-datastack:
  When the labeled parquet has a `datastack` column (produced by label.py when
  running over multiple datastacks), EdgeCropDataset opens zarr volumes
  lazily per-worker, keyed by datastack name.  If no `datastack` column is
  present the primary datastack's volumes are used for all rows.
"""

import sys
import threading
import collections
import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset
import zarr
import pandas as pd
from pathlib import Path
from scipy.ndimage import binary_dilation

sys.path.insert(0, str(Path(__file__).parent))
from config import (
    DATASTACKS,
    OUTPUT_DIR,
    CROP_SHAPE_VX,
    CONTACT_STRUCT,
    USE_SAM4EM, USE_AFFINITY, USE_AFF_CONTACT, USE_SAM_CONTACT, USE_GRAPH_FEATURES, GRAPH_FEATURE_DIM,
    USE_SKELETON_FEATURES, SKELETON_FEATURE_DIM, SKELETON_FEATS_PATH,
    TOTAL_GRAPH_FEATURE_DIM,
)


def _fast_contact_zone(mask_u: np.ndarray, mask_v: np.ndarray) -> np.ndarray:
    """Contact zone = intersection of dilated masks. CPU fallback only."""
    return (
        binary_dilation(mask_u > 0.5, structure=CONTACT_STRUCT) &
        binary_dilation(mask_v > 0.5, structure=CONTACT_STRUCT)
    ).astype(np.float32)

# Dataset yields 3 base channels (no contact_zone); training loop computes it
# on-GPU via max_pool3d — see compute_contact_zone_gpu() in train.py.
# contact_zone is inserted as channel index 3 before the forward pass.
N_CHANNELS = (6
    + int(USE_SAM4EM)
    + (3 if USE_AFFINITY else 0)
    + (3 if (USE_AFFINITY and USE_AFF_CONTACT) else 0)
    + (1 if (USE_SAM4EM and USE_SAM_CONTACT) else 0))
# Channels yielded by dataset (contact_zone/raw_sv/raw_contact/*_contact absent, added by training loop)
N_CHANNELS_RAW = 3 + int(USE_SAM4EM) + (3 if USE_AFFINITY else 0)

CHANNEL_NAMES = ["raw", "mask_u", "mask_v", "contact_zone", "raw_sv", "raw_contact"]
if USE_SAM4EM:
    CHANNEL_NAMES.append("sam4em")
if USE_AFFINITY:
    CHANNEL_NAMES += ["aff_x", "aff_y", "aff_z"]
if USE_AFFINITY and USE_AFF_CONTACT:
    CHANNEL_NAMES += ["aff_contact_x", "aff_contact_y", "aff_contact_z"]
if USE_SAM4EM and USE_SAM_CONTACT:
    CHANNEL_NAMES.append("sam_contact")

# Skeleton feature lookup table: {(sv_u, sv_v): np.ndarray(4,)}
# Loaded once at module import if USE_SKELETON_FEATURES is True.
_SKEL_FEATS: "dict | None" = None
if USE_SKELETON_FEATURES:
    if not SKELETON_FEATS_PATH.exists():
        raise FileNotFoundError(
            f"USE_SKELETON_FEATURES=True but cache not found: {SKELETON_FEATS_PATH}\n"
            "Run: python compute_skeleton_features.py"
        )
    _skel_df = pd.read_parquet(SKELETON_FEATS_PATH)
    _SKEL_FEATS = {
        (int(r.sv_u), int(r.sv_v)): np.array(
            [r.tangent_dot, r.tangent_dot_abs, r.dist_contact_u, r.dist_contact_v,
             r.tangent_valid_u, r.tangent_valid_v],
            dtype=np.float32,
        )
        for r in _skel_df.itertuples(index=False)
    }
    del _skel_df

# Build a name → DatastackConfig lookup for fast per-row access
_DS_BY_NAME = {ds.name: ds for ds in DATASTACKS}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Volume helpers (per DatastackConfig)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def open_seg_volume(ds=None):
    if ds is None:
        ds = DATASTACKS[0]
    return zarr.open(str(ds.seg_zarr_path), mode="r")[ds.seg_zarr_array]

def open_raw_volume(ds=None):
    if ds is None:
        ds = DATASTACKS[0]
    return zarr.open(str(ds.raw_zarr_path), mode="r")[ds.raw_zarr_array]

def open_sam4em_volume(ds=None):
    if ds is None:
        ds = DATASTACKS[0]
    if not USE_SAM4EM or ds.sam4em_zarr_path is None:
        return None
    return zarr.open(str(ds.sam4em_zarr_path), mode="r")[ds.sam4em_zarr_array]

def open_affinity_volume(ds=None):
    if ds is None:
        ds = DATASTACKS[0]
    if not USE_AFFINITY or ds.aff_zarr_path is None:
        return None
    return zarr.open(str(ds.aff_zarr_path), mode="r")[ds.aff_zarr_array]


def _read_padded(vol, z0, z1, y0, y1, x0, x1) -> np.ndarray:
    sz, sy, sx = vol.shape
    if z0 >= 0 and y0 >= 0 and x0 >= 0 and z1 <= sz and y1 <= sy and x1 <= sx:
        return np.array(vol[z0:z1, y0:y1, x0:x1])
    out = np.zeros((z1 - z0, y1 - y0, x1 - x0), dtype=vol.dtype)
    z0c, z1c = max(0, z0), min(sz, z1)
    y0c, y1c = max(0, y0), min(sy, y1)
    x0c, x1c = max(0, x0), min(sx, x1)
    out[z0c-z0:z1c-z0, y0c-y0:y1c-y0, x0c-x0:x1c-x0] = \
        np.array(vol[z0c:z1c, y0c:y1c, x0c:x1c])
    return out


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Crop extraction
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _crop_bounds(contact_zyx: tuple) -> tuple[tuple, tuple]:
    """Compute crop bounds in seg coordinate space."""
    cz, cy, cx = (int(round(v)) for v in contact_zyx)
    dz, dy, dx = CROP_SHAPE_VX
    z0, y0, x0 = cz - dz // 2, cy - dy // 2, cx - dx // 2
    return (z0, y0, x0), (z0 + dz, y0 + dy, x0 + dx)


def extract_mask_channels(
    contact_zyx: tuple,
    sv_u_id: int,
    sv_v_id: int,
    seg_vol,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Read the frag zarr cube and compute per-supervoxel mask channels.

    Returns:
        mask_u      : float32 (Z, Y, X) in {0, 1}
        mask_v      : float32 (Z, Y, X) in {0, 1}
        contact_zone: float32 (Z, Y, X) in {0, 1}
    """
    (z0, y0, x0), (z1, y1, x1) = _crop_bounds(contact_zyx)

    cube = _read_padded(seg_vol, z0, z1, y0, y1, x0, x1)   # uint64 (Z,Y,X)

    mask_u = (cube == sv_u_id).astype(np.float32)
    mask_v = (cube == sv_v_id).astype(np.float32)
    contact = _fast_contact_zone(mask_u, mask_v)
    return mask_u, mask_v, contact


def extract_raw_crop(contact_zyx: tuple, raw_vol, raw_offset_vx=(0,0,0)) -> np.ndarray:
    """
    Normalized raw EM crop centred on contact_zyx.
    Returns float32 (Z, Y, X) in [0, 1].
    """
    (z0, y0, x0), (z1, y1, x1) = _crop_bounds(contact_zyx)
    oz, oy, ox = raw_offset_vx
    raw = _read_padded(raw_vol, z0 + oz, z1 + oz,
                       y0 + oy, y1 + oy, x0 + ox, x1 + ox).astype(np.float32)
    rmin, rmax = raw.min(), raw.max()
    if rmax > rmin:
        raw = (raw - rmin) / (rmax - rmin)
    return raw


def extract_sam4em_crop(contact_zyx: tuple, sam4em_vol, sam4em_offset_vx=(0,0,0)) -> np.ndarray:
    (z0, y0, x0), (z1, y1, x1) = _crop_bounds(contact_zyx)
    oz, oy, ox = sam4em_offset_vx
    crop = _read_padded(sam4em_vol, z0 + oz, z1 + oz,
                        y0 + oy, y1 + oy, x0 + ox, x1 + ox).astype(np.float32)
    if crop.max() > 1.0:  # uint8 [0,255] from predict_fast.py
        crop = crop / 255.0
    return np.clip(crop, 0.0, 1.0)


def extract_affinity_crop(contact_zyx: tuple, aff_vol, aff_offset_vx=(0,0,0)) -> np.ndarray:
    """Returns float16 (3, Z, Y, X) in [0, 1]. Reads uint8 [0,255] from zarr."""
    (z0, y0, x0), (z1, y1, x1) = _crop_bounds(contact_zyx)
    oz, oy, ox = aff_offset_vx
    sz, sy, sx = aff_vol.shape[1], aff_vol.shape[2], aff_vol.shape[3]
    rz0, rz1 = max(0, z0+oz), min(sz, z1+oz)
    ry0, ry1 = max(0, y0+oy), min(sy, y1+oy)
    rx0, rx1 = max(0, x0+ox), min(sx, x1+ox)
    dz, dy, dx = CROP_SHAPE_VX
    out = np.zeros((3, dz, dy, dx), dtype=np.float16)
    block = np.array(aff_vol[:, rz0:rz1, ry0:ry1, rx0:rx1]).astype(np.float16) / 255.0
    out[:, :block.shape[1], :block.shape[2], :block.shape[3]] = block
    return out


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Graph features (scalar side-channel for MLP branch)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _graph_feats_from_row(row) -> np.ndarray:
    """
    Extract TOTAL_GRAPH_FEATURE_DIM scalar features from a labeled-parquet row.

    Base features (indices 0-6, always present):
      0  merge_score          — raw edge score from MongoDB [0, 1]
      1  log_degree_u         — log1p(edges incident to sv_u in this subgraph)
      2  log_degree_v         — log1p(edges incident to sv_v)
      3  degree_asymmetry     — |log_deg_u - log_deg_v|
      4  log_size_u           — log1p(voxel count of sv_u); 0 if unavailable
      5  log_size_v           — log1p(voxel count of sv_v); 0 if unavailable
      6  size_asymmetry       — |log_size_u - log_size_v|; 0 if unavailable

    Skeleton features (indices 7-12, when USE_SKELETON_FEATURES=True):
      7  tangent_dot          — dot product of root tangent vectors at contact
      8  tangent_dot_abs      — abs(tangent_dot)
      9  dist_contact_u       — normalised distance from contact to sv_u centroid
      10 dist_contact_v       — normalised distance from contact to sv_v centroid
      11 tangent_valid_u      — 1.0 if root_u cloud was large enough for tangent
      12 tangent_valid_v      — 1.0 if root_v cloud was large enough for tangent
    """
    merge_score = float(getattr(row, "merge_score", 0.0))
    log_deg_u   = np.log1p(float(getattr(row, "degree_u", 1)))
    log_deg_v   = np.log1p(float(getattr(row, "degree_v", 1)))
    deg_asym    = abs(log_deg_u - log_deg_v)
    log_size_u  = np.log1p(float(getattr(row, "size_u", 0) or 0))
    log_size_v  = np.log1p(float(getattr(row, "size_v", 0) or 0))
    size_asym   = abs(log_size_u - log_size_v)
    base = np.array(
        [merge_score, log_deg_u, log_deg_v, deg_asym, log_size_u, log_size_v, size_asym],
        dtype=np.float32,
    )
    if not USE_SKELETON_FEATURES or _SKEL_FEATS is None:
        return base
    key = (int(getattr(row, "sv_u", 0)), int(getattr(row, "sv_v", 0)))
    skel = _SKEL_FEATS.get(key, np.zeros(SKELETON_FEATURE_DIM, dtype=np.float32))
    return np.concatenate([base, skel])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Dataset
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class EdgeCropDataset(Dataset):
    """
    On-the-fly 3D crop extraction for supervoxel edge classification.

    Supports single- and multi-datastack parquets.  When a `datastack` column
    is present, zarr volumes are opened lazily per-worker, keyed by datastack
    name.  All datastacks referenced in the parquet must appear in DATASTACKS.

    Expected parquet columns (from edges_labeled.parquet):
      sv_u, sv_v               — uint64 supervoxel IDs
      contact_cz/cy/cx         — contact midpoint in seg voxel coordinates
      label                    — int {0=split, 1=merge}
      weight                   — float sample weight
      datastack                — str (optional; defaults to primary datastack)
    """

    def __init__(self, labeled_df: pd.DataFrame, transform=None):
        df = labeled_df.reset_index(drop=True)
        self.transform    = transform
        self._has_ds_col  = "datastack" in df.columns
        self._n           = len(df)

        # Pre-extract hot columns as numpy arrays to avoid per-sample iloc overhead
        self._sv_u    = df["sv_u"].to_numpy(dtype=np.int64)
        self._sv_v    = df["sv_v"].to_numpy(dtype=np.int64)
        self._cz      = df["contact_cz"].to_numpy(dtype=np.float32)
        self._cy      = df["contact_cy"].to_numpy(dtype=np.float32)
        self._cx      = df["contact_cx"].to_numpy(dtype=np.float32)
        self._labels  = df["label"].to_numpy(dtype=np.float32)
        self._weights = df["weight"].to_numpy(dtype=np.float32)
        self._ds_names = (df["datastack"].tolist() if self._has_ds_col
                          else [DATASTACKS[0].name] * self._n)

        # Graph features — only extracted if needed
        if USE_GRAPH_FEATURES:
            self._gfeat_rows = df  # keep df only for graph feat extraction
        else:
            self._gfeat_rows = None

        # Per-datastack volume cache: {ds_name: {"seg": ..., "raw": ..., ...}}
        self._vol_cache: dict[str, dict] = {}

        # Failure tracking (thread-safe counter across workers via shared memory isn't
        # practical; instead we track per-instance and warn at high rates)
        self._n_failures = 0
        self._lock = threading.Lock()

    def _get_vols(self, ds_name: str) -> dict:
        if ds_name not in self._vol_cache:
            import numcodecs
            numcodecs.blosc.use_threads = False
            ds = _DS_BY_NAME[ds_name]
            self._vol_cache[ds_name] = {
                "seg":    open_seg_volume(ds),
                "raw":    open_raw_volume(ds),
                "sam4em": open_sam4em_volume(ds) if USE_SAM4EM else None,
                "aff":    open_affinity_volume(ds) if USE_AFFINITY else None,
                "ds":     ds,
            }
        return self._vol_cache[ds_name]

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, idx: int):
        centroid = (float(self._cz[idx]), float(self._cy[idx]), float(self._cx[idx]))
        sv_u     = int(self._sv_u[idx])
        sv_v     = int(self._sv_v[idx])
        ds_name  = self._ds_names[idx]
        label    = self._labels[idx]
        weight   = self._weights[idx]

        vols = self._get_vols(ds_name)
        ds   = vols["ds"]

        try:
            raw = extract_raw_crop(centroid, vols["raw"],
                                   raw_offset_vx=ds.raw_offset_vx)
            mask_u, mask_v, _ = extract_mask_channels(
                centroid, sv_u, sv_v, vols["seg"],
            )

            channels = [raw[None], mask_u[None], mask_v[None]]

            if USE_SAM4EM:
                s = vols["sam4em"]
                sam = (extract_sam4em_crop(centroid, s,
                                           sam4em_offset_vx=ds.sam4em_offset_vx)
                       if s is not None
                       else np.zeros(CROP_SHAPE_VX, dtype=np.float32))
                channels.append(sam[None])

            if USE_AFFINITY:
                a = vols["aff"]
                aff = (extract_affinity_crop(centroid, a,
                                             aff_offset_vx=ds.aff_offset_vx)
                       if a is not None
                       else np.zeros((3,) + CROP_SHAPE_VX, dtype=np.float32))
                channels.append(aff)

            crop = np.concatenate(channels, axis=0)   # (C, Z, Y, X)

        except Exception as _e:
            import warnings
            with self._lock:
                self._n_failures += 1
                n_fail = self._n_failures
            fail_rate = n_fail / max(idx + 1, 1)
            msg = (f"EdgeCropDataset[{idx}]: failed for "
                   f"datastack={ds_name} sv_u={sv_u} sv_v={sv_v} "
                   f"centroid={centroid} — {_e}. Returning zeros. "
                   f"(total failures: {n_fail}, rate={fail_rate:.1%})")
            if fail_rate > 0.05:
                warnings.warn(msg + " WARNING: >5% failure rate!", RuntimeWarning, stacklevel=2)
            else:
                warnings.warn(msg, RuntimeWarning, stacklevel=2)
            crop = np.zeros((N_CHANNELS,) + CROP_SHAPE_VX, dtype=np.float32)

        crop_t = torch.from_numpy(crop)
        if self.transform is not None:
            crop_t = self.transform(crop_t)

        if USE_GRAPH_FEATURES:
            row = self._gfeat_rows.iloc[idx]
            return (
                crop_t,
                torch.tensor(label,  dtype=torch.float32),
                torch.tensor(weight, dtype=torch.float32),
                torch.from_numpy(_graph_feats_from_row(row)),
            )
        return (
            crop_t,
            torch.tensor(label,  dtype=torch.float32),
            torch.tensor(weight, dtype=torch.float32),
        )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Process-pool helpers for ChunkBufferedDataset
# Must be module-level to be picklable by ProcessPoolExecutor.
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _pack_item(crop_t, label, weight, gfeats):
    if gfeats is not None:
        return (crop_t,
                torch.tensor(label,  dtype=torch.float32),
                torch.tensor(weight, dtype=torch.float32),
                torch.from_numpy(gfeats))
    return (crop_t,
            torch.tensor(label,  dtype=torch.float32),
            torch.tensor(weight, dtype=torch.float32))


def _aug_worker(crop_np: np.ndarray, label: float, weight: float, gfeats,
                use_sam4em: bool = False, use_affinity: bool = False):
    """
    Top-level function for ProcessPoolExecutor workers.
    Returns raw numpy/float — no torch calls — so forked workers never touch
    the inherited CUDA context (which would deadlock after parent calls torch.compile).
    Flags are passed explicitly because subprocess workers don't inherit
    runtime patches applied by _patch_channel_flags() in the parent.
    """
    from augment import augment_crop
    return augment_crop(crop_np, use_sam4em=use_sam4em, use_affinity=use_affinity), label, weight, gfeats


def _aug_and_pack(crop_np: np.ndarray, label: float, weight: float, gfeats,
                  use_sam4em: bool = False, use_affinity: bool = False):
    """Top-level function so ProcessPoolExecutor can pickle it."""
    from augment import augment_crop
    augmented = augment_crop(crop_np, use_sam4em=use_sam4em, use_affinity=use_affinity)
    return _pack_item(torch.from_numpy(augmented), label, weight, gfeats)


class _ImmediateFuture:
    """Wraps a pre-computed result in a future-like interface."""
    def __init__(self, result):
        self._result = result

    def result(self):
        return self._result


class _AugFuture:
    """
    Wraps a ProcessPoolExecutor future whose result is a raw numpy tuple.
    Converts to torch tensors in .result() (main thread) so worker processes
    never call torch after fork — which would deadlock against the inherited
    CUDA context from the parent.
    """
    def __init__(self, fut):
        self._fut = fut

    def result(self):
        augmented, label, weight, gfeats = self._fut.result()
        return _pack_item(torch.from_numpy(augmented), label, weight, gfeats)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Chunk-buffered dataset
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def sort_by_chunk(df: pd.DataFrame,
                  seg_chunk: tuple = (100, 500, 500)) -> pd.DataFrame:
    """
    Return df sorted by zarr chunk triplet so spatially nearby edges are
    grouped together.  Call once and save the result; pass the sorted parquet
    to ChunkBufferedDataset.
    """
    cz, cy, cx = seg_chunk
    df = df.copy()
    df["_ck_z"] = (df["contact_cz"] // cz).astype(int)
    df["_ck_y"] = (df["contact_cy"] // cy).astype(int)
    df["_ck_x"] = (df["contact_cx"] // cx).astype(int)
    df = df.sort_values(["_ck_z", "_ck_y", "_ck_x"]).drop(
        columns=["_ck_z", "_ck_y", "_ck_x"]
    ).reset_index(drop=True)
    return df


class ChunkBufferedDataset(IterableDataset):
    """
    Drop-in replacement for EdgeCropDataset that amortises the seg-zarr I/O
    cost across all edges that share a zarr chunk.

    Strategy
    --------
    Edges are expected to arrive pre-sorted by chunk triplet (use
    sort_by_chunk() once and save the result).  The dataset loads the full
    zarr chunk block for the *current* group of edges into RAM, serves all
    crops from that in-memory block, and async-prefetches the *next* chunk
    block in a background thread while the GPU trains on the current one.

    Per-chunk RAM cost
    ------------------
    Seg chunk (100, 500, 500) uint64  = 191 MB.  Up to 2×2 in YX for
    straddling crops → 763 MB peak.  Raw chunk (54, 484, 484) uint8 = 12 MB.
    Total peak ≈ 800 MB — well within normal training budgets.

    Usage
    -----
        df_sorted = sort_by_chunk(labeled_df)
        train_ds  = ChunkBufferedDataset(df_sorted, transform=aug)
        # Use a standard DataLoader with num_workers=0 or 1 — I/O is handled
        # inside the dataset via a background thread, not DataLoader workers.
        train_loader = DataLoader(train_ds, batch_size=16, shuffle=False,
                                  num_workers=0)
        # shuffle=False is intentional: ordering is managed internally.
    """

    SEG_CHUNK = (100, 500, 500)   # must match the actual zarr chunk shape

    # Keep more groups pre-fetched so the single IO thread can overlap with
    # both GPU training and the augmentation process pool.  With 280ms IO per
    # group and 600ms aug per group, we need 2-3 groups queued at all times.
    # 16 gives plenty of headroom without wasting RAM (each group ≤ 800MB).
    PIPELINE_DEPTH = 16

    def __init__(self, labeled_df: pd.DataFrame, transform=None,
                 ds_name: str = None, aug_workers: int = 32,
                 block_cache_mb: int = 8192,
                 merge_ratio: float = 1.0):
        import concurrent.futures
        import multiprocessing
        self._io_executor  = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        # ProcessPoolExecutor bypasses the GIL for scipy-heavy augmentation.
        # Use fork on Linux — workers are CPU-only (scipy/numpy), so forking is safe
        # and avoids the spawn re-import of torch/CUDA which crashes when the parent
        # has already initialized CUDA (e.g. after torch.compile).
        # Skip the pool entirely when transform=None (val set) — no work to do.
        if transform is not None:
            _mp_ctx = multiprocessing.get_context("fork")
            self._aug_executor = concurrent.futures.ProcessPoolExecutor(
                max_workers=aug_workers, mp_context=_mp_ctx)
        else:
            self._aug_executor = None
        self._executor = self._io_executor  # backwards compat alias

        # LRU block cache: keep recently-decompressed zarr blocks in RAM so that
        # the same chunk (visited in later epochs) is never re-read from disk.
        # Cache capacity in MB → number of entries (each block ~700MB worst-case,
        # ~500MB typical for seg+raw+sam+aff combined).
        self._block_cache_mb  = block_cache_mb
        self._block_cache: "collections.OrderedDict" = None  # lazy init in __iter__
        self._block_cache_bytes = 0
        self._merge_ratio = merge_ratio

        df = labeled_df.reset_index(drop=True)
        self.transform = transform
        self._n = len(df)

        ds_name = ds_name or DATASTACKS[0].name
        self._ds = _DS_BY_NAME[ds_name]

        import numcodecs
        numcodecs.blosc.use_threads = False
        self._seg_vol = open_seg_volume(self._ds)
        self._raw_vol = open_raw_volume(self._ds)
        self._sam_vol = open_sam4em_volume(self._ds) if USE_SAM4EM else None
        self._aff_vol = open_affinity_volume(self._ds) if USE_AFFINITY else None

        # Pre-extract columns
        self._sv_u    = df["sv_u"].to_numpy(dtype=np.int64)
        self._sv_v    = df["sv_v"].to_numpy(dtype=np.int64)
        self._cz      = df["contact_cz"].to_numpy(dtype=np.float32)
        self._cy      = df["contact_cy"].to_numpy(dtype=np.float32)
        self._cx      = df["contact_cx"].to_numpy(dtype=np.float32)
        self._labels  = df["label"].to_numpy(dtype=np.float32)
        self._weights = df["weight"].to_numpy(dtype=np.float32)
        self._gfeat_rows = df if USE_GRAPH_FEATURES else None

        # Compute chunk group membership for each edge
        cz_s, cy_s, cx_s = self.SEG_CHUNK
        ck_z = (self._cz // cz_s).astype(int)
        ck_y = (self._cy // cy_s).astype(int)
        ck_x = (self._cx // cx_s).astype(int)
        chunk_key = np.stack([ck_z, ck_y, ck_x], axis=1)  # (N, 3)

        # Build group boundaries (consecutive runs of same chunk triplet)
        # Each group is a slice [start, end) into the sorted df
        self._groups: list[tuple[int, int, tuple]] = []  # (start, end, (ckz,cky,ckx))
        prev = None
        g_start = 0
        for i, key in enumerate(map(tuple, chunk_key)):
            if key != prev:
                if prev is not None:
                    self._groups.append((g_start, i, prev))
                prev = key
                g_start = i
        self._groups.append((g_start, self._n, prev))

        # Shuffled order in which groups will be visited each epoch
        self._group_order: list[int] = list(range(len(self._groups)))
        self._shuffle_groups()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _shuffle_groups(self):
        import random
        random.shuffle(self._group_order)

    def _fetch_block(self, group_idx: int) -> dict:
        """
        Read zarr blocks for a chunk group. Checks LRU cache first;
        on miss reads from disk and inserts into cache (evicting LRU if needed).
        """
        start, end, (ck_z, ck_y, ck_x) = self._groups[group_idx]
        cache_key = (ck_z, ck_y, ck_x)

        if self._block_cache is not None and cache_key in self._block_cache:
            self._block_cache.move_to_end(cache_key)
            return self._block_cache[cache_key]

        cz_s, cy_s, cx_s = self.SEG_CHUNK
        seg_shape = np.array(self._seg_vol.shape)
        sz0 = int(ck_z * cz_s)
        sz1 = min(int(sz0 + cz_s + CROP_SHAPE_VX[0]), seg_shape[0])
        sy0 = int(ck_y * cy_s)
        sy1 = min(int(sy0 + cy_s + CROP_SHAPE_VX[1]), seg_shape[1])
        sx0 = int(ck_x * cx_s)
        sx1 = min(int(sx0 + cx_s + CROP_SHAPE_VX[2]), seg_shape[2])

        seg_block = np.array(self._seg_vol[sz0:sz1, sy0:sy1, sx0:sx1])
        seg_lo    = np.array([sz0, sy0, sx0])

        oz, oy, ox = self._ds.raw_offset_vx
        raw_shape = np.array(self._raw_vol.shape)
        rz0 = max(0, sz0 + oz); rz1 = min(raw_shape[0], sz1 + oz)
        ry0 = max(0, sy0 + oy); ry1 = min(raw_shape[1], sy1 + oy)
        rx0 = max(0, sx0 + ox); rx1 = min(raw_shape[2], sx1 + ox)
        raw_block = np.array(self._raw_vol[rz0:rz1, ry0:ry1, rx0:rx1])
        raw_lo    = np.array([rz0, ry0, rx0])

        result = {"seg": seg_block, "seg_lo": seg_lo,
                  "raw": raw_block, "raw_lo": raw_lo,
                  "group_idx": group_idx}

        if USE_SAM4EM and self._sam_vol is not None:
            oz2, oy2, ox2 = self._ds.sam4em_offset_vx
            sv_shape = np.array(self._sam_vol.shape)
            vz0 = max(0, sz0+oz2); vz1 = min(sv_shape[0], sz1+oz2)
            vy0 = max(0, sy0+oy2); vy1 = min(sv_shape[1], sy1+oy2)
            vx0 = max(0, sx0+ox2); vx1 = min(sv_shape[2], sx1+ox2)
            result["sam"] = np.array(self._sam_vol[vz0:vz1, vy0:vy1, vx0:vx1])
            result["sam_lo"] = np.array([vz0, vy0, vx0])

        if USE_AFFINITY and self._aff_vol is not None:
            oz3, oy3, ox3 = self._ds.aff_offset_vx
            av_shape = np.array(self._aff_vol.shape[1:])
            az0 = max(0, sz0+oz3); az1 = min(av_shape[0], sz1+oz3)
            ay0 = max(0, sy0+oy3); ay1 = min(av_shape[1], sy1+oy3)
            ax0 = max(0, sx0+ox3); ax1 = min(av_shape[2], sx1+ox3)
            result["aff"] = np.array(self._aff_vol[:, az0:az1, ay0:ay1, ax0:ax1])
            result["aff_lo"] = np.array([az0, ay0, ax0])

        if self._block_cache is not None:
            block_mb = sum(v.nbytes for v in result.values()
                           if isinstance(v, np.ndarray)) / 1e6
            while (self._block_cache_bytes + block_mb > self._block_cache_mb
                   and self._block_cache):
                _, evicted = self._block_cache.popitem(last=False)
                self._block_cache_bytes -= sum(
                    v.nbytes for v in evicted.values()
                    if isinstance(v, np.ndarray)) / 1e6
            self._block_cache[cache_key] = result
            self._block_cache_bytes += block_mb

        return result

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self._n

    def _group_indices(self, group_idx: int) -> list:
        """
        Return shuffled edge indices for a group, oversampling the minority
        class to achieve self._merge_ratio merges per split in each batch.

        merge_ratio=1.0 → 50/50 (original behaviour).
        merge_ratio=0.5 → 1 merge per 2 splits (closer to the real 4.7:1 prior).
        """
        import random as _random
        start, end, _ = self._groups[group_idx]
        indices = list(range(start, end))
        merges = [i for i in indices if self._labels[i] == 1]
        splits  = [i for i in indices if self._labels[i] == 0]
        _random.shuffle(merges); _random.shuffle(splits)
        if merges and splits:
            # n_splits is the anchor; oversample merges to reach the target ratio
            n_splits = len(splits)
            n_merges = max(1, round(n_splits * self._merge_ratio))
            mp = [merges[i % len(merges)] for i in range(n_merges)]
            interleaved = mp + splits
        else:
            interleaved = merges + splits
        _random.shuffle(interleaved)
        return interleaved

    def _crop_from_data(self, data: dict, idx: int) -> np.ndarray:
        """
        Extract one crop from a pre-fetched block dict — pure RAM slices, no zarr I/O.
        Falls back to live read only for rare boundary edge cases.
        """
        centroid = (float(self._cz[idx]), float(self._cy[idx]), float(self._cx[idx]))
        sv_u = int(self._sv_u[idx])
        sv_v = int(self._sv_v[idx])
        (z0, y0, x0), (z1, y1, x1) = _crop_bounds(centroid)

        buf_seg = data["seg"]; seg_lo = data["seg_lo"]
        buf_raw = data["raw"]; raw_lo = data["raw_lo"]

        seg_cube = buf_seg[z0-seg_lo[0]:z1-seg_lo[0],
                           y0-seg_lo[1]:y1-seg_lo[1],
                           x0-seg_lo[2]:x1-seg_lo[2]]
        if seg_cube.shape != CROP_SHAPE_VX:
            seg_cube = _read_padded(self._seg_vol, z0, z1, y0, y1, x0, x1)
        mask_u = (seg_cube == sv_u).astype(np.float32)
        mask_v = (seg_cube == sv_v).astype(np.float32)

        oz, oy, ox = self._ds.raw_offset_vx
        raw_cube = buf_raw[(z0+oz)-raw_lo[0]:(z1+oz)-raw_lo[0],
                           (y0+oy)-raw_lo[1]:(y1+oy)-raw_lo[1],
                           (x0+ox)-raw_lo[2]:(x1+ox)-raw_lo[2]]
        if raw_cube.shape != CROP_SHAPE_VX:
            raw_cube = _read_padded(self._raw_vol, z0+oz, z1+oz,
                                    y0+oy, y1+oy, x0+ox, x1+ox)
        raw_cube = raw_cube.astype(np.float32)
        rmin, rmax = raw_cube.min(), raw_cube.max()
        if rmax > rmin:
            raw_cube = (raw_cube - rmin) / (rmax - rmin)

        channels = [raw_cube[None], mask_u[None], mask_v[None]]

        if USE_SAM4EM:
            buf_sam = data.get("sam"); sam_lo = data.get("sam_lo")
            if buf_sam is not None:
                oz2, oy2, ox2 = self._ds.sam4em_offset_vx
                sam_cube = buf_sam[(z0+oz2)-sam_lo[0]:(z1+oz2)-sam_lo[0],
                                   (y0+oy2)-sam_lo[1]:(y1+oy2)-sam_lo[1],
                                   (x0+ox2)-sam_lo[2]:(x1+ox2)-sam_lo[2]]
                if sam_cube.shape != CROP_SHAPE_VX:
                    sam_cube = _read_padded(self._sam_vol, z0+oz2, z1+oz2,
                                            y0+oy2, y1+oy2, x0+ox2, x1+ox2)
                sam_cube = sam_cube.astype(np.float32)
                if sam_cube.max() > 1.0:
                    sam_cube /= 255.0
            else:
                sam_cube = np.zeros(CROP_SHAPE_VX, dtype=np.float32)
            channels.append(sam_cube[None])

        if USE_AFFINITY:
            buf_aff = data.get("aff"); aff_lo = data.get("aff_lo")
            if buf_aff is not None:
                oz3, oy3, ox3 = self._ds.aff_offset_vx
                aff_cube = buf_aff[:, (z0+oz3)-aff_lo[0]:(z1+oz3)-aff_lo[0],
                                      (y0+oy3)-aff_lo[1]:(y1+oy3)-aff_lo[1],
                                      (x0+ox3)-aff_lo[2]:(x1+ox3)-aff_lo[2]
                                   ].astype(np.float16) / 255.0
                if aff_cube.shape[1:] != CROP_SHAPE_VX:
                    aff_cube = np.zeros((3,)+CROP_SHAPE_VX, dtype=np.float32)
            else:
                aff_cube = np.zeros((3,)+CROP_SHAPE_VX, dtype=np.float32)
            channels.append(aff_cube)

        return np.concatenate(channels, axis=0).astype(np.float32)

    def _extract_item(self, data: dict, idx: int):
        """Extract crop + metadata from pre-fetched block. Fast numpy slicing only."""
        crop = self._crop_from_data(data, idx)
        label  = self._labels[idx]
        weight = self._weights[idx]
        gfeats = (
            _graph_feats_from_row(self._gfeat_rows.iloc[idx])
            if USE_GRAPH_FEATURES else None
        )
        return crop, label, weight, gfeats

    def _submit_aug_for_block(self, data: dict, group_idx: int) -> list:
        """
        Extract crops from a pre-fetched block dict and submit augmentation
        to the process pool. Called on the MAIN THREAD so the io_executor is
        free to start the next group's zarr read immediately.
        """
        indices = self._group_indices(group_idx)
        futures = []
        for idx in indices:
            crop, label, weight, gfeats = self._extract_item(data, idx)
            if self.transform is not None:
                f = _AugFuture(self._aug_executor.submit(
                    _aug_worker, crop, label, weight, gfeats,
                    USE_SAM4EM, USE_AFFINITY))
            else:
                crop_t = torch.from_numpy(crop)
                item = _pack_item(crop_t, label, weight, gfeats)
                f = _ImmediateFuture(item)
            futures.append(f)
        return futures

    def __iter__(self):
        """
        2-stage fully-pipelined iterator.

          Stage 1 — io_executor (1 thread):  _fetch_block only — pure zarr I/O.
          Main thread:                       receives block, submits aug jobs, yields.
          Stage 2 — aug_executor (N procs):  augment_crop per crop in parallel.

        The io_executor is kept free for the next zarr read by doing crop extraction
        and aug submission on the main thread (cheap numpy slices, no I/O).
        """
        if self._block_cache is None:
            self._block_cache = collections.OrderedDict()
            self._block_cache_bytes = 0.0

        self._shuffle_groups()
        order = self._group_order
        n = len(order)

        # pipeline holds io_executor futures; each resolves to a block dict.
        pipeline: collections.deque = collections.deque()
        pipeline_next = 0

        def _enqueue(up_to: int):
            nonlocal pipeline_next
            while pipeline_next < up_to and pipeline_next < n:
                pipeline.append(
                    self._io_executor.submit(self._fetch_block, order[pipeline_next]))
                pipeline_next += 1

        _enqueue(self.PIPELINE_DEPTH)

        for cursor in range(n):
            _enqueue(cursor + self.PIPELINE_DEPTH + 1)
            # io future resolves as soon as zarr read is done; the io thread is
            # then immediately free for the next group's read.
            data = pipeline.popleft().result()
            # Crop extraction + aug submission happens here on the main thread.
            aug_futures = self._submit_aug_for_block(data, order[cursor])
            for fut in aug_futures:
                yield fut.result()

    def __getitem__(self, idx: int):
        """Direct index access — falls back to live zarr read (for val set use)."""
        centroid = (float(self._cz[idx]), float(self._cy[idx]), float(self._cx[idx]))
        sv_u     = int(self._sv_u[idx])
        sv_v     = int(self._sv_v[idx])
        label    = self._labels[idx]
        weight   = self._weights[idx]

        vols = {
            "seg":    self._seg_vol,
            "raw":    self._raw_vol,
            "sam4em": self._sam_vol,
            "aff":    self._aff_vol,
            "ds":     self._ds,
        }
        raw = extract_raw_crop(centroid, vols["raw"],
                               raw_offset_vx=self._ds.raw_offset_vx)
        mask_u, mask_v, _ = extract_mask_channels(
            centroid, sv_u, sv_v, vols["seg"])
        channels = [raw[None], mask_u[None], mask_v[None]]

        if USE_SAM4EM:
            s = vols["sam4em"]
            sam = (extract_sam4em_crop(centroid, s,
                                       sam4em_offset_vx=self._ds.sam4em_offset_vx)
                   if s is not None else np.zeros(CROP_SHAPE_VX, dtype=np.float32))
            channels.append(sam[None])
        if USE_AFFINITY:
            a = vols["aff"]
            aff = (extract_affinity_crop(centroid, a,
                                         aff_offset_vx=self._ds.aff_offset_vx)
                   if a is not None else np.zeros((3,)+CROP_SHAPE_VX, dtype=np.float32))
            channels.append(aff)

        crop_t = torch.from_numpy(np.concatenate(channels, axis=0))
        if self.transform is not None:
            crop_t = self.transform(crop_t)

        if USE_GRAPH_FEATURES:
            row = self._gfeat_rows.iloc[idx]
            return (crop_t,
                    torch.tensor(label,  dtype=torch.float32),
                    torch.tensor(weight, dtype=torch.float32),
                    torch.from_numpy(_graph_feats_from_row(row)))
        return (crop_t,
                torch.tensor(label,  dtype=torch.float32),
                torch.tensor(weight, dtype=torch.float32))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Smoke test
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    labeled = pd.read_parquet(OUTPUT_DIR / "edges_labeled.parquet")
    print(f"Labeled edges: {len(labeled):,}")
    print(f"USE_SAM4EM={USE_SAM4EM}  USE_AFFINITY={USE_AFFINITY}  N_CHANNELS={N_CHANNELS}")
    print(f"CROP_SHAPE_VX={CROP_SHAPE_VX}  channels={CHANNEL_NAMES}")
    if "datastack" in labeled.columns:
        print(f"Datastacks: {labeled['datastack'].value_counts().to_dict()}")

    print(f"USE_GRAPH_FEATURES={USE_GRAPH_FEATURES}  GRAPH_FEATURE_DIM={GRAPH_FEATURE_DIM}")

    ds = EdgeCropDataset(labeled)
    import time
    t0 = time.perf_counter()
    sample = ds[0]
    crop, label, weight = sample[:3]
    gfeats = sample[3] if USE_GRAPH_FEATURES else None
    t1 = time.perf_counter()
    print(f"Sample 0: shape={tuple(crop.shape)}  label={label.item():.0f}  "
          f"weight={weight.item():.2f}  time={1e3*(t1-t0):.1f}ms")
    for i, name in enumerate(CHANNEL_NAMES):
        print(f"  {name:12s}  [{crop[i].min():.3f}, {crop[i].max():.3f}]  "
              f"nonzero={crop[i].count_nonzero().item()}")
    if gfeats is not None:
        names = ["merge_score", "log_deg_u", "log_deg_v", "deg_asym",
                 "log_size_u", "log_size_v", "size_asym"]
        for n, v in zip(names, gfeats.tolist()):
            print(f"  {n:14s}  {v:.4f}")
