"""
infer_v6.py — chunk-amortized inference for MergeSplitNet v6.

Performance strategy
────────────────────
Naïve approach (v5 style): one zarr read per edge → ~64ms median → 26h for 1.5M edges.

v6 approach: group edges by the frag zarr's native chunk tile (100×500×500 vox),
load each tile once, extract all edge crops from the in-memory numpy array.

  1 zarr tile read (~800ms)  +  N × in-memory array slice (< 0.5ms each)
  vs N × 64ms zarr reads.

For N=200 edges/tile (typical density): ~1.9s vs 12.8s → ~7× speedup.
Cross-tile edges (crop extends into a neighbour tile) are padded automatically
by loading the tile with a crop-halfsize border.

Single-chunk test mode
──────────────────────
Use --parquet to point at one of the pre-scored chunk_*.parquet files from v4/cache.
This lets you evaluate v6 on a known region without touching MongoDB.

Full-volume mode
────────────────
Use --all-edges-parquet to pass an edges parquet (with sv_u, sv_v, contact coords).
Edges are sorted and grouped spatially, then processed tile by tile.

Fragment size handling
──────────────────────
For each edge, we count how many voxels belong to sv_u and sv_v inside the crop
(n_vox_u, n_vox_v). Very small fragments — fewer than MIN_VOXELS — often represent
watershed artifacts: a tiny sliver of noise given a supervoxel ID. For these:
  • If BOTH fragments are small: low_confidence=True, p_merge_adj clipped toward 0.5
  • If one is tiny AND the mask voxels are dark (mean raw < DARK_THRESHOLD): these
    are likely staining/imaging artifacts, not real structures. Scale p_merge down.
  • n_vox_u, n_vox_v, brightness_u/v are written to the output for downstream analysis.

Usage
─────
    # Quick single-chunk test (uses pre-scored parquet, no MongoDB needed):
    python infer_v6.py --checkpoint cache/runs/20250120_120000/best.pt \\
        --parquet ../v4/cache/chunk_z300-360_y4700-5200_x4200-4700.parquet \\
        --out /tmp/chunk_test.parquet

    # Full volume from an edges parquet:
    python infer_v6.py --checkpoint best.pt \\
        --all-edges-parquet cache/edges_labeled.parquet \\
        --out cache/v6_predictions.parquet

    # Specific spatial bbox (queries MongoDB):
    python infer_v6.py --checkpoint best.pt \\
        --bbox 300,360,4700,5200,4200,4700
"""

from __future__ import annotations

import sys
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import zarr
import torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).parent))
from config import (
    SEG_ZARR_PATH, SEG_ZARR_ARRAY,
    RAW_ZARR_PATH, RAW_ZARR_ARRAY, RAW_OFFSET_VX,
    SAM4EM_ZARR_PATH, SAM4EM_ZARR_ARRAY, SAM4EM_OFFSET_VX,
    AFF_ZARR_PATH, AFF_ZARR_ARRAY, AFF_OFFSET_VX,
    CROP_SHAPE_VX, CONTACT_STRUCT,
    USE_SAM4EM, USE_AFFINITY,
    MONGO_URI, MONGO_DB, MONGO_SV_COL, MONGO_EDGE_COL,
    SV_FIELD_ID, SV_FIELD_CX, SV_FIELD_CY, SV_FIELD_CZ,
    EDGE_FIELD_U, EDGE_FIELD_V, EDGE_FIELD_SCORE,
    VOXEL_RES_NM, WORLD_OFFSET_NM,
)
from model import MergeSplitNet
from model_v2 import MergeSplitNetV2, insert_edt_channels


def _insert_contact_zone(crops: torch.Tensor, kz: int, ky: int, kx: int,
                         aff_contact: bool = False,
                         sam_contact: bool = False) -> torch.Tensor:
    """Batched GPU contact zone: insert contact_zone, raw_sv, raw_contact at channels 3-5.
    Optionally appends masked variants: aff_contact_x/y/z and/or sam_contact."""
    raw  = crops[:, 0:1]
    both = crops[:, 1:3]
    pad  = (kz // 2, ky // 2, kx // 2)
    d    = F.max_pool3d(both, (kz, ky, kx), stride=1, padding=pad)
    contact     = ((d[:, 0:1] > 0.5) & (d[:, 1:2] > 0.5)).float()
    sv_union    = ((both[:, 0:1] > 0.5) | (both[:, 1:2] > 0.5)).float()
    raw_sv      = raw * sv_union
    raw_contact = raw * contact
    out = torch.cat([crops[:, :3], contact, raw_sv, raw_contact, crops[:, 3:]], dim=1)
    if aff_contact and out.shape[1] >= 9:
        aff = out[:, -3:]
        out = torch.cat([out, aff * contact], dim=1)
    if sam_contact and out.shape[1] >= 7:
        sam = out[:, 6:7]
        out = torch.cat([out, sam * contact], dim=1)
    return out


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Thresholds for fragment size / quality screening
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

MIN_VOXELS      = 10      # fragments with fewer crop-voxels are flagged "small"
DARK_THRESHOLD  = 0.25    # mean raw brightness below which a small frag is "dark"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Volume accessors
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _open_volumes():
    import numcodecs
    numcodecs.blosc.use_threads = False
    seg = zarr.open(str(SEG_ZARR_PATH), mode="r")[SEG_ZARR_ARRAY]
    raw = zarr.open(str(RAW_ZARR_PATH), mode="r")[RAW_ZARR_ARRAY]
    sam = zarr.open(str(SAM4EM_ZARR_PATH), mode="r")[SAM4EM_ZARR_ARRAY] if USE_SAM4EM else None
    aff = zarr.open(str(AFF_ZARR_PATH),    mode="r")[AFF_ZARR_ARRAY]    if USE_AFFINITY else None
    return seg, raw, sam, aff


def _safe_read(vol, z0, z1, y0, y1, x0, x1):
    """Clamp to volume bounds and zero-pad out-of-bounds regions."""
    sz, sy, sx = vol.shape
    z0c, z1c = max(0, z0), min(sz, z1)
    y0c, y1c = max(0, y0), min(sy, y1)
    x0c, x1c = max(0, x0), min(sx, x1)
    out = np.zeros((z1 - z0, y1 - y0, x1 - x0), dtype=vol.dtype)
    if z0c < z1c and y0c < y1c and x0c < x1c:
        out[z0c - z0:z1c - z0,
            y0c - y0:y1c - y0,
            x0c - x0:x1c - x0] = np.array(vol[z0c:z1c, y0c:y1c, x0c:x1c])
    return out


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Numba JIT crop extraction kernel
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

try:
    from numba import njit, prange
    _HAVE_NUMBA = True
except ImportError:
    _HAVE_NUMBA = False

if _HAVE_NUMBA:
    @njit(parallel=True, cache=True)
    def _extract_crops_numba(seg_tile, raw_tile,
                             lzs, lys, lxs,
                             rlzs, rlys, rlxs,
                             uids, vids,
                             dz, dy, dx,
                             crops_raw, crops_mu, crops_mv,
                             n_vox_u, n_vox_v,
                             brightness_u, brightness_v,
                             skip):
        N = len(lzs)
        hz = dz // 2;  hy = dy // 2;  hx = dx // 2
        n_total = dz * dy * dx
        for i in prange(N):
            lz = lzs[i];  ly = lys[i];  lx = lxs[i]
            z0s = lz - hz;  y0s = ly - hy;  x0s = lx - hx
            nu = 0;  nv = 0
            for zz in range(dz):
                for yy in range(dy):
                    for xx in range(dx):
                        v = seg_tile[z0s + zz, y0s + yy, x0s + xx]
                        if v == uids[i]:
                            nu += 1
                            crops_mu[i, zz, yy, xx] = 1.0
                        else:
                            crops_mu[i, zz, yy, xx] = 0.0
                        if v == vids[i]:
                            nv += 1
                            crops_mv[i, zz, yy, xx] = 1.0
                        else:
                            crops_mv[i, zz, yy, xx] = 0.0
            n_vox_u[i] = nu
            n_vox_v[i] = nv
            if nu == 0 or nv == 0 or nu == n_total or nv == n_total:
                skip[i] = True

            rlz = rlzs[i];  rly = rlys[i];  rlx = rlxs[i]
            rz0 = rlz - hz;  ry0 = rly - hy;  rx0 = rlx - hx
            rmin = raw_tile[rz0, ry0, rx0]
            rmax = rmin
            for zz in range(dz):
                for yy in range(dy):
                    for xx in range(dx):
                        v = raw_tile[rz0 + zz, ry0 + yy, rx0 + xx]
                        if v < rmin:
                            rmin = v
                        if v > rmax:
                            rmax = v
            scale = 1.0 / (rmax - rmin + 1e-6)
            sum_u = 0.0;  sum_v = 0.0
            for zz in range(dz):
                for yy in range(dy):
                    for xx in range(dx):
                        rn = (raw_tile[rz0 + zz, ry0 + yy, rx0 + xx] - rmin) * scale
                        crops_raw[i, zz, yy, xx] = rn
                        if crops_mu[i, zz, yy, xx] > 0.5:
                            sum_u += rn
                        if crops_mv[i, zz, yy, xx] > 0.5:
                            sum_v += rn
            brightness_u[i] = sum_u / nu if nu > 0 else -1.0
            brightness_v[i] = sum_v / nv if nv > 0 else -1.0


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Extra numba kernels for channel extraction and SV counting
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if _HAVE_NUMBA:
    @njit(parallel=True, cache=True)
    def _extract_channel_crops_nb(tile, lzs, lys, lxs, dz, dy, dx, out, ch):
        N = len(lzs)
        hz = dz // 2;  hy = dy // 2;  hx = dx // 2
        for i in prange(N):
            lz = lzs[i];  ly = lys[i];  lx = lxs[i]
            z0 = lz - hz;  y0 = ly - hy;  x0 = lx - hx
            for zz in range(dz):
                for yy in range(dy):
                    for xx in range(dx):
                        v = tile[z0 + zz, y0 + yy, x0 + xx]
                        out[i, ch, zz, yy, xx] = v if v <= 1.0 else v / 255.0

    @njit(parallel=True, cache=True)
    def _count_sv_ids(seg_tile, query_ids, counts_out):
        """Count occurrences of each query_id in seg_tile (parallel over query_ids)."""
        flat = seg_tile.ravel()
        M = len(flat)
        Q = len(query_ids)
        for q in prange(Q):
            c = 0
            qid = query_ids[q]
            for k in range(M):
                if flat[k] == qid:
                    c += 1
            counts_out[q] = c


def _extract_channel_crops(tile_2d, lzs, lys, lxs, dz, dy, dx, out, ch):
    if _HAVE_NUMBA:
        t = tile_2d if tile_2d.dtype == np.float32 else tile_2d.astype(np.float32)
        _extract_channel_crops_nb(t, lzs, lys, lxs, dz, dy, dx, out, ch)
    else:
        hz, hy, hx = dz // 2, dy // 2, dx // 2
        for i in range(len(lzs)):
            lz, ly, lx = int(lzs[i]), int(lys[i]), int(lxs[i])
            v = tile_2d[lz - hz:lz - hz + dz, ly - hy:ly - hy + dy, lx - hx:lx - hx + dx]
            out[i, ch] = np.clip(v, 0.0, 1.0) if v.max() <= 1.0 else np.clip(v / 255.0, 0.0, 1.0)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Tile-level in-memory crop extraction
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TileCache:
    """
    Loads a padded frag/raw/sam4em/aff sub-volume once and serves all edge crops
    within it by slicing the in-memory array.

    The tile covers [tz0:tz1, ty0:ty1, tx0:tx1] in seg-voxel coordinates plus
    a border of CROP_SHAPE_VX//2 on each side to avoid cross-tile edge-fallbacks.
    """

    def __init__(self,
                 seg_vol, raw_vol, sam_vol, aff_vol,
                 tz0, tz1, ty0, ty1, tx0, tx1):
        dz, dy, dx = CROP_SHAPE_VX
        hz, hy, hx = dz // 2, dy // 2, dx // 2

        _t0 = time.time()

        # padded seg tile (for frag masks)
        self.seg_o = (tz0 - hz, ty0 - hy, tx0 - hx)
        oz, oy, ox = self.seg_o
        self.seg_tile = _safe_read(
            seg_vol,
            tz0 - hz, tz1 + hz + (dz % 2),
            ty0 - hy, ty1 + hy + (dy % 2),
            tx0 - hx, tx1 + hx + (dx % 2),
        )  # uint64
        print(f"  seg   {time.time()-_t0:.1f}s  shape={self.seg_tile.shape}", flush=True)

        # padded raw tile (offset-adjusted)
        _t1 = time.time()
        roz, roy, rox = RAW_OFFSET_VX
        self.raw_o = (tz0 - hz, ty0 - hy, tx0 - hx)  # tile origin in seg coords
        self.raw_tile = _safe_read(
            raw_vol,
            tz0 - hz + roz, tz1 + hz + (dz % 2) + roz,
            ty0 - hy + roy, ty1 + hy + (dy % 2) + roy,
            tx0 - hx + rox, tx1 + hx + (dx % 2) + rox,
        ).astype(np.float32)  # uint8/uint16 raw
        print(f"  raw   {time.time()-_t1:.1f}s  shape={self.raw_tile.shape}", flush=True)

        self.sam_tile = None
        if sam_vol is not None:
            _t2 = time.time()
            soz, soy, sox = SAM4EM_OFFSET_VX
            self.sam_tile = np.clip(_safe_read(
                sam_vol,
                tz0 - hz + soz, tz1 + hz + (dz % 2) + soz,
                ty0 - hy + soy, ty1 + hy + (dy % 2) + soy,
                tx0 - hx + sox, tx1 + hx + (dx % 2) + sox,
            ).astype(np.float32) / 255.0, 0.0, 1.0)
            print(f"  sam   {time.time()-_t2:.1f}s  shape={self.sam_tile.shape}", flush=True)

        self.aff_tile = None
        if aff_vol is not None:
            aoz, aoy, aox = AFF_OFFSET_VX
            az0 = tz0 - hz + aoz;  az1 = tz1 + hz + (dz % 2) + aoz
            ay0 = ty0 - hy + aoy;  ay1 = ty1 + hy + (dy % 2) + aoy
            ax0 = tx0 - hx + aox;  ax1 = tx1 + hx + (dx % 2) + aox
            sz, sy, sx = aff_vol.shape[-3:]
            az0c, az1c = max(0, az0), min(sz, az1)
            ay0c, ay1c = max(0, ay0), min(sy, ay1)
            ax0c, ax1c = max(0, ax0), min(sx, ax1)
            out_aff = np.zeros((3, az1 - az0, ay1 - ay0, ax1 - ax0), dtype=np.float32)
            if az0c < az1c and ay0c < ay1c and ax0c < ax1c:
                # Read all 3 channels in one zarr call — avoids decompressing the
                # (3, Z, Y, X) chunk 3 separate times.
                block = np.array(aff_vol[:, az0c:az1c, ay0c:ay1c, ax0c:ax1c], dtype=np.float32)
                out_aff[:,
                        az0c - az0:az1c - az0,
                        ay0c - ay0:ay1c - ay0,
                        ax0c - ax0:ax1c - ax0] = block / 255.0
            self.aff_tile = out_aff  # (3, Z, Y, X) float32
            print(f"  aff   {time.time()-_t0:.1f}s total  shape={self.aff_tile.shape}", flush=True)

    def extract_crops_batch(self,
                            czs: np.ndarray, cys: np.ndarray, cxs: np.ndarray,
                            uids: np.ndarray, vids: np.ndarray,
                            ) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                       np.ndarray, np.ndarray, np.ndarray]:
        """
        Vectorised extraction of N crops from the in-memory tile.

        Returns:
            crops        — (N, C, dz, dy, dx) float32  (C excludes contact_zone)
            n_vox_u      — (N,) int32
            n_vox_v      — (N,) int32
            brightness_u — (N,) float32  (nan where n_vox_u==0)
            brightness_v — (N,) float32
            skip         — (N,) bool
        """
        dz, dy, dx = CROP_SHAPE_VX
        hz, hy, hx = dz // 2, dy // 2, dx // 2
        n_total = dz * dy * dx
        N = len(czs)

        oz, oy, ox = self.seg_o
        lzs = czs - oz
        lys = cys - oy
        lxs = cxs - ox

        roz, roy, rox = self.raw_o
        rlzs = czs - roz
        rlys = cys - roy
        rlxs = cxs - rox

        n_ch = 3 + int(self.sam_tile is not None) + (3 if self.aff_tile is not None else 0)
        crops = np.zeros((N, n_ch, dz, dy, dx), dtype=np.float32)
        n_vox_u = np.zeros(N, dtype=np.int32)
        n_vox_v = np.zeros(N, dtype=np.int32)
        brightness_u = np.full(N, np.nan, dtype=np.float32)
        brightness_v = np.full(N, np.nan, dtype=np.float32)
        skip = np.zeros(N, dtype=bool)

        if _HAVE_NUMBA:
            _extract_crops_numba(
                self.seg_tile, self.raw_tile,
                lzs, lys, lxs, rlzs, rlys, rlxs,
                uids, vids, dz, dy, dx,
                crops[:, 0], crops[:, 1], crops[:, 2],
                n_vox_u, n_vox_v, brightness_u, brightness_v, skip,
            )
            brightness_u[n_vox_u == 0] = np.nan
            brightness_v[n_vox_v == 0] = np.nan
        else:
            for i in range(N):
                lz, ly, lx = int(lzs[i]), int(lys[i]), int(lxs[i])
                seg_crop = self.seg_tile[lz - hz:lz - hz + dz,
                                         ly - hy:ly - hy + dy,
                                         lx - hx:lx - hx + dx]
                mu = (seg_crop == uids[i]).view(np.uint8)
                mv = (seg_crop == vids[i]).view(np.uint8)
                nu = int(mu.sum()); nv = int(mv.sum())
                n_vox_u[i] = nu;   n_vox_v[i] = nv
                if nu == 0 or nv == 0 or nu == n_total or nv == n_total:
                    skip[i] = True
                rlz, rly, rlx = int(rlzs[i]), int(rlys[i]), int(rlxs[i])
                raw_crop = self.raw_tile[rlz - hz:rlz - hz + dz,
                                         rly - hy:rly - hy + dy,
                                         rlx - hx:rlx - hx + dx]
                if raw_crop.shape != (dz, dy, dx):
                    raw_crop = np.zeros((dz, dy, dx), dtype=np.float32)
                rmin = raw_crop.min()
                raw_norm = (raw_crop - rmin) / (raw_crop.max() - rmin + 1e-6)
                if nu > 0: brightness_u[i] = float(raw_norm[mu > 0].mean())
                if nv > 0: brightness_v[i] = float(raw_norm[mv > 0].mean())
                crops[i, 0] = raw_norm
                crops[i, 1] = mu.astype(np.float32)
                crops[i, 2] = mv.astype(np.float32)

        ch = 3
        if self.sam_tile is not None:
            _extract_channel_crops(self.sam_tile, lzs, lys, lxs, dz, dy, dx, crops, ch)
            ch += 1
        if self.aff_tile is not None:
            for c in range(3):
                _extract_channel_crops(self.aff_tile[c], lzs, lys, lxs, dz, dy, dx, crops, ch + c)

        return crops, n_vox_u, n_vox_v, brightness_u, brightness_v, skip


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Fragment-size confidence adjustment
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _adjust_logits_vec(logits: np.ndarray,
                       n_u: np.ndarray, n_v: np.ndarray,
                       br_u: np.ndarray, br_v: np.ndarray,
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised version of _adjust_logit — operates on full arrays at once."""
    adj   = logits.copy()
    lc    = np.zeros(len(logits), dtype=bool)

    both_absent = (n_u == 0) & (n_v == 0)
    one_absent  = ((n_u == 0) | (n_v == 0)) & ~both_absent

    adj[both_absent] = 0.0
    lc[both_absent]  = True
    adj[one_absent] *= 0.5
    lc[one_absent]   = True

    u_small = n_u < MIN_VOXELS
    v_small = n_v < MIN_VOXELS
    u_dark  = (~np.isnan(br_u)) & (br_u < DARK_THRESHOLD)
    v_dark  = (~np.isnan(br_v)) & (br_v < DARK_THRESHOLD)

    both_bad = (u_small & u_dark) & (v_small & v_dark)
    one_bad  = ((u_small & u_dark) | (v_small & v_dark)) & ~both_bad

    adj[both_bad] *= 0.3;  lc[both_bad] = True
    adj[one_bad]  *= 0.6;  lc[one_bad]  = True
    lc[u_small | v_small] = True

    return adj, lc


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MongoDB helpers (reused from v5/infer_chunk.py)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _nm_to_vox(z_nm, y_nm, x_nm):
    return (
        (z_nm - WORLD_OFFSET_NM[0]) / VOXEL_RES_NM[0],
        (y_nm - WORLD_OFFSET_NM[1]) / VOXEL_RES_NM[1],
        (x_nm - WORLD_OFFSET_NM[2]) / VOXEL_RES_NM[2],
    )


def _get_edges_in_bbox_from_mongo(z0, z1, y0, y1, x0, x1) -> pd.DataFrame:
    """Query MongoDB for SVs and edges in the given voxel bounding box."""
    from pymongo import MongoClient
    from tqdm import tqdm

    z0_nm = int(z0 * VOXEL_RES_NM[0] + WORLD_OFFSET_NM[0])
    z1_nm = int(z1 * VOXEL_RES_NM[0] + WORLD_OFFSET_NM[0])
    y0_nm = int(y0 * VOXEL_RES_NM[1] + WORLD_OFFSET_NM[1])
    y1_nm = int(y1 * VOXEL_RES_NM[1] + WORLD_OFFSET_NM[1])
    x0_nm = int(x0 * VOXEL_RES_NM[2] + WORLD_OFFSET_NM[2])
    x1_nm = int(x1 * VOXEL_RES_NM[2] + WORLD_OFFSET_NM[2])

    client = MongoClient(MONGO_URI)
    db = client[MONGO_DB]

    docs = list(db[MONGO_SV_COL].find(
        {SV_FIELD_CZ: {"$gte": z0_nm, "$lt": z1_nm},
         SV_FIELD_CY: {"$gte": y0_nm, "$lt": y1_nm},
         SV_FIELD_CX: {"$gte": x0_nm, "$lt": x1_nm}},
        projection={SV_FIELD_ID: 1, SV_FIELD_CX: 1, SV_FIELD_CY: 1, SV_FIELD_CZ: 1, "_id": 0},
    ))
    sv_meta = {}
    for d in docs:
        cz_v, cy_v, cx_v = _nm_to_vox(d[SV_FIELD_CZ], d[SV_FIELD_CY], d[SV_FIELD_CX])
        sv_meta[int(d[SV_FIELD_ID])] = (cz_v, cy_v, cx_v)
    print(f"  {len(sv_meta):,} SVs in bbox")

    sv_list = list(sv_meta.keys())
    BATCH = 10_000
    seen, rows = set(), []
    proj = {EDGE_FIELD_U: 1, EDGE_FIELD_V: 1, EDGE_FIELD_SCORE: 1, "_id": 0}
    for i in tqdm(range(0, len(sv_list), BATCH), desc="edge batches"):
        batch = sv_list[i:i + BATCH]
        for doc in db[MONGO_EDGE_COL].find({EDGE_FIELD_U: {"$in": batch}},
                                            projection=proj, batch_size=50_000):
            u, v = int(doc[EDGE_FIELD_U]), int(doc[EDGE_FIELD_V])
            key = (min(u, v), max(u, v))
            if key in seen or u not in sv_meta or v not in sv_meta:
                continue
            seen.add(key)
            mu, mv = sv_meta[u], sv_meta[v]
            rows.append({
                "sv_u": u, "sv_v": v,
                "cz_u": mu[0], "cy_u": mu[1], "cx_u": mu[2],
                "cz_v": mv[0], "cy_v": mv[1], "cx_v": mv[2],
                "contact_cz": (mu[0] + mv[0]) / 2,
                "contact_cy": (mu[1] + mv[1]) / 2,
                "contact_cx": (mu[2] + mv[2]) / 2,
                "contact_area": float(doc[EDGE_FIELD_SCORE]),
            })
    client.close()
    print(f"  {len(rows):,} edges found")
    return pd.DataFrame(rows)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Core inference engine
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _load_tile(seg_vol, raw_vol, sam_vol, aff_vol,
               tz0, tz1, ty0, ty1, tx0, tx1):
    return TileCache(seg_vol, raw_vol, sam_vol, aff_vol,
                     tz0, tz1, ty0, ty1, tx0, tx1)


def run_inference(
    model: torch.nn.Module,
    edges_df: pd.DataFrame,
    seg_vol, raw_vol, sam_vol, aff_vol,
    batch_size: int = 128,
    device: torch.device = torch.device("cpu"),
    seg_chunk_shape: tuple = (100, 500, 500),
    min_sv_voxels: int = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Run model inference on edges_df, grouped by frag zarr tile for efficiency.

    Returns edges_df with new columns:
        p_merge, p_merge_adj, n_vox_u, n_vox_v,
        brightness_u, brightness_v, low_confidence
    """
    cz_chunk, cy_chunk, cx_chunk = seg_chunk_shape

    edges_df = edges_df.copy()
    edges_df["tile_z"] = (edges_df["contact_cz"] // cz_chunk).astype(int)
    edges_df["tile_y"] = (edges_df["contact_cy"] // cy_chunk).astype(int)
    edges_df["tile_x"] = (edges_df["contact_cx"] // cx_chunk).astype(int)

    edges_df = edges_df.sort_values(["tile_z", "tile_y", "tile_x"]).reset_index(drop=True)
    tile_groups = list(edges_df.groupby(["tile_z", "tile_y", "tile_x"]))
    n_tiles = len(tile_groups)

    out_logits       = np.zeros(len(edges_df), dtype=np.float32)
    out_logits_adj   = np.zeros(len(edges_df), dtype=np.float32)
    out_nvox_u       = np.zeros(len(edges_df), dtype=np.int32)
    out_nvox_v       = np.zeros(len(edges_df), dtype=np.int32)
    out_brightness_u = np.full(len(edges_df), np.nan, dtype=np.float32)
    out_brightness_v = np.full(len(edges_df), np.nan, dtype=np.float32)
    out_low_conf     = np.zeros(len(edges_df), dtype=bool)
    # Tracks indices dropped by min_sv_voxels so they can be excluded from output
    size_filtered_idxs: list[np.ndarray] = []

    _ck_z, _ck_y, _ck_x = CONTACT_STRUCT.shape
    t_start = time.time()

    def _tile_coords(tile_num):
        (tz, ty, tx), _ = tile_groups[tile_num]
        return (int(tz * cz_chunk), int(tz * cz_chunk) + cz_chunk,
                int(ty * cy_chunk), int(ty * cy_chunk) + cy_chunk,
                int(tx * cx_chunk), int(tx * cx_chunk) + cx_chunk)

    # Tile prefetch uses a dedicated thread; CPU extraction runs in main thread
    # to avoid GIL contention with numba parallel kernels.
    with ThreadPoolExecutor(max_workers=1) as tile_pool:
        fut = tile_pool.submit(_load_tile, seg_vol, raw_vol, sam_vol, aff_vol,
                               *_tile_coords(0))

        for tile_num in range(n_tiles):
            t_tile = time.time()
            tile = fut.result()
            t_load = time.time() - t_tile

            if tile_num + 1 < n_tiles:
                fut = tile_pool.submit(_load_tile, seg_vol, raw_vol, sam_vol, aff_vol,
                                       *_tile_coords(tile_num + 1))

            _, group = tile_groups[tile_num]

            # Count voxels per SV in the loaded seg tile — free since we already
            # have the array in RAM. Use this to skip tiny-fragment edges entirely.
            if min_sv_voxels is not None:
                tile_ids, tile_counts = np.unique(tile.seg_tile, return_counts=True)
                tile_sv_sizes = dict(zip(tile_ids.tolist(), tile_counts.tolist()))
                sv_u_arr = group["sv_u"].to_numpy(dtype=np.int64)
                sv_v_arr = group["sv_v"].to_numpy(dtype=np.int64)
                u_counts = np.array([tile_sv_sizes.get(int(u), 0) for u in sv_u_arr], dtype=np.int32)
                v_counts = np.array([tile_sv_sizes.get(int(v), 0) for v in sv_v_arr], dtype=np.int32)
                size_keep = (u_counts >= min_sv_voxels) & (v_counts >= min_sv_voxels)
                n_size_dropped = int((~size_keep).sum())
                if n_size_dropped > 0:
                    dropped_idxs = group.index.to_numpy()[~size_keep]
                    size_filtered_idxs.append(dropped_idxs)
                    group = group[size_keep]
                    if verbose:
                        print(f"  tile {tile_num+1}/{n_tiles}  "
                              f"size filter: dropped {n_size_dropped:,} small-SV edges  "
                              f"({len(group):,} remain)", flush=True)

            czs_all  = group["contact_cz"].to_numpy(dtype=np.int64)
            cys_all  = group["contact_cy"].to_numpy(dtype=np.int64)
            cxs_all  = group["contact_cx"].to_numpy(dtype=np.int64)
            uids_all = group["sv_u"].to_numpy(dtype=np.int64)
            vids_all = group["sv_v"].to_numpy(dtype=np.int64)
            idxs_all = group.index.to_numpy()

            # Extract crops and forward in the same batch_size loop so peak RAM is
            # one batch of crops at a time (~270 MB) rather than all crops at once.
            # CPU extraction of batch[i+1] is pipelined with GPU forward on batch[i]
            # via a background thread, hiding extraction latency behind GPU compute.
            n_skipped = 0
            n_total   = len(idxs_all)
            n_batches = (n_total + batch_size - 1) // batch_size

            def _extract(s):
                e = min(s + batch_size, n_total)
                return tile.extract_crops_batch(
                    czs_all[s:e], cys_all[s:e], cxs_all[s:e],
                    uids_all[s:e], vids_all[s:e])

            with ThreadPoolExecutor(max_workers=1) as extract_pool:
                # Pre-submit first batch so it's ready when the loop starts
                next_fut = extract_pool.submit(_extract, 0)

                for chunk_i, s in enumerate(range(0, n_total, batch_size)):
                    e    = min(s + batch_size, n_total)
                    idxs = idxs_all[s:e]

                    # Get current batch result (already computing while previous GPU step ran)
                    crops_t, n_u_t, n_v_t, br_u_t, br_v_t, skip_t = next_fut.result()

                    # Immediately kick off extraction of next batch in background
                    next_s = s + batch_size
                    if next_s < n_total:
                        next_fut = extract_pool.submit(_extract, next_s)

                    if verbose and (chunk_i % 100 == 0 or chunk_i == n_batches - 1):
                        elapsed = time.time() - t_start
                        print(f"  tile {tile_num+1}/{n_tiles}  "
                              f"batch {chunk_i+1}/{n_batches}  "
                              f"elapsed={elapsed:.0f}s",
                              flush=True)

                    n_skipped += int(skip_t.sum())

                    skip_idxs = idxs[skip_t]
                    out_nvox_u[skip_idxs]       = n_u_t[skip_t]
                    out_nvox_v[skip_idxs]       = n_v_t[skip_t]
                    out_brightness_u[skip_idxs] = br_u_t[skip_t]
                    out_brightness_v[skip_idxs] = br_v_t[skip_t]
                    out_low_conf[skip_idxs]     = True

                    keep = ~skip_t
                    if keep.any():
                        keep_idxs = idxs[keep]
                        crops_np  = np.ascontiguousarray(crops_t[keep])
                        del crops_t
                        batch = torch.from_numpy(crops_np).pin_memory().to(device, non_blocking=True)
                        del crops_np
                        batch = _insert_contact_zone(batch, _ck_z, _ck_y, _ck_x)
                        if isinstance(model, MergeSplitNetV2):
                            batch = insert_edt_channels(batch)
                        with torch.no_grad(), torch.autocast(device.type,
                                                             enabled=device.type == "cuda"):
                            out = model(batch)
                            logits_k = (out[0] if isinstance(out, tuple) else out).cpu().numpy().ravel()
                        del batch

                        adj_k, lc_k = _adjust_logits_vec(
                            logits_k, n_u_t[keep], n_v_t[keep], br_u_t[keep], br_v_t[keep])

                        out_logits[keep_idxs]       = logits_k
                        out_logits_adj[keep_idxs]   = adj_k
                        out_nvox_u[keep_idxs]       = n_u_t[keep]
                        out_nvox_v[keep_idxs]       = n_v_t[keep]
                        out_brightness_u[keep_idxs] = br_u_t[keep]
                        out_brightness_v[keep_idxs] = br_v_t[keep]
                        out_low_conf[keep_idxs]     = lc_k
                    else:
                        del crops_t

            del tile

            if verbose:
                elapsed = time.time() - t_start
                eta = elapsed / (tile_num + 1) * (n_tiles - tile_num - 1)
                print(f"  tile {tile_num+1}/{n_tiles}  "
                      f"load={t_load*1e3:.0f}ms  "
                      f"edges={len(group):,}  skip={n_skipped}  "
                      f"elapsed={elapsed:.0f}s  eta={eta:.0f}s",
                      flush=True)

    edges_df["p_merge"]        = torch.sigmoid(torch.from_numpy(out_logits)).numpy()
    edges_df["p_merge_adj"]    = torch.sigmoid(torch.from_numpy(out_logits_adj)).numpy()
    edges_df["n_vox_u"]        = out_nvox_u
    edges_df["n_vox_v"]        = out_nvox_v
    edges_df["brightness_u"]   = out_brightness_u
    edges_df["brightness_v"]   = out_brightness_v
    edges_df["low_confidence"] = out_low_conf

    edges_df = edges_df.drop(columns=["tile_z", "tile_y", "tile_x"])

    if size_filtered_idxs:
        all_dropped = np.concatenate(size_filtered_idxs)
        n_before = len(edges_df)
        edges_df = edges_df.drop(index=all_dropped).reset_index(drop=True)
        if verbose:
            print(f"  size filter total: removed {len(all_dropped):,} rows  "
                  f"({n_before:,} → {len(edges_df):,})", flush=True)

    return edges_df


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Entry point
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True,
                    help="Path to best.pt from v6 train.py")
    ap.add_argument("--out", default=None,
                    help="Output parquet path (default: <checkpoint_dir>/v6_preds.parquet)")
    ap.add_argument("--batch-size",  type=int,   default=128,
                    help="Inference batch size (default: 128).")
    ap.add_argument("--device",      type=str,   default="cuda",
                    help="PyTorch device string, e.g. cuda:0 (default: cuda).")

    # ── input mode (pick one) ─────────────────────────────────────────────
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--parquet",
                     help="Single chunk_*.parquet for a quick single-chunk test. "
                          "Must have columns: sv_u, sv_v, contact_cz/cy/cx, "
                          "cz_u/cy_u/cx_u, cz_v/cy_v/cx_v")
    grp.add_argument("--all-edges-parquet",
                     help="Full edges parquet (e.g. edges_labeled.parquet)")
    grp.add_argument("--bbox",
                     help="z0,z1,y0,y1,x0,x1 in seg voxels — queries MongoDB")

    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load model — auto-detect v1 vs v2 and architecture flags from checkpoint
    ckpt  = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model_version = ckpt.get("model_version", "v1")
    if model_version == "v2":
        _sd_keys      = [k.removeprefix("_orig_mod.") for k in ckpt["model"].keys()]
        _n_iso        = ckpt.get("n_iso", 1 if any(k.startswith("iso.") for k in _sd_keys) else 0)
        _contact_pool = ckpt.get("contact_pool", False)
        model = MergeSplitNetV2(n_iso=_n_iso, contact_pool=_contact_pool)
    else:
        model = MergeSplitNet()
    sd = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    print(f"Loaded: {args.checkpoint}  (iter {ckpt.get('iteration','?')}  model={model_version})")
    if model_version == "v2":
        print(f"  n_iso={_n_iso}  contact_pool={_contact_pool}")
    print(f"Channels: {ckpt.get('channel_names', '?')}")

    # Build edge table
    if args.parquet:
        print(f"\nSingle-chunk test from: {args.parquet}")
        edges_df = pd.read_parquet(args.parquet)
        # Standardise column names: chunk parquets use contact_cz/cy/cx
        for col in ("contact_cz", "contact_cy", "contact_cx"):
            if col not in edges_df.columns:
                raise ValueError(f"Missing column {col} in parquet")
        print(f"  {len(edges_df):,} edges")

    elif args.all_edges_parquet:
        print(f"\nFull parquet: {args.all_edges_parquet}")
        edges_df = pd.read_parquet(args.all_edges_parquet)
        print(f"  {len(edges_df):,} edges")

    else:
        z0, z1, y0, y1, x0, x1 = [int(v) for v in args.bbox.split(",")]
        print(f"\nMongoDB query bbox z=[{z0},{z1}) y=[{y0},{y1}) x=[{x0},{x1})")
        edges_df = _get_edges_in_bbox_from_mongo(z0, z1, y0, y1, x0, x1)

    if edges_df.empty:
        print("No edges to process.")
        return

    # Open volumes
    print("\nOpening zarr volumes...")
    seg_vol, raw_vol, sam_vol, aff_vol = _open_volumes()
    print(f"  frag chunks: {seg_vol.chunks}")
    seg_chunk_shape = seg_vol.chunks   # (100, 500, 500)

    # Run inference
    print(f"\nRunning inference on {len(edges_df):,} edges...")
    result = run_inference(
        model, edges_df, seg_vol, raw_vol, sam_vol, aff_vol,
        batch_size=args.batch_size,
        device=device,
        seg_chunk_shape=seg_chunk_shape,
        verbose=True,
    )

    # Summary stats
    pma = result["p_merge_adj"].values
    lc  = result["low_confidence"].values
    print(f"\n── Predictions ──")
    print(f"  total edges:      {len(result):,}")
    print(f"  low_confidence:   {lc.sum():,}  ({100*lc.mean():.1f}%)")
    print(f"  p_merge_adj>0.5:  {(pma > 0.5).sum():,}  (predicted merge)")
    print(f"  p_merge_adj≤0.5:  {(pma <= 0.5).sum():,}  (predicted split)")
    print(f"  mean p_merge_adj: {pma.mean():.3f}")
    print(f"  n_vox_u median:   {result['n_vox_u'].median():.0f}")
    print(f"  n_vox_v median:   {result['n_vox_v'].median():.0f}")

    # Save
    out = args.out or str(Path(args.checkpoint).parent / "v6_predictions.parquet")
    result.to_parquet(out, index=False)
    print(f"\nWrote {out}  ({len(result):,} rows)")


if __name__ == "__main__":
    main()
