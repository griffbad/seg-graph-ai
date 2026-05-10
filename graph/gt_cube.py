"""
gt_cube.py — one-time pre-run: derive edge labels from a hand-painted GT cube.

Given a small annotated cube (raw EM zarr + hand-painted label zarr), this
script:

  1. Verifies the small raw zarr matches the large dataset raw zarr at the
     given physical location (sample-based pixel comparison).
  2. Shrinks the working region to the labeled zarr's extent — labels are
     typically smaller than the raw cube, so the effective bounding box and
     all subsequent coordinate math is adjusted to the label footprint.
  3. Reads the fragment (supervoxel) zarr for the labeled region and
     majority-votes each fragment ID onto a GT object label.
  4. Queries MongoDB for edges whose both SV centroids fall inside the labeled
     box and assigns merge=1 (same GT object) or split=0 (different GT objects).
  5. Writes a parquet whose columns match edges_labeled.parquet, ready to be
     merged in for training or used stand-alone for the active learning loop.

Coordinate convention
─────────────────────
All physical coordinates are (Z, Y, X) in nm, matching world_offset_nm in
config.py.  --location-nm is the physical origin of the small raw zarr.

    frag_voxel = (nm − world_offset_nm) / VOXEL_RES_NM
    raw_voxel  = frag_voxel + raw_offset_vx          (from DatastackConfig)

--label-offset-vx is a (Z, Y, X) voxel shift of the label zarr origin
within the raw zarr (default 0 0 0, i.e. labels start at the same corner).

Usage
─────
    python gt_cube.py \\
        --name cube1 \\
        --location-nm 99650 -12410 450410 \\
        --raw-zarr /path/to/cube_raw.zarr \\
        --label-zarr /path/to/cube_labels.zarr \\
        --datastack my_dataset

    # labels offset 10 voxels in Z, 50 in Y/X within the raw:
        --label-offset-vx 10 50 50

    # skip raw verification (if you already trust the location):
        --skip-verify
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import zarr
from pymongo import MongoClient
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from config import DATASTACKS, VOXEL_RES_NM, PIPELINE_WORKERS


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Helpers
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _ts(t0: float, msg: str) -> None:
    print(f"  ✓ {msg}  ({time.time()-t0:.1f}s)", flush=True)


def _auto_array(zarr_path: str | Path) -> str:
    """Return the first array name found in a zarr store."""
    z = zarr.open(str(zarr_path), mode="r")
    for candidate in ("raw", "RAW", "labels", "seg", "frags", "data", "0"):
        if candidate in z:
            return candidate
    keys = [k for k in z.keys()]
    if not keys:
        raise ValueError(f"No arrays found in {zarr_path}")
    return keys[0]


def _nm_to_frag_vx(nm_zyx: tuple, ds) -> tuple[int, int, int]:
    return tuple(
        int(round((nm - off) / res))
        for nm, off, res in zip(nm_zyx, ds.world_offset_nm, VOXEL_RES_NM)
    )


def _frag_vx_to_nm(vx_zyx: tuple, ds) -> tuple[float, float, float]:
    return tuple(
        vx * res + off
        for vx, res, off in zip(vx_zyx, VOXEL_RES_NM, ds.world_offset_nm)
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Step 1 – raw verification
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _verify_raw(
    small_raw_path: Path,
    raw_array: str,
    large_raw_vol,
    raw_vx_origin: tuple[int, int, int],
    n_samples: int = 10_000,
) -> float:
    """
    Sample n_samples voxels from the small raw zarr and compare them to the
    corresponding voxels in the large raw zarr at raw_vx_origin.

    Returns the fraction of sampled voxels that match exactly.
    Raises RuntimeError if the mismatch rate exceeds 1 %.
    """
    small = zarr.open(str(small_raw_path), mode="r")[raw_array]
    Z, Y, X = small.shape[:3]
    oz, oy, ox = raw_vx_origin

    rng    = np.random.default_rng(0)
    idx_z  = rng.integers(0, Z, n_samples)
    idx_y  = rng.integers(0, Y, n_samples)
    idx_x  = rng.integers(0, X, n_samples)

    # Read small zarr at sample points
    small_arr = np.array(small[:Z, :Y, :X])   # load into RAM once
    vals_small = small_arr[idx_z, idx_y, idx_x].astype(np.int64)

    # Read large zarr — sort by z so we minimise chunk re-reads
    order   = np.argsort(idx_z)
    zs      = idx_z[order];  ys = idx_y[order];  xs = idx_x[order]
    vals_large = np.empty(n_samples, dtype=np.int64)

    z_uniq, z_inv = np.unique(zs, return_inverse=True)
    pos = 0
    for ui, z_local in enumerate(z_uniq):
        mask_ui = z_inv == ui
        cnt     = mask_ui.sum()
        slice_  = np.array(large_raw_vol[oz + z_local, oy:oy+Y, ox:ox+X]).astype(np.int64)
        vals_large[order[pos:pos+cnt]] = slice_[ys[mask_ui], xs[mask_ui]]
        pos += cnt

    match_frac = float((vals_small == vals_large).sum()) / n_samples
    if match_frac < 0.99:
        raise RuntimeError(
            f"Raw verification FAILED: only {match_frac*100:.1f}% of sampled voxels "
            f"match the large raw zarr at {raw_vx_origin}.  "
            f"Check --location-nm or --datastack."
        )
    return match_frac


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Step 2 – fragment → GT majority vote
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _frag_to_gt(
    frag_region: np.ndarray,
    label_region: np.ndarray,
    min_overlap: float = 0.5,
) -> dict[int, int]:
    """
    Majority-vote each fragment ID to a GT object label.

    Parameters
    ----------
    frag_region   : uint64 (Z, Y, X) — supervoxel IDs from the frag zarr
    label_region  : integer (Z, Y, X) — painted GT labels (0 = background)
    min_overlap   : fragment must have ≥ this fraction of its visible voxels
                    in one GT label to be assigned; others are excluded as
                    ambiguous boundary fragments

    Returns
    -------
    dict  { frag_id (int) : gt_label (int) }  — excludes background & ambiguous
    """
    assert frag_region.shape == label_region.shape, (
        f"Shape mismatch: frag {frag_region.shape} vs label {label_region.shape}"
    )

    frag_flat  = frag_region.ravel().astype(np.int64)
    label_flat = label_region.ravel().astype(np.int64)

    # Drop voxels where either layer is background
    mask = (frag_flat != 0) & (label_flat != 0)
    frag_flat  = frag_flat[mask]
    label_flat = label_flat[mask]

    if len(frag_flat) == 0:
        print("  WARNING: no non-background overlap between frag and label zarrs",
              flush=True)
        return {}

    # Majority vote per fragment using pandas groupby
    df = pd.DataFrame({"frag": frag_flat, "gt": label_flat})
    sv_gt: dict[int, int] = {}
    n_ambiguous = 0

    for fid, grp in df.groupby("frag", sort=False):
        counts    = grp["gt"].value_counts()
        best_gt   = int(counts.index[0])
        frac      = counts.iloc[0] / len(grp)
        if frac >= min_overlap:
            sv_gt[int(fid)] = best_gt
        else:
            n_ambiguous += 1

    if n_ambiguous:
        print(f"  {n_ambiguous:,} ambiguous fragments (overlap < {min_overlap:.2f}) — excluded",
              flush=True)

    return sv_gt


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Step 3 – query edges and label them
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _query_and_label_edges(
    sv_gt: dict[int, int],
    ds,
    label_nm_lo: tuple[float, float, float],
    label_nm_hi: tuple[float, float, float],
    weight: float,
    source: str,
) -> pd.DataFrame:
    """
    Find all edges in MongoDB whose both SV centroids fall inside the labeled
    bounding box, then assign merge/split labels via sv_gt.

    MongoDB centroid fields are in nm (Z→center_z, Y→center_y, X→center_x).
    Only edges where both endpoints have a GT assignment are kept.
    """
    zlo, ylo, xlo = label_nm_lo
    zhi, yhi, xhi = label_nm_hi

    # ── Query SVs in bounding box ─────────────────────────────────────────────
    t0     = time.time()
    client = MongoClient(ds.mongo_uri)
    sv_col = client[ds.mongo_db][ds.mongo_sv_col]

    proj = {
        ds.sv_field_id: 1, ds.sv_field_cx: 1,
        ds.sv_field_cy: 1, ds.sv_field_cz: 1, "_id": 0,
    }
    if ds.sv_field_size:
        proj[ds.sv_field_size] = 1

    # MongoDB stores X→center_x, Y→center_y, Z→center_z in nm
    sv_docs = list(sv_col.find(
        {
            ds.sv_field_cz: {"$gte": zlo, "$lte": zhi},
            ds.sv_field_cy: {"$gte": ylo, "$lte": yhi},
            ds.sv_field_cx: {"$gte": xlo, "$lte": xhi},
        },
        projection=proj,
    ))
    client.close()
    _ts(t0, f"{len(sv_docs):,} SVs found in labeled bounding box")

    if not sv_docs:
        return pd.DataFrame()

    # ── Build SV metadata dict ────────────────────────────────────────────────
    sv_meta: dict[int, dict] = {}
    for doc in sv_docs:
        sv_meta[int(doc[ds.sv_field_id])] = {
            "cx": (doc[ds.sv_field_cx] - ds.world_offset_nm[2]) / VOXEL_RES_NM[2],
            "cy": (doc[ds.sv_field_cy] - ds.world_offset_nm[1]) / VOXEL_RES_NM[1],
            "cz": (doc[ds.sv_field_cz] - ds.world_offset_nm[0]) / VOXEL_RES_NM[0],
            "size": (int(doc[ds.sv_field_size]) if ds.sv_field_size else 0),
        }

    sv_ids_in_box = set(sv_meta.keys())
    # Only keep SVs that have a GT assignment
    sv_ids_labeled = sv_ids_in_box & set(sv_gt.keys())
    print(f"  SVs with GT assignment: {len(sv_ids_labeled):,} / {len(sv_ids_in_box):,}",
          flush=True)

    if not sv_ids_labeled:
        print("  WARNING: no SV IDs overlap with the frag zarr GT assignments",
              flush=True)
        return pd.DataFrame()

    # ── Query edges incident to labeled SVs ───────────────────────────────────
    t0       = time.time()
    edge_col = MongoClient(ds.mongo_uri)[ds.mongo_db][ds.mongo_edge_col]
    edge_proj = {
        ds.edge_field_u: 1, ds.edge_field_v: 1,
        ds.edge_field_score: 1, "_id": 0,
    }

    BATCH   = 10_000
    sv_list = list(sv_ids_labeled)
    seen    = set()
    rows    = []

    for i in tqdm(range(0, len(sv_list), BATCH), desc="  edge batches"):
        batch = sv_list[i : i + BATCH]
        for doc in edge_col.find(
            {ds.edge_field_u: {"$in": batch}},
            projection=edge_proj,
            batch_size=50_000,
        ):
            u = int(doc[ds.edge_field_u])
            v = int(doc[ds.edge_field_v])
            # Both endpoints must be inside the box and have GT assignments
            if v not in sv_ids_labeled:
                continue
            key = (min(u, v), max(u, v))
            if key in seen:
                continue
            seen.add(key)
            rows.append({
                "sv_u":        u,
                "sv_v":        v,
                "merge_score": float(doc[ds.edge_field_score]),
            })

    _ts(t0, f"{len(rows):,} candidate edges fetched")

    if not rows:
        return pd.DataFrame()

    edges = pd.DataFrame(rows)

    # ── Attach SV metadata ────────────────────────────────────────────────────
    for side, sfx in [("sv_u", "u"), ("sv_v", "v")]:
        cx_map  = {sid: m["cx"]   for sid, m in sv_meta.items()}
        cy_map  = {sid: m["cy"]   for sid, m in sv_meta.items()}
        cz_map  = {sid: m["cz"]   for sid, m in sv_meta.items()}
        sz_map  = {sid: m["size"] for sid, m in sv_meta.items()}
        edges[f"cx_{sfx}"]   = edges[side].map(cx_map)
        edges[f"cy_{sfx}"]   = edges[side].map(cy_map)
        edges[f"cz_{sfx}"]   = edges[side].map(cz_map)
        edges[f"size_{sfx}"] = edges[side].map(sz_map).fillna(0).astype(np.int64)

    edges["contact_cx"] = (edges["cx_u"] + edges["cx_v"]) / 2.0
    edges["contact_cy"] = (edges["cy_u"] + edges["cy_v"]) / 2.0
    edges["contact_cz"] = (edges["cz_u"] + edges["cz_v"]) / 2.0

    # ── Compute degree within this edge set ───────────────────────────────────
    deg = pd.concat([edges["sv_u"], edges["sv_v"]]).value_counts()
    edges["degree_u"] = edges["sv_u"].map(deg).fillna(1).astype(np.int32)
    edges["degree_v"] = edges["sv_v"].map(deg).fillna(1).astype(np.int32)

    # ── Assign GT labels ──────────────────────────────────────────────────────
    edges["gt_u"] = edges["sv_u"].map(sv_gt)
    edges["gt_v"] = edges["sv_v"].map(sv_gt)

    # Drop edges where either SV is ambiguous / unmapped
    before = len(edges)
    edges  = edges.dropna(subset=["gt_u", "gt_v"])
    if len(edges) < before:
        print(f"  Dropped {before - len(edges):,} edges with unmapped GT endpoints",
              flush=True)

    edges["label"]  = (edges["gt_u"] == edges["gt_v"]).astype(np.int8)
    edges["weight"] = weight
    edges["source"] = source
    edges = edges.drop(columns=["gt_u", "gt_v"])

    n_merge = int((edges["label"] == 1).sum())
    n_split = int((edges["label"] == 0).sum())
    print(f"  Labeled edges:  merge={n_merge:,}  split={n_split:,}  "
          f"ratio={n_merge/max(n_split,1):.2f}", flush=True)

    return edges


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Main
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def run(
    name:             str,
    location_nm:      tuple[float, float, float],
    raw_zarr_path:    Path,
    raw_array:        str | None,
    label_zarr_path:  Path,
    label_array:      str | None,
    label_offset_vx:  tuple[int, int, int],
    datastack_name:   str,
    out_path:         Path,
    min_overlap:      float,
    weight:           float,
    verify_samples:   int,
    skip_verify:      bool,
) -> pd.DataFrame:

    ds = next((d for d in DATASTACKS if d.name == datastack_name), None)
    if ds is None:
        raise ValueError(
            f"Datastack '{datastack_name}' not in config.  "
            f"Available: {[d.name for d in DATASTACKS]}"
        )

    if raw_array is None:
        raw_array = _auto_array(raw_zarr_path)
        print(f"  Auto-detected raw array: '{raw_array}'", flush=True)

    if label_array is None:
        label_array = _auto_array(label_zarr_path)
        print(f"  Auto-detected label array: '{label_array}'", flush=True)

    # ── Coordinate math ───────────────────────────────────────────────────────
    # frag voxel origin of the small raw cube
    frag_vx_origin = _nm_to_frag_vx(location_nm, ds)

    # raw voxel origin in the large raw zarr (raw_index = seg_index + raw_offset_vx)
    raw_vx_origin = tuple(f + r for f, r in zip(frag_vx_origin, ds.raw_offset_vx))

    # frag voxel origin of the labeled region (may be offset within the raw)
    label_frag_vx_origin = tuple(f + lo for f, lo in zip(frag_vx_origin, label_offset_vx))

    # Physical bounding box of labeled region (nm)
    label_vol  = zarr.open(str(label_zarr_path), mode="r")[label_array]
    label_shape = label_vol.shape[:3]

    label_nm_lo = _frag_vx_to_nm(label_frag_vx_origin, ds)
    label_nm_hi = tuple(
        lo + sz * res
        for lo, sz, res in zip(label_nm_lo, label_shape, VOXEL_RES_NM)
    )

    print(f"\n══ GT cube '{name}' ═══════════════════════════════════════════", flush=True)
    print(f"  Datastack      : {ds.name}", flush=True)
    print(f"  location_nm    : {location_nm}", flush=True)
    print(f"  frag_vx_origin : {frag_vx_origin}", flush=True)
    print(f"  raw_vx_origin  : {raw_vx_origin}", flush=True)
    print(f"  label_offset_vx: {label_offset_vx}", flush=True)
    print(f"  label_shape    : {label_shape}  (Z Y X voxels)", flush=True)
    print(f"  label_nm_lo    : {tuple(round(v,1) for v in label_nm_lo)}", flush=True)
    print(f"  label_nm_hi    : {tuple(round(v,1) for v in label_nm_hi)}", flush=True)

    # ── Step 1: verify raw ────────────────────────────────────────────────────
    if not skip_verify:
        print(f"\n── Step 1: raw verification ({verify_samples:,} samples) ──────────", flush=True)
        t0 = time.time()
        large_raw = zarr.open(str(ds.raw_zarr_path), mode="r")[ds.raw_zarr_array]
        match_frac = _verify_raw(
            raw_zarr_path, raw_array, large_raw, raw_vx_origin, verify_samples,
        )
        _ts(t0, f"raw match {match_frac*100:.2f}%  ✓")
    else:
        print("\n── Step 1: raw verification SKIPPED ──────────────────────────", flush=True)

    # ── Step 2: frag → GT majority vote ──────────────────────────────────────
    print("\n── Step 2: fragment → GT majority vote ───────────────────────", flush=True)
    t0 = time.time()

    frag_vol = zarr.open(str(ds.seg_zarr_path), mode="r")[ds.seg_zarr_array]
    zlo, ylo, xlo = label_frag_vx_origin
    zhi = zlo + label_shape[0]
    yhi = ylo + label_shape[1]
    xhi = xlo + label_shape[2]

    # Clamp to frag zarr bounds
    fz, fy, fx = frag_vol.shape[:3]
    zlo_c, ylo_c, xlo_c = max(0, zlo), max(0, ylo), max(0, xlo)
    zhi_c, yhi_c, xhi_c = min(fz, zhi), min(fy, yhi), min(fx, xhi)

    if zhi_c <= zlo_c or yhi_c <= ylo_c or xhi_c <= xlo_c:
        raise RuntimeError(
            f"Labeled region {label_frag_vx_origin}→{(zhi,yhi,xhi)} is entirely "
            f"outside the frag zarr (shape {frag_vol.shape}).  Check --location-nm."
        )

    if (zlo_c, ylo_c, xlo_c) != (zlo, ylo, xlo) or \
       (zhi_c, yhi_c, xhi_c) != (zhi, yhi, xhi):
        print(f"  WARNING: labeled region partly outside frag zarr — clamped to "
              f"({zlo_c}:{zhi_c}, {ylo_c}:{yhi_c}, {xlo_c}:{xhi_c})", flush=True)

    print(f"  Reading frag zarr [{zlo_c}:{zhi_c}, {ylo_c}:{yhi_c}, {xlo_c}:{xhi_c}]...",
          flush=True)
    frag_region  = np.array(frag_vol [zlo_c:zhi_c, ylo_c:yhi_c, xlo_c:xhi_c])
    label_region = np.array(label_vol[
        zlo_c - zlo : zhi_c - zlo,
        ylo_c - ylo : yhi_c - ylo,
        xlo_c - xlo : xhi_c - xlo,
    ])
    _ts(t0, f"loaded frag {frag_region.shape}  label {label_region.shape}")

    t0    = time.time()
    sv_gt = _frag_to_gt(frag_region, label_region, min_overlap)
    _ts(t0, f"{len(sv_gt):,} fragments assigned to GT objects  "
            f"({len(set(sv_gt.values()))} unique GT labels)")

    if not sv_gt:
        print("  No GT assignments produced — check label zarr content.", flush=True)
        return pd.DataFrame()

    # ── Step 3: query edges and label ─────────────────────────────────────────
    print("\n── Step 3: edge labeling ──────────────────────────────────────", flush=True)

    # Adjust nm bounding box to clamped region
    clamped_nm_lo = _frag_vx_to_nm((zlo_c, ylo_c, xlo_c), ds)
    clamped_nm_hi = _frag_vx_to_nm((zhi_c, yhi_c, xhi_c), ds)

    edges = _query_and_label_edges(
        sv_gt       = sv_gt,
        ds          = ds,
        label_nm_lo = clamped_nm_lo,
        label_nm_hi = clamped_nm_hi,
        weight      = weight,
        source      = f"gt_cube_{name}",
    )

    if edges.empty:
        print("  No labeled edges produced.", flush=True)
        return edges

    # ── Write output ──────────────────────────────────────────────────────────
    out_path.parent.mkdir(parents=True, exist_ok=True)
    edges.to_parquet(out_path, index=False)

    print(f"\n══ Done ════════════════════════════════════════════════════════", flush=True)
    print(f"  Output : {out_path}  ({len(edges):,} edges)", flush=True)
    print(f"  Columns: {list(edges.columns)}", flush=True)
    return edges


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CLI
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--name",             required=True,
                    help="Short identifier for this cube (used in source column and default output path)")
    ap.add_argument("--location-nm",      required=True, nargs=3, type=float,
                    metavar=("Z", "Y", "X"),
                    help="Physical origin of the small raw zarr in nm (Z Y X)")
    ap.add_argument("--raw-zarr",         required=True, type=Path,
                    help="Path to the small raw EM zarr (used for location verification)")
    ap.add_argument("--raw-array",        default=None,
                    help="Array name inside the raw zarr (auto-detected if omitted)")
    ap.add_argument("--label-zarr",       required=True, type=Path,
                    help="Path to the hand-painted GT label zarr")
    ap.add_argument("--label-array",      default=None,
                    help="Array name inside the label zarr (auto-detected if omitted)")
    ap.add_argument("--label-offset-vx",  nargs=3, type=int, default=[0, 0, 0],
                    metavar=("Z", "Y", "X"),
                    help="Voxel offset of the label zarr origin within the raw zarr [default: 0 0 0]")
    ap.add_argument("--datastack",        default=DATASTACKS[0].name,
                    help=f"DatastackConfig name from config.py [default: {DATASTACKS[0].name}]")
    ap.add_argument("--out",              default=None, type=Path,
                    help="Output parquet path [default: cache/<datastack>/gt_cube_<name>.parquet]")
    ap.add_argument("--min-overlap",      default=0.5, type=float,
                    help="Min fraction of a fragment's voxels in one GT label to assign it [default: 0.5]")
    ap.add_argument("--weight",           default=1.0, type=float,
                    help="Sample weight for edges from this cube [default: 1.0]")
    ap.add_argument("--verify-samples",   default=10_000, type=int,
                    help="Number of voxels sampled for raw verification [default: 10000]")
    ap.add_argument("--skip-verify",      action="store_true",
                    help="Skip raw verification entirely")
    args = ap.parse_args()

    ds = next((d for d in DATASTACKS if d.name == args.datastack), DATASTACKS[0])
    out = args.out or (ds.output_dir / f"gt_cube_{args.name}.parquet")

    run(
        name            = args.name,
        location_nm     = tuple(args.location_nm),
        raw_zarr_path   = args.raw_zarr,
        raw_array       = args.raw_array,
        label_zarr_path = args.label_zarr,
        label_array     = args.label_array,
        label_offset_vx = tuple(args.label_offset_vx),
        datastack_name  = args.datastack,
        out_path        = out,
        min_overlap     = args.min_overlap,
        weight          = args.weight,
        verify_samples  = args.verify_samples,
        skip_verify     = args.skip_verify,
    )
