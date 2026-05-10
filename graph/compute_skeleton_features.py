"""
compute_skeleton_features.py — pre-training skeleton tangent feature cache.

For each edge (sv_u, sv_v) we reconstruct a coarsened pseudo-skeleton from the
SV centroid point cloud of each root, then compute local tangent vectors at the
contact point via k-nearest-neighbour PCA on the coarsened cloud.

Coarsening: SV centroids are snapped to a spatial grid (default 200 nm) and
averaged within each bin.  This smooths per-SV jitter and makes tangents
describe the neurite trajectory rather than local supervoxel scatter.

Graceful degradation: roots with fewer than MIN_PTS_FOR_TANGENT coarsened
points get tangent = zero vector, so their dot product is 0 (neutral).  The
model learns to ignore these rather than fitting noise.  This handles
incomplete/fragment neurons at inference time.

Output: edges_skeleton_feats.parquet with columns (sv_u, sv_v, tangent_dot,
tangent_dot_abs, dist_contact_u, dist_contact_v, tangent_valid_u,
tangent_valid_v).

  tangent_dot       — dot product of root_u and root_v tangents at contact [-1,1]
  tangent_dot_abs   — abs(tangent_dot); sign is ambiguous for neurite direction
  dist_contact_u    — distance (vx) from contact to sv_u centroid, normalised
                      by sqrt(n_coarsened_pts_in_root_u)
  dist_contact_v    — same for sv_v
  tangent_valid_u   — 1.0 if root_u had enough points for a reliable tangent
  tangent_valid_v   — 1.0 if root_v had enough points for a reliable tangent

Run once before training:
    python compute_skeleton_features.py [--parquet PATH] [--out PATH]
                                        [--coarsen-nm 200] [--k 8]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from config import OUTPUT_DIR, VOXEL_RES_NM

# Roots with fewer coarsened points than this get zero tangent (neutral).
MIN_PTS_FOR_TANGENT = 3


# ── coarsening ────────────────────────────────────────────────────────────────

def _coarsen(pts: np.ndarray, grid_nm: float) -> np.ndarray:
    """
    Snap SV centroids (N×3, in voxels, order z/y/x) to a spatial grid of
    `grid_nm` and return the mean centroid of each occupied bin.

    Voxel resolution from config is applied so the grid is isotropic in nm.
    Always returns at least the original points if grid_nm <= 0.
    """
    if grid_nm <= 0 or len(pts) == 0:
        return pts

    vz, vy, vx = VOXEL_RES_NM
    # Grid cell size in voxels per axis
    gz = max(1.0, grid_nm / vz)
    gy = max(1.0, grid_nm / vy)
    gx = max(1.0, grid_nm / vx)

    # Bin index for each SV
    bin_z = np.floor(pts[:, 0] / gz).astype(np.int32)
    bin_y = np.floor(pts[:, 1] / gy).astype(np.int32)
    bin_x = np.floor(pts[:, 2] / gx).astype(np.int32)

    # Pack into a single int64 key
    # Shift to non-negative then encode
    bz = bin_z - bin_z.min()
    by = bin_y - bin_y.min()
    bx = bin_x - bin_x.min()
    stride_y = int(by.max()) + 1
    stride_z = int(bz.max()) + 1
    keys = bx.astype(np.int64) * (stride_y * stride_z) + by.astype(np.int64) * stride_z + bz.astype(np.int64)

    order = np.argsort(keys)
    sorted_keys = keys[order]
    sorted_pts  = pts[order]

    # Group by key and compute mean
    splits = np.where(np.diff(sorted_keys))[0] + 1
    groups = np.split(sorted_pts, splits)
    coarsened = np.array([g.mean(axis=0) for g in groups], dtype=np.float32)
    return coarsened


# ── tangent batch ─────────────────────────────────────────────────────────────

def _tangents_for_root(
    pts: np.ndarray,
    queries: np.ndarray,
    k_max: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Batch-compute local tangent unit vectors for all `queries` (M×3) against
    the coarsened point cloud `pts` (N×3).

    k adapts to cloud size: k = min(k_max, max(2, N // 10)) so the
    neighbourhood is always locally meaningful regardless of cloud density.

    Returns:
        tangents  (M, 3) float32  — zero vector where tangent is unreliable
        valid     (M,)   float32  — 1.0 where pts had enough points, else 0.0
    """
    M = len(queries)
    tangents = np.zeros((M, 3), dtype=np.float32)
    valid    = np.zeros(M, dtype=np.float32)

    if len(pts) < MIN_PTS_FOR_TANGENT:
        return tangents, valid

    k = min(k_max, max(2, len(pts) // 10))
    k = min(k, len(pts))

    tree = cKDTree(pts)
    _, idx = tree.query(queries, k=k)   # (M, k)
    if idx.ndim == 1:
        idx = idx[:, None]

    valid[:] = 1.0

    for i in range(M):
        nbrs = pts[idx[i]] - queries[i]   # (k, 3) centred
        cov  = (nbrs.T @ nbrs) / k
        _, eigvecs = np.linalg.eigh(cov)
        tangents[i] = eigvecs[:, -1].astype(np.float32)

    return tangents, valid


# ── per-root point-cloud builder ──────────────────────────────────────────────

def build_root_clouds(
    df: pd.DataFrame,
    coarsen_nm: float = 200.0,
) -> dict[int, np.ndarray]:
    """
    Return {root_id: (N, 3) float32 coarsened centroid array} for every root.

    Deduplicates SVs per root first, then coarsens.  The raw (uncoarsened)
    cloud is used for distance normalisation so that's returned separately
    as cloud_sizes {root_id: int}.
    """
    side_u = df[["sv_u", "root_u", "cz_u", "cy_u", "cx_u"]].rename(
        columns={"sv_u": "sv", "root_u": "root", "cz_u": "cz", "cy_u": "cy", "cx_u": "cx"}
    )
    side_v = df[["sv_v", "root_v", "cz_v", "cy_v", "cx_v"]].rename(
        columns={"sv_v": "sv", "root_v": "root", "cz_v": "cz", "cy_v": "cy", "cx_v": "cx"}
    )
    combined = pd.concat([side_u, side_v], ignore_index=True).drop_duplicates(subset=["sv", "root"])

    clouds: dict[int, np.ndarray] = {}
    raw_sizes: dict[int, int] = {}
    for root_id, grp in combined.groupby("root"):
        raw_pts = grp[["cz", "cy", "cx"]].to_numpy(dtype=np.float32)
        raw_sizes[int(root_id)] = len(raw_pts)
        clouds[int(root_id)] = _coarsen(raw_pts, coarsen_nm)
    return clouds, raw_sizes


# ── main feature computation ──────────────────────────────────────────────────

def compute_features(
    df: pd.DataFrame,
    k_max: int = 8,
    coarsen_nm: float = 200.0,
) -> pd.DataFrame:
    """
    Compute 6 skeleton-derived scalar features for every row in df.
    """
    print(f"Building root point clouds (coarsen={coarsen_nm:.0f} nm) …", flush=True)
    clouds, raw_sizes = build_root_clouds(df, coarsen_nm=coarsen_nm)
    n_roots  = len(clouds)
    n_coarse = sum(len(v) for v in clouds.values())
    n_raw    = sum(raw_sizes.values())
    print(f"  {n_roots} roots  |  {n_raw:,} raw SVs → {n_coarse:,} coarsened nodes", flush=True)

    N = len(df)
    tan_u_all   = np.zeros((N, 3), dtype=np.float32)
    tan_v_all   = np.zeros((N, 3), dtype=np.float32)
    valid_u_all = np.zeros(N, dtype=np.float32)
    valid_v_all = np.zeros(N, dtype=np.float32)

    contacts    = df[["contact_cz", "contact_cy", "contact_cx"]].to_numpy(dtype=np.float32)
    centroids_u = df[["cz_u", "cy_u", "cx_u"]].to_numpy(dtype=np.float32)
    centroids_v = df[["cz_v", "cy_v", "cx_v"]].to_numpy(dtype=np.float32)
    root_u_arr  = df["root_u"].to_numpy(dtype=np.int64)
    root_v_arr  = df["root_v"].to_numpy(dtype=np.int64)
    same_root   = root_u_arr == root_v_arr

    # For same-root (merge) edges both sides share one cloud, so querying the
    # same contact point yields identical tangents and dot=1 trivially.
    # Instead query each SV's own centroid — this captures local axis alignment
    # at each SV's position and is informative at a branch/bend even within a root.
    query_u = np.where(same_root[:, None], centroids_u, contacts)
    query_v = np.where(same_root[:, None], centroids_v, contacts)

    for ri, root_id in enumerate(sorted(clouds.keys())):
        if ri % 50 == 0:
            print(f"  root {ri}/{n_roots}  ({len(clouds[root_id])} nodes)", end="\r", flush=True)
        pts = clouds[root_id]

        mask_u = root_u_arr == root_id
        if mask_u.any():
            tan_u_all[mask_u], valid_u_all[mask_u] = _tangents_for_root(
                pts, query_u[mask_u], k_max)

        mask_v = root_v_arr == root_id
        if mask_v.any():
            tan_v_all[mask_v], valid_v_all[mask_v] = _tangents_for_root(
                pts, query_v[mask_v], k_max)

    print(f"\nComputing dot products …", flush=True)

    dot     = (tan_u_all * tan_v_all).sum(axis=1).astype(np.float32)
    dot_abs = np.abs(dot)

    # Normalise contact distance by sqrt(coarsened cloud size)
    coarse_sizes_u = np.array([len(clouds.get(r, np.empty((1,3)))) for r in root_u_arr], dtype=np.float32)
    coarse_sizes_v = np.array([len(clouds.get(r, np.empty((1,3)))) for r in root_v_arr], dtype=np.float32)

    dist_u = (np.linalg.norm(contacts - centroids_u, axis=1)
              / np.maximum(1.0, np.sqrt(coarse_sizes_u))).astype(np.float32)
    dist_v = (np.linalg.norm(contacts - centroids_v, axis=1)
              / np.maximum(1.0, np.sqrt(coarse_sizes_v))).astype(np.float32)

    n_valid = int((valid_u_all * valid_v_all).sum())
    print(f"  Both tangents valid for {n_valid:,}/{N:,} edges "
          f"({100*n_valid/N:.1f}%)", flush=True)

    out = pd.DataFrame({
        "sv_u":             df["sv_u"].to_numpy(),
        "sv_v":             df["sv_v"].to_numpy(),
        "tangent_dot":      dot,
        "tangent_dot_abs":  dot_abs,
        "dist_contact_u":   dist_u,
        "dist_contact_v":   dist_v,
        "tangent_valid_u":  valid_u_all,
        "tangent_valid_v":  valid_v_all,
    })
    print(f"Done — {len(out):,} features computed.", flush=True)
    return out


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path,
                        default=OUTPUT_DIR / "edges_labeled.parquet")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--coarsen-nm", type=float, default=200.0,
                        help="Grid bin size in nm for centroid coarsening (default: 200)")
    parser.add_argument("--k", type=int, default=8,
                        help="Max k-NN neighbourhood for tangent PCA (default: 8, "
                             "auto-reduced for small clouds)")
    args = parser.parse_args()

    if not args.parquet.exists():
        print(f"ERROR: parquet not found: {args.parquet}", file=sys.stderr)
        sys.exit(1)

    out_path = args.out or (args.parquet.parent / "edges_skeleton_feats.parquet")

    print(f"Loading {args.parquet} …", flush=True)
    df = pd.read_parquet(args.parquet)
    print(f"  {len(df):,} edges loaded.", flush=True)

    feats = compute_features(df, k_max=args.k, coarsen_nm=args.coarsen_nm)
    feats.to_parquet(out_path, index=False)
    print(f"Saved → {out_path}")

    print("\nSample output:")
    print(feats.head(5).to_string())
    print("\nFeature stats:")
    print(feats[["tangent_dot", "tangent_dot_abs", "dist_contact_u", "dist_contact_v"]].describe())


if __name__ == "__main__":
    main()
