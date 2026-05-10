"""
05_verify.py
────────────────────────────────────────────────────────────────────────────────
Sanity checks before you start training. Run this after steps 01-03 and
read every line of output before touching the model.

Checks:
  - label counts and merge:split ratios per source
  - confidence weight distribution
  - spatial coverage (labels shouldn't all be in one corner)
  - complete neuron size distribution + split_trust decay
  - crop shape vs voxel resolution
  - a few random crops extracted on the fly and checked for obvious corruption
  - class imbalance estimate at training batch level
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from config import (
    OUTPUT_DIR, CROP_SHAPE_VX, VOXEL_RES_NM, PHYSICAL_CROP_NM,
)

SEP = "─" * 60


def check_crop_sample(labeled: pd.DataFrame, n: int = 5):
    """Extract a few random crops on the fly and check basic properties."""
    from dataset import open_volumes, extract_edge_crop

    sample = labeled.sample(min(n, len(labeled)))
    seg_vol, raw_vol = open_volumes()

    print(f"  Spot-checking {len(sample)} random crops (on-the-fly extraction):")
    for row in sample.itertuples(index=False):
        try:
            arr = extract_edge_crop(
                int(row.sv_u), int(row.sv_v),
                (row.contact_cz, row.contact_cy, row.contact_cx),
                seg_vol, raw_vol,
            )
            raw  = arr[0]
            mask = arr[1]
            n_u  = (mask == 1).sum()
            n_v  = (mask == 2).sum()
            ok   = "OK" if (n_u > 0 and n_v > 0) else "!!"
            print(f"    [{ok}] {row.sv_u}_{row.sv_v}: shape={arr.shape} "
                  f"raw=[{raw.min():.2f},{raw.max():.2f}] "
                  f"sv_u_vx={n_u} sv_v_vx={n_v}")
            if arr.shape != (2,) + CROP_SHAPE_VX:
                print(f"         !! SHAPE MISMATCH — expected (2,{CROP_SHAPE_VX})")
            if n_u == 0:
                print(f"         !! sv_u not found in crop mask")
            if n_v == 0:
                print(f"         !! sv_v not found in crop mask")
        except Exception as e:
            print(f"    [!!] {row.sv_u}_{row.sv_v}: FAILED — {e}")


def verify():
    print(SEP)
    print("VOXEL RESOLUTION AND CROP CONFIG")
    print(SEP)
    print(f"  Voxel resolution (z,y,x nm): {VOXEL_RES_NM}")
    print(f"  Physical crop size (z,y,x nm): {PHYSICAL_CROP_NM}")
    print(f"  Derived crop shape (z,y,x vx): {CROP_SHAPE_VX}")
    physical_actual = tuple(c*r for c,r in zip(CROP_SHAPE_VX, VOXEL_RES_NM))
    print(f"  Actual physical size after rounding: {physical_actual} nm")
    aniso = max(VOXEL_RES_NM) / min(VOXEL_RES_NM)
    print(f"  Anisotropy ratio: {aniso:.1f}x  "
          f"({'anisotropic CNN kernels recommended' if aniso > 2 else 'approximately isotropic'})")

    print()
    print(SEP)
    print("NODE STATISTICS")
    print(SEP)
    nodes = pd.read_parquet(OUTPUT_DIR / "nodes_raw.parquet")
    print(f"  Total supervoxels: {len(nodes):,}")
    print(f"  Missing root_id:   {nodes['root_id'].isna().sum():,}")

    print()
    print(SEP)
    print("ROOT / OBJECT STATISTICS")
    print(SEP)
    root_stats = pd.read_parquet(OUTPUT_DIR / "root_stats.parquet")
    n_complete = root_stats['is_complete'].sum()
    print(f"  Total roots:       {len(root_stats):,}")
    print(f"  Complete neurons:  {n_complete}")
    if n_complete > 0:
        comp = root_stats[root_stats['is_complete']]
        print(f"\n  Complete neuron fragment counts:")
        print(comp[['root_id','fragment_count']]
              .sort_values('fragment_count', ascending=False)
              .to_string(index=False))

    print()
    print(SEP)
    print("LABEL STATISTICS")
    print(SEP)
    labeled = pd.read_parquet(OUTPUT_DIR / "edges_labeled.parquet")
    print(f"  Total labeled edges: {len(labeled):,}")
    print()
    print(f"  {'source':<30} {'n':>8} {'merge':>8} {'split':>8} {'ratio':>8} {'w_mean':>8}")
    print(f"  {'-'*30} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    for src, grp in labeled.groupby('source'):
        n_m = (grp['label'] == 1).sum()
        n_s = (grp['label'] == 0).sum()
        rat = n_m / max(n_s, 1)
        wm  = grp['weight'].mean()
        print(f"  {src:<30} {len(grp):>8,} {n_m:>8,} {n_s:>8,} "
              f"{rat:>8.2f} {wm:>8.3f}")

    total_merge = (labeled['label'] == 1).sum()
    total_split = (labeled['label'] == 0).sum()
    print(f"\n  Overall merge:split ratio: {total_merge/max(total_split,1):.2f}:1")
    if total_merge / max(total_split, 1) > 10:
        print(f"  !! Strong merge imbalance — consider upweighting splits "
              f"in loss or oversampling split edges in batches")

    print()
    print(SEP)
    print("WEIGHT DISTRIBUTION")
    print(SEP)
    print(labeled.groupby('source')['weight'].describe().to_string())

    print()
    print(SEP)
    print("SPATIAL COVERAGE")
    print(SEP)
    for col in ['contact_cz', 'contact_cy', 'contact_cx']:
        if col not in labeled.columns:
            continue
        p = labeled[col].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).values.astype(int)
        print(f"  {col}: p5={p[0]:6d}  p25={p[1]:6d}  "
              f"p50={p[2]:6d}  p75={p[3]:6d}  p95={p[4]:6d}")
    # crude spatial clustering check
    for col in ['contact_cz', 'contact_cy', 'contact_cx']:
        if col not in labeled.columns:
            continue
        v = labeled[col].dropna()
        r = (v.max() - v.min())
        iqr = v.quantile(0.75) - v.quantile(0.25)
        if r > 0 and iqr / r < 0.1:
            print(f"  !! {col}: IQR/range = {iqr/r:.3f} — "
                  f"labels may be spatially clustered")

    print()
    print(SEP)
    print("CONTEXT EDGES")
    print(SEP)
    ctx_path = OUTPUT_DIR / "edges_context.parquet"
    if ctx_path.exists():
        ctx = pd.read_parquet(ctx_path)
        print(f"  Context (unlabeled neighbor) edges: {len(ctx):,}")
        print(f"  Ratio context:labeled = "
              f"{len(ctx)/max(len(labeled),1):.1f}:1")
    else:
        print("  Not found — run 03_extract_edges.py")

    print()
    print(SEP)
    print("CROP SPOT-CHECK (on-the-fly)")
    print(SEP)
    check_crop_sample(labeled, n=5)

    print()
    print(SEP)
    print("ESTIMATED TRAINING BATCH COMPOSITION")
    print(SEP)
    # rough estimate assuming balanced batch sampling from labeled edges
    n_labeled = len(labeled)
    n_merge   = (labeled['label'] == 1).sum()
    n_split   = (labeled['label'] == 0).sum()
    print(f"  If sampling uniformly from labeled edges:")
    print(f"    p(merge) = {n_merge/n_labeled:.3f}")
    print(f"    p(split) = {n_split/n_labeled:.3f}")
    print(f"  Recommendation: sample merge and split edges equally within "
          f"each source tier, then mix tiers by weight")

    print()
    print(SEP)
    print("VERIFY COMPLETE")
    print(SEP)


if __name__ == "__main__":
    verify()
