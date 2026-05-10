"""
Filter edges_labeled.parquet to remove edges involving tiny/useless fragments.

Filters (all optional, applied in combination):
  --min-edge-count N    both SVs must appear in at least N edges in the graph
  --min-contact-dist D  both SVs must have centroid > D voxels from contact point
  --min-voxels V        both SVs must have >= V voxels (needs sv_sizes.parquet)
  --sv-sizes PATH       path to sv_sizes.parquet (default: <output_dir>/sv_sizes.parquet)

Output overwrites edges_labeled.parquet (original backed up as edges_labeled_unfiltered.parquet).

Usage:
  python3 filter_parquet.py --min-edge-count 2 --min-contact-dist 5 --min-voxels 100
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import OUTPUT_DIR


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-edge-count",   type=int,   default=None,
                    help="Both SVs must appear in >= N edges")
    ap.add_argument("--min-contact-dist", type=float, default=None,
                    help="Both SVs must have centroid > D voxels from contact")
    ap.add_argument("--min-voxels",       type=int,   default=None,
                    help="Both SVs must have >= V voxels (requires sv_sizes.parquet)")
    ap.add_argument("--sv-sizes",         type=str,   default=None,
                    help="Path to sv_sizes.parquet")
    ap.add_argument("--input",            type=str,   default=None,
                    help="Input parquet (default: edges_labeled.parquet)")
    ap.add_argument("--output",           type=str,   default=None,
                    help="Output parquet (default: overwrite input, backup original)")
    ap.add_argument("--dry-run",          action="store_true",
                    help="Print stats only, don't write")
    args = ap.parse_args()

    if all(v is None for v in [args.min_edge_count, args.min_contact_dist, args.min_voxels]):
        ap.error("Specify at least one filter: --min-edge-count, --min-contact-dist, --min-voxels")

    unfiltered = OUTPUT_DIR / "edges_labeled_unfiltered.parquet"
    in_path  = Path(args.input)  if args.input  else (
        unfiltered if unfiltered.exists() else OUTPUT_DIR / "edges_labeled.parquet"
    )
    out_path = Path(args.output) if args.output else OUTPUT_DIR / "edges_labeled.parquet"
    backup   = unfiltered  # label.py now always writes this; no extra copy needed

    df = pd.read_parquet(in_path)
    n_orig = len(df)
    print(f"Loaded {n_orig:,} edges from {in_path}")
    print(f"  merge={( df.label==1).sum():,}  split={(df.label==0).sum():,}")

    keep = np.ones(len(df), dtype=bool)

    # Filter 1: edge count (graph degree proxy for size)
    if args.min_edge_count is not None:
        from collections import Counter
        counts = Counter(df.sv_u.tolist() + df.sv_v.tolist())
        ec_u = df.sv_u.map(counts).to_numpy()
        ec_v = df.sv_v.map(counts).to_numpy()
        mask = (ec_u >= args.min_edge_count) & (ec_v >= args.min_edge_count)
        n_drop = (~mask).sum()
        print(f"\nMin edge count >= {args.min_edge_count}: drops {n_drop:,} "
              f"({100*n_drop/n_orig:.1f}%)")
        keep &= mask

    # Filter 2: centroid-to-contact distance
    if args.min_contact_dist is not None:
        du = np.sqrt((df.cx_u - df.contact_cx)**2 +
                     (df.cy_u - df.contact_cy)**2 +
                     (df.cz_u - df.contact_cz)**2)
        dv = np.sqrt((df.cx_v - df.contact_cx)**2 +
                     (df.cy_v - df.contact_cy)**2 +
                     (df.cz_v - df.contact_cz)**2)
        mask = (du >= args.min_contact_dist) & (dv >= args.min_contact_dist)
        n_drop = (~mask).sum()
        print(f"\nMin contact dist >= {args.min_contact_dist} vx: drops {n_drop:,} "
              f"({100*n_drop/n_orig:.1f}%)")
        keep &= mask

    # Filter 3: voxel count
    if args.min_voxels is not None:
        sizes_path = Path(args.sv_sizes) if args.sv_sizes else OUTPUT_DIR / "sv_sizes.parquet"
        if not sizes_path.exists():
            print(f"\nERROR: sv_sizes.parquet not found at {sizes_path}")
            print("Run compute_sv_sizes.py first.")
            sys.exit(1)
        sizes = pd.read_parquet(sizes_path).set_index("sv_id")["voxel_count"]
        vc_u = df.sv_u.map(sizes).fillna(0).to_numpy()
        vc_v = df.sv_v.map(sizes).fillna(0).to_numpy()
        mask = (vc_u >= args.min_voxels) & (vc_v >= args.min_voxels)
        n_drop = (~mask).sum()
        print(f"\nMin voxels >= {args.min_voxels}: drops {n_drop:,} "
              f"({100*n_drop/n_orig:.1f}%)")
        keep &= mask

    filtered = df[keep].reset_index(drop=True)
    n_kept = len(filtered)
    n_total_drop = n_orig - n_kept
    print(f"\nTotal: {n_orig:,} → {n_kept:,}  (dropped {n_total_drop:,} = {100*n_total_drop/n_orig:.1f}%)")
    print(f"  merge={( filtered.label==1).sum():,}  split={(filtered.label==0).sum():,}")

    if args.dry_run:
        print("\n[dry-run] nothing written")
        return

    if not backup.exists() and in_path != backup:
        import shutil
        shutil.copy(in_path, backup)
        print(f"\nBackup: {backup}")

    filtered.to_parquet(out_path, index=False)
    print(f"Written: {out_path}")


if __name__ == "__main__":
    main()
