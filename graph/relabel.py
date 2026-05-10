"""
relabel.py
──────────────────────────────────────────────────────────────────────────────
Re-applies the label priority logic to existing edge files without touching
MongoDB. Use this after adding new complete neurons to COMPLETE_ROOT_IDS:

  1. Edit COMPLETE_ROOT_IDS in config.py
  2. python 01_extract_nodes.py          # updates root_stats.parquet (fast)
  3. python relabel.py                   # re-labels from existing edge files

Reads:
    cache/edges_labeled.parquet
    cache/edges_context.parquet
    cache/root_stats.parquet
    cache/labels_cg.parquet

Overwrites:
    cache/edges_labeled.parquet
    cache/edges_context.parquet

Label priority (same as 03_extract_edges.py):
  1. CG explicit operation  — always wins, weight=1.0
  2. complete_internal      — both SVs in same complete neuron → merge
  3. complete_boundary      — endpoints in different neurons, ≥1 complete → split
  4. unlabeled              → moves to edges_context
"""

import sys
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from config import (
    OUTPUT_DIR,
    WEIGHT_COMPLETE_INTERNAL, WEIGHT_COMPLETE_BOUNDARY,
)


def relabel():
    print("Loading edge files...")
    labeled  = pd.read_parquet(OUTPUT_DIR / "edges_labeled.parquet")
    context  = pd.read_parquet(OUTPUT_DIR / "edges_context.parquet")
    all_edges = pd.concat([labeled, context], ignore_index=True)
    print(f"  {len(labeled):,} labeled + {len(context):,} context = {len(all_edges):,} total")

    print("Loading lookup tables...")
    root_stats = pd.read_parquet(OUTPUT_DIR / "root_stats.parquet",
                                 columns=["root_id", "is_complete"])
    labels_cg  = pd.read_parquet(OUTPUT_DIR / "labels_cg.parquet")

    root_meta = {row.root_id: row.is_complete
                 for row in root_stats.itertuples(index=False)}
    cg_labels = {
        (min(int(r.sv_u), int(r.sv_v)),
         max(int(r.sv_u), int(r.sv_v))): (r.label, r.weight, r.source)
        for r in labels_cg.itertuples(index=False)
    }

    n_complete = sum(root_meta.values())
    print(f"  {n_complete} complete neurons  |  {len(cg_labels):,} CG explicit labels")

    new_labeled = []
    new_context = []

    for row in all_edges.itertuples(index=False):
        sv_u, sv_v   = int(row.sv_u), int(row.sv_v)
        root_u, root_v = int(row.root_u), int(row.root_v)
        edge_key = (min(sv_u, sv_v), max(sv_u, sv_v))

        label, weight, source = None, 0.0, "unknown"

        # 1. CG explicit — always wins
        if edge_key in cg_labels:
            label, weight, source = cg_labels[edge_key]

        # 2. Both in same complete neuron → merge
        elif root_u == root_v and root_meta.get(root_u, False):
            label  = 1
            weight = WEIGHT_COMPLETE_INTERNAL
            source = "complete_internal"

        # 3. Different neurons, ≥1 complete → split
        elif root_u != root_v:
            if root_meta.get(root_u, False) or root_meta.get(root_v, False):
                label  = 0
                weight = WEIGHT_COMPLETE_BOUNDARY
                source = "complete_boundary"

        record = {
            "sv_u":         sv_u,
            "sv_v":         sv_v,
            "contact_cx":   row.contact_cx,
            "contact_cy":   row.contact_cy,
            "contact_cz":   row.contact_cz,
            "cx_u":         getattr(row, "cx_u", row.contact_cx),
            "cy_u":         getattr(row, "cy_u", row.contact_cy),
            "cz_u":         getattr(row, "cz_u", row.contact_cz),
            "cx_v":         getattr(row, "cx_v", row.contact_cx),
            "cy_v":         getattr(row, "cy_v", row.contact_cy),
            "cz_v":         getattr(row, "cz_v", row.contact_cz),
            "contact_area": row.contact_area,
            "root_u":       root_u,
            "root_v":       root_v,
            "label":        label,
            "weight":       weight,
            "source":       source,
        }
        if label is not None:
            new_labeled.append(record)
        else:
            new_context.append(record)

    labeled_df = pd.DataFrame(new_labeled)
    context_df = pd.DataFrame(new_context)

    labeled_df.to_parquet(OUTPUT_DIR / "edges_labeled.parquet", index=False)
    context_df.to_parquet(OUTPUT_DIR / "edges_context.parquet",  index=False)

    print(f"\nWrote edges_labeled.parquet  ({len(labeled_df):,} rows)")
    print(f"Wrote edges_context.parquet  ({len(context_df):,} rows)")

    if len(labeled_df) > 0:
        print(f"\nBreakdown by source:")
        for src, grp in labeled_df.groupby("source"):
            n_m = (grp["label"] == 1).sum()
            n_s = (grp["label"] == 0).sum()
            print(f"  {src:30s}  merge={n_m:,}  split={n_s:,}  "
                  f"ratio={n_m/max(n_s,1):.2f}")


if __name__ == "__main__":
    relabel()
