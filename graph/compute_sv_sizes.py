"""
Compute per-supervoxel voxel counts from the seg zarr.

Since supervoxels are limited to single chunks, we read only the chunks
that contain each SV's centroid. Outputs a parquet:
  sv_id (uint64), voxel_count (int32)

Usage:
  python3 compute_sv_sizes.py [--output sv_sizes.parquet]
"""
import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import zarr

sys.path.insert(0, str(Path(__file__).parent))
from config import DATASTACKS, OUTPUT_DIR


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default=str(OUTPUT_DIR / "sv_sizes.parquet"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()

    ds = DATASTACKS[0]
    from pymongo import MongoClient
    from infer import _nm_to_vox

    seg = zarr.open(str(ds.seg_zarr_path), mode="r")[ds.seg_zarr_array]
    cz, cy, cx = seg.chunks
    print(f"Seg shape: {seg.shape}  chunks: {seg.chunks}  dtype: {seg.dtype}")

    # Pull all SVs and their centroids from MongoDB
    print(f"Loading all SVs from MongoDB ({ds.mongo_db}/{ds.mongo_sv_col})...")
    client = MongoClient(ds.mongo_uri)
    docs = list(client[ds.mongo_db][ds.mongo_sv_col].find(
        {},
        projection={ds.sv_field_id: 1,
                    ds.sv_field_cx: 1, ds.sv_field_cy: 1, ds.sv_field_cz: 1,
                    "_id": 0},
    ))
    client.close()
    print(f"  {len(docs):,} SVs loaded")

    rows = []
    for d in docs:
        vz, vy, vx = _nm_to_vox(d[ds.sv_field_cz], d[ds.sv_field_cy], d[ds.sv_field_cx])
        rows.append({"sv": int(d[ds.sv_field_id]), "cz": vz, "cy": vy, "cx": vx})
    svs = pd.DataFrame(rows).drop_duplicates("sv").reset_index(drop=True)

    svs["ck_z"] = (svs["cz"] // cz).astype(int)
    svs["ck_y"] = (svs["cy"] // cy).astype(int)
    svs["ck_x"] = (svs["cx"] // cx).astype(int)

    # Group SVs by chunk so we read each chunk once
    chunk_groups = svs.groupby(["ck_z", "ck_y", "ck_x"])["sv"].apply(set)
    n_chunks = len(chunk_groups)
    n_svs = len(svs)
    print(f"Unique SVs: {n_svs:,}  Chunks to read: {n_chunks:,} of {np.prod([int(np.ceil(s/c)) for s,c in zip(seg.shape, seg.chunks)])}")

    sv_counts: dict[int, int] = {}
    t_start = time.time()

    for i, ((ckz, cky, ckx), sv_set) in enumerate(chunk_groups.items()):
        z0, y0, x0 = ckz * cz, cky * cy, ckx * cx
        z1 = min(z0 + cz, seg.shape[0])
        y1 = min(y0 + cy, seg.shape[1])
        x1 = min(x0 + cx, seg.shape[2])

        t0 = time.time()
        block = np.array(seg[z0:z1, y0:y1, x0:x1])
        read_ms = (time.time() - t0) * 1000

        # Count voxels for each SV we expect in this chunk
        ids, counts = np.unique(block, return_counts=True)
        chunk_counts = dict(zip(ids.tolist(), counts.tolist()))

        found = 0
        for sv in sv_set:
            c = chunk_counts.get(int(sv), 0)
            sv_counts[int(sv)] = c
            if c > 0:
                found += 1

        elapsed = time.time() - t_start
        eta = elapsed / (i + 1) * (n_chunks - i - 1)
        print(f"  chunk {i+1:4d}/{n_chunks}  ({ckz},{cky},{ckx})  "
              f"read={read_ms:.0f}ms  found={found}/{len(sv_set)}  "
              f"ETA={eta/60:.1f}min", flush=True)

    out = pd.DataFrame({
        "sv_id":       pd.array(list(sv_counts.keys()), dtype="uint64"),
        "voxel_count": pd.array(list(sv_counts.values()), dtype="int32"),
    })
    out.to_parquet(args.output, index=False)
    print(f"\nSaved {len(out):,} SV sizes to {args.output}")
    print(out["voxel_count"].describe())


if __name__ == "__main__":
    main()
