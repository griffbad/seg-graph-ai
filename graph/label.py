"""
label.py — end-to-end ground-truth labeling pipeline for v6.

Reads config.py for all paths and parameters.  Run once before training:

    python label.py                        # all datastacks
    python label.py --datastack my_dataset     # one dataset only

What it does (per datastack)
─────────────────────────────
Step 1  Extract supervoxel metadata
        Parallel range queries against MongoDB nodes collection.
        Maps graphene leaf IDs → initial sv IDs via ids_to_graphene_ranges.npz.
        Outputs: <output_dir>/nodes_raw.parquet, <output_dir>/root_stats.parquet

Step 2  Extract explicit labels from ChunkedGraph
        Fetches every human merge/split operation from the CG change log.
        Last-operation-wins for edges touched multiple times.
        Outputs: <output_dir>/labels_cg.parquet

Step 3  Build labeled edge table
        Queries MongoDB for every edge incident to a labeled supervoxel.
        Applies three label tiers (priority order):
          cg_explicit       — direct human operation (weight=1.0, always correct)
          complete_internal — both endpoints same complete neuron (weight=1.0)
          complete_boundary — one endpoint in a complete neuron, other not (weight=1.0)
        Contact midpoint = mean of the two SV centroids (in seg voxel coords).
        Outputs: <output_dir>/edges_labeled.parquet

After all datastacks are processed, a merged edges_labeled.parquet (with a
`datastack` column added) is written to BASE_OUTPUT_DIR for training.

Ground-truth strategy
─────────────────────
COMPLETE_ROOT_IDS (config.py) is the primary label source.  Every edge
whose both endpoints belong to the same complete neuron is a guaranteed merge;
every edge leaving a complete neuron is a guaranteed split.  CG explicit
operations add additional labeled edges wherever a proofreader directly acted.

The two sources complement each other:
  • complete_internal / complete_boundary → large balanced set, no API overhead
  • cg_explicit → high-confidence decisions, often includes hard cases the
    model should see (the proofreader chose to act on them)
"""

from __future__ import annotations

import os
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from pymongo import MongoClient
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from config import (
    DatastackConfig,
    DATASTACKS,
    BASE_OUTPUT_DIR,
    VOXEL_RES_NM,
    PIPELINE_WORKERS,
    MAX_NODES, MAX_EDGES,
    WEIGHT_CG_EXPLICIT, WEIGHT_COMPLETE_INTERNAL, WEIGHT_COMPLETE_BOUNDARY,
    MAX_COMPLETE_INTERNAL_PER_ROOT,
    USE_GRAPH_FEATURES,
)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Helpers
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _ts(t0: float, msg: str = "") -> None:
    elapsed = time.time() - t0
    print(f"  ✓ {msg}  ({elapsed:.1f}s)", flush=True)


def _make_cg(ds: DatastackConfig):
    """Thread-safe: each call creates a fresh CAVEclient."""
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(ds.cg_credentials)
    from caveclient import CAVEclient
    return CAVEclient(ds.cg_datastack, server_address=ds.cg_server).chunkedgraph


def _g2sv_lookup(graphene_ids: set | list, ds: DatastackConfig) -> dict[int, int]:
    """
    Vectorised range lookup via ids_to_graphene_ranges.npz.
    Returns {graphene_id: sv_id}.
    """
    ids  = np.array(list(graphene_ids), dtype=np.int64)
    d    = np.load(ds.g2sv_npz_path)
    i    = np.searchsorted(d["range_starts"], ids, side="right") - 1
    i    = np.clip(i, 0, len(d["range_starts"]) - 1)
    valid    = (ids >= d["range_starts"][i]) & (ids <= d["range_ends"][i])
    flat_idx = d["offsets"][i] + (ids - d["range_starts"][i])
    ok       = np.where(valid)[0]
    sv_ids   = d["flat_initial"][flat_idx[ok]]
    return dict(zip(ids[ok].tolist(), sv_ids.tolist()))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Step 1: nodes
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _extract_nodes(ds: DatastackConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Pull SV centroids from MongoDB, map them to root IDs via ChunkedGraph.

    Returns:
        nodes_df     — sv_id, cx, cy, cz (seg voxels), root_id
        root_stats   — root_id, fragment_count, is_complete
    """
    print("\n══ Step 1: supervoxel nodes ══════════════════════════════════", flush=True)

    # ── MongoDB: parallel range scans ────────────────────────────────────────
    _has_size = bool(ds.sv_field_size)
    client = MongoClient(ds.mongo_uri)
    col    = client[ds.mongo_db][ds.mongo_sv_col]
    proj   = {ds.sv_field_id: 1, ds.sv_field_cx: 1, ds.sv_field_cy: 1,
              ds.sv_field_cz: 1, "_id": 0}
    if _has_size:
        proj[ds.sv_field_size] = 1

    total  = col.estimated_document_count()
    limit  = MAX_NODES or total
    min_sv = col.find_one(sort=[(ds.sv_field_id,  1)],
                          projection={ds.sv_field_id: 1})[ds.sv_field_id]
    max_sv = col.find_one(sort=[(ds.sv_field_id, -1)],
                          projection={ds.sv_field_id: 1})[ds.sv_field_id]
    client.close()

    print(f"  MongoDB SVs (estimated): {total:,}  limit: {limit:,}  "
          f"size_field={'yes' if _has_size else 'no'}", flush=True)
    chunk     = (max_sv - min_sv) // PIPELINE_WORKERS + 1
    per_cap   = (limit // PIPELINE_WORKERS + 1) if MAX_NODES else None
    ranges    = [(min_sv + i * chunk, min_sv + (i+1) * chunk)
                 for i in range(PIPELINE_WORKERS)]
    t0 = time.time()

    def _fetch_range(lo, hi, cap):
        _c = MongoClient(ds.mongo_uri)[ds.mongo_db][ds.mongo_sv_col]
        sv_ids, xs, ys, zs, szs = [], [], [], [], []
        for doc in _c.find({ds.sv_field_id: {"$gte": lo, "$lt": hi}},
                           projection=proj, batch_size=100_000):
            sv_ids.append(doc[ds.sv_field_id])
            xs.append(doc[ds.sv_field_cx])
            ys.append(doc[ds.sv_field_cy])
            zs.append(doc[ds.sv_field_cz])
            if _has_size:
                szs.append(doc.get(ds.sv_field_size, 0))
            if cap and len(sv_ids) >= cap:
                break
        return sv_ids, xs, ys, zs, szs

    all_sv, all_x, all_y, all_z, all_sz = [], [], [], [], []
    with ThreadPoolExecutor(max_workers=PIPELINE_WORKERS) as ex:
        futs = [ex.submit(_fetch_range, lo, hi, per_cap) for lo, hi in ranges]
        for f in tqdm(as_completed(futs), total=len(futs), desc="  sv ranges"):
            sv, x, y, z, sz = f.result()
            all_sv.extend(sv); all_x.extend(x)
            all_y.extend(y);   all_z.extend(z)
            all_sz.extend(sz)

    if MAX_NODES and len(all_sv) > MAX_NODES:
        all_sv = all_sv[:MAX_NODES]; all_x = all_x[:MAX_NODES]
        all_y  = all_y[:MAX_NODES];  all_z  = all_z[:MAX_NODES]
        all_sz = all_sz[:MAX_NODES]

    # nm → voxel coordinate transform
    cx = (np.array(all_x, dtype=np.float64) - ds.world_offset_nm[2]) / VOXEL_RES_NM[2]
    cy = (np.array(all_y, dtype=np.float64) - ds.world_offset_nm[1]) / VOXEL_RES_NM[1]
    cz = (np.array(all_z, dtype=np.float64) - ds.world_offset_nm[0]) / VOXEL_RES_NM[0]
    nodes = pd.DataFrame({"sv_id": all_sv, "cx": cx, "cy": cy, "cz": cz})
    if _has_size:
        nodes["size"] = np.array(all_sz, dtype=np.int64)
    _ts(t0, f"loaded {len(nodes):,} supervoxels from MongoDB")

    # ── ChunkedGraph: leaf IDs → root IDs ────────────────────────────────────
    print("  Fetching root mapping from ChunkedGraph...", flush=True)
    cg = _make_cg(ds)

    t0 = time.time()
    oldest_ts = cg.get_oldest_timestamp()
    delta     = cg.get_delta_roots(oldest_ts)[1]
    latest    = list(set(cg.get_latest_roots(list(delta))))
    _ts(t0, f"{len(latest):,} latest edited roots")

    # Resolve COMPLETE_ROOT_IDS at the same moment to stay consistent
    resolved_complete: set[int] = set()
    if ds.complete_root_ids:
        t0 = time.time()
        resolved_complete = set(cg.get_latest_roots(list(ds.complete_root_ids)))
        _ts(t0, f"{len(resolved_complete)}/{len(ds.complete_root_ids)} complete roots resolved")

    # Bulk get_leaves_many (batches of 200 to avoid silent truncation)
    print(f"  get_leaves_many for {len(latest):,} roots "
          f"({PIPELINE_WORKERS} threads)...", flush=True)
    _tl = threading.local()
    def _tl_cg():
        if not hasattr(_tl, "cg"):
            _tl.cg = _make_cg(ds)
        return _tl.cg

    t0 = time.time()
    LEAF_BATCH = 200
    leaf_batches = [latest[i:i+LEAF_BATCH] for i in range(0, len(latest), LEAF_BATCH)]
    leaf_to_root: dict[int, int] = {}
    with ThreadPoolExecutor(max_workers=PIPELINE_WORKERS) as ex:
        futs = [ex.submit(lambda b: _tl_cg().get_leaves_many(b), b) for b in leaf_batches]
        for f in tqdm(as_completed(futs), total=len(futs), desc="  leaves (bulk)"):
            for root_id, leaf_ids in f.result().items():
                for leaf in leaf_ids:
                    leaf_to_root[int(leaf)] = int(root_id)
    _ts(t0, f"{len(leaf_to_root):,} leaf IDs (bulk pass)")

    # Complete neurons: fetch individually to guarantee full coverage
    # (get_leaves_many may silently truncate very large responses)
    if resolved_complete:
        print(f"  Fetching leaves individually for {len(resolved_complete)} "
              f"complete neurons...", flush=True)
        t0 = time.time()
        for root_id in tqdm(resolved_complete, desc="  complete leaves"):
            for leaf in cg.get_leaves(root_id, stop_layer=1):
                leaf_to_root[int(leaf)] = int(root_id)
        _ts(t0, f"{len(leaf_to_root):,} leaf IDs total")

    # graphene → sv via range lookup
    t0 = time.time()
    g2sv = _g2sv_lookup(set(leaf_to_root.keys()), ds)
    sv_to_root = {sv: leaf_to_root[g] for g, sv in g2sv.items() if g in leaf_to_root}
    _ts(t0, f"mapped {len(sv_to_root):,} SVs → {len(set(sv_to_root.values())):,} roots")

    complete_sv_ids: set[int] = set()
    if resolved_complete:
        for g, sv in g2sv.items():
            if leaf_to_root.get(g) in resolved_complete:
                complete_sv_ids.add(sv)
        print(f"  SVs in complete neurons: {len(complete_sv_ids):,}", flush=True)

    nodes["root_id"] = nodes["sv_id"].map(sv_to_root)
    n_missing = nodes["root_id"].isna().sum()
    if n_missing:
        print(f"  {n_missing:,} SVs have no proofread root — dropping")
        nodes = nodes.dropna(subset=["root_id"])
    nodes["root_id"] = nodes["root_id"].astype("int64")

    # ── root-level stats ──────────────────────────────────────────────────────
    complete_roots_in_nodes = set(
        nodes.loc[nodes["sv_id"].isin(complete_sv_ids), "root_id"]
    )
    root_stats = (
        nodes.groupby("root_id")
        .agg(fragment_count=("sv_id", "count"))
        .reset_index()
    )
    root_stats["is_complete"] = root_stats["root_id"].isin(complete_roots_in_nodes)

    nodes.to_parquet(ds.output_dir / "nodes_raw.parquet", index=False)
    root_stats.to_parquet(ds.output_dir / "root_stats.parquet", index=False)
    print(f"\n  Wrote nodes_raw.parquet      ({len(nodes):,} rows)")
    print(f"  Wrote root_stats.parquet     ({len(root_stats):,} roots  "
          f"complete={root_stats['is_complete'].sum()})")

    if root_stats["is_complete"].any():
        comp = root_stats[root_stats["is_complete"]]
        print(f"\n  Complete neuron fragment counts (top 20):")
        print(comp.nlargest(20, "fragment_count")[["root_id", "fragment_count"]].to_string(index=False))

    return nodes, root_stats


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Step 2: CG explicit labels
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _extract_labels_cg(ds: DatastackConfig) -> pd.DataFrame:
    """
    Fetch all human merge/split operations from the CG change log.

    Returns labels_df with columns: sv_u, sv_v, label, weight, source.
    """
    print("\n══ Step 2: CG explicit labels ════════════════════════════════", flush=True)

    cg = _make_cg(ds)
    _tl = threading.local()
    def _tl_cg():
        if not hasattr(_tl, "cg"):
            _tl.cg = _make_cg(ds)
        return _tl.cg

    # ── get all roots ever edited ─────────────────────────────────────────────
    t0 = time.time()
    oldest_ts   = cg.get_oldest_timestamp()
    delta       = cg.get_delta_roots(oldest_ts)[1]
    latest      = list(set(cg.get_latest_roots(list(delta))))
    _ts(t0, f"{len(latest):,} latest edited roots")

    # ── change log: op_id → (is_merge, timestamp_ms) ─────────────────────────
    print(f"  Fetching tabular change log ({PIPELINE_WORKERS} threads)...", flush=True)
    t0     = time.time()
    BATCH  = 1_000
    op_info: dict[int, tuple[bool, int]] = {}
    batches = [latest[i:i+BATCH] for i in range(0, len(latest), BATCH)]

    def _fetch_log(batch):
        try:
            logs = _tl_cg().get_tabular_change_log(batch, filtered=True)
            out  = {}
            for df in logs.values():
                if not isinstance(df, pd.DataFrame) or "operation_id" not in df.columns:
                    continue
                for row in df.itertuples(index=False):
                    ts = int(row.timestamp) if hasattr(row, "timestamp") else 0
                    out[int(row.operation_id)] = (bool(row.is_merge), ts)
            return out
        except Exception as e:
            print(f"\n  WARNING change log batch failed: {e}", flush=True)
            return {}

    with ThreadPoolExecutor(max_workers=PIPELINE_WORKERS) as ex:
        futs = [ex.submit(_fetch_log, b) for b in batches]
        for f in tqdm(as_completed(futs), total=len(futs), desc="  change log"):
            op_info.update(f.result())
    _ts(t0, f"{len(op_info):,} operations")

    # ── operation details: op_id → {added_edges / removed_edges} ─────────────
    print(f"  Fetching operation details ({PIPELINE_WORKERS} threads)...", flush=True)
    t0   = time.time()
    BATCH = 500
    op_details: dict[int, dict] = {}
    op_batches = [list(op_info.keys())[i:i+BATCH]
                  for i in range(0, len(op_info), BATCH)]

    def _fetch_details(batch):
        try:
            d = _tl_cg().get_operation_details(batch)
            return {int(k): v for k, v in d.items()}
        except Exception as e:
            print(f"\n  WARNING op details batch failed: {e}", flush=True)
            return {}

    with ThreadPoolExecutor(max_workers=PIPELINE_WORKERS) as ex:
        futs = [ex.submit(_fetch_details, b) for b in op_batches]
        for f in tqdm(as_completed(futs), total=len(futs), desc="  op details"):
            op_details.update(f.result())
    _ts(t0, f"{len(op_details):,} op details")

    # ── collect graphene IDs and resolve to sv IDs ────────────────────────────
    graphene_needed: set[int] = set()
    for detail in op_details.values():
        for edge in detail.get("added_edges",   []):
            graphene_needed.update(int(x) for x in edge[:2])
        for edge in detail.get("removed_edges", []):
            graphene_needed.update(int(x) for x in edge[:2])

    print(f"  Resolving {len(graphene_needed):,} graphene IDs → sv IDs...", flush=True)
    t0   = time.time()
    g2sv = _g2sv_lookup(graphene_needed, ds)
    _ts(t0, f"resolved {len(g2sv):,} / {len(graphene_needed):,}")

    # ── build labels — sorted by timestamp so last-op-wins ───────────────────
    sorted_ops = sorted(op_details.keys(),
                        key=lambda oid: op_info.get(oid, (False, 0))[1])
    seen: dict[tuple[int,int], int] = {}   # canonical (min,max) → label

    for op_id in tqdm(sorted_ops, desc="  building labels", unit="op"):
        detail   = op_details[op_id]
        info     = op_info.get(op_id)
        is_merge = info[0] if info is not None else (
            True  if detail.get("added_edges")   else
            False if detail.get("removed_edges") else None
        )
        if is_merge is None:
            continue

        label = 1 if is_merge else 0
        for edge in detail.get("added_edges" if is_merge else "removed_edges", []):
            sv_u = g2sv.get(int(edge[0]))
            sv_v = g2sv.get(int(edge[1]))
            if sv_u is None or sv_v is None:
                continue
            seen[(min(sv_u, sv_v), max(sv_u, sv_v))] = label

    n_merge = sum(v == 1 for v in seen.values())
    n_split = sum(v == 0 for v in seen.values())
    print(f"\n  CG explicit labels: merge={n_merge:,}  split={n_split:,}")

    labels_df = pd.DataFrame(
        [{"sv_u": u, "sv_v": v, "label": lbl,
          "weight": WEIGHT_CG_EXPLICIT, "source": "cg_explicit"}
         for (u, v), lbl in seen.items()],
    ) if seen else pd.DataFrame(columns=["sv_u", "sv_v", "label", "weight", "source"])

    labels_df.to_parquet(ds.output_dir / "labels_cg.parquet", index=False)
    print(f"  Wrote labels_cg.parquet      ({len(labels_df):,} rows)")
    return labels_df


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Step 3: edges
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _iter_edges(sv_ids: set, ds: DatastackConfig):
    """
    Yields (sv_u, sv_v, contact_area) for every edge incident to sv_ids.
    Deduplicates by canonical (min, max) key. Parallel batched $in queries.
    """
    client  = MongoClient(ds.mongo_uri)
    sv_list = list(sv_ids)
    BATCH   = 10_000
    proj    = {ds.edge_field_u: 1, ds.edge_field_v: 1,
               ds.edge_field_score: 1, "_id": 0}
    batches = [sv_list[i:i+BATCH] for i in range(0, len(sv_list), BATCH)]

    def _query(batch):
        _col = MongoClient(ds.mongo_uri)[ds.mongo_db][ds.mongo_edge_col]
        out  = {}
        for doc in _col.find({ds.edge_field_u: {"$in": batch}},
                             projection=proj, batch_size=50_000):
            u, v = int(doc[ds.edge_field_u]), int(doc[ds.edge_field_v])
            out[(min(u, v), max(u, v))] = (u, v, float(doc[ds.edge_field_score]))
        return out

    seen: set = set()
    try:
        with ThreadPoolExecutor(max_workers=PIPELINE_WORKERS) as ex:
            futs = [ex.submit(_query, b) for b in batches]
            for f in tqdm(as_completed(futs), total=len(futs), desc="  edge batches"):
                for key, (u, v, score) in f.result().items():
                    if key not in seen:
                        seen.add(key)
                        yield u, v, score
    finally:
        client.close()


def _label_edges(
    edges: pd.DataFrame,
    nodes: pd.DataFrame,
    root_stats: pd.DataFrame,
    cg_labels: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Vectorised labeling.  Returns (labeled_df, context_df).
    """
    t0 = time.time()
    print(f"  Labeling {len(edges):,} edges (vectorised)...", flush=True)

    _has_size = "size" in nodes.columns
    _meta_cols = {"cx": "cx_u", "cy": "cy_u", "cz": "cz_u", "root_id": "root_u"}
    _meta_cols_v = {"cx": "cx_v", "cy": "cy_v", "cz": "cz_v", "root_id": "root_v"}
    if _has_size:
        _meta_cols["size"] = "size_u"
        _meta_cols_v["size"] = "size_v"

    _node_cols = ["sv_id", "cx", "cy", "cz", "root_id"] + (["size"] if _has_size else [])
    meta = nodes[_node_cols].set_index("sv_id")
    edges = edges.join(meta.rename(columns=_meta_cols),   on="sv_u")
    edges = edges.join(meta.rename(columns=_meta_cols_v), on="sv_v")

    before = len(edges)
    edges  = edges.dropna(subset=["root_u", "root_v"])
    if len(edges) < before:
        print(f"  Dropped {before-len(edges):,} edges with missing SV metadata")

    edges["root_u"] = edges["root_u"].astype("int64")
    edges["root_v"] = edges["root_v"].astype("int64")
    edges["contact_cx"] = (edges["cx_u"] + edges["cx_v"]) / 2.0
    edges["contact_cy"] = (edges["cy_u"] + edges["cy_v"]) / 2.0
    edges["contact_cz"] = (edges["cz_u"] + edges["cz_v"]) / 2.0

    # ── CG explicit labels ────────────────────────────────────────────────────
    cg_map = {
        (min(int(r.sv_u), int(r.sv_v)), max(int(r.sv_u), int(r.sv_v))): (
            r.label, r.weight, r.source
        )
        for r in cg_labels.itertuples(index=False)
    }
    keys     = [(min(int(u), int(v)), max(int(u), int(v)))
                for u, v in zip(edges["sv_u"], edges["sv_v"])]
    cg_hits  = [cg_map.get(k) for k in keys]

    edges["label"]  = None
    edges["weight"] = 0.0
    edges["source"] = "unknown"

    mask_cg = pd.array([h is not None for h in cg_hits], dtype=bool)
    if mask_cg.any():
        cg_mask_idx = edges.index[mask_cg]
        edges.loc[cg_mask_idx, "label"]  = [cg_hits[i][0] for i in np.where(mask_cg)[0]]
        edges.loc[cg_mask_idx, "weight"] = [cg_hits[i][1] for i in np.where(mask_cg)[0]]
        edges.loc[cg_mask_idx, "source"] = [cg_hits[i][2] for i in np.where(mask_cg)[0]]

    # ── complete_internal ─────────────────────────────────────────────────────
    complete_roots = set(root_stats.loc[root_stats["is_complete"], "root_id"])
    mask_same    = edges["root_u"] == edges["root_v"]
    mask_u_comp  = edges["root_u"].isin(complete_roots)
    mask_ci      = ~pd.array(mask_cg, dtype=bool) & mask_same & mask_u_comp

    if MAX_COMPLETE_INTERNAL_PER_ROOT and mask_ci.sum() > 0:
        ci_idx = edges.index[mask_ci]
        ci_sub = edges.loc[ci_idx, ["root_u"]].copy()
        ci_sub["_ord"] = np.random.default_rng(42).permutation(len(ci_sub))
        ci_sub  = ci_sub.sort_values("_ord")
        ci_sub["_rank"] = ci_sub.groupby("root_u").cumcount()
        keep = ci_sub.index[ci_sub["_rank"] < MAX_COMPLETE_INTERNAL_PER_ROOT]
        mask_ci_kept = pd.Series(False, index=edges.index)
        mask_ci_kept.loc[keep] = True
        mask_ci = mask_ci_kept
        print(f"  complete_internal after cap: {mask_ci.sum():,}")

    edges.loc[mask_ci, "label"]  = 1
    edges.loc[mask_ci, "weight"] = WEIGHT_COMPLETE_INTERNAL
    edges.loc[mask_ci, "source"] = "complete_internal"

    # ── complete_boundary ─────────────────────────────────────────────────────
    mask_diff   = edges["root_u"] != edges["root_v"]
    mask_v_comp = edges["root_v"].isin(complete_roots)
    mask_cb     = (~pd.array(mask_cg, dtype=bool) & ~mask_ci & mask_diff &
                   (mask_u_comp | mask_v_comp))

    edges.loc[mask_cb, "label"]  = 0
    edges.loc[mask_cb, "weight"] = WEIGHT_COMPLETE_BOUNDARY
    edges.loc[mask_cb, "source"] = "complete_boundary"

    _ts(t0, f"cg={mask_cg.sum():,}  ci={mask_ci.sum():,}  cb={mask_cb.sum():,}")

    cols_out = [
        "sv_u", "sv_v",
        "contact_cx", "contact_cy", "contact_cz",
        "cx_u", "cy_u", "cz_u",
        "cx_v", "cy_v", "cz_v",
        "merge_score", "degree_u", "degree_v",
        "size_u", "size_v",
        "root_u", "root_v",
        "label", "weight", "source",
    ]
    edges = edges[[c for c in cols_out if c in edges.columns]]

    labeled  = edges[edges["label"].notna()].copy()
    context  = edges[edges["label"].isna()].copy()
    return labeled, context


def _extract_edges(
    ds: DatastackConfig,
    nodes: pd.DataFrame,
    root_stats: pd.DataFrame,
    cg_labels: pd.DataFrame,
) -> pd.DataFrame:
    print("\n══ Step 3: edges ═════════════════════════════════════════════", flush=True)

    sv_ids: set = set()
    sv_ids.update(int(x) for x in cg_labels["sv_u"])
    sv_ids.update(int(x) for x in cg_labels["sv_v"])

    complete_roots = set(root_stats.loc[root_stats["is_complete"], "root_id"])
    if complete_roots:
        comp_sv = set(int(x) for x in nodes.loc[nodes["root_id"].isin(complete_roots), "sv_id"])
        sv_ids.update(comp_sv)
        print(f"  SVs to query: {len(sv_ids):,}  "
              f"(complete-neuron SVs: {len(comp_sv):,})", flush=True)
    else:
        print("  WARNING: no complete neurons — only CG explicit edges will be labeled",
              flush=True)

    cap = MAX_EDGES
    rows = []
    for sv_u, sv_v, score in _iter_edges(sv_ids, ds):
        rows.append((sv_u, sv_v, score))
        if cap and len(rows) >= cap:
            print(f"  [DEV] stopped at MAX_EDGES={cap:,}")
            break
    if not rows:
        print("  WARNING: no edges found — check MongoDB collection name and index")
        return pd.DataFrame(columns=["sv_u", "sv_v", "merge_score",
                                     "label", "weight", "source"])

    edges_df = pd.DataFrame(rows, columns=["sv_u", "sv_v", "merge_score"])
    print(f"  Raw edges fetched: {len(edges_df):,}", flush=True)

    if USE_GRAPH_FEATURES:
        deg = pd.concat([edges_df["sv_u"], edges_df["sv_v"]]).value_counts()
        edges_df["degree_u"] = edges_df["sv_u"].map(deg).fillna(1).astype(np.int32)
        edges_df["degree_v"] = edges_df["sv_v"].map(deg).fillna(1).astype(np.int32)
        print(f"  Degree computed  median={deg.median():.0f}  max={deg.max()}", flush=True)
    else:
        edges_df["degree_u"] = 0
        edges_df["degree_v"] = 0

    labeled, context = _label_edges(edges_df, nodes, root_stats, cg_labels)

    # ── save unfiltered version so filters can be re-applied without rerunning ─
    unfiltered_path = ds.output_dir / "edges_labeled_unfiltered.parquet"
    labeled.to_parquet(unfiltered_path, index=False)
    print(f"  Saved unfiltered: {unfiltered_path}  ({len(labeled):,} edges)")

    # ── size filters ──────────────────────────────────────────────────────────
    n_before = len(labeled)

    if ds.min_voxels is not None:
        sizes_path = ds.output_dir / "sv_sizes.parquet"
        if not sizes_path.exists():
            print(f"  WARNING: sv_sizes.parquet not found at {sizes_path} — skipping voxel filter")
        else:
            sizes = pd.read_parquet(sizes_path).set_index("sv_id")["voxel_count"]
            vc_u = labeled["sv_u"].map(sizes).fillna(0)
            vc_v = labeled["sv_v"].map(sizes).fillna(0)
            mask = (vc_u >= ds.min_voxels) & (vc_v >= ds.min_voxels)
            n_drop = (~mask).sum()
            labeled = labeled[mask].reset_index(drop=True)
            print(f"  Voxel filter (>= {ds.min_voxels}): dropped {n_drop:,} edges")

    if ds.min_edge_count is not None:
        from collections import Counter
        counts = Counter(labeled["sv_u"].tolist() + labeled["sv_v"].tolist())
        ec_u = labeled["sv_u"].map(counts)
        ec_v = labeled["sv_v"].map(counts)
        mask = (ec_u >= ds.min_edge_count) & (ec_v >= ds.min_edge_count)
        n_drop = (~mask).sum()
        labeled = labeled[mask].reset_index(drop=True)
        print(f"  Edge-count filter (>= {ds.min_edge_count}): dropped {n_drop:,} edges")

    if ds.min_contact_dist is not None:
        du = np.sqrt((labeled["cx_u"] - labeled["contact_cx"])**2 +
                     (labeled["cy_u"] - labeled["contact_cy"])**2 +
                     (labeled["cz_u"] - labeled["contact_cz"])**2)
        dv = np.sqrt((labeled["cx_v"] - labeled["contact_cx"])**2 +
                     (labeled["cy_v"] - labeled["contact_cy"])**2 +
                     (labeled["cz_v"] - labeled["contact_cz"])**2)
        mask = (du >= ds.min_contact_dist) & (dv >= ds.min_contact_dist)
        n_drop = (~mask).sum()
        labeled = labeled[mask].reset_index(drop=True)
        print(f"  Contact-dist filter (>= {ds.min_contact_dist} vx): dropped {n_drop:,} edges")

    if n_before != len(labeled):
        print(f"  After filters: {n_before:,} → {len(labeled):,} edges")

    labeled.to_parquet(ds.output_dir / "edges_labeled.parquet", index=False)
    context.to_parquet(ds.output_dir / "edges_context.parquet", index=False)
    print(f"\n  Wrote edges_labeled.parquet  ({len(labeled):,} rows)")
    print(f"  Wrote edges_context.parquet  ({len(context):,} rows)")

    if len(labeled) > 0:
        print(f"\n  Label breakdown:")
        for src, grp in labeled.groupby("source"):
            n_m = (grp["label"] == 1).sum()
            n_s = (grp["label"] == 0).sum()
            print(f"    {src:30s}  merge={n_m:,}  split={n_s:,}  "
                  f"ratio={n_m/max(n_s,1):.2f}")
        print(f"\n  TOTAL  merge={(labeled['label']==1).sum():,}  "
              f"split={(labeled['label']==0).sum():,}")

    return labeled


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Entry point
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def run(
    skip_nodes:     bool = False,
    skip_cg:        bool = False,
    no_cg:          bool = False,
    datastack_name: str | None = None,
):
    """
    Run the full pipeline for each datastack in DATASTACKS (or just the one
    named by datastack_name).

    After all datastacks complete, writes a merged edges_labeled.parquet
    (with a `datastack` column) to BASE_OUTPUT_DIR for use by dataset.py.

    Set skip_nodes=True / skip_cg=True to load cached intermediates for steps
    that already completed.
    Set no_cg=True to skip CG labels entirely and use only complete-neuron edges.
    """
    BASE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    t_total = time.time()

    targets = [ds for ds in DATASTACKS
               if datastack_name is None or ds.name == datastack_name]

    if not targets:
        names = [ds.name for ds in DATASTACKS]
        raise ValueError(f"No datastack named {datastack_name!r}. Available: {names}")

    all_labeled: list[pd.DataFrame] = []

    _empty_cg = pd.DataFrame(columns=["sv_u", "sv_v", "label", "weight", "source"])

    for ds in targets:
        print(f"\n{'═'*60}", flush=True)
        print(f"  Datastack: {ds.name}", flush=True)
        print(f"{'═'*60}", flush=True)
        ds.output_dir.mkdir(parents=True, exist_ok=True)

        if not skip_nodes:
            nodes, root_stats = _extract_nodes(ds)
        else:
            print("  (loading cached nodes_raw + root_stats)", flush=True)
            nodes      = pd.read_parquet(ds.output_dir / "nodes_raw.parquet")
            root_stats = pd.read_parquet(ds.output_dir / "root_stats.parquet")

        if no_cg:
            print("  (--no-cg: skipping CG labels, using complete-neuron edges only)",
                  flush=True)
            cg_labels = _empty_cg
        elif not skip_cg:
            cg_labels = _extract_labels_cg(ds)
        else:
            print("  (loading cached labels_cg)", flush=True)
            cg_labels = pd.read_parquet(ds.output_dir / "labels_cg.parquet")

        labeled = _extract_edges(ds, nodes, root_stats, cg_labels)
        labeled["datastack"] = ds.name
        all_labeled.append(labeled)

    # ── merge all datastacks into a single training parquet ───────────────────
    if len(all_labeled) > 1 or datastack_name is None:
        merged = pd.concat(all_labeled, ignore_index=True)
        out_path = BASE_OUTPUT_DIR / "edges_labeled.parquet"
        merged.to_parquet(out_path, index=False)
        elapsed = time.time() - t_total
        print(f"\n{'═'*60}", flush=True)
        print(f"  Merged {len(all_labeled)} datastack(s) → {len(merged):,} total labeled edges")
        print(f"  Wrote {out_path}")
        print(f"  Total time: {elapsed/60:.1f} min")
        return merged
    else:
        labeled = all_labeled[0]
        elapsed = time.time() - t_total
        print(f"\n══ Done in {elapsed/60:.1f} min ══════════════════════════════════════",
              flush=True)
        print(f"  edges_labeled.parquet → {targets[0].output_dir / 'edges_labeled.parquet'}",
              flush=True)
        return labeled


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-nodes", action="store_true",
                    help="Load nodes_raw.parquet + root_stats.parquet from cache "
                         "(skip step 1 if already ran)")
    ap.add_argument("--skip-cg",    action="store_true",
                    help="Load labels_cg.parquet from cache (skip step 2)")
    ap.add_argument("--no-cg",      action="store_true",
                    help="Skip CG explicit labels entirely — use only complete-neuron edges")
    ap.add_argument("--datastack",  default=None, metavar="NAME",
                    help="Run only this datastack (default: all in DATASTACKS)")
    args = ap.parse_args()
    run(skip_nodes=args.skip_nodes, skip_cg=args.skip_cg, no_cg=args.no_cg,
        datastack_name=args.datastack)
