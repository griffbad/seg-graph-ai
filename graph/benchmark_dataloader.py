"""
benchmark_dataloader.py — compare EdgeCropDataset vs ChunkBufferedDataset throughput.

Measures samples/sec and batch latency for both loaders over N batches,
using the same batch_size and augmentation as the real training loop.

Usage:
    python benchmark_dataloader.py
    python benchmark_dataloader.py --batches 100 --batch-size 16 --workers 8
"""

import sys
import time
import argparse
import statistics
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from config import OUTPUT_DIR
from dataset import EdgeCropDataset, ChunkBufferedDataset, sort_by_chunk
from augment import augment_crop


class EdgeAugment:
    def __call__(self, crop):
        return torch.from_numpy(augment_crop(crop.numpy()))


def make_loaders(df, batch_size, num_workers, prefetch_factor, pin_memory, aug,
                 aug_workers=16):
    """Return (edge_loader, chunk_loader) configured as they are in train.py."""

    edge_ds  = EdgeCropDataset(df, transform=aug)
    chunk_ds = ChunkBufferedDataset(df, transform=aug, aug_workers=aug_workers)

    edge_loader = DataLoader(
        edge_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        multiprocessing_context="fork" if num_workers > 0 else None,
        persistent_workers=(num_workers > 0),
        prefetch_factor=(prefetch_factor if num_workers > 0 else None),
    )
    chunk_loader = DataLoader(
        chunk_ds,
        batch_size=batch_size,
        shuffle=False,   # ordering managed by ChunkBufferedDataset
        num_workers=0,
        pin_memory=pin_memory,
    )
    return edge_loader, chunk_loader


def warmup(loader, n=3):
    it = iter(loader)
    for _ in range(n):
        try:
            next(it)
        except StopIteration:
            break


def run_benchmark(loader, n_batches, label, device):
    """
    Measure two things separately:
      fetch_time : time to get the next batch from the DataLoader (includes
                   any zarr I/O / chunk-load stall that the loader hasn't
                   hidden via prefetch yet)
      xfer_time  : time to move the batch to the GPU (.to + cuda sync)

    The GPU stutter the user sees is fetch_time — the GPU is idle waiting
    for this call to return.

    Returns (fetch_times, xfer_times) as lists of seconds.
    """
    fetch_times = []
    xfer_times  = []
    it = iter(loader)
    for i in range(n_batches):
        # --- fetch ---
        t0 = time.perf_counter()
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        t1 = time.perf_counter()

        # --- transfer ---
        crops = batch[0].to(device, non_blocking=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()

        fetch_times.append(t1 - t0)
        xfer_times.append(t2 - t1)

        if (i + 1) % 20 == 0:
            recent_f = fetch_times[-20:]
            avg_f = statistics.mean(recent_f) * 1000
            samples_sec = batch[0].shape[0] / max(statistics.mean(recent_f), 1e-9)
            print(f"  [{label}]  batch {i+1:3d}/{n_batches}  "
                  f"fetch={avg_f:.1f}ms  {samples_sec:.0f} samples/s")
    return fetch_times, xfer_times


def report(label, fetch_times, xfer_times, batch_size):
    def _stats(times, name):
        s = sorted(times)
        mean = statistics.mean(times)
        med  = statistics.median(times)
        p95  = s[int(0.95 * len(s))]
        p99  = s[int(0.99 * len(s))]
        sps  = batch_size / max(mean, 1e-9)
        print(f"  {name}:")
        print(f"    mean={mean*1000:.1f}ms  median={med*1000:.1f}ms  "
              f"p95={p95*1000:.1f}ms  p99={p99*1000:.1f}ms  "
              f"{sps:.0f} samp/s  stutter={p99/max(med,1e-9):.0f}x")
        return mean, med, p95, p99

    total = sum(fetch_times) + sum(xfer_times)
    print(f"\n{'─'*60}")
    print(f"  {label}  ({len(fetch_times)} batches, {total:.1f}s total)")
    print(f"{'─'*60}")
    _stats(fetch_times, "fetch  (GPU-idle time = stutter)")
    _stats(xfer_times,  "xfer   (H→D copy)")
    print(f"  effective throughput: "
          f"{batch_size / max(statistics.mean(fetch_times)+statistics.mean(xfer_times), 1e-9):.0f} samp/s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches",     type=int, default=100)
    ap.add_argument("--batch-size",  type=int, default=16)
    ap.add_argument("--workers",     type=int, default=8,
                    help="num_workers for EdgeCropDataset loader")
    ap.add_argument("--aug-workers", type=int, default=16,
                    help="process-pool workers for ChunkBufferedDataset augmentation")
    ap.add_argument("--prefetch",    type=int, default=4)
    ap.add_argument("--no-aug",      action="store_true",
                    help="disable augmentation (isolates raw I/O cost)")
    ap.add_argument("--warmup",      type=int, default=5,
                    help="batches to discard before timing")
    ap.add_argument("--skip-edge",   action="store_true",
                    help="skip EdgeCropDataset (saves time if you just want chunk numbers)")
    ap.add_argument("--n-rows",      type=int, default=None,
                    help="limit dataset to first N rows (faster iteration for testing)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin    = device.type == "cuda"
    aug    = None if args.no_aug else EdgeAugment()

    parquet_path        = OUTPUT_DIR / "edges_labeled.parquet"
    sorted_parquet_path = OUTPUT_DIR / "edges_labeled_sorted.parquet"

    labeled = pd.read_parquet(parquet_path)
    if args.n_rows:
        labeled = labeled.head(args.n_rows)

    if not sorted_parquet_path.exists():
        print("Sorting edges by zarr chunk (one-off)…")
        labeled_sorted = sort_by_chunk(labeled)
        labeled_sorted.to_parquet(sorted_parquet_path, index=False)
    else:
        labeled_sorted = pd.read_parquet(sorted_parquet_path)
        if args.n_rows:
            labeled_sorted = labeled_sorted.head(args.n_rows)

    print(f"\nDataset: {len(labeled_sorted):,} edges")
    print(f"batch_size={args.batch_size}  workers(edge)={args.workers}  "
          f"aug_workers(chunk)={args.aug_workers}  "
          f"prefetch={args.prefetch}  aug={'on' if aug else 'off'}  device={device}")

    edge_loader, chunk_loader = make_loaders(
        labeled_sorted, args.batch_size, args.workers, args.prefetch, pin, aug,
        aug_workers=args.aug_workers,
    )

    # ── EdgeCropDataset ────────────────────────────────────────────────────────
    if not args.skip_edge:
        print(f"\nWarming up EdgeCropDataset ({args.warmup} batches)…")
        warmup(edge_loader, args.warmup)
        print(f"Benchmarking EdgeCropDataset ({args.batches} batches)…")
        edge_fetch, edge_xfer = run_benchmark(edge_loader, args.batches,
                                              "EdgeCropDataset", device)
        report(f"EdgeCropDataset  (num_workers={args.workers})",
               edge_fetch, edge_xfer, args.batch_size)
    else:
        edge_fetch = edge_xfer = None

    # ── ChunkBufferedDataset ───────────────────────────────────────────────────
    print(f"\nWarming up ChunkBufferedDataset ({args.warmup} batches)…")
    warmup(chunk_loader, args.warmup)
    print(f"Benchmarking ChunkBufferedDataset ({args.batches} batches)…")
    chunk_fetch, chunk_xfer = run_benchmark(chunk_loader, args.batches,
                                            "ChunkBufferedDataset", device)
    report(f"ChunkBufferedDataset  (aug_workers={args.aug_workers} processes, prefetch thread)",
           chunk_fetch, chunk_xfer, args.batch_size)

    # ── summary ───────────────────────────────────────────────────────────────
    if edge_fetch is not None:
        speedup = statistics.mean(edge_fetch) / max(statistics.mean(chunk_fetch), 1e-9)
        stutter_edge  = (sorted(edge_fetch) [int(0.99*len(edge_fetch)) ]
                         / max(statistics.median(edge_fetch),  1e-9))
        stutter_chunk = (sorted(chunk_fetch)[int(0.99*len(chunk_fetch))]
                         / max(statistics.median(chunk_fetch), 1e-9))
        print(f"\n{'=':=<60}")
        print(f"  SUMMARY  (fetch latency = GPU stall time)")
        print(f"{'=':=<60}")
        print(f"  ChunkBuffered mean fetch:  {statistics.mean(chunk_fetch)*1000:.1f}ms")
        print(f"  EdgeCrop      mean fetch:  {statistics.mean(edge_fetch)*1000:.1f}ms")
        print(f"  Speedup (mean fetch):      {speedup:.1f}x")
        print(f"  Stutter (p99/med):")
        print(f"    EdgeCrop:      {stutter_edge:.0f}x")
        print(f"    ChunkBuffered: {stutter_chunk:.0f}x")
        print(f"{'=':=<60}\n")


if __name__ == "__main__":
    main()
