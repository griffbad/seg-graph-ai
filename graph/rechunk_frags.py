"""
rechunk_frags.py — fast parallel rechunking of a zarr frag array.

Strategy:
  - Read entire source zarr chunks in parallel (aligned to chunk boundaries)
  - Multiple threads hide RAID latency
  - Bounded queue limits memory use

Run:
    python rechunk_frags.py /path/to/src.zarr/frags /path/to/dst.zarr
    python rechunk_frags.py --help
"""

import math
import time
import argparse
from queue import Queue
from threading import Thread, Event, Lock
from tqdm import tqdm
import numpy as np
import zarr
import numcodecs
import os


numcodecs.blosc.use_threads = True


def parse_args():
    p = argparse.ArgumentParser(description="Fast parallel rechunking by whole zarr chunks")
    p.add_argument("src", help="source zarr frags array path (e.g. /data/frags.zarr/frags)")
    p.add_argument("dst", help="destination zarr store path (e.g. /data/frags_rechunked.zarr)")
    p.add_argument("--array", default="frags", help="array name inside zarr store")
    p.add_argument("--out-chunk", default="64,64,64", help="output chunk shape as comma-separated ints")
    p.add_argument("--clevel", type=int, default=5, help="zstd compression level for Blosc")
    p.add_argument("--read-workers", type=int, default=0, help="number of read threads (0=auto)")
    p.add_argument("--write-workers", type=int, default=0, help="number of write threads (0=auto)")
    p.add_argument("--queue-size", type=int, default=0, help="max in-flight chunks (0=auto)")
    p.add_argument(
        "--missing-chunk-policy",
        choices=["fill", "error"],
        default="fill",
        help="how to handle missing source chunks (default: fill with source fill_value)",
    )
    p.add_argument("--no-du", action="store_true", help="skip computing final disk usage with du")
    return p.parse_args()


def parse_chunk_arg(s):
    return tuple(int(x) for x in s.replace(" ", "").split(","))


def reader_worker(src, work_queue, data_queue, pbar, err_queue, stop_event, missing_chunk_policy, fill_value, missing_counter, missing_lock):
    """Read chunks from source zarr and enqueue them."""
    while True:
        if stop_event.is_set():
            return
        item = work_queue.get()
        if item is None:
            work_queue.task_done()
            break
        try:
            chunk_id, z0, z1, y0, y1, x0, x1 = item
            try:
                block = np.array(src[z0:z1, y0:y1, x0:x1])
            except KeyError:
                if missing_chunk_policy == "error":
                    raise
                # Sparse/missing chunk in store: treat as fill-value block.
                shape = (z1 - z0, y1 - y0, x1 - x0)
                block = np.full(shape, fill_value, dtype=src.dtype)
                with missing_lock:
                    missing_counter["count"] += 1

            data_queue.put((chunk_id, z0, z1, y0, y1, x0, x1, block))
            pbar.update(1)
        except Exception as exc:
            err_queue.put(exc)
            stop_event.set()
            return
        finally:
            work_queue.task_done()


def writer_worker(dst, data_queue, pbar, err_queue, stop_event):
    """Write chunks from queue to destination zarr."""
    while True:
        if stop_event.is_set() and data_queue.empty():
            return
        item = data_queue.get()
        if item is None:
            data_queue.task_done()
            break
        try:
            chunk_id, z0, z1, y0, y1, x0, x1, block = item
            dst[z0:z1, y0:y1, x0:x1] = block
            pbar.update(1)
        except Exception as exc:
            err_queue.put(exc)
            stop_event.set()
            return
        finally:
            data_queue.task_done()


def main():
    args = parse_args()

    SRC = args.src
    DST = args.dst
    ARRAY = args.array
    OUT_CHUNK = parse_chunk_arg(args.out_chunk)

    compressor = numcodecs.Blosc(cname="zstd", clevel=args.clevel, shuffle=numcodecs.Blosc.BITSHUFFLE)

    src = zarr.open(SRC, mode="r")
    dst_store = zarr.open(DST, mode="a")

    print(f"src: {src.shape} {src.dtype}  chunks={src.chunks}")
    print(f"dst: {DST}/{ARRAY}  chunks={OUT_CHUNK}  compressor=zstd/bitshuffle")

    if ARRAY in dst_store:
        print("WARNING: destination array already exists, overwriting")
        del dst_store[ARRAY]

    dst = dst_store.zeros(
        ARRAY,
        shape=src.shape,
        chunks=OUT_CHUNK,
        dtype=src.dtype,
        compressor=compressor,
    )

    # Enumerate all source zarr chunks
    cz, cy, cx = src.chunks
    nz, ny, nx = src.shape
    n_z_chunks = math.ceil(nz / cz)
    n_y_chunks = math.ceil(ny / cy)
    n_x_chunks = math.ceil(nx / cx)
    n_chunks = n_z_chunks * n_y_chunks * n_x_chunks

    print(f"Reading {n_chunks} source chunks ({n_z_chunks}×{n_y_chunks}×{n_x_chunks})")
    print(f"Missing source chunks policy: {args.missing_chunk_policy}")

    # Worker counts
    read_workers = args.read_workers or max(2, (os.cpu_count() or 4) // 2)
    write_workers = args.write_workers or max(2, (os.cpu_count() or 4) // 2)
    queue_size = args.queue_size or max(read_workers * 2, 8)

    print(f"read_workers={read_workers}, write_workers={write_workers}, queue_size={queue_size}")

    # Build chunk ranges
    chunk_ranges = []
    chunk_id = 0
    for iz in range(n_z_chunks):
        z0 = iz * cz
        z1 = min(z0 + cz, nz)
        for iy in range(n_y_chunks):
            y0 = iy * cy
            y1 = min(y0 + cy, ny)
            for ix in range(n_x_chunks):
                x0 = ix * cx
                x1 = min(x0 + cx, nx)
                chunk_ranges.append((chunk_id, z0, z1, y0, y1, x0, x1))
                chunk_id += 1

    work_queue = Queue()
    data_queue = Queue(maxsize=queue_size)
    err_queue = Queue()
    stop_event = Event()
    missing_counter = {"count": 0}
    missing_lock = Lock()
    fill_value = 0 if src.fill_value is None else src.fill_value
    t0 = time.time()

    with tqdm(total=n_chunks * 2, desc="Rechunking (R+W)") as pbar:
        # Enqueue all work
        for chunk_range in chunk_ranges:
            work_queue.put(chunk_range)

        # Send sentinels for readers
        for _ in range(read_workers):
            work_queue.put(None)

        # Start reader threads
        reader_threads = []
        for _ in range(read_workers):
            t = Thread(
                target=reader_worker,
                args=(
                    src,
                    work_queue,
                    data_queue,
                    pbar,
                    err_queue,
                    stop_event,
                    args.missing_chunk_policy,
                    fill_value,
                    missing_counter,
                    missing_lock,
                ),
                daemon=False,
            )
            t.start()
            reader_threads.append(t)

        # Start writer threads
        writer_threads = []
        for _ in range(write_workers):
            t = Thread(target=writer_worker, args=(dst, data_queue, pbar, err_queue, stop_event), daemon=False)
            t.start()
            writer_threads.append(t)

        # Wait for all read tasks to complete.
        work_queue.join()

        # If any thread errored, stop quickly and raise.
        if not err_queue.empty():
            stop_event.set()

        # Send sentinels for writers
        for _ in range(write_workers):
            data_queue.put(None)

        # Wait for queued write tasks to complete.
        data_queue.join()

        # Wait for readers to finish
        for t in reader_threads:
            t.join()

        # Wait for writers to finish
        for t in writer_threads:
            t.join()

    if not err_queue.empty():
        raise RuntimeError(f"Rechunk failed: {err_queue.get()}")

    elapsed = time.time() - t0
    total_bytes = nz * ny * nx * src.dtype.itemsize
    throughput_gbps = (total_bytes / (1024 ** 3)) / max(1e-6, elapsed)
    print(f"\nDone in {elapsed:.1f}s")
    print(f"  shape={dst.shape}  chunks={dst.chunks}")
    print(f"  throughput: {throughput_gbps:.2f} GB/s")
    print(f"  missing source chunks filled: {missing_counter['count']}")

    if not args.no_du:
        import subprocess
        result = subprocess.run(["du", "-sh", DST], capture_output=True, text=True)
        print(f"  disk usage: {result.stdout.strip()}")


if __name__ == "__main__":
    main()
