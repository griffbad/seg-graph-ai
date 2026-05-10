"""
rechunk_predictions.py — rechunk pred and pred_aff arrays from Z=1 to Z=100 chunks.

Typical use: SAM4EM outputs Z-slice-per-chunk zarrs; this script rechunks them to
Z=100 so the training pipeline can read large contiguous blocks efficiently.

Run:
    python rechunk_predictions.py /path/to/src_pred.zarr /path/to/dst_rechunked.zarr
    python rechunk_predictions.py --help
"""

import argparse
import time
import math
import numpy as np
import zarr
import numcodecs

numcodecs.blosc.use_threads = False


def rechunk_array(src_arr, dst_arr, out_chunks, label):
    shape = src_arr.shape
    cz = out_chunks[0] if src_arr.ndim == 3 else out_chunks[1]
    n_z = shape[0] if src_arr.ndim == 3 else shape[1]
    n_blocks = math.ceil(n_z / cz)
    t0 = time.time()
    for i in range(n_blocks):
        z0 = i * cz
        z1 = min(z0 + cz, n_z)
        if src_arr.ndim == 3:
            block = np.array(src_arr[z0:z1])
            dst_arr[z0:z1] = block
        else:
            block = np.array(src_arr[:, z0:z1])
            dst_arr[:, z0:z1] = block
        elapsed = time.time() - t0
        rate = (i + 1) / elapsed
        eta = (n_blocks - i - 1) / rate
        print(f"  {label}  block {i+1}/{n_blocks}  z={z0}-{z1}  "
              f"{elapsed:.0f}s elapsed  ETA {eta:.0f}s", flush=True)
    print(f"  {label} done in {time.time()-t0:.0f}s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src", help="source zarr store path (contains 'pred' and 'pred_aff' arrays)")
    p.add_argument("dst", help="destination zarr store path")
    p.add_argument("--z-chunk", type=int, default=100, help="output Z chunk size (default 100)")
    p.add_argument("--xy-chunk", type=int, default=512, help="output XY chunk size (default 512)")
    args = p.parse_args()

    Z_CHUNK = args.z_chunk
    XY = args.xy_chunk

    src = zarr.open(args.src, mode="r")
    dst = zarr.open(args.dst, mode="w")

    compressor = numcodecs.Blosc(cname="lz4", clevel=5, shuffle=numcodecs.Blosc.SHUFFLE)

    # ── pred (Z, Y, X) uint8 ──────────────────────────────────────────────────
    p_arr = src["pred"]
    print(f"pred: {p_arr.shape} {p_arr.dtype}  → chunks ({Z_CHUNK}, {XY}, {XY})")
    dst_p = dst.zeros(
        "pred",
        shape=p_arr.shape,
        chunks=(Z_CHUNK, XY, XY),
        dtype=p_arr.dtype,
        compressor=compressor,
    )
    rechunk_array(p_arr, dst_p, (Z_CHUNK, XY, XY), "pred")

    # ── pred_aff (3, Z, Y, X) uint8 ──────────────────────────────────────────
    a_arr = src["pred_aff"]
    print(f"\npred_aff: {a_arr.shape} {a_arr.dtype}  → chunks (3, {Z_CHUNK}, {XY}, {XY})")
    dst_a = dst.zeros(
        "pred_aff",
        shape=a_arr.shape,
        chunks=(3, Z_CHUNK, XY, XY),
        dtype=a_arr.dtype,
        compressor=compressor,
    )
    rechunk_array(a_arr, dst_a, (3, Z_CHUNK, XY, XY), "pred_aff")

    print("\nDone. Verify:")
    print(f"  pred:     {dst['pred'].shape}  chunks={dst['pred'].chunks}")
    print(f"  pred_aff: {dst['pred_aff'].shape}  chunks={dst['pred_aff'].chunks}")


if __name__ == "__main__":
    main()
