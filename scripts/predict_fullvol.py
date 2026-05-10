#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
predict_fullvol.py — Fast tiled inference with block-wise disk-backed accumulation.

Key differences from predict_fast.py:
    • The output volume is processed one XY block at a time
    • Only one block's scratch data lives on disk at once
    • The temp accumulation location is explicit and required
    • N parallel model workers share one GPU for throughput

Usage:
        python predict_fullvol.py \
                --checkpoint tmp/run04/models/best_weights/last.pth \
                --sam2_base_ckpt .../sam2_hiera_base_plus.pt \
                --zarr_path /path/to/input.zarr --raw_key RAW \
                --out_zarr /path/to/output.zarr --out_key pred \
                --accum_dir /path/to/workspace \
                --block_size 512 \
                --device cuda:0 --canvas_embed --tile_size 200 --overlap 100 \
                --n_workers 3

Output arrays in --out_zarr (uint8, divide by 255 to get [0,1]):
    <out_key>      (Z, H, W)    membrane probability
    <out_key>_aff  (3, Z, H, W) affinity maps (+X, +Y, +Z)

Scratch usage is bounded by one spatial block at a time.
"""

from __future__ import annotations

import argparse
import contextlib
from concurrent.futures import ThreadPoolExecutor
import json
import os
import queue
import sys
import threading
from pathlib import Path

import numpy as np
import numcodecs
import torch
import torch._dynamo
torch._dynamo.config.suppress_errors = True
import torch.nn.functional as F
import zarr
from scipy.ndimage import uniform_filter
from tqdm import tqdm

numcodecs.blosc.set_nthreads(4)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

_REPO = Path(__file__).resolve().parent
_SAM4EM_DIR = _REPO.parent / "third_party" / "sam4em_upstream"
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_SAM4EM_DIR))

from sam4em_affinity.affinity_head import AffinityHead
from sam4em_affinity.sam_affinity_wrapper import SamAffinityWrapper
from LoRa_image_encoder2 import LoRA_Sam
from sam2.build_sam import build_sam

_MEAN = 0.485
_STD = 0.229


# ─────────────────────────────────────────────────────────────────────────────
# Model Loading
# ─────────────────────────────────────────────────────────────────────────────

def load_model(
    checkpoint_path: str,
    sam2_base_ckpt: str,
    lora_rank: int,
    double_mask: bool,
    mem_avg_parm: float,
    device: torch.device,
    use_compile: bool = True,
) -> SamAffinityWrapper:
    global _MEAN, _STD

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    state = {k.replace("module.", "", 1): v for k, v in state.items()}

    img_size = state["sam.sam.mem.positional_encoding"].shape[-1] * 4
    mem_slot = state["sam.sam.mem.memory"].shape[0]

    settings_path = Path(checkpoint_path).parent.parent / "settings.json"
    cfg = {}
    if settings_path.exists():
        with open(settings_path) as f:
            cfg = json.load(f)
    double_mask = bool(cfg.get("double_mask", double_mask))
    mem_avg_parm = float(cfg.get("mem_avg_parm", mem_avg_parm))
    lora_rank = int(cfg.get("lora", lora_rank))
    _MEAN = float(cfg.get("norm_mean", _MEAN))
    _STD = float(cfg.get("norm_std", _STD))

    print(f"  img_size={img_size}  mem_slot={mem_slot}  double_mask={double_mask}")

    sam_base = build_sam(
        checkpoint_sam2=sam2_base_ckpt,
        is_double_masking=double_mask,
        img_size=img_size,
        num_classes=1,
        mem_slot=mem_slot,
        mem_avg_parm=mem_avg_parm,
    )
    lora_sam = LoRA_Sam(sam_base, lora_rank)
    aff_head = AffinityHead(in_channels=256, mid_channels=64, n_dirs=3)
    model = SamAffinityWrapper(lora_sam, aff_head)

    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"  Missing keys: {len(missing)}")
    if unexpected:
        print(f"  Unexpected keys: {len(unexpected)}")

    model.to(device).eval()

    if use_compile:
        try:
            os.environ["TORCH_DYNAMO_DISABLE_SYMBOLIC_SHAPES"] = "1"
            sam = model.sam.sam
            with torch.cuda.device(device):
                sam.image_encoder = torch.compile(
                    sam.image_encoder,
                    mode="reduce-overhead",
                    fullgraph=False,
                    dynamic=False,
                )
                sam.fpn = torch.compile(
                    sam.fpn,
                    mode="reduce-overhead",
                    fullgraph=False,
                )
            print("  torch.compile enabled")
        except Exception as e:
            print(f"  torch.compile failed ({e}), continuing without")
    else:
        print("  torch.compile disabled")

    return model


# ─────────────────────────────────────────────────────────────────────────────
# Raw I/O & Preprocessing
# ─────────────────────────────────────────────────────────────────────────────

def read_and_preprocess(
    raw,
    z_axis: int,
    zs: int,
    ze: int,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    img_size: int,
    H: int,
    W: int,
    canvas_embed: bool,
    pin_memory: bool = False,
) -> torch.Tensor:
    """Read and preprocess a batch of Z slices for one tile.
    Returns (B, 3, img_size, img_size) float32 CPU tensor.
    """
    z_ax = z_axis % raw.ndim
    ry0 = max(0, y0)
    ry1 = min(H, y1)
    rx0 = max(0, x0)
    rx1 = min(W, x1)
    pad_top = ry0 - y0
    pad_bot = y1 - ry1
    pad_left = rx0 - x0
    pad_right = x1 - rx1

    if z_ax == 0:
        block = np.asarray(raw[zs:ze, ry0:ry1, rx0:rx1], dtype=np.float32)
    else:
        idx = [slice(None)] * raw.ndim
        idx[z_ax] = slice(zs, ze)
        idx[-2] = slice(ry0, ry1)
        idx[-1] = slice(rx0, rx1)
        block = np.asarray(raw[tuple(idx)], dtype=np.float32)

    if pad_top or pad_bot or pad_left or pad_right:
        block = np.pad(
            block,
            ((0, 0), (pad_top, pad_bot), (pad_left, pad_right)),
            mode="reflect",
        )

    mn = block.min(axis=(1, 2), keepdims=True)
    mx = block.max(axis=(1, 2), keepdims=True)
    rng = np.where(mx > mn, mx - mn, 1.0)
    block = (block - mn) / rng

    t = torch.from_numpy(block).unsqueeze(1)  # (B, 1, h, w)

    if canvas_embed and (t.shape[-2] < img_size or t.shape[-1] < img_size):
        th, tw = t.shape[-2], t.shape[-1]
        cy = (img_size - th) // 2
        cx = (img_size - tw) // 2
        canvas = torch.zeros(t.shape[0], 1, img_size, img_size, dtype=t.dtype)
        canvas[:, :, cy : cy + th, cx : cx + tw] = t
        t = canvas
    elif t.shape[-2] != img_size or t.shape[-1] != img_size:
        t = F.interpolate(
            t, size=(img_size, img_size), mode="bilinear", align_corners=False
        )

    t = t.expand(-1, 3, -1, -1).contiguous()
    t = (t - _MEAN) / _STD
    if pin_memory and torch.cuda.is_available():
        t = t.pin_memory()
    return t


# ─────────────────────────────────────────────────────────────────────────────
# Decoding & Tile Processing
# ─────────────────────────────────────────────────────────────────────────────

def decode_slice(
    sam,
    fpn_feat: torch.Tensor,
    prev_mask: torch.Tensor,
    amp_ctx,
    double_mask: bool,
) -> torch.Tensor:
    """Run memory update + mask decoder for one slice.
    Returns low_res_masks (1, 1, lr, lr) — sigmoid not applied.
    """
    masks = prev_mask.unsqueeze(0).float()

    with amp_ctx:
        curr_embedding = sam.mem(fpn_feat, masks)
        sparse_emb, dense_emb = sam.prompt_encoder(points=None, boxes=None, masks=masks)
        low_res_masks, _, _, up_embedd = sam.mask_decoder(
            image_embeddings=curr_embedding,
            image_pe=sam.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_emb,
            dense_prompt_embeddings=dense_emb,
            multimask_output=False,
            repeat_image=True,
        )

        if double_mask and sam.mask_decoder2 is not None:
            mask2 = (torch.sigmoid(low_res_masks) > 0.5).float()
            sparse2, dense2 = sam.prompt_encoder2(points=None, boxes=None, masks=mask2)
            low_res_masks, _, _, _ = sam.mask_decoder2(
                image_embeddings=curr_embedding,
                image_pe=sam.prompt_encoder2.get_dense_pe(),
                sparse_prompt_embeddings=sparse2,
                dense_prompt_embeddings=dense2,
                multimask_output=False,
                repeat_image=True,
                up_embedd=up_embedd,
            )

    return low_res_masks


def tile_starts(size: int, tile: int, overlap: int) -> list[int]:
    """Return tile start positions covering the full dimension."""
    pad = overlap // 2
    step = tile - overlap
    starts = list(range(-pad, size - tile + pad, step))
    if not starts or starts[-1] + tile < size:
        starts.append(size - tile + pad)
    seen, out = set(), []
    for s in starts:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def estimate_block_ram_bytes(z: int, h: int, w: int) -> dict[str, int]:
    sum_prob = z * h * w * np.dtype(np.float32).itemsize
    sum_aff = 3 * z * h * w * np.dtype(np.float32).itemsize
    sum_w = z * h * w * np.dtype(np.float32).itemsize
    return {
        "sum_prob": sum_prob,
        "sum_aff": sum_aff,
        "sum_w": sum_w,
        "total": sum_prob + sum_aff + sum_w,
    }


def iter_blocks(h: int, w: int, block_size: int):
    for by0 in range(0, h, block_size):
        by1 = min(by0 + block_size, h)
        for bx0 in range(0, w, block_size):
            bx1 = min(bx0 + block_size, w)
            yield by0, by1, bx0, bx1


def tile_intersects_block(
    y0: int, y1: int, x0: int, x1: int,
    by0: int, by1: int, bx0: int, bx1: int,
) -> bool:
    return not (y1 <= by0 or y0 >= by1 or x1 <= bx0 or x0 >= bx1)


# ─────────────────────────────────────────────────────────────────────────────
# Per-tile inference (runs in a worker thread, owns one model instance)
# ─────────────────────────────────────────────────────────────────────────────

def infer_tile(
    model: SamAffinityWrapper,
    raw,
    y0: int,
    x0: int,
    Z: int,
    H: int,
    W: int,
    z_ax: int,
    tile_size: int,
    encode_batch: int,
    canvas_embed: bool,
    amp_ctx,
    double_mask: bool,
    cy0: int,
    cy1: int,
    cx0: int,
    cx1: int,
    gpu_lock: threading.Lock,
) -> tuple[np.ndarray, np.ndarray]:
    """Process one tile column (all Z slices). Returns (tile_prob, tile_aff)."""
    sam = model.sam.sam
    aff_head = model.affinity_head
    device = next(model.parameters()).device
    img_size = sam.mem.positional_encoding.shape[-1] * 4
    mask_size = img_size
    y1, x1 = y0 + tile_size, x0 + tile_size

    tile_prob = np.empty((Z, tile_size, tile_size), dtype=np.float32)
    tile_aff = np.empty((3, Z, tile_size, tile_size), dtype=np.float32)

    n_chunks = (Z + encode_batch - 1) // encode_batch

    with torch.inference_mode():
        sam.mem.memory.zero_()
        prev_mask = torch.zeros(1, img_size, img_size, device=device)

        # Prefetch first chunk in background
        with ThreadPoolExecutor(max_workers=1) as prefetch:
            def submit_read(cs):
                return prefetch.submit(
                    read_and_preprocess,
                    raw, z_ax, cs, min(cs + encode_batch, Z),
                    y0, y1, x0, x1, img_size, H, W, canvas_embed,
                    device.type == "cuda",
                )

            chunk_future = submit_read(0)

            for chunk_idx in range(n_chunks):
                zs = chunk_idx * encode_batch
                ze = min(zs + encode_batch, Z)
                real = ze - zs

                chunk_cpu = chunk_future.result()
                if chunk_idx + 1 < n_chunks:
                    chunk_future = submit_read((chunk_idx + 1) * encode_batch)

                chunk_gpu = chunk_cpu.to(device, non_blocking=True)
                del chunk_cpu

                if real < encode_batch:
                    batch = torch.cat([chunk_gpu, chunk_gpu[: encode_batch - real]], dim=0)
                else:
                    batch = chunk_gpu

                # Serialize GPU ops across workers — CUDA kernel launches are
                # async but cuDNN/cublas state is per-stream; a single lock
                # ensures workers don't interleave kernel launches on the default stream.
                with gpu_lock:
                    with amp_ctx:
                        backbone_out = sam.image_encoder(batch)
                        f1, f2, f3 = backbone_out["backbone_fpn"]
                        p1, p2, p3 = backbone_out["vision_pos_enc"]
                        fpn_out = sam.fpn(f1 + p1, f2 + p2, f3 + p3)
                    del batch, backbone_out, f1, f2, f3, p1, p2, p3, chunk_gpu

                    with amp_ctx:
                        aff_batch = aff_head(fpn_out)

                    fpn_h, fpn_w = aff_batch.shape[-2], aff_batch.shape[-1]
                    if canvas_embed and tile_size < mask_size:
                        aff_scale = fpn_h / mask_size
                        affy0 = round(cy0 * aff_scale)
                        affx0 = round(cx0 * aff_scale)
                        affy1 = round(cy1 * aff_scale)
                        affx1 = round(cx1 * aff_scale)
                    else:
                        affy0 = affx0 = 0
                        affy1, affx1 = fpn_h, fpn_w

                    prob_chunk_gpu = []
                    aff_chunk_gpu = []

                    for i in range(real):
                        fpn_feat = fpn_out[i : i + 1]
                        sam.mem.memory.clamp_(-10.0, 10.0)
                        low_res_masks = decode_slice(sam, fpn_feat, prev_mask, amp_ctx, double_mask)

                        prob_full = torch.nan_to_num(
                            torch.sigmoid(low_res_masks[0, 0].float()), nan=0.0
                        )
                        aff_fpn = torch.nan_to_num(
                            torch.sigmoid(aff_batch[i].float()), nan=0.0
                        )

                        prob_crop = prob_full[cy0:cy1, cx0:cx1]
                        aff_crop  = aff_fpn[:, affy0:affy1, affx0:affx1]

                        if prob_crop.shape[-2] == tile_size and prob_crop.shape[-1] == tile_size:
                            prob_tile_t = prob_crop
                        else:
                            prob_tile_t = F.interpolate(
                                prob_crop.unsqueeze(0).unsqueeze(0),
                                size=(tile_size, tile_size),
                                mode="bilinear",
                                align_corners=False,
                            ).squeeze()

                        # aff is always at fpn resolution (tile_size/4) — always needs resize
                        aff_tile_t = F.interpolate(
                            aff_crop.unsqueeze(0),
                            size=(tile_size, tile_size),
                            mode="bilinear",
                            align_corners=False,
                        ).squeeze(0)

                        prev_mask = (prob_full.unsqueeze(0) > 0.5).float()
                        prob_chunk_gpu.append(prob_tile_t)
                        aff_chunk_gpu.append(aff_tile_t)

                    prob_stacked = torch.stack(prob_chunk_gpu)
                    aff_stacked = torch.stack(aff_chunk_gpu).permute(1, 0, 2, 3)
                    del prob_chunk_gpu, aff_chunk_gpu, fpn_out, aff_batch

                # D2H outside lock — lets another worker start GPU work immediately
                prob_chunk_np = prob_stacked.cpu().numpy()
                aff_chunk_np = aff_stacked.cpu().numpy()
                del prob_stacked, aff_stacked

                tile_prob[zs:ze] = prob_chunk_np
                tile_aff[:, zs:ze] = aff_chunk_np

    return tile_prob, tile_aff


# ─────────────────────────────────────────────────────────────────────────────
# Inference Loop
# ─────────────────────────────────────────────────────────────────────────────

_ACCUM_SENTINEL = None  # signals accumulator thread to stop


def run_inference(
    models: list[SamAffinityWrapper],
    raw,
    out_prob: zarr.Array,
    out_aff: zarr.Array,
    z_axis: int,
    tile_size: int,
    overlap: int,
    encode_batch: int,
    use_amp: bool,
    double_mask: bool,
    canvas_embed: bool,
    bias_sigma: int,
    block_size: int,
    progress_path: Path | None = None,
    done_blocks: set[int] | None = None,
) -> None:
    n_workers = len(models)
    z_ax = z_axis % raw.ndim
    shape = list(raw.shape)
    Z = shape.pop(z_ax)
    H, W = shape[-2], shape[-1]

    device = next(models[0].parameters()).device
    amp_ctxs = [
        torch.autocast(device_type=device.type, dtype=torch.float16) if use_amp
        else contextlib.nullcontext()
        for _ in models
    ]

    img_size = models[0].sam.sam.mem.positional_encoding.shape[-1] * 4
    mask_size = img_size

    ys = tile_starts(H, tile_size, overlap)
    xs = tile_starts(W, tile_size, overlap)
    all_tiles = [(y0, x0) for y0 in ys for x0 in xs]
    n_tiles = len(all_tiles)

    print(f"  tiles: {len(ys)}y × {len(xs)}x = {n_tiles} columns, {Z} slices each")
    print(
        f"  tile_size={tile_size}  overlap={overlap}  canvas_embed={canvas_embed}  "
        f"encode_batch={encode_batch}  amp={use_amp}  n_workers={n_workers}"
    )

    if canvas_embed and tile_size < mask_size:
        cy0 = (mask_size - tile_size) // 2
        cx0 = (mask_size - tile_size) // 2
        cy1 = cy0 + tile_size
        cx1 = cx0 + tile_size
    else:
        cy0 = cx0 = 0
        cy1 = cx1 = mask_size

    blend_w = np.outer(
        np.hanning(tile_size).astype(np.float32) + 1e-3,
        np.hanning(tile_size).astype(np.float32) + 1e-3,
    )

    def accumulate_tile_batch(
        sum_prob, sum_aff, sum_w,
        prob_all, aff_all,
        y0, y1, x0, x1,
        by0, by1, bx0, bx1,
    ) -> None:
        vy0 = max(y0, by0); vy1 = min(y1, by1)
        vx0 = max(x0, bx0); vx1 = min(x1, bx1)
        if vy0 >= vy1 or vx0 >= vx1:
            return
        py0 = vy0 - y0; py1 = py0 + (vy1 - vy0)
        px0 = vx0 - x0; px1 = px0 + (vx1 - vx0)
        ly0 = vy0 - by0; ly1 = ly0 + (vy1 - vy0)
        lx0 = vx0 - bx0; lx1 = lx0 + (vx1 - vx0)
        wp = blend_w[py0:py1, px0:px1]

        # Direct numpy += — no zarr R/W overhead since accumulators are now RAM arrays
        sum_prob[:, ly0:ly1, lx0:lx1] += prob_all[:, py0:py1, px0:px1] * wp[np.newaxis]
        sum_aff[:, :, ly0:ly1, lx0:lx1] += aff_all[:, :, py0:py1, px0:px1] * wp[np.newaxis, np.newaxis]
        sum_w[:, ly0:ly1, lx0:lx1] += wp[np.newaxis]

    def finalize_block(sum_prob, sum_aff, sum_w, by0, by1, bx0, bx1) -> None:
        wt_safe = np.where(sum_w > 0, sum_w, 1.0)
        prob = sum_prob / wt_safe
        aff = sum_aff / wt_safe[np.newaxis]

        if bias_sigma > 0:
            for z in range(Z):
                bias = uniform_filter(prob[z], size=bias_sigma)
                prob[z] = np.clip(prob[z] / np.maximum(bias, 0.05), 0, 1)
                for c in range(3):
                    bc = uniform_filter(aff[c, z], size=bias_sigma)
                    aff[c, z] = np.clip(aff[c, z] / np.maximum(bc, 0.05), 0, 1)

        out_prob[:, by0:by1, bx0:bx1] = (prob * 255).astype(np.uint8)
        out_aff[:, :, by0:by1, bx0:bx1] = (aff * 255).astype(np.uint8)

    blocks = list(iter_blocks(H, W, block_size))
    max_block_h = min(block_size, H)
    max_block_w = min(block_size, W)
    scratch_sizes = estimate_block_ram_bytes(Z, max_block_h, max_block_w)
    print(f"  block_size={block_size}  blocks={len(blocks)}")
    print(
        "  max block scratch (float32, uncompressed): "
        f"{scratch_sizes['total']/1e9:.2f} GB total "
        f"[sum_prob={scratch_sizes['sum_prob']/1e9:.2f} GB, "
        f"sum_aff={scratch_sizes['sum_aff']/1e9:.2f} GB, "
        f"sum_w={scratch_sizes['sum_w']/1e9:.2f} GB]"
    )

    # One lock serializes GPU kernel launches across workers.
    # Workers share the default CUDA stream so their kernels must not interleave.
    gpu_lock = threading.Lock()

    for block_idx, (by0, by1, bx0, bx1) in enumerate(blocks, start=1):
        if progress_path is not None and block_idx in done_blocks:
            print(f"  Skipping block {block_idx}/{len(blocks)} (already done)")
            continue
        block_h = by1 - by0
        block_w = bx1 - bx0
        block_tiles = [
            (y0, x0)
            for y0, x0 in all_tiles
            if tile_intersects_block(y0, y0 + tile_size, x0, x0 + tile_size, by0, by1, bx0, bx1)
        ]
        print(
            f"\nBlock {block_idx}/{len(blocks)}: y={by0}:{by1} x={bx0}:{bx1} "
            f"({block_h}×{block_w}), tiles={len(block_tiles)}"
        )

        # In-RAM accumulation — eliminates zarr scratch R/W from the hot path.
        # Peak RAM: (1+3+1) × Z × block_h × block_w × 4B ≈ 14.7 GB at block=1024, Z=703.
        sum_prob = np.zeros((Z, block_h, block_w), dtype=np.float32)
        sum_aff  = np.zeros((3, Z, block_h, block_w), dtype=np.float32)
        sum_w    = np.zeros((Z, block_h, block_w), dtype=np.float32)

        pbar = tqdm(
            total=len(block_tiles) * Z,
            unit="slice",
            desc=f"block {block_idx}/{len(blocks)}",
        )

        # Accumulator thread: serializes numpy writes so workers never write
        # concurrently to overlapping spatial regions.
        accum_queue: queue.Queue = queue.Queue(maxsize=n_workers * 2)

        def accumulator_thread():
            while True:
                item = accum_queue.get()
                if item is _ACCUM_SENTINEL:
                    break
                tile_prob, tile_aff, ty0, tx0 = item
                accumulate_tile_batch(
                    sum_prob, sum_aff, sum_w,
                    tile_prob, tile_aff,
                    ty0, ty0 + tile_size, tx0, tx0 + tile_size,
                    by0, by1, bx0, bx1,
                )

        accum_thread = threading.Thread(target=accumulator_thread, daemon=True)
        accum_thread.start()

        tile_queue: queue.Queue = queue.Queue()
        for t in block_tiles:
            tile_queue.put(t)

        def worker_fn(worker_id: int):
            model = models[worker_id]
            amp_ctx = amp_ctxs[worker_id]
            while True:
                try:
                    ty0, tx0 = tile_queue.get_nowait()
                except queue.Empty:
                    break
                tile_prob, tile_aff = infer_tile(
                    model=model,
                    raw=raw,
                    y0=ty0,
                    x0=tx0,
                    Z=Z,
                    H=H,
                    W=W,
                    z_ax=z_ax,
                    tile_size=tile_size,
                    encode_batch=encode_batch,
                    canvas_embed=canvas_embed,
                    amp_ctx=amp_ctx,
                    double_mask=double_mask,
                    cy0=cy0,
                    cy1=cy1,
                    cx0=cx0,
                    cx1=cx1,
                    gpu_lock=gpu_lock,
                )
                accum_queue.put((tile_prob, tile_aff, ty0, tx0))
                pbar.update(Z)

        worker_threads = [
            threading.Thread(target=worker_fn, args=(i,), daemon=True)
            for i in range(n_workers)
        ]
        for t in worker_threads:
            t.start()
        for t in worker_threads:
            t.join()

        accum_queue.put(_ACCUM_SENTINEL)
        accum_thread.join()

        pbar.close()

        print(f"  Finalizing block {block_idx}/{len(blocks)} to output zarr...")
        finalize_block(sum_prob, sum_aff, sum_w, by0, by1, bx0, bx1)
        del sum_prob, sum_aff, sum_w

        if progress_path is not None:
            done_blocks.add(block_idx)
            progress_path.write_text(json.dumps(sorted(done_blocks)))

        print(f"  Block {block_idx}/{len(blocks)} complete")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Tiled SAM4EM-Affinity inference with incremental zarr writes.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    p.add_argument("--checkpoint", required=True,
                   help="Path to trained SAM4EM-Affinity checkpoint (.pth).")
    p.add_argument("--sam2_base_ckpt", required=True,
                   help="Path to the pretrained SAM2 base checkpoint (.pt).")
    p.add_argument("--zarr_path", required=True,
                   help="Path to the input zarr store containing raw EM data.")
    p.add_argument("--raw_key", default="raw",
                   help="Array key within the input zarr (default: raw).")
    p.add_argument("--out_zarr", required=True,
                   help="Path to the output zarr store (created if it doesn't exist).")
    p.add_argument("--out_key", default="pred",
                   help="Array key for output predictions (default: pred). "
                        "Affinity is written to <out_key>_aff.")
    p.add_argument("--accum_dir", default=None,
                   help="Ignored (accumulation is now in RAM). Kept for backwards compatibility.")

    p.add_argument("--z_axis", type=int, default=None,
                   help="Z axis index in the raw array. Default: auto-detect as the smallest dimension.")
    p.add_argument("--tile_size", type=int, default=200,
                   help="Spatial tile size in pixels (default: 200). Must fit in GPU memory.")
    p.add_argument("--overlap", type=int, default=32,
                   help="Overlap between adjacent tiles in pixels for seamless blending (default: 32).")
    p.add_argument("--encode_batch", type=int, default=8,
                   help="Z slices per encoder forward pass (default: 8). Higher = more GPU memory, "
                        "better throughput.")
    p.add_argument("--canvas_embed", action="store_true", default=False,
                   help="Embed tiles smaller than img_size into a zero-padded canvas instead of "
                        "resizing. Preserves pixel-accurate resolution for small tiles.")
    p.add_argument("--device", default="cuda:0",
                   help="PyTorch device string, e.g. cuda:0 (default: cuda:0).")
    p.add_argument("--no_amp", action="store_true",
                   help="Disable AMP mixed precision (use full float32).")
    p.add_argument("--no_compile", action="store_true",
                   help="Disable torch.compile on the image encoder and FPN.")
    p.add_argument("--n_workers", type=int, default=1,
                   help="Number of parallel model instances on the GPU (default: 1). "
                        "Multiple workers pipeline CPU I/O with GPU compute.")
    p.add_argument("--overwrite", action="store_true",
                   help="Ignore existing progress and restart from scratch.")

    p.add_argument("--lora", type=int, default=100,
                   help="LoRA rank (default: 100). Overridden by settings.json if present.")
    p.add_argument("--double_mask", action="store_true",
                   help="Enable the second mask decoder head. Overridden by settings.json if present.")
    p.add_argument("--mem_avg_parm", type=float, default=0.1,
                   help="EMA coefficient for memory bank update (default: 0.1). "
                        "Overridden by settings.json if present.")
    p.add_argument("--bias_sigma", type=int, default=400,
                   help="Sigma (pixels) of local bias correction filter (0=disable, default: 400). "
                        "Corrects spatially varying brightness bias in the output.")
    p.add_argument("--block_size", type=int, default=512,
                   help="XY block size for block-wise output accumulation (default: 512). "
                        "Larger blocks use more RAM but reduce zarr write overhead.")

    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  n_workers: {args.n_workers}")

    print("Loading models...")
    models = []
    for i in range(args.n_workers):
        print(f"  Loading worker {i}...")
        # Only compile the first model — torch.compile caches compiled graphs
        # keyed on the module, so subsequent identical models won't benefit and
        # will just waste warmup time.
        m = load_model(
            checkpoint_path=args.checkpoint,
            sam2_base_ckpt=args.sam2_base_ckpt,
            lora_rank=args.lora,
            double_mask=args.double_mask,
            mem_avg_parm=args.mem_avg_parm,
            device=device,
            use_compile=(not args.no_compile) and (i == 0),
        )
        models.append(m)

    print(f"Opening input zarr: {args.zarr_path}")
    root = zarr.open(args.zarr_path, mode="r")
    raw = root[args.raw_key]
    print(f"  shape={raw.shape}  dtype={raw.dtype}")

    shape = list(raw.shape)
    z_axis = args.z_axis if args.z_axis is not None else int(np.argmin(raw.shape))
    print(f"  z_axis={z_axis}")
    z_ax = z_axis % len(shape)
    Z = shape.pop(z_ax)
    H, W = shape[-2], shape[-1]


    print(f"Creating output zarr: {args.out_zarr}")
    out_root = zarr.open(args.out_zarr, mode="a")
    xy_chunk = 512
    # On resume, open existing arrays rather than zeroing them out
    resuming = not args.overwrite and args.out_key in out_root
    if resuming:
        out_prob = out_root[args.out_key]
        out_aff = out_root[args.out_key + "_aff"]
        print(f"  Resuming into existing arrays")
    else:
        out_prob = out_root.zeros(
            args.out_key,
            shape=(Z, H, W),
            dtype=np.uint8,
            chunks=(1, xy_chunk, xy_chunk),
            overwrite=True,
        )
        out_aff = out_root.zeros(
            args.out_key + "_aff",
            shape=(3, Z, H, W),
            dtype=np.uint8,
            chunks=(3, 1, xy_chunk, xy_chunk),
            overwrite=True,
        )
    print(f"  out_prob: {out_prob.shape}")
    print(f"  out_aff:  {out_aff.shape}")

    # Resume support: track completed blocks in a sidecar file next to the output zarr
    progress_path = Path(str(args.out_zarr).rstrip("/") + ".predict_progress.json")
    done_blocks: set[int] = set()
    if progress_path.exists() and not args.overwrite:
        done_blocks = set(json.loads(progress_path.read_text()))
        print(f"Resuming: {len(done_blocks)} blocks already done (progress file: {progress_path})")
    elif args.overwrite and progress_path.exists():
        progress_path.unlink()
        print("Overwrite mode: cleared progress file")

    scratch_sizes = estimate_block_ram_bytes(Z, min(args.block_size, H), min(args.block_size, W))
    print(
        "Estimated max scratch per block: "
        f"{scratch_sizes['total']/1e9:.2f} GB uncompressed float32 "
        f"(sum_prob={scratch_sizes['sum_prob']/1e9:.2f} GB, "
        f"sum_aff={scratch_sizes['sum_aff']/1e9:.2f} GB, "
        f"sum_w={scratch_sizes['sum_w']/1e9:.2f} GB)"
    )

    print("\nRunning inference...")
    run_inference(
        models=models,
        raw=raw,
        out_prob=out_prob,
        out_aff=out_aff,
        z_axis=z_axis,
        tile_size=args.tile_size,
        overlap=args.overlap,
        encode_batch=args.encode_batch,
        use_amp=not args.no_amp,
        double_mask=args.double_mask,
        canvas_embed=args.canvas_embed,
        bias_sigma=args.bias_sigma,
        block_size=args.block_size,
        progress_path=progress_path,
        done_blocks=done_blocks,
    )

    print("Done.")


if __name__ == "__main__":
    main()
