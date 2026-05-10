"""
augment.py — 3D augmentations for v6 edge crops.

Channel layout (see dataset.py):
  [0]      raw EM          float32 [0, 1]
  [1]      mask_u          float32 {0, 1}
  [2]      mask_v          float32 {0, 1}
  [3]      contact_zone    float32 {0, 1}
  [4]      sam4em          float32 [0, 1]  (if USE_SAM4EM)
  [4/5]    aff_x           float32 [0, 1]  (if USE_AFFINITY)
  [5/6]    aff_y
  [6/7]    aff_z

Augmentation rules:
  Spatial (flip, rot90, elastic): all channels.
  Intensity (scale/shift, gamma, noise, etc.): raw only.
  Elastic warp:
    - raw, sam4em, aff: bilinear (order=1) — continuous maps
    - mask_u, mask_v:   nearest  (order=0) — binary, must stay {0,1}
    - contact_zone:     recomputed from warped mask_u/mask_v so it
                        remains geometrically consistent
"""

from __future__ import annotations
import sys
from pathlib import Path
import random
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter, binary_dilation, binary_erosion

sys.path.insert(0, str(Path(__file__).parent))
from config import CONTACT_STRUCT


def augment_crop(crop: np.ndarray,
                 use_sam4em: bool | None = None,
                 use_affinity: bool | None = None) -> np.ndarray:
    """
    Full augmentation pipeline. Input/output: (C, Z, Y, X) float32.
    Channel layout: [raw, mask_u, mask_v, (sam4em)?, (aff x3)?]
    contact_zone is absent here — computed on-GPU in the training loop.

    use_sam4em / use_affinity: explicit flags; if None, fall back to config
    module globals (for backward-compat callers that don't pass them).
    """
    if use_sam4em is None:
        from config import USE_SAM4EM
        use_sam4em = USE_SAM4EM
    if use_affinity is None:
        from config import USE_AFFINITY
        use_affinity = USE_AFFINITY

    raw    = crop[0].copy()
    mask_u = crop[1].copy()
    mask_v = crop[2].copy()

    ch = 3
    sam4em = crop[ch].copy() if use_sam4em else None
    if use_sam4em:
        ch += 1

    aff = crop[ch:ch+3].copy() if use_affinity else None  # (3, Z, Y, X)

    # ── mask swap: u↔v are interchangeable labels; swap 50% of the time ──────
    if random.random() < 0.5:
        mask_u, mask_v = mask_v, mask_u

    # ── spatial: flip ─────────────────────────────────────────────────────────
    for ax, p in [(2, 0.5), (1, 0.5), (0, 0.2)]:
        if random.random() < p:
            raw    = np.flip(raw,    axis=ax).copy()
            mask_u = np.flip(mask_u, axis=ax).copy()
            mask_v = np.flip(mask_v, axis=ax).copy()
            if sam4em is not None:
                sam4em = np.flip(sam4em, axis=ax).copy()
            if aff is not None:
                aff = np.flip(aff, axis=ax + 1).copy()

    # ── spatial: rot90 in y-x plane ───────────────────────────────────────────
    if random.random() < 0.5:
        k = random.choice([1, 2, 3])
        raw    = np.rot90(raw,    k=k, axes=(1, 2)).copy()
        mask_u = np.rot90(mask_u, k=k, axes=(1, 2)).copy()
        mask_v = np.rot90(mask_v, k=k, axes=(1, 2)).copy()
        if sam4em is not None:
            sam4em = np.rot90(sam4em, k=k, axes=(1, 2)).copy()
        if aff is not None:
            aff = np.stack([np.rot90(aff[i], k=k, axes=(1, 2)) for i in range(3)])

    # ── spatial: elastic warp ─────────────────────────────────────────────────
    if random.random() < 0.3:
        shape  = raw.shape
        coarse = tuple(max(2, int(np.ceil(s / max(1, cps))) + 1)
                       for s, cps in zip(shape, (1, 40, 40)))
        disp = np.zeros((3,) + shape, dtype=np.float32)
        for c, sigma in enumerate((0.0, 2.5, 2.5)):
            if sigma == 0:
                continue
            noise  = np.random.randn(*coarse).astype(np.float32) * sigma
            noise  = gaussian_filter(noise, sigma=1.0)
            coords = np.mgrid[
                0:coarse[0]-1:shape[0]*1j,
                0:coarse[1]-1:shape[1]*1j,
                0:coarse[2]-1:shape[2]*1j,
            ]
            disp[c] = map_coordinates(noise, coords, order=1, mode="nearest")

        gz = np.arange(shape[0], dtype=np.float32).reshape(-1, 1, 1)
        gy = np.arange(shape[1], dtype=np.float32).reshape(1, -1, 1)
        gx = np.arange(shape[2], dtype=np.float32).reshape(1, 1, -1)
        warp_coords = np.array([gz + disp[0], gy + disp[1], gx + disp[2]])

        raw = np.clip(
            map_coordinates(raw, warp_coords, order=1, mode="mirror"),
            0.0, 1.0,
        ).astype(np.float32)

        # Binary masks: nearest-neighbour warp preserves {0,1}
        mask_u = (map_coordinates(mask_u, warp_coords, order=0, mode="constant",
                                  cval=0) > 0.5).astype(np.float32)
        mask_v = (map_coordinates(mask_v, warp_coords, order=0, mode="constant",
                                  cval=0) > 0.5).astype(np.float32)

        if sam4em is not None:
            sam4em = np.clip(
                map_coordinates(sam4em, warp_coords, order=1, mode="mirror"),
                0.0, 1.0,
            ).astype(np.float32)

        if aff is not None:
            aff = np.stack([
                np.clip(map_coordinates(aff[i], warp_coords, order=1, mode="mirror"),
                        0.0, 1.0).astype(np.float32)
                for i in range(3)
            ])

        # contact_zone is recomputed on-GPU after augmentation — nothing to do here.
        pass

    # ── mask morphology: random dilation/erosion ───────────────────────────────
    # Simulates different watershed aggressiveness across datasets/segmentations.
    # contact_zone is recomputed on-GPU from the modified masks — no extra wiring.
    mask_u, mask_v = _mask_morph_augment(mask_u, mask_v)

    # ── intensity: raw channel only ────────────────────────────────────────────
    raw = _intensity_augment(raw)
    raw = _defect_augment(raw)
    raw = _blur_augment(raw)
    raw = _sharpen_augment(raw)
    raw = _gamma_augment(raw)
    raw = _noise_augment(raw)
    raw = _cutout_augment(raw)

    # ── SAM4EM: noise + occasional full dropout ────────────────────────────────
    # aff_z quality is variable in practice; teach the model not to over-rely.
    if sam4em is not None:
        sam4em = _sam4em_augment(sam4em)

    # ── affinity: per-channel independent dropout ──────────────────────────────
    # Randomly zero individual aff channels so the model stays robust to
    # missing/low-quality affinity data at inference time.
    if aff is not None:
        aff = _aff_channel_dropout(aff)

    channels = [raw, mask_u, mask_v]
    if sam4em is not None:
        channels.append(sam4em)
    if aff is not None:
        channels.extend([aff[0], aff[1], aff[2]])
    return np.stack(channels)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Intensity helpers (raw only — unchanged from v5)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _intensity_augment(raw, scale_range=(0.8, 1.2), shift_range=(-0.15, 0.15)):
    raw = raw.copy()
    nz  = raw.shape[0]
    global_scale = float(np.random.uniform(*scale_range))
    global_shift = float(np.random.uniform(*shift_range))
    raw = raw * global_scale + global_shift
    scales = np.random.uniform(0.9, 1.1, size=(nz, 1, 1)).astype(np.float32)
    shifts = np.random.uniform(-0.05, 0.05, size=(nz, 1, 1)).astype(np.float32)
    raw = raw * scales + shifts
    return np.clip(raw, 0.0, 1.0)


def _defect_augment(raw, prob_missing=0.03, prob_dark=0.03,
                    prob_shift=0.03, max_shift_px=10):
    raw = raw.copy()
    nz  = raw.shape[0]
    for z in range(nz):
        r = random.random()
        if r < prob_missing:
            if 0 < z < nz - 1:
                raw[z] = (raw[z - 1] + raw[z + 1]) / 2.0
            else:
                raw[z] = 0.0
        elif r < prob_missing + prob_dark:
            raw[z] = raw[z] * random.uniform(0.1, 0.4)
        elif r < prob_missing + prob_dark + prob_shift:
            dy = random.randint(-max_shift_px, max_shift_px)
            dx = random.randint(-max_shift_px, max_shift_px)
            raw[z] = np.roll(np.roll(raw[z], dy, axis=0), dx, axis=1)
    return np.clip(raw, 0.0, 1.0)


def _blur_augment(raw, prob=0.15, sigma_range=(0.0, 1.5)):
    raw = raw.copy()
    # Apply a single sigma to all slices that are selected, avoiding per-slice
    # Python loops and repeated gaussian_filter calls on 2D arrays.
    mask = np.random.random(raw.shape[0]) < prob
    if mask.any():
        sigma = random.uniform(*sigma_range)
        if sigma > 0.1:
            raw[mask] = gaussian_filter(raw[mask], sigma=(0, sigma, sigma))
    return raw


def _gamma_augment(raw, gamma_range=(0.75, 1.5)):
    # Per-slice gamma via vectorised power — gammas broadcast as (Z, 1, 1).
    gammas = np.random.uniform(*gamma_range, size=(raw.shape[0], 1, 1)).astype(np.float32)
    return np.power(np.clip(raw, 1e-8, 1.0), gammas)


def _noise_augment(raw, sigma=0.02):
    return np.clip(raw + np.random.randn(*raw.shape).astype(np.float32) * sigma,
                   0.0, 1.0)


def _cutout_augment(raw, p=0.5, n_holes=2, hole_yx=(24, 24)):
    if random.random() > p:
        return raw
    raw = raw.copy()
    _, H, W = raw.shape
    hy, hx = hole_yx
    for _ in range(n_holes):
        y0 = random.randint(0, max(0, H - hy))
        x0 = random.randint(0, max(0, W - hx))
        raw[:, y0:y0 + hy, x0:x0 + hx] = 0.0
    return raw


def _sharpen_augment(raw: np.ndarray, prob: float = 0.25,
                     strength_range: tuple = (0.5, 2.0)) -> np.ndarray:
    """
    Unsharp mask sharpening per slice. Covers the high-frequency end that
    blur_augment doesn't — different datasets vary in membrane sharpness.
    """
    if random.random() > prob:
        return raw
    raw = raw.copy()
    strength = random.uniform(*strength_range)
    blurred = gaussian_filter(raw, sigma=(0, 1.0, 1.0))
    return np.clip(raw + strength * (raw - blurred), 0.0, 1.0)


def _mask_morph_augment(mask_u: np.ndarray, mask_v: np.ndarray,
                        prob: float = 0.3,
                        max_iters: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """
    Randomly dilate or erode both masks by 1–2 voxels in XY only.
    Simulates different watershed aggressiveness across datasets.
    Both masks get the same operation so contact geometry stays consistent.
    contact_zone is recomputed on-GPU from the modified masks.
    """
    if random.random() > prob:
        return mask_u, mask_v
    iters = random.randint(1, max_iters)
    # XY-only structuring element (Z kernel size = 1)
    struct = np.zeros((1, 3, 3), dtype=bool)
    struct[0] = True
    op = binary_dilation if random.random() < 0.5 else binary_erosion
    mask_u = op(mask_u > 0.5, structure=struct, iterations=iters).astype(np.float32)
    mask_v = op(mask_v > 0.5, structure=struct, iterations=iters).astype(np.float32)
    return mask_u, mask_v


def _sam4em_augment(sam4em: np.ndarray,
                    prob_dropout: float = 0.10,
                    noise_sigma: float = 0.05) -> np.ndarray:
    """
    SAM4EM channel augmentation.
    - Full channel zero-out (prob_dropout): teaches the model to work without it.
    - Gaussian noise otherwise: simulates quality variation across regions.
    """
    if random.random() < prob_dropout:
        return np.zeros_like(sam4em)
    return np.clip(
        sam4em + np.random.randn(*sam4em.shape).astype(np.float32) * noise_sigma,
        0.0, 1.0,
    )


def _aff_channel_dropout(aff: np.ndarray, prob_per_channel: float = 0.20) -> np.ndarray:
    """
    Independently zero each affinity channel (aff_x, aff_y, aff_z) with
    prob_per_channel. aff_z quality is particularly variable in practice.
    """
    aff = aff.copy()
    for i in range(aff.shape[0]):
        if random.random() < prob_per_channel:
            aff[i] = 0.0
    return aff
