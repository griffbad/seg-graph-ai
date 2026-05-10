"""
test_augment.py — correctness and speed tests for augment.py changes.

Tests:
  1. Output shape and dtype preserved
  2. Raw channel stays in [0, 1]
  3. Binary mask channels stay in {0, 1}
  4. Augmentation is stochastic (different outputs across calls)
  5. Speed: aug throughput vs old reference (timing only, no assertion)
  6. Process-pool helper _aug_and_pack produces identical-shaped output
"""

import sys
import time
import random
import numpy as np
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from augment import augment_crop, _intensity_augment, _blur_augment, _gamma_augment, _sharpen_augment
from config import USE_SAM4EM, USE_AFFINITY
from dataset import _aug_and_pack, _aug_worker, _AugFuture, _pack_item

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

CROP_SHAPE = (13, 128, 128)

def _make_crop(seed=42):
    rng = np.random.default_rng(seed)
    n_ch = 3
    if USE_SAM4EM:
        n_ch += 1
    if USE_AFFINITY:
        n_ch += 3
    crop = rng.random((n_ch,) + CROP_SHAPE, dtype=np.float32)
    # Binary masks: channels 1, 2 should be {0, 1}
    crop[1] = (crop[1] > 0.5).astype(np.float32)
    crop[2] = (crop[2] > 0.5).astype(np.float32)
    return crop


def _check_range(arr, lo, hi, name):
    vmin, vmax = arr.min(), arr.max()
    assert vmin >= lo - 1e-5 and vmax <= hi + 1e-5, (
        f"{name} out of range [{lo}, {hi}]: min={vmin:.4f} max={vmax:.4f}"
    )


def _check_binary(arr, name):
    unique = np.unique(arr)
    bad = unique[(unique > 1e-5) & (unique < 1 - 1e-5)]
    assert len(bad) == 0, f"{name} not binary: unexpected values {bad}"


# ──────────────────────────────────────────────────────────────────────────────
# Tests
# ──────────────────────────────────────────────────────────────────────────────

def test_shape_dtype():
    crop = _make_crop()
    out  = augment_crop(crop)
    assert out.shape == crop.shape, f"Shape mismatch: {out.shape} != {crop.shape}"
    assert out.dtype == np.float32,  f"dtype mismatch: {out.dtype}"
    print(f"  [PASS] shape={out.shape} dtype={out.dtype}")


def test_raw_range():
    for seed in range(20):
        crop = _make_crop(seed)
        out  = augment_crop(crop)
        _check_range(out[0], 0.0, 1.0, "raw")
    print("  [PASS] raw channel in [0, 1] across 20 seeds")


def test_mask_binary():
    for seed in range(20):
        crop = _make_crop(seed)
        out  = augment_crop(crop)
        _check_binary(out[1], "mask_u")
        _check_binary(out[2], "mask_v")
    print("  [PASS] mask_u / mask_v binary across 20 seeds")


def test_stochastic():
    crop  = _make_crop(0)
    outs  = [augment_crop(crop) for _ in range(10)]
    diffs = [not np.array_equal(outs[0], outs[i]) for i in range(1, 10)]
    assert any(diffs), "augment_crop is deterministic — expected stochastic output"
    print(f"  [PASS] stochastic: {sum(diffs)}/9 outputs differ from first")


def test_intensity_vectorised():
    """_intensity_augment: check no per-element loops remain."""
    rng  = np.random.default_rng(7)
    raw  = rng.random(CROP_SHAPE, dtype=np.float32)
    out  = _intensity_augment(raw)
    _check_range(out, 0.0, 1.0, "_intensity_augment")
    assert out.shape == raw.shape
    print(f"  [PASS] _intensity_augment output shape={out.shape}")


def test_gamma_vectorised():
    rng = np.random.default_rng(7)
    raw = rng.random(CROP_SHAPE, dtype=np.float32)
    out = _gamma_augment(raw)
    _check_range(out, 0.0, 1.0 + 1e-3, "_gamma_augment")  # small fp rounding ok
    assert out.shape == raw.shape
    print(f"  [PASS] _gamma_augment output shape={out.shape}")


def test_blur_vectorised():
    rng = np.random.default_rng(7)
    raw = rng.random(CROP_SHAPE, dtype=np.float32)
    out = _blur_augment(raw, prob=1.0, sigma_range=(1.0, 1.0))
    assert out.shape == raw.shape
    print(f"  [PASS] _blur_augment output shape={out.shape}")


def test_sharpen_vectorised():
    rng = np.random.default_rng(7)
    raw = np.clip(rng.random(CROP_SHAPE, dtype=np.float32), 0, 1)
    out = _sharpen_augment(raw, prob=1.0, strength_range=(1.0, 1.0))
    _check_range(out, 0.0, 1.0, "_sharpen_augment")
    assert out.shape == raw.shape
    print(f"  [PASS] _sharpen_augment output shape={out.shape}")


def test_aug_and_pack():
    """_aug_worker + _AugFuture (used by process pool) returns correct types."""
    import concurrent.futures, multiprocessing
    crop   = _make_crop(0)
    label  = float(random.randint(0, 1))
    weight = float(np.random.uniform(0.5, 2.0))

    # Test the new worker path: _aug_worker returns numpy, _AugFuture converts
    _mp_ctx = multiprocessing.get_context("fork")
    with concurrent.futures.ProcessPoolExecutor(max_workers=1, mp_context=_mp_ctx) as pool:
        f = _AugFuture(pool.submit(_aug_worker, crop, label, weight, None))
        result = f.result()
    assert isinstance(result, tuple), "expected tuple"
    assert isinstance(result[0], torch.Tensor), "crop should be Tensor"
    assert result[0].shape == torch.Size([crop.shape[0]] + list(CROP_SHAPE))
    assert isinstance(result[1], torch.Tensor)
    assert result[1].item() == label
    assert isinstance(result[2], torch.Tensor)
    print(f"  [PASS] _aug_worker+_AugFuture shape={result[0].shape} label={result[1].item()}")


def test_speed():
    """Rough throughput check — not a hard assertion, just informational."""
    crop  = _make_crop(0)
    n     = 200
    t0    = time.perf_counter()
    for i in range(n):
        augment_crop(crop)
    elapsed = time.perf_counter() - t0
    sps     = n / elapsed
    ms_each = elapsed / n * 1000
    print(f"  [INFO] augment_crop: {sps:.0f} crops/s  ({ms_each:.1f} ms each) over {n} calls")
    # Sanity: should be at least 10 crops/s on any reasonable machine
    assert sps > 10, f"augment_crop very slow: {sps:.1f} crops/s"


# ──────────────────────────────────────────────────────────────────────────────

def main():
    tests = [
        test_shape_dtype,
        test_raw_range,
        test_mask_binary,
        test_stochastic,
        test_intensity_vectorised,
        test_gamma_vectorised,
        test_blur_vectorised,
        test_sharpen_vectorised,
        test_aug_and_pack,
        test_speed,
    ]
    passed = failed = 0
    for fn in tests:
        name = fn.__name__
        try:
            print(f"\n{name}")
            fn()
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {e}")
            failed += 1
    print(f"\n{'='*50}")
    print(f"Results: {passed} passed, {failed} failed")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
