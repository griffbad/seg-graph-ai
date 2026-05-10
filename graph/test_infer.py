"""
test_infer.py — correctness and speed tests for infer.py changes.

Tests:
  1. _extract_channel_crops: shape, range, matches loop baseline
  2. TileCache.extract_crops_batch: shape, binary masks, raw range
  3. run_inference with a tiny mock model: output columns present, p_merge in [0,1]
  4. Speed: channel extraction time with numba vs Python loop
"""

import sys
import time
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# Patch config so we don't need real zarr paths
import config as _cfg
_cfg.USE_SAM4EM  = True
_cfg.USE_AFFINITY = True

from infer import (
    _extract_channel_crops, TileCache, _insert_contact_zone,
    _HAVE_NUMBA,
)
from config import CROP_SHAPE_VX

dz, dy, dx = CROP_SHAPE_VX


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _make_tile(shape=(150, 650, 650), n_svs=5, seed=0):
    rng = np.random.default_rng(seed)
    seg = rng.integers(1, n_svs + 1, size=shape, dtype=np.uint64)
    raw = rng.integers(0, 256, size=shape, dtype=np.uint8)
    sam = rng.integers(0, 256, size=shape, dtype=np.uint8)
    aff = rng.integers(0, 256, size=(3,) + shape, dtype=np.uint8)
    return seg, raw, sam, aff


def _make_centroids(n, tile_shape, margin=10, seed=42):
    rng = np.random.default_rng(seed)
    hz, hy, hx = dz // 2, dy // 2, dx // 2
    czs = rng.integers(hz + margin, tile_shape[0] - hz - margin, size=n)
    cys = rng.integers(hy + margin, tile_shape[1] - hy - margin, size=n)
    cxs = rng.integers(hx + margin, tile_shape[2] - hx - margin, size=n)
    return czs.astype(np.int64), cys.astype(np.int64), cxs.astype(np.int64)


# ──────────────────────────────────────────────────────────────────────────────
# Tests
# ──────────────────────────────────────────────────────────────────────────────

def test_extract_channel_crops_shape():
    seg, raw, sam, aff = _make_tile()
    N = 32
    czs, cys, cxs = _make_centroids(N, seg.shape)
    lzs = czs  # already tile-relative since tile_o=(0,0,0) in our synthetic case
    lys, lxs = cys, cxs
    crops = np.zeros((N, 1, dz, dy, dx), dtype=np.float32)
    tile_2d = sam.astype(np.float32) / 255.0
    _extract_channel_crops(tile_2d, lzs, lys, lxs, dz, dy, dx, crops, 0)
    assert crops.shape == (N, 1, dz, dy, dx), f"shape mismatch: {crops.shape}"
    assert crops.min() >= 0.0 and crops.max() <= 1.0 + 1e-5, (
        f"range error: [{crops.min():.4f}, {crops.max():.4f}]")
    print(f"  [PASS] _extract_channel_crops shape={crops.shape} range ok  (numba={_HAVE_NUMBA})")


def test_extract_channel_crops_values():
    """Numba output must match the reference Python loop."""
    seg, raw, sam, aff = _make_tile(shape=(80, 200, 200))
    N = 16
    czs, cys, cxs = _make_centroids(N, seg.shape, margin=8)
    lzs, lys, lxs = czs, cys, cxs
    tile_2d = sam.astype(np.float32) / 255.0
    hz, hy, hx = dz // 2, dy // 2, dx // 2

    # Reference: plain Python loop
    ref = np.zeros((N, 1, dz, dy, dx), dtype=np.float32)
    for i in range(N):
        v = tile_2d[lzs[i]-hz:lzs[i]-hz+dz, lys[i]-hy:lys[i]-hy+dy, lxs[i]-hx:lxs[i]-hx+dx]
        ref[i, 0] = np.clip(v, 0.0, 1.0)

    # Function under test
    out = np.zeros((N, 1, dz, dy, dx), dtype=np.float32)
    _extract_channel_crops(tile_2d, lzs, lys, lxs, dz, dy, dx, out, 0)

    np.testing.assert_allclose(out, ref, atol=1e-5,
                               err_msg="_extract_channel_crops differs from reference")
    print(f"  [PASS] _extract_channel_crops matches reference loop (max_err={np.abs(out-ref).max():.2e})")


def test_extract_crops_batch_shapes():
    """TileCache.extract_crops_batch returns correct shapes with synthetic tile."""
    seg, raw, sam, aff = _make_tile()
    N = 20
    n_sv = 5
    czs, cys, cxs = _make_centroids(N, seg.shape)
    uids = np.ones(N, dtype=np.int64)
    vids = np.full(N, 2, dtype=np.int64)

    # Build a mock TileCache without opening zarr
    class MockTile:
        pass
    tile = MockTile()
    tile.seg_tile = seg
    tile.seg_o    = (0, 0, 0)
    tile.raw_tile = raw.astype(np.float32)
    tile.raw_o    = (0, 0, 0)
    tile.sam_tile = sam.astype(np.float32) / 255.0
    tile.aff_tile = aff.astype(np.float32) / 255.0
    # Bind the method
    tile.extract_crops_batch = lambda *a, **kw: TileCache.extract_crops_batch(tile, *a, **kw)

    crops, n_u, n_v, br_u, br_v, skip = tile.extract_crops_batch(czs, cys, cxs, uids, vids)

    # With USE_SAM4EM=True and USE_AFFINITY=True: 3 + 1 + 3 = 7 channels
    assert crops.shape == (N, 7, dz, dy, dx), f"crops shape: {crops.shape}"
    assert n_u.shape == (N,)
    assert skip.dtype == bool
    assert crops[:, 0].min() >= 0.0 and crops[:, 0].max() <= 1.0 + 1e-5
    print(f"  [PASS] extract_crops_batch shape={crops.shape}  skip={skip.sum()}/{N}")


def test_insert_contact_zone():
    """_insert_contact_zone inserts a binary channel at index 3."""
    B, C = 4, 3
    Z, Y, X = dz, dy, dx
    crops = torch.zeros(B, C, Z, Y, X)
    hz = max(1, Z // 4)
    crops[:, 1, :hz, 40:60, 40:60] = 1.0
    crops[:, 2, :hz, 50:70, 50:70] = 1.0
    out = _insert_contact_zone(crops, 3, 5, 5)
    assert out.shape == (B, C + 1, Z, Y, X), f"shape: {out.shape}"
    assert out[:, 3].min() >= 0.0 and out[:, 3].max() <= 1.0
    contact = out[:, 3]
    assert contact.sum() > 0, "contact zone should be non-zero where masks overlap"
    print(f"  [PASS] _insert_contact_zone shape={out.shape}  contact_vox={int(contact.sum())}")


def test_run_inference_mock():
    """run_inference returns correct columns with a dummy model and synthetic zarr-like arrays."""
    import pandas as pd
    from infer import run_inference

    class _FakeVol:
        def __init__(self, data):
            self._data = data
            self.shape = data.shape
            self.dtype = data.dtype
        def __getitem__(self, idx):
            return self._data[idx]

    rng = np.random.default_rng(0)
    shape = (150, 650, 650)
    seg_data = rng.integers(1, 6, size=shape, dtype=np.uint64)
    raw_data = rng.integers(0, 256, size=shape, dtype=np.uint8)
    sam_data = rng.integers(0, 256, size=shape, dtype=np.uint8)
    aff_data = rng.integers(0, 256, size=(3,) + shape, dtype=np.uint8)

    seg_vol = _FakeVol(seg_data)
    raw_vol = _FakeVol(raw_data)
    sam_vol = _FakeVol(sam_data)
    aff_vol = _FakeVol(aff_data)

    # Patch offsets
    import infer as _infer
    _infer.RAW_OFFSET_VX    = (0, 0, 0)
    _infer.SAM4EM_OFFSET_VX = (0, 0, 0)
    _infer.AFF_OFFSET_VX    = (0, 0, 0)

    N = 50
    czs, cys, cxs = _make_centroids(N, shape, margin=15)
    edges_df = pd.DataFrame({
        "sv_u": np.ones(N, dtype=np.int64),
        "sv_v": np.full(N, 2, dtype=np.int64),
        "contact_cz": czs.astype(float),
        "contact_cy": cys.astype(float),
        "contact_cx": cxs.astype(float),
    })

    from config import USE_SAM4EM, USE_AFFINITY
    n_ch = 3 + int(USE_SAM4EM) + (3 if USE_AFFINITY else 0) + 1  # +1 contact_zone

    class _DummyModel(nn.Module):
        def forward(self, x):
            return torch.zeros(x.shape[0], 1, device=x.device)

    model = _DummyModel().eval()
    device = torch.device("cpu")

    result = run_inference(
        model, edges_df, seg_vol, raw_vol, sam_vol, aff_vol,
        batch_size=16, device=device, seg_chunk_shape=(100, 500, 500),
        verbose=False,
    )

    required = {"p_merge", "p_merge_adj", "n_vox_u", "n_vox_v",
                "brightness_u", "brightness_v", "low_confidence"}
    missing = required - set(result.columns)
    assert not missing, f"Missing columns: {missing}"
    assert len(result) <= N
    assert result["p_merge"].between(0, 1).all(), "p_merge out of [0,1]"
    assert result["p_merge_adj"].between(0, 1).all(), "p_merge_adj out of [0,1]"
    print(f"  [PASS] run_inference: {len(result)} rows, all columns present, p_merge in [0,1]")


def test_channel_extraction_speed():
    rng = np.random.default_rng(0)
    tile_2d = rng.random((200, 700, 700), dtype=np.float32)
    N = 512
    czs, cys, cxs = _make_centroids(N, tile_2d.shape, margin=10)
    crops = np.zeros((N, 1, dz, dy, dx), dtype=np.float32)

    # Warmup
    _extract_channel_crops(tile_2d, czs, cys, cxs, dz, dy, dx, crops, 0)

    t0 = time.perf_counter()
    for _ in range(5):
        _extract_channel_crops(tile_2d, czs, cys, cxs, dz, dy, dx, crops, 0)
    elapsed = (time.perf_counter() - t0) / 5
    crops_per_sec = N / elapsed
    print(f"  [INFO] _extract_channel_crops: {crops_per_sec:.0f} crops/s  "
          f"({elapsed*1000:.1f}ms for {N} crops)  numba={_HAVE_NUMBA}")
    assert crops_per_sec > 100, f"Too slow: {crops_per_sec:.0f} crops/s"


# ──────────────────────────────────────────────────────────────────────────────

def main():
    tests = [
        test_extract_channel_crops_shape,
        test_extract_channel_crops_values,
        test_extract_crops_batch_shapes,
        test_insert_contact_zone,
        test_run_inference_mock,
        test_channel_extraction_speed,
    ]
    passed = failed = 0
    for fn in tests:
        name = fn.__name__
        try:
            print(f"\n{name}")
            fn()
            passed += 1
        except Exception as e:
            import traceback
            print(f"  [FAIL] {e}")
            traceback.print_exc()
            failed += 1
    print(f"\n{'='*50}")
    print(f"Results: {passed} passed, {failed} failed")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
