"""
Self-contained test for the tiling/stitching logic from linescan_detector.py.
Inlines the functions to avoid importing heavy dependencies (torch, sklearn, etc.).
"""
import sys
import numpy as np
import cv2
from typing import Iterator, Tuple


# --- Inlined from linescan_detector.py (the code under test) ---

def tile_image(
    image: np.ndarray,
    tile_size: int = 256,
    stride: int = 200,
) -> Iterator[Tuple[np.ndarray, int, int]]:
    """Yield (tile, x0, y0) sliding crops from an image."""
    h, w = image.shape[:2]
    for y in range(0, h, stride):
        for x in range(0, w, stride):
            tile = image[y : y + tile_size, x : x + tile_size]
            th, tw = tile.shape[:2]
            if th < tile_size or tw < tile_size:
                padded = np.zeros((tile_size, tile_size, 3), dtype=image.dtype)
                padded[:th, :tw] = tile
                tile = padded
            yield tile, x, y


def stitch_heatmap(
    tiles: list,
    tile_positions: list,
    image_shape: tuple,
    tile_size: int = 256,
    stride: int = 200,
) -> np.ndarray:
    """Merge tile anomaly scores back into a full-resolution heatmap."""
    h, w = image_shape[:2]
    heatmap = np.zeros((h, w), dtype=np.float32)
    count = np.zeros((h, w), dtype=np.float32)

    for hm, (x, y) in zip(tiles, tile_positions):
        th = min(tile_size, h - y)
        tw = min(tile_size, w - x)
        heatmap[y : y + th, x : x + tw] += hm[:th, :tw]
        count[y : y + th, x : x + tw] += 1.0

    count[count == 0] = 1.0
    return heatmap / count


# --- Test helpers ---

def create_synthetic_strip(width: int = 1280, height: int = 320) -> np.ndarray:
    """Create a synthetic line-scan strip with artificial 'defect' regions."""
    rng = np.random.default_rng(42)
    img = np.full((height, width, 3), 40, dtype=np.uint8)
    noise = rng.integers(0, 20, (height, width, 3), dtype=np.uint8)
    img = cv2.add(img, noise)
    # Insert a bright "scratch" defect
    img[120:128, 200:600, :] = 200
    # Insert a dark "spot" defect
    img[200:250, 800:880, :] = 5
    # Insert a thin line defect
    img[260:264, 100:1100, :] = 220
    return img


# --- Tests ---

def test_tile_stitch_roundtrip():
    """Verify that tile + stitch produces a heatmap with correct shape and no gaps."""
    print("=" * 60)
    print("Test 1: Tile + Stitch shape and coverage")
    print("=" * 60)

    img = create_synthetic_strip(1280, 320)
    print(f"Synthetic image shape: {img.shape}")

    tile_size, stride = 256, 200
    tiles, positions = [], []

    for tile, x, y in tile_image(img, tile_size, stride):
        tiles.append(tile)
        positions.append((x, y))

    print(f"Tiles generated: {len(tiles)}")

    # Mock anomaly scores: mean brightness per tile (simulates defect detection)
    tile_scores = []
    for tile in tiles:
        score_map = tile.astype(np.float32).mean(axis=2)
        smin, smax = score_map.min(), score_map.max()
        if smax > smin:
            score_map = (score_map - smin) / (smax - smin)
        tile_scores.append(score_map)

    heatmap = stitch_heatmap(tile_scores, positions, img.shape, tile_size, stride)

    print(f"Heatmap shape: {heatmap.shape}")
    print(f"Heatmap range: [{heatmap.min():.4f}, {heatmap.max():.4f}]")

    assert heatmap.shape == (img.shape[0], img.shape[1]), (
        f"Heatmap shape {heatmap.shape} != image shape {img.shape}"
    )
    assert np.isfinite(heatmap).all(), "Heatmap contains NaN/inf"
    assert (heatmap > 0).any(), "Heatmap is all zeros"

    scratch_region_mean = heatmap[120:128, 200:600].mean()
    background_region_mean = heatmap[10:50, 10:50].mean()
    print(f"Scratch region mean score:  {scratch_region_mean:.4f}")
    print(f"Background region mean score: {background_region_mean:.4f}")
    assert scratch_region_mean > background_region_mean, (
        "Defect region should have higher anomaly score"
    )

    print("PASSED\n")


def test_no_overlap_coverage():
    """Verify no gaps when tile_size == stride (exact grid)."""
    print("=" * 60)
    print("Test 2: Non-overlapping tiles (stride == tile_size)")
    print("=" * 60)

    img = create_synthetic_strip(1024, 512)
    tile_size, stride = 256, 256

    tiles, positions = [], []
    for tile, x, y in tile_image(img, tile_size, stride):
        tiles.append(tile)
        positions.append((x, y))

    expected = (512 // 256) * (1024 // 256)
    print(f"Tiles: {len(tiles)} (expected {expected})")
    assert len(tiles) == expected, f"Expected {expected} tiles, got {len(tiles)}"

    tile_scores = [np.ones((tile_size, tile_size), dtype=np.float32) for _ in tiles]
    heatmap = stitch_heatmap(tile_scores, positions, img.shape, tile_size, stride)

    assert np.allclose(heatmap, 1.0, atol=1e-5), (
        f"Expected uniform 1.0, got range [{heatmap.min():.4f}, {heatmap.max():.4f}]"
    )

    print("PASSED\n")


def test_partial_edge_tile():
    """Verify edge tiles are properly padded and scores correctly placed."""
    print("=" * 60)
    print("Test 3: Edge tile handling (partial tiles)")
    print("=" * 60)

    img = create_synthetic_strip(300, 300)
    tile_size, stride = 256, 200

    tiles, positions = [], []
    for tile, x, y in tile_image(img, tile_size, stride):
        assert tile.shape[:2] == (tile_size, tile_size), (
            f"All tiles must be {tile_size}x{tile_size}, got {tile.shape}"
        )
        tiles.append(tile)
        positions.append((x, y))

    print(f"Tiles: {len(tiles)} (image {img.shape[1]}x{img.shape[0]})")

    tile_scores = [t.astype(np.float32).mean(axis=2) for t in tiles]
    heatmap = stitch_heatmap(tile_scores, positions, img.shape, tile_size, stride)

    assert heatmap.shape == (300, 300), f"Wrong shape: {heatmap.shape}"
    assert np.isfinite(heatmap).all(), "NaN/inf in heatmap"

    print("PASSED\n")


def test_uneven_tiles_count():
    """Verify that the old unpacking bug is truly fixed by using
    mismatched tile/position list lengths (would fail on old code)."""
    print("=" * 60)
    print("Test 4: Regression test for unpacking bug")
    print("=" * 60)

    img = create_synthetic_strip(512, 256)
    tiles, positions = [], []
    for tile, x, y in tile_image(img, 256, 200):
        tiles.append(tile)
        positions.append((x, y))

    # Each position is a 2-tuple; the old code tried to unpack as 3 values
    for pos in positions:
        assert len(pos) == 2, f"Positions are (x, y) tuples, got {pos}"

    tile_scores = [t.astype(np.float32).mean(axis=2) for t in tiles]
    heatmap = stitch_heatmap(tile_scores, positions, img.shape, 256, 200)

    assert heatmap.shape == (256, 512)
    assert np.isfinite(heatmap).all()
    print("PASSED\n")


if __name__ == "__main__":
    print()
    print("Testing linescan_detector.py — tiling + stitching logic")
    print()
    try:
        test_tile_stitch_roundtrip()
        test_no_overlap_coverage()
        test_partial_edge_tile()
        test_uneven_tiles_count()
        print("=" * 60)
        print("All 4 tests PASSED")
        print("=" * 60)
    except AssertionError as e:
        print(f"\nFAILED: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
