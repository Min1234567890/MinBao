"""
DINOv3 anomaly detection — compare good vs bad undercarriage images.

Uses Meta's DINOv3 ViT-B/16 with patch-level L2 distance comparison.
No PCA training required — just pass a reference and test image.

Weights are loaded from a local .pth file (to avoid Meta's gated CDN).
If not found locally, falls back to torch.hub (requires authentication).

Usage:
  python run_dinov3.py compare --good <ref.jpg> --bad <test.jpg>
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
MODEL_NAME = "dinov3_vitb16"       # ViT-Base, patch 16
INPUT_SIZE  = 224                  # input resolution (14×14 grid)
PATCH_SIZE  = 16                   # pixel per patch
FEATURE_DIM = 768                  # ViT-B embedding dim
GRID_SIZE   = INPUT_SIZE // PATCH_SIZE  # 14 × 14

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ImageNet normalization (same as DINOv3 training)
TRANSFORM = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# Default model and weights directory (offline — no internet needed)
_MODEL_DIR = Path(__file__).resolve().parent / "dinov3"
_WEIGHTS_DIR = Path(__file__).resolve().parent / "models"

_WEIGHTS_CANDIDATES = [
    _WEIGHTS_DIR / "dinov3_vitb16.pth",       # default standalone location
    _WEIGHTS_DIR / "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
]

# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
_model: torch.nn.Module | None = None


def _find_local_weights() -> str | None:
    """Return path to a local DINOv3 checkpoint, or None."""
    for p in _WEIGHTS_CANDIDATES:
        if p.exists():
            return str(p)
    return None


def get_model() -> torch.nn.Module:
    """Load DINOv3 ViT-B/16 from local files only (offline).

    Architecture is imported from the bundled ./dinov3 package.
    Weights are loaded from ./models/dinov3_vitb16.pth.
    No internet access required.
    """
    global _model
    if _model is not None:
        return _model

    print("Loading DINOv3 ViT-B/16 (offline)...", flush=True)
    t0 = time.perf_counter()

    # Import architecture from local package (no torch.hub, no internet)
    import sys as _sys
    _script_dir = str(Path(__file__).resolve().parent)
    if _script_dir not in _sys.path:
        _sys.path.insert(0, _script_dir)
    from dinov3.hub.backbones import dinov3_vitb16
    model = dinov3_vitb16(pretrained=False)

    # Load weights from local file (no network fallback)
    weights_path = _find_local_weights()
    if weights_path is None:
        raise FileNotFoundError(
            "DINOv3 weights not found. Please place dinov3_vitb16.pth in:\n"
            + "\n".join(f"  - {p}" for p in _WEIGHTS_CANDIDATES)
        )
    print(f"  Weights: {weights_path}")
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model = model.eval().to(DEVICE)

    # FP16 for speed
    if DEVICE.type == "cuda":
        model = model.half()

    _model = model
    print(f"  Model ready ({time.perf_counter() - t0:.1f}s)", flush=True)
    return model


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
def get_features(image: Image.Image) -> np.ndarray:
    """Extract patch features: returns (grid, grid, D) float32 numpy array."""
    model = get_model()

    img_tensor = TRANSFORM(image).unsqueeze(0).to(DEVICE)
    if DEVICE.type == "cuda":
        img_tensor = img_tensor.half()

    with torch.no_grad():
        tokens = model.get_intermediate_layers(
            img_tensor, n=1, return_class_token=False,
        )[0]  # (1, N_patches, D)

    grid = int(np.sqrt(tokens.shape[1]))
    features = tokens.reshape(1, grid, grid, FEATURE_DIM)
    return features.squeeze(0).float().cpu().numpy()  # (grid, grid, D)


# ---------------------------------------------------------------------------
# Tiling helpers
# ---------------------------------------------------------------------------
def _tile_positions(img_w: int, img_h: int, tile_size: int, stride: int):
    """Yield (x, y, tw, th) positions for sliding-window tiles."""
    for y in range(0, img_h, stride):
        for x in range(0, img_w, stride):
            tw = min(tile_size, img_w - x)
            th = min(tile_size, img_h - y)
            yield x, y, tw, th


def _pad_tile(tile: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Zero-pad a tile to target size (bottom-right padding)."""
    th, tw = tile.shape[:2]
    if th == target_h and tw == target_w:
        return tile
    padded = np.zeros((target_h, target_w, 3), dtype=tile.dtype)
    padded[:th, :tw] = tile
    return padded


def _stitch_heatmap(
    tile_heatmaps: list,
    positions: list,
    out_w: int, out_h: int,
    tile_size: int,
) -> np.ndarray:
    """Blend tile heatmaps into a full-resolution heatmap with overlap averaging."""
    heatmap = np.zeros((out_h, out_w), dtype=np.float32)
    count = np.zeros((out_h, out_w), dtype=np.float32)
    for hm_patch, (x, y, tw, th) in zip(tile_heatmaps, positions):
        heatmap[y: y + th, x: x + tw] += hm_patch[:th, :tw]
        count[y: y + th, x: x + tw] += 1.0
    count[count == 0] = 1.0
    return heatmap / count


# ---------------------------------------------------------------------------
# Direct comparison (1:1, good vs bad)
# ---------------------------------------------------------------------------
def compare_images(
    query: Image.Image,
    reference: Image.Image,
) -> np.ndarray:
    """Return anomaly heatmap (H_bad, W_bad) — L2 distance per patch."""
    feat_q = get_features(query)      # (G, G, D)
    feat_r = get_features(reference)  # (G, G, D)

    diff = np.linalg.norm(feat_q - feat_r, axis=-1)  # (G, G)

    # Resize heatmap to original image resolution
    heatmap = cv2.resize(
        diff, (query.width, query.height),
        interpolation=cv2.INTER_LINEAR,
    )
    return heatmap


def compare_images_tiled(
    query: np.ndarray,
    reference: np.ndarray,
    tile_size: int = 448,
    stride: int = 224,
) -> np.ndarray:
    """Tiled anomaly heatmap — higher spatial resolution for small FOD.

    Slides INPUT_SIZE×INPUT_SIZE windows across both images, extracts
    DINOv3 features per tile, computes L2 distance, and stitches back.

    Args:
        query: bad image as (H, W, 3) uint8 numpy array
        reference: good image as (H, W, 3) uint8 numpy array
        tile_size: sliding window size (should be >= INPUT_SIZE)
        stride: step between tiles

    Returns:
        heatmap at query image resolution (H, W)
    """
    img_h, img_w = query.shape[:2]
    tile_heatmaps = []
    positions = []

    # If tile_size > INPUT_SIZE, we'll resize tiles internally;
    # the TRANSFORM already does INPUT_SIZE×INPUT_SIZE resize.
    # Use tile_size == INPUT_SIZE for best speed.

    for x, y, tw, th in _tile_positions(img_w, img_h, tile_size, stride):
        # Bad tile
        bad_tile = query[y: y + tile_size, x: x + tile_size]
        bad_tile = _pad_tile(bad_tile, tile_size, tile_size)
        bad_pil = Image.fromarray(bad_tile)

        # Corresponding good tile
        g_tile = reference[max(0, y): min(img_h, y + tile_size),
                           max(0, x): min(img_w, x + tile_size)]
        g_tile = _pad_tile(g_tile, tile_size, tile_size)
        good_pil = Image.fromarray(g_tile)

        # Extract features and compute L2 distance
        f_bad = get_features(bad_pil)     # (G, G, D)
        f_good = get_features(good_pil)   # (G, G, D)
        dists = np.linalg.norm(f_bad - f_good, axis=-1)  # (G, G)

        # Resize patch grid → tile dimensions
        hm_tile = cv2.resize(dists, (tw, th), interpolation=cv2.INTER_LINEAR)
        tile_heatmaps.append(hm_tile)
        positions.append((x, y, tw, th))

    return _stitch_heatmap(tile_heatmaps, positions, img_w, img_h, tile_size)


# ---------------------------------------------------------------------------
# CLI — compare
# ---------------------------------------------------------------------------
def cmd_compare(args):
    """Compare good vs bad image using DINOv3 patch features."""
    t_total = time.perf_counter()

    # Load images
    good = cv2.imread(args.good)
    bad = cv2.imread(args.bad)
    if good is None:
        print(f"ERROR: Cannot read {args.good}")
        return
    if bad is None:
        print(f"ERROR: Cannot read {args.bad}")
        return

    good_rgb = cv2.cvtColor(good, cv2.COLOR_BGR2RGB)
    bad_rgb = cv2.cvtColor(bad, cv2.COLOR_BGR2RGB)

    # Original dimensions (for scaling ROIs back)
    orig_w, orig_h = good.shape[1], good.shape[0]

    # Optional downscale — DINOv3 always uses 448² internally,
    # so downscaling only affects heatmap resize + morphology speed
    if args.downscale and args.downscale[0] > 0 and args.downscale[1] > 0:
        dw, dh = args.downscale
        good_rgb = cv2.resize(good_rgb, (dw, dh), interpolation=cv2.INTER_AREA)
        bad_rgb = cv2.resize(bad_rgb, (dw, dh), interpolation=cv2.INTER_AREA)
        sx, sy = orig_w / dw, orig_h / dh
    else:
        dw, dh = orig_w, orig_h
        sx, sy = 1.0, 1.0

    print(f"Good: {orig_w}x{orig_h}  Bad: {bad.shape[1]}x{bad.shape[0]}"
          + (f"  (downscaled to {dw}x{dh})" if (sx != 1.0 or sy != 1.0) else ""))

    # Warm up model before timing
    _ = get_model()

    t0 = time.perf_counter()
    if args.tiled:
        mode_str = f"tiled ({args.tile_size}x{args.tile_size}, stride={args.stride})"
        heatmap = compare_images_tiled(
            bad_rgb, good_rgb,
            tile_size=args.tile_size,
            stride=args.stride,
        )
    else:
        mode_str = "full-image"
        heatmap = compare_images(
            Image.fromarray(bad_rgb),
            Image.fromarray(good_rgb),
        )
    elapsed = time.perf_counter() - t0

    # Statistics
    hm_mean = float(heatmap.mean())
    hm_std = float(heatmap.std())
    threshold = hm_mean + args.sensitivity * hm_std
    print(f"Time: {elapsed:.1f}s ({mode_str})  "
          f"Heatmap: mean={hm_mean:.2f} std={hm_std:.2f} "
          f"threshold={threshold:.2f}")

    # ROI extraction
    mask = (heatmap > threshold).astype(np.uint8) * 255
    # Scale morphological kernels to match image resolution
    # (designed for ~2048px wide; smaller at lower res, larger at higher)
    kscale = max(1, dw // 2048)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, 5 // kscale), max(3, 5 // kscale)))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(5, 15 // kscale), max(5, 15 // kscale)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    rois = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area >= args.min_area and (args.max_area is None or area <= args.max_area):
            x, y, w, h = cv2.boundingRect(cnt)
            rois.append({
                "x": int(x * sx), "y": int(y * sy),
                "w": int(w * sx), "h": int(h * sy),
                "area": float(area * sx * sy),
                "score": float(heatmap[y:y + h, x:x + w].mean()),
                "score_max": float(heatmap[y:y + h, x:x + w].max()),
            })
    rois.sort(key=lambda r: -r["score"])

    total_elapsed = time.perf_counter() - t_total
    print(f"\n{'=' * 55}")
    print(f"RESULTS  |  {len(rois)} ROIs  (DINOv3 ViT-B/16, {total_elapsed:.1f}s total)")
    print(f"{'=' * 55}")
    for i, roi in enumerate(rois[:15]):
        print(f"  #{i + 1:2d}: ({roi['x']:4d},{roi['y']:4d}) {roi['w']:3d}x{roi['h']:3d}"
              f"  score={roi['score']:.2f}  max={roi['score_max']:.2f}")

    if rois:
        top = rois[0]
        print(f"\n  >>> Top anomaly: ({top['x']},{top['y']}) {top['w']}x{top['h']}"
              f"  score={top['score']:.2f}")
    else:
        print("\n  >>> No anomalies detected above threshold")

    # Save outputs
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if not args.no_images:
        hm_norm = ((heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
                   * 255).astype(np.uint8)
        cv2.imwrite(str(outdir / "dinov3_heatmap.png"),
                    cv2.applyColorMap(hm_norm, cv2.COLORMAP_JET))
        cv2.imwrite(str(outdir / "dinov3_heatmap_gray.png"), hm_norm)
        cv2.imwrite(str(outdir / "dinov3_mask.png"), mask)

        # Annotated result
        bad_bgr = cv2.imread(args.bad)
        hm_color = cv2.applyColorMap(hm_norm, cv2.COLORMAP_JET)
        hm_color = cv2.resize(hm_color, (bad_bgr.shape[1], bad_bgr.shape[0]))
        overlay = bad_bgr.copy()  # draw ROIs on original image

        # Color by severity level (1=critical → 5=marginal)
        SEVERITY_COLORS = {
            1: (0, 0, 255),      # Red    — Critical
            2: (0, 140, 255),    # Orange — High
            3: (0, 220, 255),    # Yellow — Medium
            4: (0, 255, 0),      # Green  — Low
            5: (255, 255, 255),  # White  — Marginal
        }
        for i, roi in enumerate(rois[:10]):
            x, y, rw, rh = roi["x"], roi["y"], roi["w"], roi["h"]
            level, _ = _roi_severity(roi["score"], hm_mean, hm_std)
            c = SEVERITY_COLORS.get(level, (0, 0, 255))
            cv2.rectangle(overlay, (x, y), (x + rw, y + rh), c, 6)
            label = f"#{i + 1} s={roi['score']:.1f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 4)
            cv2.rectangle(overlay, (x, y - th - 10), (x + tw + 8, y), c, -1)
            cv2.putText(overlay, label, (x + 4, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 4)
        cv2.imwrite(str(outdir / "dinov3_result.jpg"), overlay)

    _write_roi_json(rois, heatmap, hm_mean, hm_std, elapsed,
                    "compare" + ("+tiled" if args.tiled else ""),
                    outdir, args.bad)

    if not args.no_images:
        print(f"\nOutputs saved to: {outdir}/")
    else:
        print(f"\nROI report saved to: {outdir}/rois.json")
    print("Done.")


# ---------------------------------------------------------------------------
# TRAIN: Build memory bank from all normal images
# ---------------------------------------------------------------------------
def cmd_train(args):
    """Extract features from all good images, build PCA-compressed memory bank."""
    import glob as _glob
    from sklearn.decomposition import PCA

    paths = []
    for pattern in args.good:
        found = sorted(_glob.glob(pattern))
        if not found and _glob.has_magic(pattern):
            # Pattern didn't match — try as literal path
            p = Path(pattern)
            if p.exists():
                found = [str(p)]
        paths.extend(found)
    if not paths:
        print(f"ERROR: No images found matching: {args.good}")
        return

    print(f"Training on {len(paths)} normal images...")
    t0 = time.perf_counter()
    _ = get_model()

    all_features = []
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            print(f"  SKIP: cannot read {p}")
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if args.downscale and args.downscale[0] > 0:
            dw, dh = args.downscale
            img_rgb = cv2.resize(img_rgb, (dw, dh), interpolation=cv2.INTER_AREA)
        feat = get_features(Image.fromarray(img_rgb))
        all_features.append(feat.reshape(-1, FEATURE_DIM))

    X = np.concatenate(all_features, axis=0)
    print(f"  Total patches: {X.shape[0]:,}  (from {len(all_features)} images)")

    pca_dim = min(args.pca_dim, X.shape[1])
    pca = PCA(n_components=pca_dim, svd_solver="full")
    X_compressed = pca.fit_transform(X)

    np.savez(
        args.output,
        bank=X_compressed.astype(np.float32),
        pca_components=pca.components_,
        pca_mean=pca.mean_,
        pca_explained_variance=pca.explained_variance_,
        pca_dim=pca_dim,
        feature_dim=FEATURE_DIM,
        grid_size=GRID_SIZE,
        n_images=len(all_features),
        n_patches=X.shape[0],
    )
    elapsed = time.perf_counter() - t0
    print(f"  Bank: {X_compressed.shape[1]}d (PCA from {FEATURE_DIM}d)")
    print(f"  Saved to: {args.output}  ({elapsed:.1f}s)")

    # Build FAISS index for fast nearest-neighbor lookup
    _build_faiss_index(X_compressed.astype(np.float32), args.output)


# ---------------------------------------------------------------------------
# FAISS: constant-time nearest-neighbor lookup regardless of bank size
# ---------------------------------------------------------------------------
def _build_faiss_index(bank: np.ndarray, bank_path: str):
    """Build IVF index for fast approximate nearest-neighbor search."""
    try:
        import faiss
    except ImportError:
        return  # faiss not installed — cdist fallback works fine

    t0 = time.perf_counter()
    d = bank.shape[1]
    n = bank.shape[0]

    # For small banks, FlatL2 (exact) is faster — no approximation needed
    if n < 5000:
        index = faiss.IndexFlatL2(d)
        index.add(bank)
        kind = "FlatL2 (exact)"
    else:
        nlist = min(int(np.sqrt(n)), 65536)
        quantizer = faiss.IndexFlatL2(d)
        index = faiss.IndexIVFFlat(quantizer, d, nlist)
        index.train(bank)
        index.add(bank)
        index.nprobe = 8  # search 8 nearest clusters
        kind = f"IVF{nlist} (approximate, nprobe=8)"

    index_path = str(Path(bank_path).with_suffix(".faiss"))
    faiss.write_index(index, index_path)
    print(f"  FAISS index: {kind}  saved to {Path(index_path).name}  "
          f"({time.perf_counter() - t0:.1f}s)")


def _load_faiss_index(bank_path: str) -> tuple:
    """Load FAISS index. Returns (index, None) or (None, bank) for cdist fallback."""
    index_path = str(Path(bank_path).with_suffix(".faiss"))
    if not Path(index_path).exists():
        return None  # no index — caller uses cdist

    try:
        import faiss
        index = faiss.read_index(index_path)
        if hasattr(index, 'nprobe'):
            index.nprobe = 8
        return index
    except (ImportError, Exception):
        return None


def _search_faiss(query: np.ndarray, bank: np.ndarray,
                  faiss_index) -> np.ndarray:
    """Nearest-neighbor distance for each query patch.

    Uses FAISS index if available, falls back to scipy cdist.
    """
    if faiss_index is not None:
        distances, _ = faiss_index.search(query.astype(np.float32), 1)
        return distances[:, 0].astype(np.float64)
    else:
        from scipy.spatial.distance import cdist
        return cdist(query, bank, metric="euclidean").min(axis=1)


# ---------------------------------------------------------------------------
# TEST: Detect anomalies against trained memory bank
# ---------------------------------------------------------------------------
def cmd_test(args):
    """Load bank, compute nearest-neighbor distance for each patch."""
    from sklearn.decomposition import PCA

    print(f"Loading bank: {args.bank}")
    data = np.load(args.bank, allow_pickle=False)
    bank = data["bank"]
    pca_dim = int(data["pca_dim"])
    print(f"  Bank: {bank.shape[0]:,} patches, {pca_dim}d  "
          f"({int(data['n_images'])} images)")

    pca = PCA(n_components=pca_dim, svd_solver="full")
    pca.components_ = data["pca_components"]
    pca.mean_ = data["pca_mean"]
    pca.explained_variance_ = data["pca_explained_variance"]

    # Load FAISS index (or fall back to cdist)
    faiss_index = _load_faiss_index(args.bank)
    if faiss_index is not None:
        print(f"  Using FAISS index for fast lookup")

    bad = cv2.imread(args.bad)
    if bad is None:
        print(f"ERROR: Cannot read {args.bad}")
        return
    bad_rgb = cv2.cvtColor(bad, cv2.COLOR_BGR2RGB)
    orig_w, orig_h = bad.shape[1], bad.shape[0]

    if args.downscale and args.downscale[0] > 0:
        dw, dh = args.downscale
        bad_rgb = cv2.resize(bad_rgb, (dw, dh), interpolation=cv2.INTER_AREA)
        sx, sy = orig_w / dw, orig_h / dh
    else:
        dw, dh = orig_w, orig_h
        sx, sy = 1.0, 1.0

    print(f"Test: {orig_w}x{orig_h}" + (f"  (downscaled to {dw}x{dh})" if sx != 1.0 else ""))
    _ = get_model()

    t0 = time.perf_counter()

    if args.tiled:
        mode_str = f"tiled ({args.tile_size}x{args.tile_size}, stride={args.stride})"
        heatmap = _test_tiled(bad_rgb, bank, pca, args, faiss_index)
    else:
        mode_str = "full-image"
        feat = get_features(Image.fromarray(bad_rgb))
        query = pca.transform(feat.reshape(-1, FEATURE_DIM)).astype(np.float32)
        dists = _search_faiss(query, bank, faiss_index)
        G = feat.shape[0]
        heatmap = cv2.resize(dists.reshape(G, G), (dw, dh), interpolation=cv2.INTER_LINEAR)

    elapsed = time.perf_counter() - t0

    hm_mean, hm_std = float(heatmap.mean()), float(heatmap.std())
    threshold = hm_mean + args.sensitivity * hm_std
    print(f"Time: {elapsed:.1f}s ({mode_str})  "
          f"Heatmap: mean={hm_mean:.2f} std={hm_std:.2f}  "
          f"threshold={threshold:.2f}")

    # If std is zero (image perfectly matches bank), no anomalies
    if hm_std < 1e-6:
        print(f"\n{'=' * 55}")
        print(f"RESULTS  |  0 ROIs  (memory bank, {elapsed:.1f}s)")
        print(f"{'=' * 55}")
        print("  >>> Image matches bank — no anomalies detected")
        return

    mask = (heatmap > threshold).astype(np.uint8) * 255
    kscale = max(1, dw // 2048)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, 5 // kscale), max(3, 5 // kscale)))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(5, 15 // kscale), max(5, 15 // kscale)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rois = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area >= args.min_area and (args.max_area is None or area <= args.max_area):
            x, y, w, h = cv2.boundingRect(cnt)
            rois.append({
                "x": int(x * sx), "y": int(y * sy),
                "w": int(w * sx), "h": int(h * sy),
                "area": float(area * sx * sy),
                "score": float(heatmap[y:y + h, x:x + w].mean()),
                "score_max": float(heatmap[y:y + h, x:x + w].max()),
            })
    rois.sort(key=lambda r: -r["score"])

    # Filter by min_score if set
    if args.min_score:
        rois = [r for r in rois if r["score"] >= args.min_score]

    print(f"\n{'=' * 55}")
    print(f"RESULTS  |  {len(rois)} ROIs  (memory bank, {elapsed:.1f}s)")
    print(f"{'=' * 55}")
    for i, roi in enumerate(rois[:15]):
        print(f"  #{i + 1:2d}: ({roi['x']:4d},{roi['y']:4d}) {roi['w']:3d}x{roi['h']:3d}"
              f"  score={roi['score']:.2f}  max={roi['score_max']:.2f}")

    if rois:
        print(f"\n  >>> Top anomaly: ({rois[0]['x']},{rois[0]['y']}) {rois[0]['w']}x{rois[0]['h']}"
              f"  score={rois[0]['score']:.2f}")
    else:
        print("\n  >>> No anomalies detected above threshold")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if not args.no_images:
        hm_norm = ((heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8) * 255).astype(np.uint8)
        cv2.imwrite(str(outdir / "dinov3_heatmap.png"), cv2.applyColorMap(hm_norm, cv2.COLORMAP_JET))
        cv2.imwrite(str(outdir / "dinov3_heatmap_gray.png"), hm_norm)
        cv2.imwrite(str(outdir / "dinov3_mask.png"), mask)

        bad_bgr = cv2.imread(args.bad)
        hm_color = cv2.applyColorMap(hm_norm, cv2.COLORMAP_JET)
        hm_color = cv2.resize(hm_color, (bad_bgr.shape[1], bad_bgr.shape[0]))
        overlay = bad_bgr.copy()  # draw ROIs on original image
        SEVERITY_COLORS = {1:(0,0,255), 2:(0,140,255), 3:(0,220,255), 4:(0,255,0), 5:(255,255,255)}
        for i, roi in enumerate(rois[:10]):
            x, y, rw, rh = roi["x"], roi["y"], roi["w"], roi["h"]
            level, _ = _roi_severity(roi["score"], hm_mean, hm_std)
            c = SEVERITY_COLORS.get(level, (0,0,255))
            cv2.rectangle(overlay, (x, y), (x+rw, y+rh), c, 6)
            label = f"#{i+1} s={roi['score']:.1f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 4)
            cv2.rectangle(overlay, (x, y-th-10), (x+tw+8, y), c, -1)
            cv2.putText(overlay, label, (x+4, y-6), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 4)
        cv2.imwrite(str(outdir / "dinov3_result.jpg"), overlay)

    _write_roi_json(rois, heatmap, hm_mean, hm_std, elapsed,
                    "test" + ("+tiled" if args.tiled else ""),
                    outdir, args.bad)

    if not args.no_images:
        print(f"\nOutputs saved to: {outdir}/")
    else:
        print(f"\nROI report saved to: {outdir}/rois.json")
    print("Done.")


def _test_tiled(bad_rgb, bank, pca, args, faiss_index=None):
    """Tiled version of memory-bank anomaly detection."""
    img_h, img_w = bad_rgb.shape[:2]
    tile_heatmaps, positions = [], []
    ts = args.tile_size
    for x, y, tw, th in _tile_positions(img_w, img_h, ts, args.stride):
        tile = bad_rgb[y: y + ts, x: x + ts]
        tile = _pad_tile(tile, ts, ts)
        feat = get_features(Image.fromarray(tile))
        query = pca.transform(feat.reshape(-1, FEATURE_DIM)).astype(np.float32)
        dists = _search_faiss(query, bank, faiss_index)
        G = feat.shape[0]
        hm_tile = cv2.resize(dists.reshape(G, G), (tw, th), interpolation=cv2.INTER_LINEAR)
        tile_heatmaps.append(hm_tile)
        positions.append((x, y, tw, th))
    return _stitch_heatmap(tile_heatmaps, positions, img_w, img_h, ts)


# ---------------------------------------------------------------------------
# ROI Severity Classification & JSON Output
# ---------------------------------------------------------------------------
def _roi_severity(score: float, hm_mean: float, hm_std: float) -> tuple:
    """Assign severity level 1-5 based on z-score above mean.

    Level 1 (Critical): z >= 5.0
    Level 2 (High):     z >= 4.0
    Level 3 (Medium):   z >= 3.0
    Level 4 (Low):      z >= 2.0  (detection threshold)
    Level 5 (Marginal): z < 2.0
    """
    z = (score - hm_mean) / max(hm_std, 1e-8)
    if z >= 5.0:
        return 1, "critical"
    elif z >= 4.0:
        return 2, "high"
    elif z >= 3.0:
        return 3, "medium"
    elif z >= 2.0:
        return 4, "low"
    else:
        return 5, "marginal"


def _write_roi_json(rois: list, heatmap: np.ndarray, hm_mean: float, hm_std: float,
                    elapsed: float, mode: str, outdir: Path, image_path: str):
    """Write detected ROIs to a structured JSON file with severity levels."""
    report = {
        "image": str(Path(image_path).resolve()),
        "mode": mode,
        "inference_time_s": round(elapsed, 3),
        "heatmap_stats": {
            "mean": round(float(hm_mean), 4),
            "std": round(float(hm_std), 4),
            "min": round(float(heatmap.min()), 4),
            "max": round(float(heatmap.max()), 4),
        },
        "total_rois": len(rois),
        "severity_counts": {},
        "rois": [],
    }

    for roi in rois:
        level, label = _roi_severity(roi["score"], hm_mean, hm_std)
        report["rois"].append({
            "level": level,
            "severity": label,
            "x": roi["x"],
            "y": roi["y"],
            "width": roi["w"],
            "height": roi["h"],
            "area_px": int(roi["area"]),
            "score_mean": round(roi["score"], 4),
            "score_max": round(roi["score_max"], 4),
        })
        report["severity_counts"][label] = report["severity_counts"].get(label, 0) + 1

    json_path = outdir / "rois.json"
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    # Print severity summary
    print(f"\n  Severity breakdown:")
    for lvl, label in [(1, "critical"), (2, "high"), (3, "medium"), (4, "low"), (5, "marginal")]:
        cnt = report["severity_counts"].get(label, 0)
        if cnt > 0:
            bar = "#" * min(cnt, 40)
            print(f"    Level {lvl} {label:8s}: {cnt:3d}  {bar}")
    print(f"  ROI report saved to: {json_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="DINOv3 anomaly detection — direct comparison (good vs bad)"
    )
    sub = parser.add_subparsers(dest="command")

    cmp = sub.add_parser("compare", help="Zero-training comparison of two images")
    cmp.add_argument("--good", required=True, help="Reference (normal) image")
    cmp.add_argument("--bad", required=True, help="Test image")
    cmp.add_argument("--outdir", default="dinov3_output", help="Output directory")
    cmp.add_argument("--sensitivity", type=float, default=2.0,
                     help="Detection sensitivity (default: 2.0)")
    cmp.add_argument("--min-area", type=int, default=500,
                     help="Minimum ROI area in pixels (default: 500)")
    cmp.add_argument("--max-area", type=int, default=500000,
                     help="Maximum ROI area in pixels (default: 500000)")
    cmp.add_argument("--downscale", type=int, nargs=2, default=[2048, 1024],
                     metavar=("W", "H"),
                     help="Downscale input to WxH before processing "
                          "(default: 2048 1024, use 0 0 to disable)")
    cmp.add_argument("--tiled", action="store_true",
                     help="Use tiled mode for higher spatial resolution "
                          "(better for small FOD)")
    cmp.add_argument("--tile-size", type=int, default=448,
                     help="Tile size for tiled mode (default: 448)")
    cmp.add_argument("--min-score", type=float, default=0.0,
                     help="Minimum ROI mean score to report (default: 0.0)")
    cmp.add_argument("--stride", type=int, default=448,
                     help="Stride between tiles (default: 448)")
    cmp.add_argument("--no-images", action="store_true",
                     help="Skip saving images — output JSON only")

    # ---- train ----
    train_p = sub.add_parser("train", help="Build memory bank from normal images")
    train_p.add_argument("--good", required=True, nargs="+",
                         help="Image paths or glob patterns for good/normal images")
    train_p.add_argument("--output", default="dinov3_bank.npz",
                         help="Output bank file (default: dinov3_bank.npz)")
    train_p.add_argument("--pca-dim", type=int, default=128,
                         help="PCA compression dimension (default: 128)")
    train_p.add_argument("--downscale", type=int, nargs=2, default=[2048, 1024],
                         metavar=("W", "H"),
                         help="Downscale images before training (default: 2048 1024)")

    # ---- test ----
    test_p = sub.add_parser("test", help="Detect anomalies using trained bank")
    test_p.add_argument("--bank", required=True, help="Trained bank file (.npz)")
    test_p.add_argument("--bad", required=True, help="Image to test")
    test_p.add_argument("--outdir", default="dinov3_output", help="Output directory")
    test_p.add_argument("--sensitivity", type=float, default=2.0,
                        help="Detection sensitivity (default: 2.0)")
    test_p.add_argument("--min-area", type=int, default=500,
                        help="Minimum ROI area in pixels (default: 500)")
    test_p.add_argument("--max-area", type=int, default=500000,
                        help="Maximum ROI area in pixels (default: 500000)")
    test_p.add_argument("--downscale", type=int, nargs=2, default=[2048, 1024],
                        metavar=("W", "H"),
                        help="Downscale input before testing (default: 2048 1024)")
    test_p.add_argument("--min-score", type=float, default=1.0,
                        help="Minimum ROI mean score to report (default: 1.0)")
    test_p.add_argument("--tiled", action="store_true",
                        help="Use tiled mode for higher spatial resolution")
    test_p.add_argument("--tile-size", type=int, default=448,
                        help="Tile size for tiled mode")
    test_p.add_argument("--stride", type=int, default=448,
                        help="Stride between tiles")
    test_p.add_argument("--no-images", action="store_true",
                        help="Skip saving images — output JSON only")

    args = parser.parse_args()

    if args.command == "compare":
        cmd_compare(args)
    elif args.command == "train":
        cmd_train(args)
    elif args.command == "test":
        cmd_test(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
