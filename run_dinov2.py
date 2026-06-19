"""
DINOv2 anomaly detection pipeline — train on normal images, test for FOD.

Uses SubspaceAD from linescan_detector.py:
  - Extract DINOv2 patch features (semantic structure, not just pixels)
  - Build PCA subspace from normal images
  - Detect anomalies as PCA reconstruction error

Training:
  python run_dinov2.py train --normal "bad/LANE_*.jpg" --output model.npz

Testing (single image):
  python run_dinov2.py test --model model.npz --image bad/bad.jpg

Testing (tiled for line-scan strips):
  python run_dinov2.py test --model model.npz --image compare/bad.jpg --tiled
"""
from __future__ import annotations

import argparse
import glob
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from linescan_detector import SubspaceAD, LineScanDetector


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def cmd_train(args):
    """Fit SubspaceAD on normal images (with optional tiling for strips)."""
    paths = sorted(glob.glob(args.normal, recursive=False))
    if not paths:
        print(f"ERROR: No images found matching: {args.normal}")
        return

    from linescan_detector import tile_image
    from sklearn.decomposition import PCA

    print(f"Training on {len(paths)} normal images...")
    t0 = time.perf_counter()

    detector = SubspaceAD(
        model_name=args.model_name,
        image_res=args.image_res,
        pca_ev=args.pca_ev,
        device=args.device,
    )
    # Trigger backbone load
    _ = detector.backbone

    if args.tiled:
        # Tiled training: extract features from each tile of each normal image
        print(f"  Tiled mode: tile_size={args.tile_size}, stride={args.stride}")
        all_features = []
        for p in paths:
            img = cv2.imread(p)
            if img is None:
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            for tile, tx, ty in tile_image(img_rgb, args.tile_size, args.stride):
                tile_pil = Image.fromarray(tile)
                feats = detector._extract_patch_features(tile_pil)
                all_features.append(feats)
            print(f"  {Path(p).name}: {len(all_features)} tiles total")

        X = np.concatenate(all_features, axis=0)
        detector._feature_mean = X.mean(axis=0)
        X_centered = X - detector._feature_mean

        detector._pca = PCA(n_components=detector.pca_ev, svd_solver="full")
        detector._pca.fit(X_centered)

        detector._feature_dim = X.shape[1]
        n_patches = int(np.sqrt(all_features[0].shape[0]))
        detector._patch_h = detector._patch_w = n_patches

        print(f"[SubspaceAD] Fitted on {len(paths)} images ({len(all_features)} tiles), "
              f"{X.shape[0]} patches, {detector._pca.n_components_} PCA components "
              f"(explained variance={detector._pca.explained_variance_ratio_.sum():.2%})")
    else:
        # Standard training on full images
        detector.fit(paths)

    elapsed = time.perf_counter() - t0
    print(f"Training completed in {elapsed:.1f}s")

    # Save full state
    save_data = {
        "components": detector._pca.components_,
        "mean": detector._pca.mean_,
        "feature_mean": detector._feature_mean,
        "explained_variance": detector._pca.explained_variance_,
        "model_name": detector.model_name,
        "image_res": detector.image_res,
        "pca_ev": detector.pca_ev,
        "feature_dim": detector._feature_dim,
        "n_components": detector._pca.n_components_,
        "tiled": args.tiled,
        "tile_size": args.tile_size,
        "stride": args.stride,
    }
    np.savez(args.output, **save_data)
    print(f"Model saved to: {args.output}")
    print(f"  PCA components: {detector._pca.n_components_}")
    print(f"  Feature dim:    {detector._feature_dim}")
    print(f"  Explained var:  {detector._pca.explained_variance_ratio_.sum():.2%}")


# ---------------------------------------------------------------------------
# Testing (single image, no tiling)
# ---------------------------------------------------------------------------

def cmd_test(args):
    """Load a trained SubspaceAD model and test on an image."""
    print(f"Loading model from: {args.model}")
    data = np.load(args.model, allow_pickle=False)

    # Reconstruct SubspaceAD from saved state
    model_name = str(data["model_name"])
    image_res = int(data["image_res"])
    pca_ev = float(data["pca_ev"])

    print(f"  Model: {model_name}")
    print(f"  Image res: {image_res}")
    print(f"  PCA components: {data['n_components']}")

    detector = SubspaceAD(
        model_name=model_name,
        image_res=image_res,
        pca_ev=pca_ev,
        device=args.device,
    )

    # Restore PCA state
    from sklearn.decomposition import PCA
    detector._pca = PCA(n_components=int(data["n_components"]))
    detector._pca.components_ = data["components"]
    detector._pca.mean_ = data["mean"]
    detector._pca.explained_variance_ = data["explained_variance"]
    detector._feature_mean = data["feature_mean"]
    detector._feature_dim = int(data["feature_dim"])

    # Trigger lazy backbone load
    print("Loading DINOv2 backbone (first run will download model)...")
    _ = detector.backbone

    # Run prediction
    t0 = time.perf_counter()

    if args.tiled:
        # Tiled mode for high-res line-scan strips
        print(f"\nRunning tiled detection on: {args.image}")
        tiler = LineScanDetector(
            backend=detector,
            tile_size=args.tile_size,
            stride=args.stride,
        )
        result = tiler.predict_full_image(args.image)
        heatmap = result["heatmap"]
        elapsed = result["time_seconds"]
        tiles_processed = result["tiles_processed"]
        print(f"  Tiles processed: {tiles_processed}")
    else:
        # Single-image mode for square images
        print(f"\nRunning detection on: {args.image}")
        pred = detector.predict(args.image)
        heatmap = pred["heatmap"]
        elapsed = time.perf_counter() - t0
        print(f"  Anomaly score: {pred['anomaly_score']:.4f}")
        print(f"  Mean score:    {pred['mean_score']:.4f}")

    print(f"  Time: {elapsed:.1f}s")

    # --- Extract ROIs from heatmap ---
    # Normalize heatmap for thresholding
    hm = heatmap.copy()
    hm_mean, hm_std = hm.mean(), hm.std()
    threshold = hm_mean + args.sensitivity * hm_std
    print(f"  Heatmap: mean={hm_mean:.4f} std={hm_std:.4f} threshold={threshold:.4f}")

    mask = (hm > threshold).astype(np.uint8)

    # Morphological cleanup
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    rois = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area >= args.min_area:
            x, y, w, h = cv2.boundingRect(cnt)
            roi_hm = hm[y: y + h, x: x + w]
            rois.append({
                "x": int(x), "y": int(y), "w": int(w), "h": int(h),
                "area": float(area),
                "score": float(roi_hm.mean()),
                "score_max": float(roi_hm.max()),
            })

    rois.sort(key=lambda r: -r["score"])

    print(f"\n{'=' * 55}")
    print(f"RESULTS  —  {len(rois)} ROIs detected")
    print(f"{'=' * 55}")
    for i, roi in enumerate(rois[:15]):
        print(f"  #{i + 1:2d}: ({roi['x']:4d},{roi['y']:4d}) {roi['w']:3d}x{roi['h']:3d}"
              f"  score={roi['score']:.4f}  max={roi['score_max']:.4f}"
              f"  area={roi['area']:6.0f}")

    if rois:
        top = rois[0]
        print(f"\n  >>> Top anomaly: ({top['x']},{top['y']}) {top['w']}x{top['h']}"
              f"  score={top['score']:.4f}")

    # --- Save outputs ---
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Heatmap
    hm_norm = ((hm - hm.min()) / (hm.max() - hm.min() + 1e-8) * 255).astype(np.uint8)
    cv2.imwrite(str(outdir / "dinov2_heatmap.png"),
                cv2.applyColorMap(hm_norm, cv2.COLORMAP_JET))
    cv2.imwrite(str(outdir / "dinov2_heatmap_gray.png"), hm_norm)

    # Mask
    cv2.imwrite(str(outdir / "dinov2_mask.png"), mask * 255)

    # Annotated result
    test_img = cv2.imread(args.image)
    if test_img is None:
        print(f"WARNING: Cannot read {args.image} for overlay")
        return

    if test_img.shape[:2] != hm.shape[:2]:
        test_img = cv2.resize(test_img, (hm.shape[1], hm.shape[0]))

    hm_color = cv2.applyColorMap(hm_norm, cv2.COLORMAP_JET)
    hm_color = cv2.resize(hm_color, (test_img.shape[1], test_img.shape[0]))
    overlay = cv2.addWeighted(test_img, 0.4, hm_color, 0.6, 0)

    colors = [
        (0, 0, 255), (0, 100, 255), (0, 200, 220), (0, 255, 0),
        (255, 0, 180), (255, 200, 0),
    ]
    for i, roi in enumerate(rois[:10]):
        x, y, rw, rh = roi["x"], roi["y"], roi["w"], roi["h"]
        color = colors[i % len(colors)]
        cv2.rectangle(overlay, (x, y), (x + rw, y + rh), color, 3)
        label = f"#{i + 1} s={roi['score']:.3f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(label, font, 0.5, 2)
        cv2.rectangle(overlay, (x, y - th - 6), (x + tw + 4, y), color, -1)
        cv2.putText(overlay, label, (x + 2, y - 3), font, 0.5, (255, 255, 255), 2)

    cv2.imwrite(str(outdir / "dinov2_result.jpg"), overlay)

    print(f"\nOutputs saved to: {outdir}/")
    print(f"  dinov2_heatmap.png      — anomaly heatmap (color)")
    print(f"  dinov2_heatmap_gray.png — anomaly heatmap (grayscale)")
    print(f"  dinov2_mask.png         — binary anomaly mask")
    print(f"  dinov2_result.jpg       — annotated result")
    print("\nDone.")


# ---------------------------------------------------------------------------
# Zero-training direct comparison (no PCA)
# ---------------------------------------------------------------------------

def cmd_compare(args):
    """Direct DINOv2 feature comparison — no training needed."""
    import torch
    from transformers import AutoImageProcessor, AutoModel
    from linescan_detector import tile_image, stitch_heatmap

    print(f"Loading DINOv2 backbone...")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    size = {"height": args.image_res, "width": args.image_res}
    processor = AutoImageProcessor.from_pretrained(
        args.model_name, size=size, crop_size=size,
    )
    model = AutoModel.from_pretrained(args.model_name).to(device).eval()

    def extract_features(img_pil):
        inputs = processor(images=img_pil, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**inputs, output_hidden_states=True)
            tokens = out.last_hidden_state[:, 5:, :].squeeze(0)
        return tokens.cpu().numpy()

    # Load images
    good = cv2.imread(args.good)
    bad = cv2.imread(args.bad)
    if good is None or bad is None:
        print("ERROR: Cannot read images")
        return

    good = cv2.cvtColor(good, cv2.COLOR_BGR2RGB)
    bad = cv2.cvtColor(bad, cv2.COLOR_BGR2RGB)
    print(f"Good: {good.shape[1]}x{good.shape[0]}  Bad: {bad.shape[1]}x{bad.shape[0]}")

    t0 = time.perf_counter()

    if args.tiled:
        print(f"Tiled mode: tile_size={args.tile_size}, stride={args.stride}")
        tile_scores, tile_positions = [], []

        for tile, x, y in tile_image(bad, args.tile_size, args.stride):
            th = min(args.tile_size, bad.shape[0] - y)
            tw = min(args.tile_size, bad.shape[1] - x)

            # Bad tile features
            f_bad = extract_features(Image.fromarray(tile))

            # Corresponding good tile
            g_tile = good[max(0, y):min(good.shape[0], y + args.tile_size),
                          max(0, x):min(good.shape[1], x + args.tile_size)]
            if g_tile.shape[:2] != (args.tile_size, args.tile_size):
                padded = np.zeros((args.tile_size, args.tile_size, 3), dtype=g_tile.dtype)
                padded[:g_tile.shape[0], :g_tile.shape[1]] = g_tile
                g_tile = padded
            f_good = extract_features(Image.fromarray(g_tile))

            # L2 distance per patch
            dists = np.linalg.norm(f_bad - f_good, axis=1)
            patch_side = int(np.sqrt(len(dists)))
            hm_patch = dists.reshape(patch_side, patch_side)
            hm_full = cv2.resize(hm_patch, (tw, th), interpolation=cv2.INTER_LINEAR)

            tile_scores.append(hm_full)
            tile_positions.append((x, y))

        heatmap = stitch_heatmap(tile_scores, tile_positions, bad.shape,
                                 args.tile_size, args.stride)
    else:
        # Single-image mode
        f_good = extract_features(Image.fromarray(good))
        f_bad = extract_features(Image.fromarray(bad))
        dists = np.linalg.norm(f_bad - f_good, axis=1)
        patch_side = int(np.sqrt(len(dists)))
        heatmap_patch = dists.reshape(patch_side, patch_side)
        heatmap = cv2.resize(heatmap_patch, (bad.shape[1], bad.shape[0]),
                             interpolation=cv2.INTER_LINEAR)

    elapsed = time.perf_counter() - t0

    # Extract ROIs
    hm_mean, hm_std = heatmap.mean(), heatmap.std()
    threshold = hm_mean + args.sensitivity * hm_std
    print(f"Time: {elapsed:.1f}s  Heatmap: mean={hm_mean:.2f} std={hm_std:.2f} "
          f"threshold={threshold:.2f}")

    mask = (heatmap > threshold).astype(np.uint8)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rois = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area >= args.min_area:
            x, y, w, h = cv2.boundingRect(cnt)
            rois.append({
                "x": int(x), "y": int(y), "w": int(w), "h": int(h),
                "area": float(area),
                "score": float(heatmap[y:y+h, x:x+w].mean()),
                "score_max": float(heatmap[y:y+h, x:x+w].max()),
            })
    rois.sort(key=lambda r: -r["score"])

    print(f"\n{'=' * 55}")
    print(f"RESULTS  —  {len(rois)} ROIs  (zero-training, {elapsed:.1f}s)")
    print(f"{'=' * 55}")
    for i, roi in enumerate(rois[:15]):
        print(f"  #{i + 1:2d}: ({roi['x']:4d},{roi['y']:4d}) {roi['w']:3d}x{roi['h']:3d}"
              f"  score={roi['score']:.2f}  max={roi['score_max']:.2f}")

    if rois:
        top = rois[0]
        print(f"\n  >>> Top anomaly: ({top['x']},{top['y']}) {top['w']}x{top['h']}"
              f"  score={top['score']:.2f}")

    # Save outputs
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    hm_norm = ((heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8) * 255).astype(np.uint8)
    cv2.imwrite(str(outdir / "dinov2_heatmap.png"),
                cv2.applyColorMap(hm_norm, cv2.COLORMAP_JET))
    cv2.imwrite(str(outdir / "dinov2_heatmap_gray.png"), hm_norm)
    cv2.imwrite(str(outdir / "dinov2_mask.png"), mask * 255)

    # Annotated
    bad_bgr = cv2.cvtColor(bad, cv2.COLOR_RGB2BGR)
    hm_color = cv2.applyColorMap(hm_norm, cv2.COLORMAP_JET)
    hm_color = cv2.resize(hm_color, (bad_bgr.shape[1], bad_bgr.shape[0]))
    overlay = cv2.addWeighted(bad_bgr, 0.4, hm_color, 0.6, 0)
    colors = [(0,0,255),(0,100,255),(0,200,220),(0,255,0),(255,0,180),(255,200,0)]
    for i, roi in enumerate(rois[:10]):
        x, y, rw, rh = roi["x"], roi["y"], roi["w"], roi["h"]
        c = colors[i % len(colors)]
        cv2.rectangle(overlay, (x, y), (x+rw, y+rh), c, 3)
        label = f"#{i+1} s={roi['score']:.1f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        cv2.rectangle(overlay, (x, y-th-6), (x+tw+4, y), c, -1)
        cv2.putText(overlay, label, (x+2, y-3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)
    cv2.imwrite(str(outdir / "dinov2_result.jpg"), overlay)

    print(f"\nOutputs saved to: {outdir}/")
    print("Done.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="DINOv2 anomaly detection — train on normal, test for FOD"
    )
    sub = parser.add_subparsers(dest="command")

    # ---- train ----
    train_p = sub.add_parser("train", help="Fit SubspaceAD on normal images")
    train_p.add_argument("--normal", required=True,
                         help="Glob pattern or dir for normal images")
    train_p.add_argument("--output", default="dinov2_model.npz",
                         help="Output model file")
    train_p.add_argument("--model-name", default="facebook/dinov2-with-registers-small",
                         help="DINOv2 model name")
    train_p.add_argument("--image-res", type=int, default=672,
                         help="Input resolution for DINOv2")
    train_p.add_argument("--pca-ev", type=float, default=0.95,
                         help="PCA explained variance ratio")
    train_p.add_argument("--device", default=None,
                         help="Device: cuda / cpu (default: auto)")
    train_p.add_argument("--tiled", action="store_true",
                         help="Tiled training for line-scan strip images")
    train_p.add_argument("--tile-size", type=int, default=672,
                         help="Tile size for tiled training")
    train_p.add_argument("--stride", type=int, default=336,
                         help="Stride for tiled training")

    # ---- test ----
    test_p = sub.add_parser("test", help="Run anomaly detection on an image")
    test_p.add_argument("--model", required=True,
                        help="Trained model file (.npz)")
    test_p.add_argument("--image", required=True,
                        help="Image to test for anomalies")
    test_p.add_argument("--outdir", default="dinov2_output",
                        help="Output directory")
    test_p.add_argument("--tiled", action="store_true",
                        help="Use tiled mode for high-res strip images")
    test_p.add_argument("--tile-size", type=int, default=672,
                        help="Tile size for tiled mode")
    test_p.add_argument("--stride", type=int, default=500,
                        help="Stride for tiled mode")
    test_p.add_argument("--sensitivity", type=float, default=3.0,
                        help="Detection sensitivity (sigma multiplier)")
    test_p.add_argument("--min-area", type=int, default=500,
                        help="Minimum ROI area in pixels")
    test_p.add_argument("--device", default=None,
                         help="Device: cuda / cpu (default: auto)")

    # ---- compare (zero-training) ----
    cmp_p = sub.add_parser("compare", help="Zero-training direct DINOv2 comparison")
    cmp_p.add_argument("--good", required=True, help="Normal reference image")
    cmp_p.add_argument("--bad", required=True, help="Image to test")
    cmp_p.add_argument("--outdir", default="dinov2_output", help="Output directory")
    cmp_p.add_argument("--tiled", action="store_true", help="Tiled mode for large images")
    cmp_p.add_argument("--tile-size", type=int, default=448, help="Tile size")
    cmp_p.add_argument("--stride", type=int, default=224, help="Stride")
    cmp_p.add_argument("--sensitivity", type=float, default=2.5,
                        help="Detection sensitivity (sigma multiplier)")
    cmp_p.add_argument("--min-area", type=int, default=500, help="Min ROI area")
    cmp_p.add_argument("--image-res", type=int, default=224, help="DINOv2 resolution")
    cmp_p.add_argument("--model-name", default="facebook/dinov2-with-registers-small")
    cmp_p.add_argument("--device", default=None)

    args = parser.parse_args()

    if args.command == "train":
        cmd_train(args)
    elif args.command == "test":
        cmd_test(args)
    elif args.command == "compare":
        cmd_compare(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
