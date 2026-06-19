"""
Fast DINOv2 inference via ONNX Runtime — zero transformers import.
Eliminates the ~11s torch + transformers import overhead.

Usage:
  python dinov2_onnx.py compare --good <ref.jpg> --bad <test.jpg> [--tiled]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Image preprocessing (pure numpy — replicates AutoImageProcessor behavior)
# ---------------------------------------------------------------------------

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(pil_image: Image.Image, target_size: int = 224) -> np.ndarray:
    """Resize, center-crop, normalize a PIL image to DINOv2 input tensor.

    Returns: (1, 3, H, W) float32 numpy array.
    """
    # Resize shortest edge to target_size, preserving aspect ratio
    w, h = pil_image.size
    scale = target_size / min(w, h)
    new_w, new_h = int(w * scale + 0.5), int(h * scale + 0.5)
    pil_image = pil_image.resize((new_w, new_h), Image.BILINEAR)

    # Center crop
    left = (new_w - target_size) // 2
    top = (new_h - target_size) // 2
    pil_image = pil_image.crop((left, top, left + target_size, top + target_size))

    # To numpy, rescale, normalize
    arr = np.array(pil_image, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = arr.transpose(2, 0, 1)  # HWC -> CHW
    return arr[np.newaxis, ...]    # add batch dim


# ---------------------------------------------------------------------------
# Tiling (inlined from linescan_detector to avoid that import chain)
# ---------------------------------------------------------------------------

def tile_image(image: np.ndarray, tile_size: int = 256, stride: int = 200):
    """Yield (tile, x, y) sliding crops from an image."""
    h, w = image.shape[:2]
    for y in range(0, h, stride):
        for x in range(0, w, stride):
            tile = image[y: y + tile_size, x: x + tile_size]
            th, tw = tile.shape[:2]
            if th < tile_size or tw < tile_size:
                padded = np.zeros((tile_size, tile_size, 3), dtype=image.dtype)
                padded[:th, :tw] = tile
                tile = padded
            yield tile, x, y


def stitch_heatmap(tiles, positions, image_shape, tile_size=256, stride=200):
    """Merge tile anomaly scores back into a full-resolution heatmap."""
    h, w = image_shape[:2]
    heatmap = np.zeros((h, w), dtype=np.float32)
    count = np.zeros((h, w), dtype=np.float32)
    for hm, (x, y) in zip(tiles, positions):
        th = min(tile_size, h - y)
        tw = min(tile_size, w - x)
        heatmap[y: y + th, x: x + tw] += hm[:th, :tw]
        count[y: y + th, x: x + tw] += 1.0
    count[count == 0] = 1.0
    return heatmap / count


# ---------------------------------------------------------------------------
# ONNX DINOv2 inference
# ---------------------------------------------------------------------------

class DINOv2ONNX:
    """Fast DINOv2 patch-feature extraction via ONNX Runtime.

    No torch, no transformers — just onnxruntime.
    Loads in < 2s instead of ~13s.
    """

    @staticmethod
    def _ensure_cuda_dlls():
        """Add PyTorch's bundled CUDA/cuDNN DLLs to the search path.

        ONNX Runtime GPU needs cublas64_12.dll, cudnn64_9.dll etc.
        We locate PyTorch's lib directory without importing torch
        to keep the import footprint minimal.
        """
        import os as _os, importlib.util as _util
        try:
            spec = _util.find_spec("torch")
            if spec and spec.origin:
                lib = _os.path.join(_os.path.dirname(spec.origin), "lib")
                if _os.path.isdir(lib):
                    if hasattr(_os, "add_dll_directory"):
                        _os.add_dll_directory(lib)
                    _os.environ["PATH"] = lib + _os.pathsep + _os.environ.get("PATH", "")
        except Exception:
            pass  # hope the system has CUDA/SYSTEM32 already

    def __init__(
        self,
        model_path: str = "dinov2_patch_features.onnx",
        device: str = "auto",
    ):
        import onnxruntime as ort

        # Ensure PyTorch CUDA/cuDNN DLLs are discoverable by ONNX Runtime
        self._ensure_cuda_dlls()

        available = ort.get_available_providers()

        if device == "cpu":
            providers = ["CPUExecutionProvider"]
        elif device == "cuda":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:  # auto
            if "CUDAExecutionProvider" in available:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            elif "DmlExecutionProvider" in available:
                providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]

        t0 = time.perf_counter()
        self.session = ort.InferenceSession(model_path, providers=providers)
        self._load_time = time.perf_counter() - t0

    @property
    def load_time(self) -> float:
        return self._load_time

    def extract_patch_features(self, pil_image: Image.Image, target_size: int = 224) -> np.ndarray:
        """Return (N_patches, D) features — 256 patches × 384 dims for 224×224."""
        tensor = preprocess(pil_image, target_size)
        outputs = self.session.run(None, {"pixel_values": tensor})
        # Skip CLS token (pos 0) + 4 register tokens (pos 1-4)
        patch_tokens = outputs[0][0, 5:, :]  # (256, 384)
        return patch_tokens


# ---------------------------------------------------------------------------
# Compare command
# ---------------------------------------------------------------------------

def cmd_compare_onnx(args):
    """Compare good vs bad image using ONNX DINOv2 — no training needed."""
    print(f"Loading ONNX DINOv2 model...", end=" ", flush=True)
    detector = DINOv2ONNX(args.model, device=args.device)
    print(f"({detector.load_time:.1f}s)")

    # Load images
    good = cv2.imread(args.good)
    bad = cv2.imread(args.bad)
    if good is None:
        print(f"ERROR: Cannot read {args.good}")
        return
    if bad is None:
        print(f"ERROR: Cannot read {args.bad}")
        return

    good = cv2.cvtColor(good, cv2.COLOR_BGR2RGB)
    bad  = cv2.cvtColor(bad,  cv2.COLOR_BGR2RGB)
    print(f"Good: {good.shape[1]}x{good.shape[0]}  Bad: {bad.shape[1]}x{bad.shape[0]}")

    t0 = time.perf_counter()

    if args.tiled:
        print(f"Tiled mode: tile_size={args.tile_size}, stride={args.stride}")
        tile_scores, tile_positions = [], []
        tile_count = 0

        for tile, x, y in tile_image(bad, args.tile_size, args.stride):
            th = min(args.tile_size, bad.shape[0] - y)
            tw = min(args.tile_size, bad.shape[1] - x)

            # Bad tile features
            f_bad = detector.extract_patch_features(Image.fromarray(tile))

            # Corresponding good tile
            g_tile = good[max(0, y):min(good.shape[0], y + args.tile_size),
                          max(0, x):min(good.shape[1], x + args.tile_size)]
            if g_tile.shape[:2] != (args.tile_size, args.tile_size):
                padded = np.zeros((args.tile_size, args.tile_size, 3), dtype=g_tile.dtype)
                padded[:g_tile.shape[0], :g_tile.shape[1]] = g_tile
                g_tile = padded
            f_good = detector.extract_patch_features(Image.fromarray(g_tile))

            # L2 distance per patch
            dists = np.linalg.norm(f_bad - f_good, axis=1)
            patch_side = int(np.sqrt(len(dists)))
            hm_patch = dists.reshape(patch_side, patch_side)
            hm_full = cv2.resize(hm_patch, (tw, th), interpolation=cv2.INTER_LINEAR)

            tile_scores.append(hm_full)
            tile_positions.append((x, y))
            tile_count += 1

        heatmap = stitch_heatmap(
            tile_scores, tile_positions, bad.shape,
            args.tile_size, args.stride,
        )
    else:
        # Whole-image comparison (images must be resizable to target_size)
        f_good = detector.extract_patch_features(Image.fromarray(good))
        f_bad  = detector.extract_patch_features(Image.fromarray(bad))

        dists = np.linalg.norm(f_bad - f_good, axis=1)
        patch_side = int(np.sqrt(len(dists)))
        heatmap = dists.reshape(patch_side, patch_side)
        heatmap = cv2.resize(heatmap, (bad.shape[1], bad.shape[0]),
                             interpolation=cv2.INTER_LINEAR)
        tile_count = 1

    elapsed = time.perf_counter() - t0

    # Statistics
    hm_mean = float(heatmap.mean())
    hm_std  = float(heatmap.std())
    threshold = hm_mean + args.sensitivity * hm_std

    print(f"Time: {elapsed:.1f}s  Heatmap: mean={hm_mean:.2f} std={hm_std:.2f} "
          f"threshold={threshold:.2f}")

    # Find ROIs
    mask = (heatmap > threshold).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    rois = []
    for i in range(1, n_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < args.min_area:
            continue
        x0 = stats[i, cv2.CC_STAT_LEFT]
        y0 = stats[i, cv2.CC_STAT_TOP]
        w  = stats[i, cv2.CC_STAT_WIDTH]
        h  = stats[i, cv2.CC_STAT_HEIGHT]
        roi_heatmap = heatmap[y0:y0 + h, x0:x0 + w]
        roi_mask = (labels[y0:y0 + h, x0:x0 + w] == i)
        roi_scores = roi_heatmap[roi_mask]
        rois.append({
            "x": int(x0), "y": int(y0), "w": int(w), "h": int(h),
            "area": int(area),
            "mean_score": float(roi_scores.mean()),
            "max_score": float(roi_scores.max()),
        })

    rois.sort(key=lambda r: r["mean_score"], reverse=True)

    print(f"\n{'='*55}")
    print(f"RESULTS  |  {len(rois)} ROIs  (zero-training, {elapsed:.1f}s)")
    print(f"{'='*55}")
    for i, roi in enumerate(rois):
        print(f"  #{i+1}: ({roi['x']},{roi['y']}) {roi['w']}x{roi['h']}  "
              f"score={roi['mean_score']:.2f}  max={roi['max_score']:.2f}")

    if rois:
        top = rois[0]
        print(f"\n  >>> Top anomaly: ({top['x']},{top['y']}) {top['w']}x{top['h']}  "
              f"score={top['mean_score']:.2f}")
    else:
        print("\n  >>> No anomalies detected above threshold")

    # Save outputs
    if args.outdir:
        outdir = Path(args.outdir)
        outdir.mkdir(parents=True, exist_ok=True)

        # Heatmap (color)
        hm_norm = (heatmap / heatmap.max() * 255).astype(np.uint8)
        hm_color = cv2.applyColorMap(hm_norm, cv2.COLORMAP_JET)
        cv2.imwrite(str(outdir / "dinov2_heatmap.png"), hm_color)

        # Heatmap (gray)
        cv2.imwrite(str(outdir / "dinov2_heatmap_gray.png"), hm_norm)

        # Binary mask
        cv2.imwrite(str(outdir / "dinov2_mask.png"), mask)

        # Result overlay
        result_img = cv2.imread(args.bad)
        hm_resized = cv2.resize(hm_color, (result_img.shape[1], result_img.shape[0]))
        overlay = cv2.addWeighted(result_img, 0.5, hm_resized, 0.5, 0)

        # Draw rectangles
        for roi in rois:
            cv2.rectangle(overlay, (roi["x"], roi["y"]),
                         (roi["x"] + roi["w"], roi["y"] + roi["h"]),
                         (0, 0, 255), 4)
            cv2.putText(overlay, f"#{rois.index(roi)+1} {roi['mean_score']:.1f}",
                       (roi["x"] + 5, roi["y"] + 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.imwrite(str(outdir / "dinov2_result.jpg"), overlay)
        print(f"\nOutputs saved to: {outdir}/")
        print("Done.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Fast DINOv2 anomaly detection via ONNX Runtime"
    )
    sub = parser.add_subparsers(dest="command")

    # compare
    comp = sub.add_parser("compare", help="Zero-training comparison (good vs bad)")
    comp.add_argument("--model", default="dinov2_patch_features.onnx",
                      help="Path to ONNX model")
    comp.add_argument("--good", required=True, help="Reference (normal) image")
    comp.add_argument("--bad", required=True, help="Test image")
    comp.add_argument("--outdir", default="compare_output_onnx",
                      help="Output directory")
    comp.add_argument("--tiled", action="store_true", default=True,
                      help="Use tiling for line-scan strips")
    comp.add_argument("--no-tiled", dest="tiled", action="store_false",
                      help="Disable tiling")
    comp.add_argument("--tile-size", type=int, default=448,
                      help="Tile size (default: 448)")
    comp.add_argument("--stride", type=int, default=224,
                      help="Tile stride (default: 224)")
    comp.add_argument("--sensitivity", type=float, default=2.5,
                      help="Detection sensitivity (default: 2.5)")
    comp.add_argument("--min-area", type=int, default=100,
                      help="Minimum ROI area in pixels (default: 100)")
    comp.add_argument("--device", default="auto",
                      choices=["auto", "cuda", "cpu"],
                      help="Execution device (auto detects DirectML > CUDA > CPU)")

    args = parser.parse_args()

    if args.command == "compare":
        cmd_compare_onnx(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
