"""
Line scan FOD detection — multi-reference statistical model + frequency-domain
Gabor texture analysis.

Builds a per-pixel mean/variance model from multiple normal reference images,
then tests a target image against this model using chi-squared anomaly scores
(pixel intensity + local texture deviations), fused with Gabor filter bank
emergence for structural anomalies.

Usage:
    python run_fod_detection.py --ref <dir_or_pattern> --test <image>
    python run_fod_detection.py --ref "bad/LANE_*.jpg" --test bad/bad.jpg
    python run_fod_detection.py --ref compare/good.jpg --test compare/bad.jpg
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Gabor filter bank
# ---------------------------------------------------------------------------

def build_gabor_bank(
    n_scales: int = 3,
    n_orientations: int = 6,
    ksize: int = 31,
) -> list[tuple[float, float, np.ndarray]]:
    filters = []
    for s in range(n_scales):
        wavelength = 6.0 * (2 ** s)
        sigma = wavelength * 0.56
        for theta in np.linspace(0, np.pi, n_orientations, endpoint=False):
            kernel = cv2.getGaborKernel(
                (ksize, ksize), sigma, theta, wavelength, 0.5, 0, ktype=cv2.CV_32F,
            )
            kernel -= kernel.mean()
            kernel /= (np.linalg.norm(kernel) + 1e-8)
            filters.append((wavelength, theta, kernel))
    return filters


def gabor_emergence_per_scale(
    g_gray: np.ndarray,
    b_gray: np.ndarray,
    filters: list,
) -> dict:
    """Per-scale Gabor emergence: excess texture energy in bad vs good."""
    scales = {}
    for wl in [6, 12, 24]:
        keys = [(w, t, k) for w, t, k in filters if int(w) == wl]
        g_stack = []
        b_stack = []
        for _, _, kernel in keys:
            g_stack.append(np.abs(cv2.filter2D(g_gray, cv2.CV_32F, kernel)))
            b_stack.append(np.abs(cv2.filter2D(b_gray, cv2.CV_32F, kernel)))
        g_stack = np.stack(g_stack, axis=-1)
        b_stack = np.stack(b_stack, axis=-1)
        g_mag = np.sqrt((g_stack ** 2).sum(axis=-1))
        b_mag = np.sqrt((b_stack ** 2).sum(axis=-1))
        excess = np.maximum(b_mag - g_mag, 0)
        scales[f"wl{wl}"] = excess / (g_mag + 5.0)
    return scales


# ---------------------------------------------------------------------------
# Multi-reference statistical model
# ---------------------------------------------------------------------------

def build_reference_model(
    ref_paths: list[str],
    target_size: tuple = None,
) -> dict:
    """
    Build per-pixel mean/std model from multiple normal reference images.
    Returns dict with mean, std, and local-statistic models.
    """
    refs = []
    for p in ref_paths:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        if target_size is not None and img.shape != target_size:
            img = cv2.resize(img, (target_size[1], target_size[0]))
        refs.append(img.astype(np.float32))

    if not refs:
        raise ValueError(f"No valid reference images found in {ref_paths}")

    print(f"Loaded {len(refs)} reference images")

    stack = np.stack(refs, axis=0)
    ref_mean = stack.mean(axis=0)
    ref_std = np.maximum(stack.std(axis=0), 1.0)

    return {
        "mean": ref_mean,
        "std": ref_std,
        "refs": refs,
        "n_refs": len(refs),
    }


def chi2_anomaly_map(
    test: np.ndarray,
    model: dict,
    patch_sizes: list[int] = None,
) -> np.ndarray:
    """
    Compute chi-squared anomaly map by comparing test image against the
    reference model at multiple patch sizes.

    For each patch size: computes z-score of local mean and local std,
    combines as chi2 = z_mean^2 + z_std^2.
    """
    if patch_sizes is None:
        patch_sizes = [11, 21, 31]

    refs = model["refs"]
    fused = np.zeros_like(test)

    for ps in patch_sizes:
        kernel = np.ones((ps, ps), np.float32) / (ps ** 2)

        # Test image local stats
        t_mean = cv2.filter2D(test, -1, kernel)
        t_sq = cv2.filter2D(test ** 2, -1, kernel)
        t_std = np.sqrt(np.maximum(t_sq - t_mean ** 2, 0))

        # Reference local stats
        r_means = np.stack([cv2.filter2D(r, -1, kernel) for r in refs], axis=0)
        r_mean_mean = r_means.mean(axis=0)
        r_mean_std = np.maximum(r_means.std(axis=0), 0.5)

        r_stds = []
        for r in refs:
            rm = cv2.filter2D(r, -1, kernel)
            rs = cv2.filter2D(r ** 2, -1, kernel)
            r_stds.append(np.sqrt(np.maximum(rs - rm ** 2, 0)))
        r_stds = np.stack(r_stds, axis=0)
        r_std_mean = r_stds.mean(axis=0)
        r_std_std = np.maximum(r_stds.std(axis=0), 0.3)

        # Z-scores
        z_mean = np.abs(t_mean - r_mean_mean) / r_mean_std
        z_std = np.maximum((t_std - r_std_mean) / r_std_std, 0)

        # Chi-squared (2 degrees of freedom)
        chi2 = z_mean ** 2 + z_std ** 2
        chi2 = cv2.GaussianBlur(chi2, (0, 0), sigmaX=ps / 3.0)

        # Weight: smaller patches get more weight (capture FOD detail)
        weight = 1.0 / np.sqrt(ps)
        fused += weight * chi2

    return fused


# ---------------------------------------------------------------------------
# Main detection
# ---------------------------------------------------------------------------

def detect_fod(
    good: np.ndarray,
    bad: np.ndarray,
    ref_model: dict | None = None,
    min_area: int = 500,
) -> dict:
    """
    Hybrid FOD detection: multi-reference chi-squared + Gabor emergence.

    If ref_model is provided (multiple references), uses chi-squared anomaly
    maps as the primary signal. Otherwise falls back to single-reference
    Gabor emergence.
    """
    g_gray = cv2.cvtColor(good, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b_gray = cv2.cvtColor(bad, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # --- Gabor emergence (works with single or multiple references) ---
    print("Computing Gabor texture emergence...")
    filters = build_gabor_bank(n_scales=3, n_orientations=6, ksize=31)
    gabor_scales = gabor_emergence_per_scale(g_gray, b_gray, filters)
    gabor_fused = (
        0.5 * gabor_scales["wl6"] +
        0.3 * gabor_scales["wl12"] +
        0.2 * gabor_scales["wl24"]
    )

    # --- Multi-reference chi-squared (if available) ---
    if ref_model is not None and ref_model["n_refs"] >= 3:
        print(f"Computing multi-reference chi-squared anomaly map "
              f"(from {ref_model['n_refs']} references)...")
        chi2_map = chi2_anomaly_map(b_gray, ref_model)
        use_multiref = True
    else:
        print("Using single-reference mode (Gabor only)")
        chi2_map = None
        use_multiref = False

    # --- Fuse features ---
    if use_multiref:
        # Use robust median/MAD normalization instead of unstable p99
        def robust_norm(m):
            med = np.median(m)
            mad = np.median(np.abs(m - med)) + 1e-8
            return (m - med) / mad

        chi2_stable = robust_norm(chi2_map)
        gabor_stable = robust_norm(gabor_fused)
        fused = 0.6 * np.maximum(chi2_stable, 0) + 0.4 * np.maximum(gabor_stable, 0)
    else:
        fused = gabor_fused

    # Multi-scale smoothing
    fused_s = cv2.GaussianBlur(fused, (0, 0), sigmaX=4.0)
    fused_l = cv2.GaussianBlur(fused, (0, 0), sigmaX=16.0)
    fused = 0.35 * fused_s + 0.65 * fused_l

    # Stats
    print(f"\nAnomaly stats: mean={fused.mean():.4f}  "
          f"p90={np.percentile(fused, 90):.4f}  "
          f"p95={np.percentile(fused, 95):.4f}  "
          f"p99={np.percentile(fused, 99):.4f}  "
          f"max={fused.max():.4f}")

    # --- Multi-threshold ROI extraction ---
    thresholds = {f"p{p}": np.percentile(fused, p) for p in [90, 93, 95, 96, 97, 98]}
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kc_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    kc_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))

    all_rois = []
    for level_name, thresh in thresholds.items():
        mask = (fused > thresh).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
        kc = kc_small if int(level_name[1:]) >= 96 else kc_large
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kc)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area >= min_area:
                x, y, w, h = cv2.boundingRect(cnt)
                roi_scores = fused[y: y + h, x: x + w]
                all_rois.append({
                    "x": int(x), "y": int(y), "w": int(w), "h": int(h),
                    "area": float(area),
                    "score": float(roi_scores.mean()),
                    "score_max": float(roi_scores.max()),
                    "level": level_name,
                })

    # Deduplicate
    rois = []
    for roi in sorted(all_rois, key=lambda r: r["area"], reverse=True):
        rx, ry, rw, rh = roi["x"], roi["y"], roi["w"], roi["h"]
        contained = False
        for existing in rois:
            ex, ey, ew, eh = existing["x"], existing["y"], existing["w"], existing["h"]
            if rx >= ex and ry >= ey and rx + rw <= ex + ew and ry + rh <= ey + eh:
                if roi["score"] <= existing["score"] * 1.15:
                    contained = True
                    break
        if not contained:
            capped = min(roi["area"], 20000)
            roi["rank_key"] = roi["score"] * np.sqrt(capped)
            rois.append(roi)

    rois.sort(key=lambda r: r["rank_key"], reverse=True)

    return {
        "heatmap": fused,
        "gabor_diff": gabor_fused,
        "chi2_map": chi2_map,
        "gabor_scales": gabor_scales,
        "rois": rois,
        "thresholds": thresholds,
    }


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def draw_results(bad_bgr: np.ndarray, result: dict, output_path: str) -> np.ndarray:
    h, w = bad_bgr.shape[:2]
    heatmap = result["heatmap"]

    hm_vis = np.clip(heatmap, 0, np.percentile(heatmap, 99.9))
    hm_norm = ((hm_vis - hm_vis.min()) / (hm_vis.max() - hm_vis.min() + 1e-8) * 255).astype(np.uint8)
    hm_color = cv2.applyColorMap(hm_norm, cv2.COLORMAP_JET)
    hm_color = cv2.resize(hm_color, (w, h))
    overlay = cv2.addWeighted(bad_bgr, 0.35, hm_color, 0.65, 0)

    colors = [
        (0, 0, 255), (0, 100, 255), (0, 200, 220), (0, 255, 0),
        (255, 0, 180), (255, 200, 0), (180, 0, 255), (255, 100, 0),
        (0, 180, 180), (180, 180, 0),
    ]
    for i, roi in enumerate(result["rois"][:10]):
        x, y, rw, rh = roi["x"], roi["y"], roi["w"], roi["h"]
        color = colors[i % len(colors)]
        cv2.rectangle(overlay, (x, y), (x + rw, y + rh), color, 3)

        label = f"#{i + 1} s={roi['score']:.2f} {roi['w']}x{roi['h']}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(label, font, 0.5, 2)
        cv2.rectangle(overlay, (x, y - th - 6), (x + tw + 4, y), color, -1)
        cv2.putText(overlay, label, (x + 2, y - 3), font, 0.5, (255, 255, 255), 2)

    cv2.imwrite(output_path, overlay)
    return overlay


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="FOD detection — multi-reference statistical + Gabor frequency-domain"
    )
    parser.add_argument("--ref", required=True,
                        help="Reference image(s): glob pattern or single file")
    parser.add_argument("--test", required=True,
                        help="Test image to inspect for anomalies")
    parser.add_argument("--outdir", default=None,
                        help="Output directory (default: dir of --test)")
    parser.add_argument("--min-area", type=int, default=500,
                        help="Min ROI area in pixels")
    args = parser.parse_args()

    # Resolve reference paths
    ref_paths = sorted(glob.glob(args.ref, recursive=False))
    if not ref_paths:
        ref_paths = [args.ref]
    # Filter out the test image from references
    ref_paths = [p for p in ref_paths if Path(p).resolve() != Path(args.test).resolve()]

    if not ref_paths:
        print(f"ERROR: No reference images found matching: {args.ref}")
        return

    print(f"References: {len(ref_paths)} image(s)")
    if len(ref_paths) <= 3:
        for p in ref_paths:
            print(f"  {p}")

    # Load test image
    test_img = cv2.imread(args.test)
    if test_img is None:
        print(f"ERROR: Cannot read --test: {args.test}")
        return
    print(f"Test: {test_img.shape[1]}x{test_img.shape[0]}  ({args.test})")

    # Build reference model (for multi-reference mode)
    ref_model = None
    good_img = None

    if len(ref_paths) >= 3:
        # Multi-reference mode
        ref_model = build_reference_model(ref_paths, target_size=test_img.shape[:2])
        # Use the mean as the "good" image for Gabor comparison
        good_img = cv2.cvtColor(
            ref_model["mean"].astype(np.uint8), cv2.COLOR_GRAY2BGR,
        )
    elif len(ref_paths) == 1:
        # Single-reference mode
        good_img = cv2.imread(ref_paths[0])
        if good_img is None:
            print(f"ERROR: Cannot read reference: {ref_paths[0]}")
            return
    else:
        print("ERROR: Need at least 1 reference image")
        return

    # Align sizes
    min_h = min(good_img.shape[0], test_img.shape[0])
    min_w = min(good_img.shape[1], test_img.shape[1])
    good_img = good_img[:min_h, :min_w]
    test_img = test_img[:min_h, :min_w]

    outdir = Path(args.outdir) if args.outdir else Path(args.test).parent
    outdir.mkdir(parents=True, exist_ok=True)

    result = detect_fod(good_img, test_img, ref_model=ref_model, min_area=args.min_area)

    print(f"\n{'=' * 55}")
    print(f"RESULTS  —  {len(result['rois'])} ROIs detected")
    print(f"{'=' * 55}")

    for i, roi in enumerate(result["rois"][:15]):
        print(f"  #{i + 1:2d}: ({roi['x']:4d},{roi['y']:4d}) {roi['w']:3d}x{roi['h']:3d}"
              f"  score={roi['score']:.3f}  max={roi['score_max']:.3f}"
              f"  area={roi['area']:6.0f}  [{roi['level']}]")

    if result["rois"]:
        top = result["rois"][0]
        print(f"\n  >>> Top anomaly: ({top['x']},{top['y']}) {top['w']}x{top['h']}"
              f"  score={top['score']:.3f}")

    # Save
    bad_bgr = test_img
    for name, data in [
        ("fod_heatmap", result["heatmap"]),
        ("fod_gabor", result["gabor_diff"]),
    ]:
        vis = np.clip(data, 0, np.percentile(data, 99.9))
        norm = ((vis - vis.min()) / (vis.max() - vis.min() + 1e-8) * 255).astype(np.uint8)
        cv2.imwrite(str(outdir / f"{name}.png"), cv2.applyColorMap(norm, cv2.COLORMAP_JET))

    if result["chi2_map"] is not None:
        vis = np.clip(result["chi2_map"], 0, np.percentile(result["chi2_map"], 99.9))
        norm = ((vis - vis.min()) / (vis.max() - vis.min() + 1e-8) * 255).astype(np.uint8)
        cv2.imwrite(str(outdir / "fod_chi2.png"), cv2.applyColorMap(norm, cv2.COLORMAP_JET))

    draw_results(bad_bgr, result, str(outdir / "fod_result.jpg"))
    result_img = cv2.imread(str(outdir / "fod_result.jpg"))
    comparison = np.hstack([good_img, result_img])
    cv2.imwrite(str(outdir / "fod_comparison.jpg"), comparison)

    print(f"\nOutputs saved to: {outdir}/")
    print(f"  fod_heatmap.png    — fused anomaly heatmap")
    print(f"  fod_gabor.png      — Gabor emergence component")
    if result["chi2_map"] is not None:
        print(f"  fod_chi2.png       — multi-reference chi-squared component")
    print(f"  fod_result.jpg     — annotated result")
    print(f"  fod_comparison.jpg — side-by-side")
    print("\nDone.")


if __name__ == "__main__":
    main()
