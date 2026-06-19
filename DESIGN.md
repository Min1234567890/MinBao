# UVSS FOD Detection System — Design Methodology & Documentation

## 1. System Overview

The Under Vehicle Scanning System (UVSS) Foreign Object Debris (FOD) detection pipeline compares a test image of a vehicle underbody against one or more reference images of the same vehicle type to detect anomalies. The system supports:

- **Line-scan strip images** (high aspect ratio, e.g., 1024×4753) via overlapping tiling
- **Square images** (e.g., 1024×1024) processed directly or tiled at lower resolution
- **CPU and GPU** execution with automatic device detection

Three detection strategies are provided, trading off between accuracy, speed, and training requirements.

---

## 2. Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      Source Files                                │
├───────────────────┬─────────────────┬─────────────────────────────┤
│linescan_detector.py│ run_dinov2.py   │ run_fod_detection.py       │
│ (Core library)    │ (DINOv2 CLI)    │ (Classical CV CLI)          │
├───────────────────┼─────────────────┼─────────────────────────────┤
│ • tile_image()    │ train           │ • Gabor filter bank         │
│ • stitch_heatmap()│ test            │ • Multi-reference chi²      │
│ • SubspaceAD      │ compare         │ • Darkness × texture ratio  │
│ • LineScanDetector│                 │ • Statistical z-score       │
│ • EfficientADDet. │                 │                             │
└───────────────────┴─────────────────┴─────────────────────────────┘
```

### 2.1 `linescan_detector.py` — Core Library

**Tiling infrastructure:**
- `tile_image(image, tile_size, stride)` — Generator yielding overlapping square tiles from an image of any dimensions. Edge tiles are zero-padded to maintain uniform size.
- `stitch_heatmap(tiles, positions, image_shape, ...)` — Merges per-tile anomaly score maps back into a full-resolution heatmap using additive blending with overlap normalization.

**SubspaceAD** — DINOv2-based anomaly detector:
- Lazy-loads the DINOv2-registers-small vision transformer (~22M parameters) from HuggingFace
- Configurable input resolution (default 224×224, patch size 14 → 256 patches per tile)
- Extracts 384-dimensional patch features from the last hidden state (tokens [5:], skipping CLS + 4 register tokens)
- `fit(paths)` — Builds a PCA subspace from normal-image patch features, retaining components explaining `pca_ev` (default 95%) of variance
- `predict(path)` — Computes PCA reconstruction error ‖x − PCA⁻¹(PCA(x))‖₂ per patch, reshapes to 2D heatmap, resizes to original image resolution

**LineScanDetector** — Tiling wrapper:
- Tiles large images, saves each tile as a temporary PNG, calls `backend.predict()`, stitches heatmaps
- Uses `tempfile.gettempdir()` for platform-independent temp storage

**EfficientADDetector** — anomalib-based alternative backend (requires anomalib package):
- Wraps EfficientAd model with OpenVINO acceleration support

### 2.2 `run_dinov2.py` — DINOv2 CLI

Three commands:

| Command | Training | Use Case |
|---------|----------|----------|
| `train` | PCA on normal images | Build vehicle-specific model |
| `test` | Uses saved model | Detect FOD on new image |
| `compare` | **None** | Instant one-off comparison |

**`train`** — Supports two modes:
- *Standard*: Each full image → DINOv2 features → one PCA fit
- *Tiled*: Each image tiled → features extracted per tile → PCA fit on all tile features combined. Essential for line-scan strips where global resize would destroy detail.

**`test`** — Loads saved `.npz` model, reconstructs PCA, runs tiled or single-image inference, thresholds heatmap at `mean + sensitivity × std`, extracts connected components as ROIs.

**`compare`** — Zero-training: extracts DINOv2 features from good and bad images tile-by-tile, computes per-patch L2 distance, stitches heatmap. No PCA, no saved state. ~1.5–3s per image.

### 2.3 `run_fod_detection.py` — Classical CV Pipeline

Three detection strategies evolved during development:

1. **Gabor filter bank emergence** (current default) — 18 Gabor filters (3 scales × 6 orientations) per image. Compares normalized L2 distance between good/bad response vectors. Captures oriented texture differences in frequency domain.

2. **Multi-reference chi-squared** — When ≥3 reference images available, builds per-pixel local-mean and local-std models. Flags pixels where both intensity and texture deviate significantly (χ² with 2 df).

3. **Darkness × texture ratio** — Earliest successful approach. Computes local texture ratio `bad_std / good_std` weighted by darkness of the good image. Targets FOD appearing as bright texture on dark background.

---

## 3. Mathematical Foundations

### 3.1 DINOv2 SubspaceAD (PCA Reconstruction Error)

Given a set of normal patch features X ∈ ℝ^(N×D) (N patches, D=384 dimensions):

1. Center: X̃ = X − μ where μ = mean(X)
2. PCA: X̃ ≈ Z · Wᵀ where W ∈ ℝ^(D×k) are the top-k components
3. For a test patch feature x:
   - Project: z = Wᵀ(x − μ)
   - Reconstruct: x̂ = Wz + μ
   - Anomaly score: s = ‖x − x̂‖₂

High reconstruction error → the patch cannot be expressed as a combination of normal patch patterns → anomaly.

### 3.2 Gabor Filter Emergence

Gabor filter at wavelength λ and orientation θ:
```
G(x,y) = exp(−(x'² + γ²y'²)/(2σ²)) · cos(2πx'/λ)
where x' = x·cos(θ) + y·sin(θ), y' = −x·sin(θ) + y·cos(θ)
```

For each scale s ∈ {6, 12, 24} and 6 orientations:
- Response magnitude: R(x,y) = |I ∗ G(x,y)|
- Response vector per pixel: v = [R₁, R₂, ..., R₁₈]
- Emergence score: max(‖v_bad‖ − ‖v_good‖, 0) / (‖v_good‖ + ε)

### 3.3 Multi-Reference Chi-Squared

For each pixel at patch size p, with N reference images:
- Expected local mean: μ_ref = mean of reference local means
- Expected local std: σ_ref = mean of reference local stds
- z_mean = |test_mean − μ_ref| / std(μ_ref)
- z_std = max(test_std − σ_ref, 0) / std(σ_ref)
- χ² = z_mean² + z_std²

---

## 4. Detection Performance Summary

| Dataset | Image Size | FOD Size | Best Method | IoU | Time |
|---------|-----------|----------|-------------|-----|------|
| compare/ | 1024×4753 | 150×223 | DINOv2 PCA (224) | 0.65 | 5.4s |
| compare1/ | 1600×800 | — | DINOv2 zero-train | — | 1.9s |
| bad/ | 1024×1024 | 29×133 | DINOv2 PCA (224) | 0.44 | 1.8s |
| uvss/ | 4096×8192 | — | DINOv2 PCA (224) | — | 29s |
| uvss/512 | 512×512 | — | DINOv2 PCA (224) | — | 0.8s |

### Resolution Trade-offs

| Resolution | Patches/tile | Time/tile | Detection Quality |
|-----------|-------------|-----------|-------------------|
| 224×224 | 256 (16×16) | 19ms GPU | Best for coarse anomalies |
| 336×336 | 576 (24×24) | ~25ms | Worse (over-segments) |
| 512×512 | 1296 (36×36) | ~30ms | Marginal improvement |
| 672×672 | 2304 (48×48) | ~42ms | No benefit over 224 |

**Finding**: 224×224 is optimal — coarser patches capture structural context better than fine-grained patches for UVSS FOD.

### GPU vs CPU (RTX 3060, DINOv2-small)

| | CPU (18-core) | GPU (RTX 3060) | Speedup |
|---|---|---|---|
| Per tile | 43ms | 19ms | 2.3× |
| 1600×800 (32 tiles) | 3.2s | 1.9s | 1.7× |
| 4096×8192 (325 tiles) | ~30s | ~13s | 2.3× |

---

## 5. Recommended Production Workflow

### 5.1 Train-Once-Per-Vehicle Strategy

```
┌─────────────────────────────────────────────────────────────────┐
│                    VEHICLE ENROLLMENT                             │
│                                                                   │
│  Vehicle first seen ──► Capture N normal images (≥3)              │
│                     ──► Train PCA model: vehicle_ABC123.npz       │
│                     ──► Store in vehicle database                  │
│                                                                   │
│  Vehicle returns    ──► Look up model: vehicle_ABC123.npz         │
│                     ──► Capture test image                        │
│                     ──► Run: test --model vehicle_ABC123.npz      │
│                     ──► Anomalies → flag for inspection            │
│                                                                   │
│  Unknown vehicle    ──► Run: compare --good <any_normal> --bad <> │
│                     ──► Instant zero-training result              │
│                     ──► If flagged, enroll for next time           │
└─────────────────────────────────────────────────────────────────┘
```

### 5.2 Implementation Pseudocode

```python
def process_vehicle(vehicle_id, test_image):
    model_path = f"models/{vehicle_id}.npz"

    if os.path.exists(model_path):
        # Known vehicle — use trained PCA model
        result = test_mode(model_path, test_image)
        confidence = "high"
    else:
        # Unknown vehicle — use zero-training comparison
        # Find closest normal image by timestamp or plate match
        reference = find_best_reference(vehicle_id)
        result = compare_mode(reference, test_image)
        confidence = "medium"

        # Auto-enroll if result is clean (no anomalies)
        if result.rois == 0:
            enroll_vehicle(vehicle_id, [test_image])

    return result
```

### 5.3 Database Schema

```
vehicles:
  id, plate_number, vehicle_type, first_seen, last_seen

reference_images:
  id, vehicle_id, image_path, capture_time, quality_score

models:
  id, vehicle_id, model_path, n_references, pca_components,
  explained_variance, image_resolution, created_at

detection_results:
  id, vehicle_id, test_image, model_used, mode (trained/zero),
  rois_found, max_score, processing_time, created_at
```

---

## 6. Recommendations for Future Enhancement

### 6.1 High Priority

**A. Multi-image enrollment requirement**
Current single-reference training produces narrow PCA subspaces. Require ≥5 normal images per vehicle for robust statistical modeling. The chi-squared multi-reference approach demonstrated this benefit (FOD detectability improved from below-p50 to above-p90 when going from 1→42 references).

**B. Image registration pre-processing**
UVSS images of the same vehicle can have slight positional shifts. Sub-pixel registration (phase correlation or ORB feature matching) before comparison would reduce false positives from misalignment.

**C. Anomaly classification**
Current system only localizes anomalies. Add a classifier (lightweight CNN or feature-based SVM) to distinguish FOD types (debris, fluid leak, structural damage, loose part) for operator triage.

### 6.2 Medium Priority

**D. Online PCA updates**
When a vehicle returns and the test is clean, update the PCA model incrementally without full retraining. Use incremental PCA (`sklearn.decomposition.IncrementalPCA`) to add new normal patches to the subspace.

**E. Multi-scale anomaly fusion**
Combine DINOv2 (semantic structure) with Gabor filters (texture) and raw pixel statistics (intensity) in a learned weighted fusion, rather than fixed weights. A small learned combiner (e.g., logistic regression on per-ROI feature vectors) could improve detection.

**F. Temporal anomaly tracking**
For vehicles that visit repeatedly, track anomaly scores over time. A gradual increase in reconstruction error could indicate deteriorating components (predictive maintenance), while a sudden spike indicates FOD.

### 6.3 Low Priority

**G. Larger DINOv2 models**
The current `dinov2-with-registers-small` (22M params) is lightweight. Switching to `dinov2-with-registers-base` (86M) or `large` (304M) could improve detection of subtle anomalies, at the cost of 3–10× slower inference. GPU strongly recommended for larger models.

**H. EfficientAD integration**
The `EfficientADDetector` class is already scaffolded in `linescan_detector.py`. EfficientAD is specifically designed for industrial anomaly detection and may outperform SubspaceAD for certain FOD types. Requires anomalib package and a trained checkpoint.

**I. Active learning loop**
When an operator confirms or rejects a detection, feed that label back to improve the model. Confirmed FOD patches can be added to a supervised classifier; rejected false positives can be added to the PCA normal subspace.

---

## 7. CLI Quick Reference

```bash
# Train PCA model (once per vehicle)
python run_dinov2.py train \
    --normal "vehicle_42/normal/*.jpg" \
    --output models/vehicle_42.npz \
    --image-res 224 --tiled --tile-size 448 --stride 224

# Test with trained model
python run_dinov2.py test \
    --model models/vehicle_42.npz \
    --image vehicle_42/today.jpg \
    --outdir results/ --tiled --tile-size 448 --stride 224 \
    --sensitivity 3.0 --min-area 500

# Zero-training quick check (unknown vehicle)
python run_dinov2.py compare \
    --good reference.jpg --bad test.jpg \
    --tiled --tile-size 448 --stride 224 --sensitivity 2.5

# Classical CV pipeline (for comparison)
python run_fod_detection.py \
    --ref "vehicle_42/normal/*.jpg" --test vehicle_42/today.jpg
```

---

## 8. Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| torch | 2.11+cu128 | DINOv2 backbone, GPU acceleration |
| transformers | 5.9+ | HuggingFace model loading |
| opencv-python | 4.x | Image I/O, tiling, morphological ops |
| numpy | 2.x | Numerical computation |
| scikit-learn | 1.x | PCA decomposition |
| Pillow | 12.x | Image format handling |
| torchvision | 0.26+ | Transforms (EfficientADDetector) |

---

## 9. File Manifest

| File | Lines | Purpose |
|------|-------|---------|
| `linescan_detector.py` | 416 | Core library: tiling, SubspaceAD, LineScanDetector, EfficientADDetector |
| `run_dinov2.py` | 506 | DINOv2 CLI: train, test, compare commands |
| `run_fod_detection.py` | ~300 | Classical CV pipeline: Gabor, chi², multi-reference |
| `test_linescan_detector.py` | ~170 | Unit tests for tiling/stitching functions |
