# UVSS FOD Detection System

Under Vehicle Scanning System — Foreign Object Debris detection using DINOv3 vision transformers to compare vehicle underbody images and flag anomalies.

## How It Works

The system captures high-resolution (8192×4096) line-scan images of vehicle underbodies as they drive over an inspection camera. It compares a **test image** against a **bank of normal images** or a **single reference image** to detect anomalies: foreign objects, fluid leaks, loose parts, or structural damage.

### Detection Methods

| Script | Method | Model | Training | Best For |
|--------|--------|-------|----------|----------|
| `run_dinov3.py` | Memory bank / L2 compare | DINOv3 ViT-B (86M) | None or multi-image bank | Primary system — universal + per-vehicle |
| `run_dinov2.py` | PCA reconstruction error | DINOv2-small (22M) | Per-vehicle PCA | Legacy, known vehicles |
| `dinov2_onnx.py` | L2 patch distance | DINOv2-small ONNX | None | Fast checks (~0.9s) |

### Modes (run_dinov3.py)

```
┌──────────────────────────────────────────────────────────────────┐
│  compare  —  1:1 direct comparison (good vs bad)                 │
│              No training. Best when you have a reference image    │
│              of the same vehicle.  ~0.5s                          │
├──────────────────────────────────────────────────────────────────┤
│  train    —  Build a memory bank + FAISS index from normal images │
│              Runs once. Saved to .npz + .faiss.  ~4s for 6 imgs  │
├──────────────────────────────────────────────────────────────────┤
│  test     —  Detect anomalies against a trained bank             │
│              No reference needed — works on ANY vehicle.          │
│              ~0.5s per image regardless of bank size (FAISS)      │
└──────────────────────────────────────────────────────────────────┘
```

### Processing Pipeline

```
Input Images (8192×4096)
    │
    ├─ Downscale to 2048×1024 (configurable)
    │
    ├─ DINOv3 ViT-B/16 extracts 14×14×768 patch features (224² input)
    │     (each grid cell covers ~146×73 original pixels)
    │
    ├─ PCA compression: 768d → 128d
    │
    ├─ [compare mode] L2 distance between good/bad features
    │  [test mode]    FAISS nearest-neighbor lookup against bank
    │
    ├─ Resize heatmap → threshold → morphology → ROI extraction
    │
    ├─ ROI extraction with severity classification (1=Critical → 5=Marginal)
    │
    └─ Output: rois.json (always) + images (optional, --no-images to skip)
```

### Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| **14×14 grid** (not 28×28) | 0.5s vs 1.5s inference, no loss in FOD detection |
| **PCA 768→128** | Compresses bank 6×, negligible accuracy loss |
| **FAISS index** | Constant-time lookup regardless of bank size (1K–1M images) |
| **FP16** | 2× less VRAM, faster on GPU |
| **Fully offline** | No internet, no HF, no torch.hub after setup |

## Directory Structure

```
myuvss/
├── run_dinov3.py                # Main detection script (DINOv3)
├── run_dinov2.py                # DINOv2 detection (HuggingFace)
├── dinov2_onnx.py               # Fast ONNX inference path
├── linescan_detector.py         # Core tiling library
├── run_fod_detection.py         # Classical CV pipeline (Gabor filters)
├── dinov3/                      # DINOv3 model architecture (local, 2.4 MB)
├── models/
│   ├── dinov3_vitb16.pth        # Pretrained weights (327 MB)
│   ├── dinov3_bank.npz          # Trained memory bank
│   └── dinov3_bank.faiss        # FAISS index for fast lookup
├── image/
│   ├── Good/                    # Reference (normal) underbody images
│   └── Bad/                     # Test images with potential anomalies
├── DESIGN.md                    # Full system design documentation
├── README.md
└── requirements.txt
```

## Requirements

- **Python** 3.10+
- **GPU** with CUDA 12.x (RTX 3060 or better recommended)
- **VRAM** ~2 GB (FP16 mode)

### Python Packages

```
torch>=2.0.0
torchvision>=0.15.0
opencv-python>=4.8.0
numpy>=1.24.0
Pillow>=10.0.0
scikit-learn>=1.3.0
scipy>=1.10.0
faiss-cpu>=1.7.0            # Fast nearest-neighbor search
```

## Deployment

### 1. Prerequisites

```bash
# Install PyTorch with CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install other dependencies
pip install opencv-python numpy Pillow scikit-learn scipy faiss-cpu
```

### 2. Model Setup (Fully Offline)

The system runs completely offline — no internet required after initial setup.

```bash
# Clone/copy the project
cp -r myuvss/ /deploy/path/

# Verify model files exist
ls models/dinov3_vitb16.pth    # 327 MB weights file
ls dinov3/                     # 2.4 MB model architecture

# Test loading
python -c "from run_dinov3 import get_model; get_model()"
# Expected: "Model ready (2.0s)"
```

> **Note:** No `transformers`, no `huggingface_hub`, no `torch.hub` required at runtime.
> The `dinov3/` directory is a local copy of Meta's DINOv3 repository. Weights are
> loaded from `models/dinov3_vitb16.pth` only — there is no network fallback.

### 3. Prepare Images

```bash
image/Good/UVSS1.jpg    # Clean vehicle A
image/Good/UVSS2.jpg    # Clean vehicle B
...
image/Bad/UVSS1.jpg     # Test images to inspect
```

### 4. Quick Start

```bash
# One-time: train universal bank from all good images
python run_dinov3.py train \
    --good "image/Good/UVSS1.jpg" "image/Good/UVSS2.jpg" ... \
    --output models/universal_bank.npz

# Daily use: test any vehicle against the bank
python run_dinov3.py test \
    --bank models/universal_bank.npz \
    --bad "today/VEHICLE_ABC.jpg" \
    --outdir results/

# Or: compare against a specific reference (higher sensitivity)
python run_dinov3.py compare \
    --good "image/Good/UVSS2.jpg" \
    --bad "today/VEHICLE_ABC.jpg" \
    --outdir results/
```

### 5. CLI Reference

```bash
# === compare — 1:1 reference comparison ===
python run_dinov3.py compare \
    --good <reference.jpg> \          # Normal image of same vehicle
    --bad <test.jpg> \                # Image to inspect
    [--tiled] \                       # Enable tiling for small FOD
    [--sensitivity 2.0] \             # Lower = more detections (default: 2.0)
    [--downscale 2048 1024] \         # Processing resolution
    [--min-area 500] \                # Minimum ROI size (pixels)
    [--max-area 500000] \             # Maximum ROI size (pixels)
    [--min-score 0.0] \               # Minimum ROI mean score
    [--no-images] \                    # Skip image output, JSON only
    [--outdir results/]

# === train — build universal normal bank ===
python run_dinov3.py train \
    --good <img1.jpg> <img2.jpg> ... \  # Image paths or glob patterns
    --output models/bank.npz \          # Output bank file
    [--pca-dim 128] \                   # PCA compression (default: 128)
    [--downscale 2048 1024]             # Training resolution

    # Produces: models/bank.npz + models/bank.faiss

# === test — detect against trained bank ===
python run_dinov3.py test \
    --bank models/bank.npz \          # Trained bank from 'train'
    --bad <test.jpg> \                # Image to inspect
    [--tiled] \                       # Enable tiling for small FOD
    [--sensitivity 2.0] \             # Detection sensitivity
    [--min-area 500] \                # Minimum ROI size (pixels)
    [--max-area 500000] \             # Maximum ROI size (pixels)
    [--min-score 1.0] \               # Minimum ROI mean score
    [--no-images] \                    # Skip image output, JSON only
    [--outdir results/]
```

### 6. Algorithm Defaults

Every tunable parameter and where to change it.

#### Model Architecture
| Default | Location | Effect |
|---------|----------|--------|
| `INPUT_SIZE = 224` | `run_dinov3.py` L30 | Grid: 224÷16 = **14×14**. 448 = 28×28, 112 = 7×7 |
| `PATCH_SIZE = 16` | `run_dinov3.py` L31 | Fixed by DINOv3 ViT-B model |
| `FEATURE_DIM = 768` | `run_dinov3.py` L32 | Fixed by ViT-B embedding |
| `GRID_SIZE = 14` | `run_dinov3.py` L33 | Derived: `INPUT_SIZE // PATCH_SIZE` |

#### PCA Compression
| Default | CLI Flag | Effect |
|---------|----------|--------|
| `128` | `train --pca-dim` | Compress 768→128 dims. Lower = smaller bank + faster, less accurate |

#### Detection Thresholds
| Default | CLI Flag | Applies To | Effect |
|---------|----------|------------|--------|
| `2.0` | `--sensitivity` | compare + test | `threshold = mean + sensitivity × std`. Higher = fewer ROIs, fewer false positives |
| `500` | `--min-area` | compare + test | Min ROI pixels. Filters noise speckles |
| `500000` | `--max-area` | compare + test | Max ROI pixels. Filters oversized blobs (set `0` to disable) |
| `1.0` | `--min-score` | **test only** | Min ROI mean score. Filters PCA reconstruction noise |
| `0.0` | `--min-score` | **compare only** | Not filtered by default in compare mode |

#### Image Preprocessing
| Default | CLI Flag | Effect |
|---------|----------|--------|
| `2048×1024` | `--downscale W H` | Input resize before DINOv3. Use `0 0` for full resolution |

#### Tiling
| Default | CLI Flag | Effect |
|---------|----------|--------|
| `disabled` | `--tiled` | Enable sliding-window mode for small FOD detection |
| `448` | `--tile-size` | Tile window size in pixels |
| `448` | `--stride` | Step between tiles. Lower = more tiles, better coverage, slower |

#### FAISS Nearest-Neighbor Index
| Default | Location | Effect |
|---------|----------|--------|
| `5000` patches | `_build_faiss_index()` L~465 | Switch from exact FlatL2 to approximate IVF |
| `nprobe = 8` | `_build_faiss_index()` L~470 | IVF clusters searched. Higher = more accurate, slower |

#### Morphological Operations
| Default | Location | Effect |
|---------|----------|--------|
| `5×5` open kernel | `cmd_test()` L~520 | Removes noise speckles before contour finding |
| `15×15` close kernel | `cmd_test()` L~520 | Merges nearby anomaly regions into contiguous ROIs |
| Kernels auto-scale | `kscale = max(1, dw // 2048)` | Smaller at low resolutions, larger at high resolutions |

### 7. Production Integration

```python
from run_dinov3 import get_model, get_features
from run_dinov3 import _load_faiss_index, _search_faiss
from PIL import Image
import cv2, numpy as np
from sklearn.decomposition import PCA

# One-time startup
model = get_model()                                            # 2.0s
data = np.load("models/universal_bank.npz")                    # <0.1s
bank = data["bank"]
pca = PCA(n_components=int(data["pca_dim"]))
pca.components_ = data["pca_components"]
pca.mean_ = data["pca_mean"]
pca.explained_variance_ = data["pca_explained_variance"]
faiss_idx = _load_faiss_index("models/universal_bank.npz")    # <0.01s

# Per-vehicle inspection
def inspect_vehicle(image_path: str) -> dict:
    img = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (2048, 1024))

    feat = get_features(Image.fromarray(img))                  # 0.3s
    query = pca.transform(feat.reshape(-1, 768)).astype(np.float32)
    dists = _search_faiss(query, bank, faiss_idx)             # 0.01s
    heatmap = cv2.resize(dists.reshape(14, 14), (2048, 1024),
                         interpolation=cv2.INTER_LINEAR)

    threshold = heatmap.mean() + 2.0 * heatmap.std()
    anomalies = (heatmap > threshold).sum() > 0
    return {"heatmap": heatmap, "has_anomaly": anomalies,
            "max_score": float(heatmap.max())}
```

### 8. Bank Size Scaling (FAISS)

The two-stage FAISS lookup keeps inference **~0.5s regardless of bank size**:

| Images | Patches | Method | Search Time | Total Time |
|--------|---------|--------|-------------|------------|
| 6 | 1,176 | FAISS FlatL2 (exact) | 0.005s | **0.5s** |
| 50 | 9,800 | FAISS FlatL2 (exact) | 0.02s | **0.5s** |
| 100 | 19,600 | FAISS IVF | 0.01s | **0.5s** |
| 1,000 | 196,000 | FAISS IVF | 0.01s | **0.5s** |
| 10,000 | 1,960,000 | FAISS IVF | 0.02s | **0.5s** |

> **Auto-selection:** Banks with <5,000 patches use exact FlatL2 (100% recall).
> Larger banks use IVF with nprobe=8 (~98-99% recall, constant-time).

### 9. Performance Tuning

| Scenario | Recommendation |
|----------|---------------|
| Known vehicle, highest accuracy | `compare --good <ref> --bad <test>` |
| Unknown vehicle, quick screening | `test --bank universal_bank.npz --bad <test>` |
| Fastest possible check | `compare --downscale 1024 512` (~0.3s) |
| JSON-only output | `--no-images` (skips all image saving) |
| ROI color by severity | Green=Low, Yellow=Medium, Orange=High, Red=Critical |
| Small FOD / debris | `compare --tiled --stride 224` |
| Reduce false positives | `--sensitivity 3.0 --min-score 5.0` |
| Catch everything | `--sensitivity 1.0 --min-score 0.0 --max-area 0` |
| Large bank (>1000 images) | FAISS handles it automatically |

### 10. Output Files

Each run produces (images optional with `--no-images`):

```
results/
├── rois.json                # Structured ROI report (always saved)
├── dinov3_result.jpg        # Original image + severity-colored ROI boxes
├── dinov3_heatmap.png       # Color anomaly heatmap overlay
├── dinov3_heatmap_gray.png  # Grayscale anomaly score map
└── dinov3_mask.png          # Binary thresholded mask
```

#### ROI JSON Structure

```json
{
  "image": "/path/to/test.jpg",
  "mode": "test",
  "inference_time_s": 0.538,
  "heatmap_stats": {"mean": 5.57, "std": 1.29, "min": 3.60, "max": 10.84},
  "total_rois": 6,
  "severity_counts": {"medium": 1, "low": 5},
  "rois": [
    {
      "level": 3,
      "severity": "medium",
      "x": 5712, "y": 3816,
      "width": 1528, "height": 280,
      "area_px": 363800,
      "score_mean": 8.99,
      "score_max": 10.14
    }
  ]
}
```

#### Severity Levels (z-score based)

| Level | Label | Z-Score | ROI Color | Meaning |
|-------|-------|---------|-----------|---------|
| 1 | Critical | z ≥ 5.0 | 🔴 Red | Extremely rare, near-certain anomaly |
| 2 | High | z ≥ 4.0 | 🟠 Orange | Strong anomaly signal |
| 3 | Medium | z ≥ 3.0 | 🟡 Yellow | Clear anomaly |
| 4 | Low | z ≥ 2.0 | 🟢 Green | Above detection threshold |
| 5 | Marginal | z < 2.0 | ⚪ White | Below threshold (with min_score) |

z = (roi_score − heatmap_mean) / heatmap_std. ROI boxes on `dinov3_result.jpg` are color-coded by severity.

## Benchmarks (14×14 grid, RTX 3060)

Hardware: RTX 3060, input 8192×4096 → downscale 2048×1024. 14×14 grid (224² input).

| Mode | Model Load | Inference | Total | ROIs (typical) |
|------|-----------|-----------|-------|----------------|
| `compare` | 2.0s | 0.5s | **2.5s** | 5–10 |
| `compare --tiled` | 2.0s | 1.5s | **3.5s** | 15–25 |
| `test` (6-img bank) | 2.0s | 0.5s | **2.5s** | 5–15 |
| `test` (any size bank) | 2.0s | 0.5s | **2.5s** | 5–15 |
| `train` (6 images) | — | — | **~4s** | — |

## Detection Results (6-image universal bank)

```
GOOD IMAGES (all 0 ROIs)         BAD IMAGES (all flagged)
────────────────────              ──────────────────
UVSS1   0 ROIs  ✅                UVSS1   7 ROIs
UVSS2   0 ROIs  ✅                UVSS2   6 ROIs
UVSS3   0 ROIs  ✅                UVSS3   7 ROIs
UVSS4   0 ROIs  ✅                UVSS4   6 ROIs
UVSS7   0 ROIs  ✅                UVSS5  12 ROIs
UVSS10  0 ROIs  ✅                UVSS6   8 ROIs
                                 UVSS7  12 ROIs
100% separation                   UVSS8   7 ROIs
                                 UVSS9  10 ROIs
                                 UVSS10  4 ROIs
```

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│  DINOv3 Detection (run_dinov3.py)                            │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  compare:  query ──→ [DINOv3 14²] ──→ L2(ref, query) ──→ HM │
│                                                              │
│  train:    imgs ──→ [DINOv3 14²] ──→ PCA(768→128)           │
│                       └──→ FAISS index ──→ bank.npz + .faiss │
│                                                              │
│  test:     query ──→ [DINOv3 14²] ──→ PCA ──→ FAISS ──→ HM  │
│                                    (128d)    lookup           │
├──────────────────────────────────────────────────────────────┤
│  DINOv2 (run_dinov2.py)                                      │
│  • PCA SubspaceAD • L2 compare • ONNX export                 │
├──────────────────────────────────────────────────────────────┤
│  Classical CV (run_fod_detection.py)                          │
│  • Gabor filter bank • Chi-squared • Darkness × texture      │
└──────────────────────────────────────────────────────────────┘
```
