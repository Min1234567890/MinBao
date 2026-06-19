"""
Line Scan Camera Anomaly Detection — EfficientAD + SubspaceAD
Supports tiling for high-resolution strip images from line scan cameras.
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path
from typing import Iterator, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.decomposition import PCA
from torchvision import transforms


# ---------------------------------------------------------------------------
# Common: tile high-res line scan images
# ---------------------------------------------------------------------------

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
                # Pad incomplete edge tile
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


# ---------------------------------------------------------------------------
# Backend 1 — SubspaceAD (zero-training, few-shot)
# ---------------------------------------------------------------------------

class SubspaceAD:
    """
    Zero-training anomaly detection via PCA on DINOv2 patch features.

    Based on: Lendering et al., CVPR 2026
    https://github.com/CLendering/SubspaceAD
    """

    def __init__(
        self,
        model_name: str = "facebook/dinov2-with-registers-small",
        image_res: int = 672,
        pca_ev: float = 0.95,
        device: str | None = None,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.image_res = image_res
        self.pca_ev = pca_ev
        self.model_name = model_name
        self._pca: PCA | None = None
        self._feature_mean: np.ndarray | None = None
        self._backbone = None
        self._patch_h = self._patch_w = self._feature_dim = None

    # --- helpers -----------------------------------------------------------

    @property
    def backbone(self):
        if self._backbone is None:
            from transformers import AutoImageProcessor, AutoModel

            size = {"height": self.image_res, "width": self.image_res}
            self._processor = AutoImageProcessor.from_pretrained(
                self.model_name, size=size, crop_size=size,
            )
            self._backbone = AutoModel.from_pretrained(self.model_name).to(self.device).eval()
        return self._backbone

    @property
    def processor(self):
        if not hasattr(self, "_processor"):
            from transformers import AutoImageProcessor

            size = {"height": self.image_res, "width": self.image_res}
            self._processor = AutoImageProcessor.from_pretrained(
                self.model_name, size=size, crop_size=size,
            )
        return self._processor

    def _extract_patch_features(self, image: Image.Image) -> np.ndarray:
        """Return (N_patches, D) features from a single image."""
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.backbone(**inputs, output_hidden_states=True)
            # Use last hidden state, skip CLS + register tokens
            tokens = outputs.last_hidden_state  # (1, N, D)
            # DINOv2-reg: 4 register tokens then CLS then patches
            patch_tokens = tokens[:, 5:, :].squeeze(0)  # skip reg+CLS
        return patch_tokens.cpu().numpy()

    # --- fit on normal images ----------------------------------------------

    def fit(self, normal_image_paths: list[str]) -> None:
        """Build PCA subspace from normal (defect-free) images."""
        all_features = []
        for p in normal_image_paths:
            img = Image.open(p).convert("RGB")
            feats = self._extract_patch_features(img)
            all_features.append(feats)

        X = np.concatenate(all_features, axis=0)  # (total_patches, D)
        self._feature_mean = X.mean(axis=0)
        X_centered = X - self._feature_mean

        self._pca = PCA(n_components=self.pca_ev, svd_solver="full")
        self._pca.fit(X_centered)

        self._feature_dim = X.shape[1]
        n_patches = int(np.sqrt(all_features[0].shape[0]))
        self._patch_h = self._patch_w = n_patches

        print(
            f"[SubspaceAD] Fitted on {len(normal_image_paths)} images, "
            f"{X.shape[0]} patches, {self._pca.n_components_} PCA components "
            f"(explained variance={self._pca.explained_variance_ratio_.sum():.2%})"
        )

    # --- predict -----------------------------------------------------------

    def predict(self, image_path: str) -> dict:
        """Return anomaly_score (float) and heatmap (2D np.ndarray)."""
        img = Image.open(image_path).convert("RGB")
        feats = self._extract_patch_features(img)

        X_centered = feats - self._feature_mean
        projected = self._pca.transform(X_centered)
        reconstructed = self._pca.inverse_transform(projected)

        residuals = X_centered - reconstructed
        scores = np.linalg.norm(residuals, axis=1)

        # Reshape to 2D patch grid
        patch_side = int(np.sqrt(feats.shape[0]))
        if patch_side * patch_side != feats.shape[0]:
            raise RuntimeError(
                f"Non-square patch grid: {feats.shape[0]} patches; "
                f"image may not be square or resolution may not match model patch size"
            )
        heatmap = scores.reshape(patch_side, patch_side)
        # Resize to original image resolution
        heatmap_full = cv2.resize(
            heatmap, (img.width, img.height), interpolation=cv2.INTER_LINEAR
        )

        return {
            "anomaly_score": float(scores.max()),
            "mean_score": float(scores.mean()),
            "heatmap": heatmap_full,
        }


# ---------------------------------------------------------------------------
# Backend 2 — EfficientAD (via anomalib)
# ---------------------------------------------------------------------------

class EfficientADDetector:
    """
    Wrapper around anomalib's EfficientAd for single-image inference
    with optional OpenVINO acceleration.
    """

    def __init__(self, checkpoint_path: str, device: str = "auto"):
        self.checkpoint_path = checkpoint_path
        self.device = device
        self._model = None
        self._engine = None
        self._transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
        ])

    @property
    def model(self):
        if self._model is None:
            from anomalib.models import EfficientAd

            self._model = EfficientAd()
        return self._model

    @property
    def engine(self):
        if self._engine is None:
            from anomalib.engine import Engine

            self._engine = Engine(device=self.device)
        return self._engine

    def predict(self, image_path: str) -> dict:
        """Run inference on a single image tile."""
        from anomalib.data import PredictDataset

        dataset = PredictDataset(
            path=Path(image_path),
            image_size=(256, 256),
        )
        predictions = self.engine.predict(
            model=self.model,
            dataset=dataset,
            ckpt_path=self.checkpoint_path,
        )
        for pred in predictions:
            return {
                "anomaly_score": float(pred.pred_score),
                "pred_label": int(pred.pred_label),
                "heatmap": pred.anomaly_map.cpu().numpy().squeeze()
                if pred.anomaly_map is not None
                else None,
            }
        return {"anomaly_score": 0.0, "heatmap": None}


# ---------------------------------------------------------------------------
# High-res line scan pipeline
# ---------------------------------------------------------------------------

class LineScanDetector:
    """Tiling-based anomaly detection for high-res line scan camera images."""

    def __init__(
        self,
        backend: SubspaceAD | EfficientADDetector,
        tile_size: int = 256,
        stride: int = 200,
    ):
        self.backend = backend
        self.tile_size = tile_size
        self.stride = stride

    def predict_full_image(self, image_path: str) -> dict:
        """Tile the image, run backend on each tile, stitch heatmap."""
        t0 = time.perf_counter()

        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Cannot read {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]

        tile_scores = []
        tile_positions = []
        tile_count = 0

        for tile, x, y in tile_image(image, self.tile_size, self.stride):
            tile_path = str(Path(tempfile.gettempdir()) / f"_tile_{tile_count}.png")
            cv2.imwrite(tile_path, cv2.cvtColor(tile, cv2.COLOR_RGB2BGR))

            result = self.backend.predict(tile_path)
            Path(tile_path).unlink(missing_ok=True)

            th = min(self.tile_size, h - y)
            tw = min(self.tile_size, w - x)

            if result["heatmap"] is not None:
                hm = cv2.resize(
                    result["heatmap"], (tw, th), interpolation=cv2.INTER_LINEAR
                )
            else:
                hm = np.full((th, tw), result["anomaly_score"], dtype=np.float32)
            tile_scores.append(hm)
            tile_positions.append((x, y))
            tile_count += 1

        full_heatmap = stitch_heatmap(
            tile_scores, tile_positions, image.shape, self.tile_size, self.stride
        )

        elapsed = time.perf_counter() - t0
        return {
            "heatmap": full_heatmap,
            "max_score": float(full_heatmap.max()),
            "mean_score": float(full_heatmap.mean()),
            "tiles_processed": tile_count,
            "time_seconds": elapsed,
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Line scan camera anomaly detection — SubspaceAD & EfficientAD"
    )
    sub = parser.add_subparsers(dest="command")

    # ---- fit SubspaceAD ----
    fit_parser = sub.add_parser("fit-subspace", help="Fit SubspaceAD on normal images")
    fit_parser.add_argument("--normal-dir", required=True, help="Directory of normal images")
    fit_parser.add_argument("--output", default="subspacead_state.npz")
    fit_parser.add_argument("--image-res", type=int, default=672)
    fit_parser.add_argument("--pca-ev", type=float, default=0.95)

    # ---- predict ----
    pred_parser = sub.add_parser("predict", help="Run anomaly detection on an image")
    pred_parser.add_argument("--image", required=True)
    pred_parser.add_argument("--backend", choices=["subspacead", "efficientad"], required=True)
    pred_parser.add_argument("--state", help="SubspaceAD .npz or EfficientAD .ckpt")
    pred_parser.add_argument("--tile-size", type=int, default=256)
    pred_parser.add_argument("--stride", type=int, default=200)
    pred_parser.add_argument("--output-heatmap", help="Save heatmap to file")
    pred_parser.add_argument("--output-overlay", help="Save overlay to file")

    args = parser.parse_args()

    if args.command == "fit-subspace":
        normal_dir = Path(args.normal_dir)
        paths = sorted(str(p) for p in normal_dir.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})
        if not paths:
            print(f"No images found in {args.normal_dir}")
            return

        detector = SubspaceAD(image_res=args.image_res, pca_ev=args.pca_ev)
        detector.fit(paths)

        # Save PCA state
        np.savez(
            args.output,
            components=detector._pca.components_,
            mean=detector._pca.mean_,
            feature_mean=detector._feature_mean,
            explained_variance=detector._pca.explained_variance_,
        )
        print(f"SubspaceAD state saved to {args.output}")

    elif args.command == "predict":
        if args.backend == "subspacead":
            if not args.state:
                print("--state (xxx.npz) is required for subspacead")
                return
            data = np.load(args.state)
            ad = SubspaceAD()
            ad._pca = PCA(n_components=data["components"].shape[0])
            ad._pca.components_ = data["components"]
            ad._pca.mean_ = data["mean"]
            ad._pca.explained_variance_ = data.get("explained_variance_")
            ad._feature_mean = data["feature_mean"]
            # Trigger backbone load via property
            _ = ad.backbone
        else:
            if not args.state:
                print("--state (xxx.ckpt) is required for efficientad")
                return
            ad = EfficientADDetector(args.state)

        detector = LineScanDetector(ad, tile_size=args.tile_size, stride=args.stride)
        result = detector.predict_full_image(args.image)

        print(f"Max anomaly score:  {result['max_score']:.4f}")
        print(f"Mean anomaly score: {result['mean_score']:.4f}")
        print(f"Tiles processed:    {result['tiles_processed']}")
        print(f"Time:               {result['time_seconds']:.3f}s")

        if args.output_heatmap and result["heatmap"] is not None:
            hm = (result["heatmap"] / result["heatmap"].max() * 255).astype(np.uint8)
            hm_color = cv2.applyColorMap(hm, cv2.COLORMAP_JET)
            cv2.imwrite(args.output_heatmap, hm_color)
            print(f"Heatmap saved to {args.output_heatmap}")

        if args.output_overlay:
            img = cv2.imread(args.image)
            hm = result["heatmap"]
            hm_norm = (hm / hm.max() * 255).astype(np.uint8)
            hm_color = cv2.applyColorMap(hm_norm, cv2.COLORMAP_JET)
            hm_resized = cv2.resize(hm_color, (img.shape[1], img.shape[0]))
            overlay = cv2.addWeighted(img, 0.5, hm_resized, 0.5, 0)
            cv2.imwrite(args.output_overlay, overlay)
            print(f"Overlay saved to {args.output_overlay}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
