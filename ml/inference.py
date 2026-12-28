"""LEAF_IQ Offline Inference Engine.

Loads per-crop ONNX Runtime models (preferred for lightweight, fast <5s offline laptop
inference) with automatic fallback to PyTorch checkpoints, applies the validated
confidence threshold, and looks up fixed, source-cited prevention steps from
configs/prevention.json (no generated text).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "crops.yaml"
PREVENTION_PATH = PROJECT_ROOT / "configs" / "prevention.json"
MODELS_ROOT = PROJECT_ROOT / "models"


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def _preprocess(img: Image.Image, img_size: int, mean: List[float], std: List[float]) -> np.ndarray:
    """Match evaluation transform: Resize(1.14 * img_size) -> CenterCrop(img_size) -> Normalize."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    resize_short = int(img_size * 1.14)
    w, h = img.size
    if w < h:
        new_w = resize_short
        new_h = int(round(h * (resize_short / w)))
    else:
        new_h = resize_short
        new_w = int(round(w * (resize_short / h)))
    img = img.resize((max(1, new_w), max(1, new_h)), Image.Resampling.BILINEAR)

    left = (img.width - img_size) // 2
    top = (img.height - img_size) // 2
    img = img.crop((left, top, left + img_size, top + img_size))

    arr = np.asarray(img, dtype=np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean_arr) / std_arr
    return np.transpose(arr, (2, 0, 1))[None, ...]  # NCHW


class LeafIQPredictor:
    def __init__(
        self,
        models_root: Path = MODELS_ROOT,
        config_path: Path = CONFIG_PATH,
        prevention_path: Path = PREVENTION_PATH,
    ) -> None:
        self.models_root = Path(models_root)
        self.config_path = Path(config_path)
        self.prevention_path = Path(prevention_path)
        with open(self.config_path, "r", encoding="utf-8") as f:
            self.crops_cfg = yaml.safe_load(f)["crops"]
        with open(self.prevention_path, "r", encoding="utf-8") as f:
            self.prevention = json.load(f)
        self._sessions: Dict[str, Tuple[str, object, dict]] = {}
        self._cam_models: Dict[str, Tuple[object, dict]] = {}

    @property
    def disclaimer(self) -> str:
        return self.prevention.get("_meta", {}).get("disclaimer", "")

    def available_crops(self) -> List[dict]:
        items = []
        for idx, (key, cfg) in enumerate(self.crops_cfg.items()):
            meta_path = self.models_root / key / "metadata.json"
            is_trained = cfg.get("status") == "ready" and meta_path.exists()
            has_healthy = None
            if is_trained:
                try:
                    with open(meta_path, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                    has_healthy = any("healthy" in c for c in meta.get("classes", []))
                except Exception:
                    has_healthy = None
            items.append(
                {
                    "key": key,
                    "display_name": cfg["display_name"],
                    "build_order": cfg.get("build_order", idx + 100),
                    "status": "trained" if is_trained else cfg.get("status", "coming_soon"),
                    "has_healthy": has_healthy,
                    "note": cfg.get("note", ""),
                }
            )
        items.sort(key=lambda item: item["build_order"])
        return items

    def _load_crop(self, crop: str) -> Tuple[str, object, dict]:
        if crop in self._sessions:
            return self._sessions[crop]

        crop_dir = self.models_root / crop
        meta_path = crop_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Model for crop '{crop}' is not trained yet ({meta_path} missing).")

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        onnx_path = crop_dir / "model.onnx"
        if onnx_path.exists():
            try:
                import onnxruntime as ort

                sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
                self._sessions[crop] = ("onnx", sess, meta)
                return self._sessions[crop]
            except Exception:
                pass

        # PyTorch fallback
        import torch
        from ml.train import build_model

        pt_path = crop_dir / "best_model.pt"
        ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
        model = build_model(ckpt["backbone"], num_classes=len(ckpt["classes"]), pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        self._sessions[crop] = ("torch", model, meta)
        return self._sessions[crop]

    def predict(
        self,
        crop: str,
        image: Image.Image,
        threshold_override: Optional[float] = None,
    ) -> dict:
        if not crop:
            raise ValueError("Please select a crop before uploading a photo.")
        if crop not in self.crops_cfg:
            raise ValueError(f"Unknown crop: {crop}")
        if self.crops_cfg[crop].get("status") != "ready":
            raise ValueError(self.crops_cfg[crop].get("note", "This crop is coming soon."))
        if image is None:
            raise ValueError("Please upload a leaf photo.")

        backend, runner, meta = self._load_crop(crop)
        t0 = time.perf_counter()
        x = _preprocess(image, meta["img_size"], meta["mean"], meta["std"])

        if backend == "onnx":
            logits = runner.run(None, {"input": x})[0][0]
        else:
            import torch

            with torch.no_grad():
                logits = runner(torch.from_numpy(x)).numpy()[0]

        probs = _softmax(logits.astype(np.float64))
        latency_ms = (time.perf_counter() - t0) * 1000.0

        classes: List[str] = meta["classes"]
        display_labels: Dict[str, str] = meta["display_labels"]
        order = np.argsort(-probs)
        top_idx = int(order[0])
        top_class = classes[top_idx]
        top_conf = float(probs[top_idx])

        threshold = float(threshold_override) if threshold_override is not None else float(meta.get("confidence_threshold", 0.70))
        is_uncertain = top_conf < threshold

        probabilities = {display_labels.get(classes[int(i)], classes[int(i)]): float(probs[int(i)]) for i in order}

        if is_uncertain:
            adv = self.prevention["uncertain"]
            predicted_label = "Not sure, consult an expert"
            pathogen = "Uncertain (below confidence threshold)"
            steps = adv["steps"]
            sources = adv["sources"]
            advisory_summary = adv["summary"]
        else:
            adv = self.prevention.get(crop, {}).get(top_class)
            predicted_label = display_labels.get(top_class, top_class)
            if adv:
                pathogen = adv.get("pathogen", "—")
                steps = adv.get("steps", [])
                sources = adv.get("sources", [])
                advisory_summary = adv.get("title", predicted_label)
            else:
                pathogen = "—"
                steps = ["Consult your local agriculture officer for specific guidance."]
                sources = []
                advisory_summary = predicted_label

        return {
            "crop": crop,
            "crop_display": meta["display_name"],
            "predicted_class": top_class,
            "predicted_label": predicted_label,
            "confidence": round(top_conf, 4),
            "threshold": round(threshold, 2),
            "is_uncertain": is_uncertain,
            "probabilities": probabilities,
            "pathogen": pathogen,
            "advisory_title": advisory_summary,
            "prevention_steps": steps,
            "sources": sources,
            "disclaimer": self.prevention["_meta"]["disclaimer"],
            "latency_ms": round(latency_ms, 1),
            "backend": backend,
            "backbone": meta["backbone"],
            "model_metadata": {
                "test_accuracy": meta.get("test_accuracy"),
                "macro_recall": meta.get("macro_recall"),
                "num_classes": len(classes),
                "has_healthy": any("healthy" in c for c in classes),
                "dataset_source": meta.get("dataset_source", ""),
            },
        }

    def _load_cam_model(self, crop: str) -> Tuple[object, dict]:
        if crop in self._cam_models:
            return self._cam_models[crop]
        import torch
        from ml.train import build_model

        crop_dir = self.models_root / crop
        pt_path = crop_dir / "best_model.pt"
        meta_path = crop_dir / "metadata.json"
        if not pt_path.exists() or not meta_path.exists():
            raise FileNotFoundError(f"PyTorch checkpoint required for Grad-CAM not found: {pt_path}")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
        model = build_model(ckpt["backbone"], num_classes=len(ckpt["classes"]), pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        self._cam_models[crop] = (model, meta)
        return self._cam_models[crop]

    def generate_attention_map(
        self,
        crop: str,
        image: Image.Image,
        target_class: Optional[str] = None,
    ) -> Image.Image:
        """Compute a genuine Grad-CAM attention overlay over the preprocessed crop image.

        Highlights image regions that influenced the classifier score (NOT lesion
        bounding-box detection or severity estimation).
        """
        import cv2
        import torch

        model, meta = self._load_cam_model(crop)
        img_size = int(meta["img_size"])
        mean, std = meta["mean"], meta["std"]
        classes: List[str] = meta["classes"]

        # Prepare display image matching exact center-crop seen by the network
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        resize_short = int(img_size * 1.14)
        w, h = rgb.size
        if w < h:
            new_w, new_h = resize_short, int(round(h * (resize_short / w)))
        else:
            new_h, new_w = resize_short, int(round(w * (resize_short / h)))
        rgb = rgb.resize((max(1, new_w), max(1, new_h)), Image.Resampling.BILINEAR)
        left = (rgb.width - img_size) // 2
        top = (rgb.height - img_size) // 2
        cropped = rgb.crop((left, top, left + img_size, top + img_size))

        x_np = _preprocess(image, img_size, mean, std)
        x = torch.from_numpy(x_np).requires_grad_(True)

        activations: List[torch.Tensor] = []
        gradients: List[torch.Tensor] = []

        target_layer = model.features[-1]

        def fwd_hook(_m, _inp, out):
            activations.append(out.detach())
            out.register_hook(lambda grad: gradients.append(grad.detach()))

        handle = target_layer.register_forward_hook(fwd_hook)
        try:
            model.zero_grad(set_to_none=True)
            logits = model(x)
            if target_class and target_class in classes:
                cls_idx = classes.index(target_class)
            else:
                cls_idx = int(logits.argmax(dim=1).item())
            score = logits[0, cls_idx]
            score.backward()
        finally:
            handle.remove()

        if not activations or not gradients:
            return cropped.resize((384, 384), Image.Resampling.BICUBIC)

        act = activations[0][0]  # (C, H, W)
        grad = gradients[0][0]   # (C, H, W)
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
        cam_max = float(cam.max())
        if cam_max > 1e-8:
            cam = cam / cam_max
        cam_u8 = np.uint8(np.clip(cam * 255.0, 0, 255))
        cam_resized = cv2.resize(cam_u8, (img_size, img_size), interpolation=cv2.INTER_CUBIC)

        # Clean emerald -> amber -> red colormap suited for dark botanical UI
        heat_bgr = cv2.applyColorMap(cam_resized, cv2.COLORMAP_VIRIDIS)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        base_rgb = np.asarray(cropped, dtype=np.float32)
        alpha = (cam_resized.astype(np.float32) / 255.0)[..., None] * 0.62
        blended = base_rgb * (1.0 - alpha) + heat_rgb * alpha

        # Crisp subtle focus contour around strongest activation region (top 25% of map)
        mask = (cam_resized >= 190).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        blended_u8 = np.uint8(np.clip(blended, 0, 255))
        if contours:
            cv2.drawContours(blended_u8, contours, -1, (31, 208, 122), 2)

        return Image.fromarray(blended_u8).resize((384, 384), Image.Resampling.BICUBIC)
