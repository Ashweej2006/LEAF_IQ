"""LEAF_IQ Evaluator: Per-class Precision/Recall, confusion matrix, and threshold tuning.

Follows PRD requirements:
- Reports precision & recall per crop and per class on the held-out test set.
- Flags whether every class meets the 85% recall target (reported honestly as targets).
- Saves confusion matrix PNG for error analysis (Step 7).
- Tunes confidence threshold on the VALIDATION set (starting from 0.70) and writes it
  to models/<crop>/metadata.json.
- Benchmarks single-image CPU inference latency (target < 5 seconds).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets

from ml.train import build_model, build_transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@torch.no_grad()
def predict_probs(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_list: List[np.ndarray] = []
    labels_list: List[int] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        probs_list.append(probs)
        labels_list.append(y.numpy())
    return np.concatenate(probs_list, axis=0), np.concatenate(labels_list, axis=0)


def tune_threshold_on_val(
    val_probs: np.ndarray,
    val_labels: np.ndarray,
    default_thr: float = 0.70,
    min_precision_target: float = 0.90,
) -> Tuple[float, List[dict]]:
    """Sweep confidence thresholds from 0.50 to 0.95 on validation predictions.
    Pick the smallest threshold >= 0.70 (or best overall if none hits target) that
    achieves >= min_precision_target selective accuracy while retaining strong coverage.
    """
    confs = val_probs.max(axis=1)
    preds = val_probs.argmax(axis=1)
    correct = (preds == val_labels)

    sweep = []
    for thr in [round(t, 2) for t in np.arange(0.50, 0.96, 0.05)]:
        accepted = confs >= thr
        coverage = float(accepted.mean())
        sel_acc = float(correct[accepted].mean()) if accepted.any() else 0.0
        sweep.append(
            {
                "threshold": thr,
                "coverage": round(coverage, 4),
                "selective_accuracy": round(sel_acc, 4),
                "rejected_count": int((~accepted).sum()),
            }
        )

    # Choose tuned threshold starting from default_thr (0.70)
    candidates = [s for s in sweep if s["threshold"] >= default_thr and s["selective_accuracy"] >= min_precision_target and s["coverage"] >= 0.65]
    if candidates:
        chosen = candidates[0]["threshold"]
    else:
        # Fallback: maximize F1-like balance of selective accuracy and coverage among thr >= 0.60
        viable = [s for s in sweep if s["threshold"] >= 0.60 and s["coverage"] >= 0.50]
        if viable:
            chosen = max(viable, key=lambda s: 2 * s["selective_accuracy"] * s["coverage"] / max(s["selective_accuracy"] + s["coverage"], 1e-6))["threshold"]
        else:
            chosen = default_thr
    return float(chosen), sweep


def plot_confusion_matrix(cm: np.ndarray, display_labels: List[str], out_path: Path, title: str) -> None:
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    n_cls = len(display_labels)
    fig_size = (6.5, 5.5) if n_cls <= 5 else (max(9.0, n_cls * 1.05), max(7.8, n_cls * 0.90))
    cell_font = 9 if n_cls <= 5 else 8
    fig, ax = plt.subplots(figsize=fig_size)
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Greens", vmin=0.0, vmax=1.0)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(display_labels))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(display_labels, rotation=32, ha="right")
    ax.set_yticklabels(display_labels)
    ax.set_ylabel("True Class")
    ax.set_xlabel("Predicted Class")
    ax.set_title(title)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            pct = cm_norm[i, j] * 100.0
            text_color = "white" if cm_norm[i, j] > 0.55 else "black"
            label_txt = f"{val}\n({pct:.0f}%)" if n_cls > 5 else f"{val}\n({pct:.1f}%)"
            ax.text(j, i, label_txt, ha="center", va="center", color=text_color, fontsize=cell_font)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def benchmark_latency_ms(models_root: Path, crop: str, img_size: int) -> Dict[str, float]:
    out: Dict[str, float] = {}
    onnx_path = models_root / crop / "model.onnx"
    if onnx_path.exists():
        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            dummy = np.random.randn(1, 3, img_size, img_size).astype(np.float32)
            # Warmup
            for _ in range(3):
                sess.run(None, {"input": dummy})
            times = []
            for _ in range(15):
                t0 = time.perf_counter()
                sess.run(None, {"input": dummy})
                times.append((time.perf_counter() - t0) * 1000.0)
            out["onnx_cpu_ms_median"] = round(float(np.median(times)), 2)
        except Exception:
            pass
    return out


def evaluate_crop(crop: str, data_root: Path, models_root: Path, reports_root: Path, batch_size: int = 32) -> dict:
    crop_model_dir = models_root / crop
    pt_path = crop_model_dir / "best_model.pt"
    meta_path = crop_model_dir / "metadata.json"
    if not pt_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Missing model artifacts for '{crop}' in {crop_model_dir}")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    classes: List[str] = ckpt["classes"]
    backbone: str = ckpt["backbone"]
    img_size: int = ckpt["img_size"]
    display_labels = [meta["display_labels"].get(c, c) for c in classes]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(backbone=backbone, num_classes=len(classes), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    _, eval_tf = build_transforms(img_size)
    val_ds = datasets.ImageFolder(data_root / "splits" / crop / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(data_root / "splits" / crop / "test", transform=eval_tf)
    assert val_ds.classes == classes and test_ds.classes == classes, "Class mismatch between splits and checkpoint!"

    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"\n{'='*60}\nEvaluating {meta['display_name']} ({crop})\n{'='*60}")
    val_probs, val_labels = predict_probs(model, val_loader, device)
    cfg_path = PROJECT_ROOT / "configs" / "crops.yaml"
    default_thr = float(meta.get("default_threshold", 0.70))
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as cf:
            default_thr = float(yaml.safe_load(cf).get("crops", {}).get(crop, {}).get("default_threshold", default_thr))
    tuned_thr, sweep = tune_threshold_on_val(val_probs, val_labels, default_thr=default_thr)
    print(f"  Tuned confidence threshold (on val set): {tuned_thr:.2f}")

    test_probs, test_labels = predict_probs(model, test_loader, device)
    test_preds = test_probs.argmax(axis=1)
    test_confs = test_probs.max(axis=1)

    report_dict = classification_report(
        test_labels, test_preds, target_names=classes, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(test_labels, test_preds)

    # Check 85% recall target per class
    per_class = {}
    all_meet_target = True
    print("\n  Test set metrics (per class):")
    print(f"  {'Class':26s} {'Precision':>10s} {'Recall':>10s} {'F1':>10s} {'Support':>9s} {'Target>=85%':>12s}")
    for cls in classes:
        m = report_dict[cls]
        meets = m["recall"] >= 0.85
        if not meets:
            all_meet_target = False
        per_class[cls] = {
            "display_label": meta["display_labels"].get(cls, cls),
            "precision": round(m["precision"], 4),
            "recall": round(m["recall"], 4),
            "f1": round(m["f1-score"], 4),
            "support": int(m["support"]),
            "meets_85_recall_target": bool(meets),
        }
        print(
            f"  {cls:26s} {m['precision']*100:9.2f}% {m['recall']*100:9.2f}% {m['f1-score']*100:9.2f}% "
            f"{int(m['support']):9d} {'PASS' if meets else 'BELOW':>12s}"
        )

    # Selective metrics at tuned threshold AND default 0.70
    def selective_stats(thr: float) -> dict:
        acc_mask = test_confs >= thr
        return {
            "threshold": thr,
            "coverage": round(float(acc_mask.mean()), 4),
            "accepted_count": int(acc_mask.sum()),
            "abstained_count": int((~acc_mask).sum()),
            "selective_accuracy": round(float((test_preds[acc_mask] == test_labels[acc_mask]).mean()), 4)
            if acc_mask.any()
            else 0.0,
        }

    sel_default = selective_stats(0.70)
    sel_tuned = selective_stats(tuned_thr)
    latency = benchmark_latency_ms(models_root, crop, img_size)

    print(f"\n  Overall test accuracy : {report_dict['accuracy']*100:.2f}% (n={len(test_ds)})")
    print(f"  Macro avg P / R / F1  : {report_dict['macro avg']['precision']*100:.2f}% / {report_dict['macro avg']['recall']*100:.2f}% / {report_dict['macro avg']['f1-score']*100:.2f}%")
    print(f"  Selective @0.70       : coverage={sel_default['coverage']*100:.1f}%, accuracy={sel_default['selective_accuracy']*100:.2f}%")
    print(f"  Selective @{tuned_thr:.2f} (tuned): coverage={sel_tuned['coverage']*100:.1f}%, accuracy={sel_tuned['selective_accuracy']*100:.2f}%")
    if latency:
        print(f"  ONNX CPU latency      : {latency.get('onnx_cpu_ms_median')} ms/image (target < 5000 ms)")

    cm_path = reports_root / "plots" / f"{crop}_confusion_matrix.png"
    plot_confusion_matrix(cm, display_labels, cm_path, title=f"{meta['display_name']} — Test Confusion Matrix (n={len(test_ds)})")
    print(f"  [saved] Confusion matrix -> {cm_path}")

    metrics = {
        "crop": crop,
        "display_name": meta["display_name"],
        "backbone": backbone,
        "test_count": len(test_ds),
        "val_count": len(val_ds),
        "test_accuracy": round(float(report_dict["accuracy"]), 4),
        "macro_precision": round(float(report_dict["macro avg"]["precision"]), 4),
        "macro_recall": round(float(report_dict["macro avg"]["recall"]), 4),
        "macro_f1": round(float(report_dict["macro avg"]["f1-score"]), 4),
        "all_classes_meet_85_recall_target": all_meet_target,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classes": classes,
        "tuned_threshold": tuned_thr,
        "validation_threshold_sweep": sweep,
        "test_selective_at_0_70": sel_default,
        "test_selective_at_tuned": sel_tuned,
        "latency": latency,
    }
    metrics_dir = reports_root / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / f"{crop}_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"  [saved] Metrics -> {metrics_path}")

    # Update model metadata with tuned threshold & summary metrics
    meta["confidence_threshold"] = tuned_thr
    meta["test_count"] = len(test_ds)
    meta["test_accuracy"] = metrics["test_accuracy"]
    meta["macro_precision"] = metrics["macro_precision"]
    meta["macro_recall"] = metrics["macro_recall"]
    meta["per_class_metrics"] = per_class
    meta["all_classes_meet_85_recall_target"] = all_meet_target
    meta["latency"] = latency
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained crop disease classifiers.")
    parser.add_argument("--crops", nargs="+", default=None, help="Crops to evaluate (default: all trained crops in models/)")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--models-root", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument("--reports-root", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    crops_to_run = args.crops or sorted(
        d.name for d in args.models_root.iterdir() if d.is_dir() and (d / "best_model.pt").exists()
    )
    for crop in crops_to_run:
        evaluate_crop(
            crop=crop,
            data_root=args.data_root,
            models_root=args.models_root,
            reports_root=args.reports_root,
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()
