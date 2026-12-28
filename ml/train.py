"""LEAF_IQ Model Trainer: Transfer learning per crop with two-stage fine-tuning.

Implements every PRD accuracy recommendation:
- MobileNetV3-Large or EfficientNet-B0 pretrained backbone (ImageNet)
- Train-only augmentation: random resized crop, flips, rotation, brightness/contrast, Gaussian blur
- Inverse-frequency class weights for imbalanced datasets
- Stage 1: train new classifier head only (backbone frozen)
- Stage 2: unfreeze last backbone blocks at a lower learning rate
- Early stopping on validation macro-recall (tie-break by validation loss)
- Mixed precision (AMP) on CUDA GPU (fits comfortably in 4 GB RTX 3050 VRAM)
- Exports best PyTorch checkpoint AND ONNX model for fast offline laptop inference
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import f1_score, recall_score
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "crops.yaml"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_transforms(img_size: int) -> Tuple[transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0), ratio=(0.85, 1.15)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.25),
            transforms.RandomRotation(degrees=25),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.20, hue=0.03),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.25),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize(int(img_size * 1.14)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


def build_model(backbone: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if backbone == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model
    elif backbone == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")


def set_trainable_stage(model: nn.Module, backbone: str, stage: int, unfreeze_blocks: int = 4) -> None:
    """stage=1: head only; stage=2: head + last `unfreeze_blocks` feature blocks."""
    for p in model.parameters():
        p.requires_grad = False

    for p in model.classifier.parameters():
        p.requires_grad = True

    if stage == 2:
        feature_blocks = list(model.features.children())
        for block in feature_blocks[-unfreeze_blocks:]:
            for p in block.parameters():
                p.requires_grad = True


def compute_class_weights(targets: List[int], num_classes: int, device: torch.device) -> torch.Tensor:
    counts = np.bincount(targets, minlength=num_classes).astype(np.float64)
    total = counts.sum()
    weights = total / np.maximum(num_classes * counts, 1.0)
    # Soft cap extreme weights to keep gradients stable
    weights = np.clip(weights, 0.25, 5.0)
    return torch.tensor(weights, dtype=torch.float32, device=device)


@torch.no_grad()
def eval_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds: List[int] = []
    all_labels: List[int] = []

    use_amp = device.type == "cuda"
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)
        bs = y.size(0)
        total_loss += loss.item() * bs
        total_samples += bs
        all_preds.extend(logits.argmax(dim=1).cpu().tolist())
        all_labels.extend(y.cpu().tolist())

    acc = float(np.mean(np.array(all_preds) == np.array(all_labels)))
    macro_rec = float(recall_score(all_labels, all_preds, average="macro", zero_division=0))
    macro_f1 = float(f1_score(all_labels, all_preds, average="macro", zero_division=0))
    return {
        "loss": total_loss / max(total_samples, 1),
        "acc": acc,
        "macro_recall": macro_rec,
        "macro_f1": macro_f1,
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_samples = 0
    correct = 0
    use_amp = device.type == "cuda"

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = y.size(0)
        total_loss += loss.item() * bs
        total_samples += bs
        correct += int((logits.argmax(dim=1) == y).sum().item())

    return {
        "loss": total_loss / max(total_samples, 1),
        "acc": correct / max(total_samples, 1),
    }


def save_training_curves(history: List[dict], out_path: Path, title: str) -> None:
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    train_acc = [h["train_acc"] for h in history]
    val_rec = [h["val_macro_recall"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, train_loss, label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs, val_loss, label="Val Loss", marker="s", markersize=3)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title(f"{title} — Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, train_acc, label="Train Acc", marker="o", markersize=3)
    axes[1].plot(epochs, val_rec, label="Val Macro Recall", marker="s", markersize=3)
    axes[1].axhline(0.85, color="green", linestyle="--", linewidth=1, label="Target Recall (85%)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].set_title(f"{title} — Accuracy & Macro Recall")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    # Mark stage 1 -> stage 2 transition
    stage2_epochs = [h["epoch"] for h in history if h["stage"] == 2]
    if stage2_epochs:
        split_ep = stage2_epochs[0] - 0.5
        for ax in axes:
            ax.axvline(split_ep, color="gray", linestyle=":", linewidth=1.2)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def export_onnx(model: nn.Module, img_size: int, onnx_path: Path) -> bool:
    """Export trained model to ONNX (CPU) for fast offline laptop inference."""
    try:
        cpu_model = copy.deepcopy(model).cpu().eval()
        dummy = torch.randn(1, 3, img_size, img_size)
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        # Try legacy exporter first for broad onnxruntime compatibility across PyTorch 2.x
        try:
            torch.onnx.export(
                cpu_model,
                dummy,
                str(onnx_path),
                input_names=["input"],
                output_names=["logits"],
                dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
                opset_version=17,
                dynamo=False,
            )
        except TypeError:
            torch.onnx.export(
                cpu_model,
                dummy,
                str(onnx_path),
                input_names=["input"],
                output_names=["logits"],
                dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
                opset_version=17,
            )
        print(f"  [export] Saved ONNX model -> {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB)")
        return True
    except Exception as exc:
        print(f"  [warn] ONNX export failed ({exc}); PyTorch checkpoint remains usable.")
        return False


def train_crop(
    crop: str,
    data_root: Path,
    models_root: Path,
    reports_root: Path,
    backbone: str,
    img_size: int,
    batch_size: int,
    stage1_epochs: int,
    stage2_epochs: int,
    lr_head: float,
    lr_finetune: float,
    patience: int,
    num_workers: int,
    seed: int,
    unfreeze_blocks: int,
) -> dict:
    seed_everything(seed)
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    crop_cfg = cfg["crops"][crop]

    split_dir = data_root / "splits" / crop
    train_dir = split_dir / "train"
    val_dir = split_dir / "val"
    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(f"Split directories not found for '{crop}': {split_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"Training {crop_cfg['display_name']} ({crop}) | backbone={backbone} | device={device}")
    print(f"{'='*60}")

    train_tf, eval_tf = build_transforms(img_size)
    train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
    val_ds = datasets.ImageFolder(val_dir, transform=eval_tf)
    classes = train_ds.classes
    num_classes = len(classes)

    print(f"  Classes ({num_classes}): {classes}")
    print(f"  Train images: {len(train_ds)} | Val images: {len(val_ds)}")

    class_weights = compute_class_weights(train_ds.targets, num_classes, device)
    print(f"  Class weights: {dict(zip(classes, [round(float(w), 3) for w in class_weights.cpu()]))}")

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(backbone=backbone, num_classes=num_classes, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    val_criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_state = copy.deepcopy(model.state_dict())
    best_score = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    history: List[dict] = []
    global_epoch = 0
    t0 = time.time()

    # Stage 1: train new classifier head only
    set_trainable_stage(model, backbone, stage=1)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr_head, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(stage1_epochs, 1))

    print(f"\n  [Stage 1] Training classifier head ({stage1_epochs} epochs, lr={lr_head})")
    for ep in range(1, stage1_epochs + 1):
        global_epoch += 1
        tr = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        va = eval_epoch(model, val_loader, val_criterion, device)
        scheduler.step()
        history.append(
            {
                "epoch": global_epoch,
                "stage": 1,
                "train_loss": round(tr["loss"], 4),
                "train_acc": round(tr["acc"], 4),
                "val_loss": round(va["loss"], 4),
                "val_acc": round(va["acc"], 4),
                "val_macro_recall": round(va["macro_recall"], 4),
                "val_macro_f1": round(va["macro_f1"], 4),
            }
        )
        print(
            f"    Ep {global_epoch:02d} (S1) | train_loss={tr['loss']:.4f} acc={tr['acc']:.3f} "
            f"| val_loss={va['loss']:.4f} acc={va['acc']:.3f} macro_rec={va['macro_recall']:.3f}"
        )
        if va["macro_recall"] > best_score + 1e-4 or (
            abs(va["macro_recall"] - best_score) <= 1e-4 and va["loss"] < best_val_loss
        ):
            best_score = va["macro_recall"]
            best_val_loss = va["loss"]
            best_epoch = global_epoch
            best_state = copy.deepcopy(model.state_dict())

    # Stage 2: unfreeze last backbone blocks at lower learning rate + early stopping
    set_trainable_stage(model, backbone, stage=2, unfreeze_blocks=unfreeze_blocks)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"\n  [Stage 2] Fine-tuning last {unfreeze_blocks} blocks "
        f"({trainable_params:,}/{total_params:,} params, up to {stage2_epochs} epochs, lr={lr_finetune})"
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr_finetune, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(stage2_epochs, 1))
    no_improve = 0

    for ep in range(1, stage2_epochs + 1):
        global_epoch += 1
        tr = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        va = eval_epoch(model, val_loader, val_criterion, device)
        scheduler.step()
        history.append(
            {
                "epoch": global_epoch,
                "stage": 2,
                "train_loss": round(tr["loss"], 4),
                "train_acc": round(tr["acc"], 4),
                "val_loss": round(va["loss"], 4),
                "val_acc": round(va["acc"], 4),
                "val_macro_recall": round(va["macro_recall"], 4),
                "val_macro_f1": round(va["macro_f1"], 4),
            }
        )
        improved = va["macro_recall"] > best_score + 1e-4 or (
            abs(va["macro_recall"] - best_score) <= 1e-4 and va["loss"] < best_val_loss
        )
        flag = " *" if improved else ""
        print(
            f"    Ep {global_epoch:02d} (S2) | train_loss={tr['loss']:.4f} acc={tr['acc']:.3f} "
            f"| val_loss={va['loss']:.4f} acc={va['acc']:.3f} macro_rec={va['macro_recall']:.3f}{flag}"
        )
        if improved:
            best_score = va["macro_recall"]
            best_val_loss = va["loss"]
            best_epoch = global_epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"    [early stop] No improvement for {patience} epochs.")
                break

    elapsed = time.time() - t0
    print(f"\n  Best epoch: {best_epoch} | Best val macro_recall={best_score:.4f} | val_loss={best_val_loss:.4f} | time={elapsed:.1f}s")

    model.load_state_dict(best_state)
    crop_model_dir = models_root / crop
    crop_model_dir.mkdir(parents=True, exist_ok=True)
    pt_path = crop_model_dir / "best_model.pt"
    torch.save(
        {
            "crop": crop,
            "backbone": backbone,
            "img_size": img_size,
            "classes": classes,
            "state_dict": best_state,
            "best_epoch": best_epoch,
            "best_val_macro_recall": best_score,
            "best_val_loss": best_val_loss,
        },
        pt_path,
    )
    print(f"  [saved] PyTorch checkpoint -> {pt_path} ({pt_path.stat().st_size / 1e6:.2f} MB)")

    onnx_path = crop_model_dir / "model.onnx"
    onnx_ok = export_onnx(model, img_size, onnx_path)

    curves_path = reports_root / "plots" / f"{crop}_training_curves.png"
    save_training_curves(history, curves_path, title=crop_cfg["display_name"])
    print(f"  [saved] Training curves -> {curves_path}")

    metadata = {
        "crop": crop,
        "display_name": crop_cfg["display_name"],
        "dataset_source": crop_cfg["dataset_source"],
        "backbone": backbone,
        "img_size": img_size,
        "classes": classes,
        "display_labels": {c: crop_cfg["display_labels"].get(c, c) for c in classes},
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "confidence_threshold": crop_cfg.get("default_threshold", 0.70),
        "onnx_available": onnx_ok,
        "best_epoch": best_epoch,
        "best_val_macro_recall": round(best_score, 4),
        "best_val_loss": round(best_val_loss, 4),
        "train_time_seconds": round(elapsed, 1),
        "train_count": len(train_ds),
        "val_count": len(val_ds),
    }
    meta_path = crop_model_dir / "metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"  [saved] Metadata -> {meta_path}")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train crop disease classifiers using transfer learning.")
    parser.add_argument("--crops", nargs="+", default=None, help="Crops to train (default: all ready crops in crops.yaml)")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--models-root", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument("--reports-root", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument("--backbone", default=None, choices=["mobilenet_v3_large", "efficientnet_b0"], help="Override per-crop backbone from crops.yaml")
    parser.add_argument("--img-size", type=int, default=None, help="Override per-crop img_size from crops.yaml")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--stage1-epochs", type=int, default=5)
    parser.add_argument("--stage2-epochs", type=int, default=15)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-finetune", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--unfreeze-blocks", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        crops_cfg = yaml.safe_load(f)["crops"]
    crops_to_run = args.crops or [k for k, v in crops_cfg.items() if v.get("status") == "ready"]

    for crop in crops_to_run:
        ccfg = crops_cfg[crop]
        train_crop(
            crop=crop,
            data_root=args.data_root,
            models_root=args.models_root,
            reports_root=args.reports_root,
            backbone=args.backbone or ccfg.get("backbone", "mobilenet_v3_large"),
            img_size=args.img_size or ccfg.get("img_size", 224),
            batch_size=args.batch_size,
            stage1_epochs=args.stage1_epochs,
            stage2_epochs=args.stage2_epochs,
            lr_head=args.lr_head,
            lr_finetune=args.lr_finetune,
            patience=args.patience,
            num_workers=args.num_workers,
            seed=args.seed,
            unfreeze_blocks=args.unfreeze_blocks,
        )


if __name__ == "__main__":
    main()
