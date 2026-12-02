#!/usr/bin/env python3
"""
benchmark_cnn_damage.py — CNN Transfer Learning Benchmark for Damage Classification
=====================================================================================

Benchmarks pretrained CNN architectures (MobileNetV2, ResNet18, EfficientNet-B0)
fine-tuned on wall/roof damage images.

Comparison with classical ML (Logistic Regression baseline from benchmark_damage.py).

Usage:
    python benchmark_cnn_damage.py --tag damage_cnn_v1
    python benchmark_cnn_damage.py --tag damage_cnn_v1 --epochs 30 --batch-size 32
    python benchmark_cnn_damage.py --tag damage_cnn_v1 --models mobilenet_v2 resnet18

Output (in outputs/):
    benchmark_results_<tag>.csv
    benchmark_confusion_matrices_<tag>.png
    benchmark_chart_<tag>.png
    benchmark_training_curves_<tag>.png

Author : ImageCap Internship
"""

from __future__ import annotations

import sys
import os

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

import time
import copy
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms, models

import cv2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix
)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# ANSI
# ─────────────────────────────────────────────────────────────────────────────
BOLD   = "\033[1m"
GREEN  = "\033[92m"
CYAN   = "\033[96m"
YELLOW = "\033[93m"
RED    = "\033[91m"
RESET  = "\033[0m"

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent
RAW_DIR    = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

IMG_SIZE      = 224          # standard for pretrained CNNs
TEST_SIZE     = 0.20
RANDOM_SEED   = 42
DEFAULT_CLASSES = ["cracks", "humidity", "peeling_spalling"]

# ImageNet normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────────────────────────────────────────────────────────
# 1. DATASET
# ─────────────────────────────────────────────────────────────────────────────

class DamageDataset(Dataset):
    """Simple dataset: loads images from data/raw/<class>/."""

    def __init__(self, filepaths: list[str], labels: list[int],
                 transform=None):
        self.filepaths = filepaths
        self.labels    = labels
        self.transform = transform

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx):
        img = cv2.imread(self.filepaths[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        if self.transform:
            # Convert to PIL for torchvision transforms
            from PIL import Image as PILImage
            img = PILImage.fromarray(img)
            img = self.transform(img)
        else:
            img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

        return img, self.labels[idx]


def load_filepaths(classes: list[str]) -> tuple[list[str], list[str]]:
    """Return (filepaths, labels) for all images."""
    EXTS = {".jpg", ".jpeg", ".png", ".jfif", ".bmp", ".webp"}
    filepaths, labels = [], []

    for cls in classes:
        folder = RAW_DIR / cls
        if not folder.exists():
            print(f"  {YELLOW}⚠  Folder not found: {folder}{RESET}")
            continue
        for f in sorted(folder.iterdir()):
            if f.is_file() and f.suffix.lower() in EXTS:
                filepaths.append(str(f))
                labels.append(cls)

    return filepaths, labels


# ─────────────────────────────────────────────────────────────────────────────
# 2. TRANSFORMS (with data augmentation for training)
# ─────────────────────────────────────────────────────────────────────────────

def get_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    test_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    return train_transform, test_transform


# ─────────────────────────────────────────────────────────────────────────────
# 3. MODEL DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────

def build_model(arch: str, num_classes: int) -> nn.Module:
    """
    Build a pretrained CNN and replace the classification head.

    Supported: mobilenet_v2, resnet18, efficientnet_b0
    """
    if arch == "mobilenet_v2":
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        # Freeze backbone
        for param in model.features.parameters():
            param.requires_grad = False
        # Unfreeze last 3 blocks for fine-tuning
        for param in model.features[-3:].parameters():
            param.requires_grad = True
        # Replace classifier
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    elif arch == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        # Freeze all except layer4
        for name, param in model.named_parameters():
            if "layer4" not in name and "fc" not in name:
                param.requires_grad = False
        # Replace fc
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    elif arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        # Freeze backbone
        for param in model.features.parameters():
            param.requires_grad = False
        # Unfreeze last 2 blocks
        for param in model.features[-2:].parameters():
            param.requires_grad = True
        # Replace classifier
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    else:
        raise ValueError(f"Unknown architecture: {arch}")

    return model


# ─────────────────────────────────────────────────────────────────────────────
# 4. TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────

def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader:   DataLoader,
    epochs:   int = 30,
    lr:       float = 1e-3,
    patience: int = 7,
) -> tuple[nn.Module, dict]:
    """
    Train with early stopping.
    Returns (best_model, history).
    """
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()

    # Different LR for backbone vs head
    backbone_params = [p for name, p in model.named_parameters()
                       if p.requires_grad and "classifier" not in name and "fc" not in name]
    head_params     = [p for name, p in model.named_parameters()
                       if p.requires_grad and ("classifier" in name or "fc" in name)]

    optimizer = optim.Adam([
        {"params": backbone_params, "lr": lr * 0.1},   # backbone: lower LR
        {"params": head_params,     "lr": lr},          # head: full LR
    ], weight_decay=1e-4)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    best_model_wts = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0

    for epoch in range(epochs):
        # ── Train phase ───────────────────────────────────────────────────────
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for inputs, targets in train_loader:
            inputs  = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, preds = outputs.max(1)
            correct += (preds == targets).sum().item()
            total   += inputs.size(0)

        train_loss = running_loss / total
        train_acc  = correct / total

        # ── Validation phase ──────────────────────────────────────────────────
        model.eval()
        val_loss_sum, val_correct, val_total = 0.0, 0, 0

        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs  = inputs.to(DEVICE)
                targets = targets.to(DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss_sum += loss.item() * inputs.size(0)
                _, preds = outputs.max(1)
                val_correct += (preds == targets).sum().item()
                val_total   += inputs.size(0)

        val_loss = val_loss_sum / val_total
        val_acc  = val_correct / val_total

        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        # ── Early stopping ────────────────────────────────────────────────────
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
            marker = f"{GREEN}★{RESET}"
        else:
            epochs_no_improve += 1
            marker = " "

        if (epoch + 1) % 5 == 0 or epoch == 0 or epochs_no_improve == 0:
            print(f"    {marker} Epoch {epoch+1:>3}/{epochs}  "
                  f"loss={train_loss:.4f}/{val_loss:.4f}  "
                  f"acc={train_acc:.3f}/{val_acc:.3f}")

        if epochs_no_improve >= patience:
            print(f"    {YELLOW}Early stopping at epoch {epoch+1}{RESET}")
            break

    model.load_state_dict(best_model_wts)
    return model, history


# ─────────────────────────────────────────────────────────────────────────────
# 5. EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference, return (y_true, y_pred)."""
    model.eval()
    all_preds, all_targets = [], []

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            _, preds = outputs.max(1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.numpy())

    return np.array(all_targets), np.array(all_preds)


# ─────────────────────────────────────────────────────────────────────────────
# 6. VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────

def save_training_curves(all_histories: dict, suffix: str) -> None:
    """Plot training/validation loss and accuracy curves for all models."""
    n = len(all_histories)
    fig, axes = plt.subplots(n, 2, figsize=(14, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]
    fig.suptitle("Training Curves — CNN Damage Classification",
                 fontsize=14, fontweight="bold")

    for i, (name, hist) in enumerate(all_histories.items()):
        epochs = range(1, len(hist["train_loss"]) + 1)

        # Loss
        axes[i, 0].plot(epochs, hist["train_loss"], "b-", label="Train loss", linewidth=2)
        axes[i, 0].plot(epochs, hist["val_loss"], "r-", label="Val loss", linewidth=2)
        axes[i, 0].set_title(f"{name} — Loss", fontweight="bold")
        axes[i, 0].set_xlabel("Epoch")
        axes[i, 0].set_ylabel("Loss")
        axes[i, 0].legend()
        axes[i, 0].grid(alpha=0.3)

        # Accuracy
        axes[i, 1].plot(epochs, hist["train_acc"], "b-", label="Train acc", linewidth=2)
        axes[i, 1].plot(epochs, hist["val_acc"], "r-", label="Val acc", linewidth=2)
        axes[i, 1].set_title(f"{name} — Accuracy", fontweight="bold")
        axes[i, 1].set_xlabel("Epoch")
        axes[i, 1].set_ylabel("Accuracy")
        axes[i, 1].legend()
        axes[i, 1].grid(alpha=0.3)

    plt.tight_layout()
    path = OUTPUT_DIR / f"benchmark_training_curves{suffix}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  {GREEN}✔  Training curves: {path}{RESET}")


def save_confusion_matrices(all_cms: dict, class_names: list[str], suffix: str) -> None:
    """Grid of confusion matrices."""
    n = len(all_cms)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.5 * rows))
    if n == 1:
        axes = np.array([axes])
    axes = np.array(axes).flatten()
    fig.suptitle("Confusion Matrices — CNN Damage Classification",
                 fontsize=14, fontweight="bold")

    display_names = [c.replace("_", "\n") for c in class_names]

    for idx, (name, cm) in enumerate(all_cms.items()):
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
        annot = np.array(
            [[f"{cm[r,c]}\n({cm_norm[r,c]:.0%})" for c in range(len(class_names))]
             for r in range(len(class_names))]
        )
        sns.heatmap(cm_norm, annot=annot, fmt="", cmap="Blues",
                    xticklabels=display_names, yticklabels=display_names,
                    ax=axes[idx], vmin=0, vmax=1)
        axes[idx].set_title(name, fontsize=11, fontweight="bold")
        axes[idx].set_xlabel("Predicted")
        axes[idx].set_ylabel("True")

    for idx in range(n, len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()
    path = OUTPUT_DIR / f"benchmark_confusion_matrices{suffix}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  {GREEN}✔  Confusion matrices: {path}{RESET}")


def save_comparison_chart(df: pd.DataFrame, suffix: str) -> None:
    """Bar chart comparing all models (CNN + classical baseline)."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle("Damage Classification — CNN vs Classical ML",
                 fontsize=14, fontweight="bold")

    colors = plt.cm.plasma(np.linspace(0.15, 0.85, len(df)))

    for ax, col, title in zip(
        axes,
        ["Accuracy", "F1 (weighted)"],
        ["Accuracy per Model", "F1 Score (weighted) per Model"],
    ):
        ax.barh(df["Model"], df[col], color=colors)
        ax.set_xlabel(col)
        ax.set_title(title, fontweight="bold")
        ax.set_xlim(0, 1.05)
        for i, v in enumerate(df[col]):
            ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)

    plt.tight_layout()
    path = OUTPUT_DIR / f"benchmark_chart{suffix}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  {GREEN}✔  Chart: {path}{RESET}")


# ─────────────────────────────────────────────────────────────────────────────
# 7. MAIN
# ─────────────────────────────────────────────────────────────────────────────

AVAILABLE_MODELS = ["mobilenet_v2", "resnet18", "efficientnet_b0"]

# Classical ML baseline (from benchmark_damage.py damage_v2)
CLASSICAL_BASELINES = [
    {"Model": "Random Forest (ML)",       "Accuracy": 0.8670, "F1 (weighted)": 0.8670},
    {"Model": "Logistic Regression (ML)", "Accuracy": 0.8245, "F1 (weighted)": 0.8210},
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CNN Transfer Learning benchmark for damage classification."
    )
    parser.add_argument(
        "--classes", nargs="+", default=DEFAULT_CLASSES,
        help=f"Sub-folders of data/raw/ (default: {' '.join(DEFAULT_CLASSES)})"
    )
    parser.add_argument("--tag", type=str, default="damage_cnn_v1")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument(
        "--models", nargs="+", default=AVAILABLE_MODELS,
        choices=AVAILABLE_MODELS,
        help="CNN architectures to benchmark"
    )
    args = parser.parse_args()

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    # ── Header ────────────────────────────────────────────────────────────────
    print(f"\n{CYAN}{BOLD}{'═'*65}{RESET}")
    print(f"{CYAN}{BOLD}  CNN Damage Classification Benchmark{RESET}")
    print(f"{CYAN}{BOLD}  Tag        : {args.tag}{RESET}")
    print(f"{CYAN}{BOLD}  Classes    : {', '.join(args.classes)}{RESET}")
    print(f"{CYAN}{BOLD}  Models     : {', '.join(args.models)}{RESET}")
    print(f"{CYAN}{BOLD}  Device     : {DEVICE}{RESET}")
    print(f"{CYAN}{BOLD}  Epochs     : {args.epochs} (patience={args.patience}){RESET}")
    print(f"{CYAN}{BOLD}  Batch size : {args.batch_size}{RESET}")
    print(f"{CYAN}{BOLD}{'═'*65}{RESET}")

    # ── 1. Load data ──────────────────────────────────────────────────────────
    print(f"\n{CYAN}{BOLD}[1/4] Loading dataset …{RESET}")
    filepaths, labels = load_filepaths(args.classes)
    le = LabelEncoder()
    y  = le.fit_transform(labels)
    class_names = list(le.classes_)
    num_classes = len(class_names)

    print(f"  Total: {len(filepaths)} images, {num_classes} classes")
    print(f"  Distribution: {dict(Counter(labels))}")

    # Split
    idx_train, idx_test = train_test_split(
        np.arange(len(filepaths)),
        test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y,
    )

    fps_train = [filepaths[i] for i in idx_train]
    fps_test  = [filepaths[i] for i in idx_test]
    y_train   = [int(y[i]) for i in idx_train]
    y_test_np = np.array([int(y[i]) for i in idx_test])
    y_test_list = [int(y[i]) for i in idx_test]

    print(f"  Train: {len(fps_train)} | Test: {len(fps_test)}\n")

    # Transforms
    train_transform, test_transform = get_transforms()

    # Datasets
    train_dataset = DamageDataset(fps_train, y_train, transform=train_transform)
    test_dataset  = DamageDataset(fps_test, y_test_list, transform=test_transform)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=0, pin_memory=True)
    test_loader  = DataLoader(test_dataset, batch_size=args.batch_size,
                              shuffle=False, num_workers=0, pin_memory=True)

    # ── 2. Benchmark each CNN ─────────────────────────────────────────────────
    print(f"{CYAN}{BOLD}[2/4] Training CNNs …{RESET}\n")

    results        = []
    all_histories  = {}
    all_cms        = {}

    for arch in args.models:
        print(f"  {BOLD}━━━ {arch.upper()} ━━━{RESET}")

        model = build_model(arch, num_classes)
        n_params     = sum(p.numel() for p in model.parameters())
        n_trainable  = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"    Params: {n_params:,} total, {n_trainable:,} trainable "
              f"({n_trainable/n_params:.0%})")

        t0 = time.perf_counter()
        model, history = train_model(
            model, train_loader, test_loader,
            epochs=args.epochs, lr=args.lr, patience=args.patience,
        )
        train_time = time.perf_counter() - t0

        # Evaluate
        t0 = time.perf_counter()
        y_true, y_pred = evaluate_model(model, test_loader)
        infer_time = (time.perf_counter() - t0) / len(y_true) * 1000  # ms/img

        acc = accuracy_score(y_true, y_pred)
        f1  = f1_score(y_true, y_pred, average="weighted")
        cm  = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

        # Model size (saved state dict)
        tmp_path = OUTPUT_DIR / f"_tmp_{arch}.pt"
        torch.save(model.state_dict(), tmp_path)
        model_kb = tmp_path.stat().st_size / 1024
        tmp_path.unlink()

        all_histories[arch] = history
        all_cms[arch]       = cm

        results.append({
            "Model":            arch,
            "Accuracy":         round(acc, 4),
            "F1 (weighted)":    round(f1, 4),
            "Train time (s)":   round(train_time, 1),
            "Latency (ms/img)": round(infer_time, 3),
            "Model size (KB)":  round(model_kb, 1),
            "Trainable params": n_trainable,
            "Epochs trained":   len(history["train_loss"]),
        })

        print(f"    {GREEN}✔{RESET}  acc={acc:.3f}  f1={f1:.3f}  "
              f"time={train_time:.0f}s  size={model_kb:.0f}KB\n")

        # Classification report
        print(classification_report(
            y_true, y_pred, target_names=class_names, digits=3
        ))

    # ── 3. Aggregate results ──────────────────────────────────────────────────
    print(f"{CYAN}{BOLD}[3/4] Comparing with classical ML …{RESET}\n")

    df_cnn = pd.DataFrame(results)

    # Add classical baselines for comparison chart
    df_comparison = pd.concat([
        df_cnn[["Model", "Accuracy", "F1 (weighted)"]],
        pd.DataFrame(CLASSICAL_BASELINES),
    ], ignore_index=True).sort_values("F1 (weighted)", ascending=False)

    # ── 4. Save outputs ──────────────────────────────────────────────────────
    print(f"{CYAN}{BOLD}[4/4] Saving results …{RESET}")
    suffix = f"_{args.tag}" if args.tag else ""

    # CSV
    csv_path = OUTPUT_DIR / f"benchmark_results{suffix}.csv"
    df_cnn.to_csv(csv_path, index=False)
    print(f"  {GREEN}✔  Results CSV: {csv_path}{RESET}")

    # Charts
    save_training_curves(all_histories, suffix)
    save_confusion_matrices(all_cms, class_names, suffix)
    save_comparison_chart(df_comparison, suffix)

    # ── Summary ───────────────────────────────────────────────────────────────
    width = 92
    print(f"\n{BOLD}{'═'*width}{RESET}")
    print(f"{BOLD}  CNN BENCHMARK — Sorted by F1 (weighted){RESET}")
    print(f"{BOLD}{'═'*width}{RESET}")
    print(
        f"  {'Model':<22} {'Accuracy':>9} {'F1':>8} "
        f"{'Time':>8} {'Latency':>12} {'Size':>10} {'Epochs':>7}"
    )
    print(f"  {'─'*22} {'─'*9} {'─'*8} {'─'*8} {'─'*12} {'─'*10} {'─'*7}")
    for _, row in df_cnn.sort_values("F1 (weighted)", ascending=False).iterrows():
        print(
            f"  {row['Model']:<22} "
            f"{row['Accuracy']:>9.3f} "
            f"{row['F1 (weighted)']:>8.3f} "
            f"{row['Train time (s)']:>6.0f} s "
            f"{row['Latency (ms/img)']:>9.3f} ms "
            f"{row['Model size (KB)']:>7.0f} KB "
            f"{row['Epochs trained']:>5}"
        )

    print(f"\n{BOLD}  vs Classical ML baselines:{RESET}")
    for bl in CLASSICAL_BASELINES:
        print(f"  {bl['Model']:<22}  acc={bl['Accuracy']:.3f}  f1={bl['F1 (weighted)']:.3f}")

    best = df_cnn.sort_values("F1 (weighted)", ascending=False).iloc[0]
    print(f"\n  {GREEN}{BOLD}Best CNN : {best['Model']}  —  "
          f"Accuracy: {best['Accuracy']:.1%}  F1: {best['F1 (weighted)']:.1%}{RESET}\n")


if __name__ == "__main__":
    main()
