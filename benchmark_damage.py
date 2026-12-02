#!/usr/bin/env python3
"""
benchmark_damage.py — Wall / Roof Damage Classification Benchmark
==================================================================

Benchmarks multiple ML classifiers on wall/roof damage images with a full
hyperparameter grid search (GridSearchCV, cv=5) for each algorithm.

Classes (sub-folders of data/raw/ passed via --classes):
    • cracks           — surface cracks / fissures
    • humidity         — humidity stains / mould
    • peeling_spalling — paint peeling / spalling

Features extracted per image (all via OpenCV):
    • HOG  (Histogram of Oriented Gradients)  — shape/texture
    • Color Histogram (HSV)                   — color distribution
    • LBP  (Local Binary Patterns)            — surface micro-texture

Usage:
    python benchmark_damage.py --tag damage_v1
    python benchmark_damage.py --classes cracks humidity peeling_spalling --tag damage_v1
    python benchmark_damage.py --no-grid   # fast run, fixed params

Output (in outputs/):
    benchmark_results_<tag>.csv          — accuracy / F1 / latency per model
    benchmark_params_<tag>.csv           — best hyper-params found per model
    benchmark_chart_<tag>.png            — accuracy & F1 bar chart
    benchmark_confusion_matrices_<tag>.png

Author : ImageCap Internship
"""

from __future__ import annotations

import sys
import os

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

import time
import pickle
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Image processing — OpenCV only
import cv2

# ML
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

# Evaluation & tuning
from sklearn.model_selection import (
    train_test_split, GridSearchCV, StratifiedKFold
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix
)
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# ANSI colours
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

IMG_SIZE    = (128, 128)   # resize target
TEST_SIZE   = 0.20         # 80/20 split
RANDOM_SEED = 42
CV_FOLDS    = 5            # stratified k-fold for GridSearchCV

DEFAULT_CLASSES = ["cracks", "humidity", "peeling_spalling"]

# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_dataset(classes: list[str]) -> tuple[list[np.ndarray], list[str]]:
    """
    Load images from data/raw/<class>/ for each class in `classes`.

    Returns
    -------
    images : list of np.ndarray  (H, W, 3) BGR
    labels : list of str         class name for each image
    """
    print(f"\n{CYAN}{BOLD}[1/4] Loading damage dataset …{RESET}")
    EXTS = {".jpg", ".jpeg", ".png", ".jfif", ".bmp", ".webp"}

    images, labels = [], []
    stats: dict[str, int] = {}

    for cls in classes:
        folder = RAW_DIR / cls
        if not folder.exists():
            print(f"  {YELLOW}⚠  Folder not found: {folder}{RESET}")
            stats[cls] = 0
            continue

        files = [f for f in sorted(folder.iterdir())
                 if f.is_file() and f.suffix.lower() in EXTS]

        loaded = 0
        for f in files:
            img = cv2.imread(str(f))
            if img is None:
                continue
            images.append(cv2.resize(img, IMG_SIZE))
            labels.append(cls)
            loaded += 1

        stats[cls] = loaded

    # ── Summary table ─────────────────────────────────────────────────────────
    print(f"\n  {'Class':<22} {'Images':>8}")
    print(f"  {'─'*22} {'─'*8}")
    for cls, n in stats.items():
        bar = "█" * (n // 5)
        print(f"  {cls:<22} {n:>6}  {bar}")
    print(f"  {'─'*22} {'─'*8}")
    total = sum(stats.values())
    print(f"  {'TOTAL':<22} {total:>6}")
    print(f"\n  {GREEN}✔  {total} images loaded across {len(classes)} classes{RESET}\n")

    return images, labels


# ─────────────────────────────────────────────────────────────────────────────
# 2. FEATURE EXTRACTION  (OpenCV — HOG + HSV hist + LBP)
# ─────────────────────────────────────────────────────────────────────────────

_HOG_CELL  = 16
_HOG_BLOCK = 2
_HOG_NBINS = 9

_hog_descriptor = cv2.HOGDescriptor(
    _winSize   = (IMG_SIZE[1], IMG_SIZE[0]),
    _blockSize = (_HOG_BLOCK * _HOG_CELL, _HOG_BLOCK * _HOG_CELL),
    _blockStride = (_HOG_CELL, _HOG_CELL),
    _cellSize  = (_HOG_CELL, _HOG_CELL),
    _nbins     = _HOG_NBINS,
)

_LBP_P = 24
_LBP_R = 3


def _build_uniform_lut(P: int) -> np.ndarray:
    """Pre-build the uniform-LBP look-up table (vectorised, built once)."""
    codes   = np.arange(2 ** P, dtype=np.uint32)
    shifted = ((codes << 1) | (codes >> (P - 1))) & ((2 ** P) - 1)
    xor     = codes ^ shifted

    def _popcount_u32(a: np.ndarray) -> np.ndarray:
        bc = np.zeros(len(a), dtype=np.int32)
        lut8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)
        for shift in (0, 8, 16, 24):
            bc += lut8[(a >> shift) & 0xFF]
        return bc

    transitions = _popcount_u32(xor)
    return np.where(transitions <= 2, transitions, P + 1).astype(np.int32)


_LBP_LUT = _build_uniform_lut(_LBP_P)


def _lbp_opencv(gray: np.ndarray, P: int = _LBP_P, R: int = _LBP_R) -> np.ndarray:
    """Uniform LBP via pure OpenCV bilinear interpolation (P neighbours, radius R)."""
    h, w    = gray.shape
    gray_f  = gray.astype(np.float32)
    pattern = np.zeros((h, w), dtype=np.int32)

    grid_x = np.tile(np.arange(w, dtype=np.float32)[None, :], (h, 1))
    grid_y = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w))

    for p in range(P):
        angle = 2.0 * np.pi * p / P
        map_x = grid_x + np.float32(R * np.cos(angle))
        map_y = grid_y - np.float32(R * np.sin(angle))
        neighbour = cv2.remap(
            gray_f, map_x, map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        pattern += (neighbour >= gray_f).astype(np.int32) << p

    return _LBP_LUT[pattern].astype(np.float64)


def extract_features(images: list[np.ndarray]) -> np.ndarray:
    """
    HOG + HSV Color Histogram + LBP per image.
    Returns X of shape (n_samples, n_features).
    """
    print(f"{CYAN}{BOLD}[2/4] Extracting features (OpenCV) …{RESET}")
    feature_vectors = []

    for i, img in enumerate(images):
        # HOG
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hog_feat = _hog_descriptor.compute(gray).flatten()

        # HSV color histogram
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hist_h = cv2.calcHist([hsv], [0], None, [32], [0, 180]).flatten()
        hist_s = cv2.calcHist([hsv], [1], None, [32], [0, 256]).flatten()
        hist_v = cv2.calcHist([hsv], [2], None, [32], [0, 256]).flatten()
        color_feat = np.concatenate([hist_h, hist_s, hist_v])

        # LBP
        lbp = _lbp_opencv(gray)
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=26, range=(0, 26))
        lbp_feat = lbp_hist.astype(float)

        feature_vectors.append(np.concatenate([hog_feat, color_feat, lbp_feat]))

        if (i + 1) % 20 == 0 or (i + 1) == len(images):
            print(f"  {i+1}/{len(images)} images processed", end="\r")

    X = np.array(feature_vectors)
    print(f"\n  {GREEN}✔  Feature matrix: {X.shape[0]} × {X.shape[1]}{RESET}\n")
    return X


# ─────────────────────────────────────────────────────────────────────────────
# 3. MODEL DEFINITIONS — fixed params + grid params
# ─────────────────────────────────────────────────────────────────────────────

def get_model_configs(use_grid: bool) -> list[dict]:
    """
    Return list of dicts:
        name       : display name
        estimator  : sklearn estimator
        param_grid : hyperparameter grid (empty dict if use_grid=False)
        fixed      : dict of params used when use_grid=False
    """
    configs = [
        {
            "name": "KNN",
            "estimator": KNeighborsClassifier(),
            "param_grid": {
                "n_neighbors": [3, 5, 7, 11, 15],
                "metric":      ["euclidean", "manhattan", "cosine"],
                "weights":     ["uniform", "distance"],
            },
            "fixed": {"n_neighbors": 5, "metric": "euclidean"},
        },
        {
            "name": "Naive Bayes",
            "estimator": GaussianNB(),
            "param_grid": {
                "var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6, 1e-5],
            },
            "fixed": {"var_smoothing": 1e-9},
        },
        {
            "name": "Random Forest",
            "estimator": RandomForestClassifier(random_state=RANDOM_SEED),
            "param_grid": {
                "n_estimators": [50, 100, 200],
                "max_depth":    [None, 10, 20],
                "max_features": ["sqrt", "log2"],
            },
            "fixed": {"n_estimators": 100, "max_depth": None, "max_features": "sqrt"},
        },
        {
            "name": "SVM (RBF)",
            "estimator": SVC(kernel="rbf", random_state=RANDOM_SEED),
            "param_grid": {
                "C":     [0.1, 1, 10, 100],
                "gamma": ["scale", "auto", 0.001, 0.01],
            },
            "fixed": {"C": 10, "gamma": "scale"},
        },
        {
            "name": "SVM (Linear)",
            "estimator": SVC(kernel="linear", random_state=RANDOM_SEED),
            "param_grid": {
                "C": [0.01, 0.1, 1, 10],
            },
            "fixed": {"C": 1},
        },
        {
            "name": "Logistic Regression",
            "estimator": LogisticRegression(max_iter=2000, random_state=RANDOM_SEED),
            "param_grid": {
                "C":      [0.01, 0.1, 1, 10],
                "solver": ["lbfgs", "saga"],
                "penalty": ["l2"],
            },
            "fixed": {"C": 1, "solver": "lbfgs"},
        },
        {
            "name": "Decision Tree",
            "estimator": DecisionTreeClassifier(random_state=RANDOM_SEED),
            "param_grid": {
                "max_depth":    [None, 5, 10, 20],
                "criterion":    ["gini", "entropy"],
                "min_samples_split": [2, 5, 10],
            },
            "fixed": {"max_depth": None, "criterion": "gini"},
        },
    ]
    return configs


# ─────────────────────────────────────────────────────────────────────────────
# 4. BENCHMARK WITH OPTIONAL GRID SEARCH
# ─────────────────────────────────────────────────────────────────────────────

def run_benchmark(
    X_train: np.ndarray,
    X_test:  np.ndarray,
    y_train: np.ndarray,
    y_test:  np.ndarray,
    class_names: list[str],
    use_grid: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Train and evaluate each model (optionally with GridSearchCV).

    Returns
    -------
    df_results  : per-model metrics (accuracy, F1, latency, size)
    df_params   : best hyperparams per model (only when use_grid=True)
    all_cms     : confusion matrices dict
    """
    print(f"{CYAN}{BOLD}[3/4] Running benchmark "
          f"{'(GridSearchCV cv=' + str(CV_FOLDS) + ')' if use_grid else '(fixed params)'}…{RESET}\n")

    configs  = get_model_configs(use_grid)
    cv       = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    results   = []
    params_log = []
    all_cms   = {}

    for cfg in configs:
        name      = cfg["name"]
        estimator = cfg["estimator"]

        print(f"  {BOLD}{name}{RESET}", end=" … ", flush=True)
        t_start = time.perf_counter()

        if use_grid and cfg["param_grid"]:
            # ── Grid Search ───────────────────────────────────────────────────
            gs = GridSearchCV(
                estimator  = estimator,
                param_grid = cfg["param_grid"],
                cv         = cv,
                scoring    = "f1_weighted",
                n_jobs     = -1,
                refit      = True,
                verbose    = 0,
            )
            gs.fit(X_train, y_train)
            best_model  = gs.best_estimator_
            best_params = gs.best_params_
            cv_f1       = gs.best_score_
        else:
            # ── Fixed params ──────────────────────────────────────────────────
            estimator.set_params(**cfg["fixed"])
            estimator.fit(X_train, y_train)
            best_model  = estimator
            best_params = cfg["fixed"]
            cv_f1       = None

        train_time = time.perf_counter() - t_start

        # ── Inference ─────────────────────────────────────────────────────────
        t0     = time.perf_counter()
        y_pred = best_model.predict(X_test)
        infer_time = (time.perf_counter() - t0) / len(X_test) * 1000  # ms/image

        # ── Metrics ───────────────────────────────────────────────────────────
        acc = accuracy_score(y_test, y_pred)
        f1  = f1_score(y_test, y_pred, average="weighted")
        cm  = confusion_matrix(y_test, y_pred, labels=list(range(len(class_names))))

        model_kb = len(pickle.dumps(best_model)) / 1024
        all_cms[name] = cm

        results.append({
            "Model":             name,
            "Accuracy":          round(acc, 4),
            "F1 (weighted)":     round(f1, 4),
            "CV F1 (best)":      round(cv_f1, 4) if cv_f1 is not None else "—",
            "Train time (s)":    round(train_time, 2),
            "Latency (ms/img)":  round(infer_time, 3),
            "Model size (KB)":   round(model_kb, 1),
        })

        params_log.append({
            "Model":        name,
            "Best params":  str(best_params),
            **{f"param_{k}": v for k, v in best_params.items()},
        })

        cv_str = f"  cv_F1={cv_f1:.3f}" if cv_f1 is not None else ""
        print(f"{GREEN}✔{RESET}  acc={acc:.3f}  f1={f1:.3f}{cv_str}  "
              f"({train_time:.1f}s)")

    df_results = pd.DataFrame(results).sort_values("F1 (weighted)", ascending=False)
    df_params  = pd.DataFrame(params_log)
    return df_results, df_params, all_cms


# ─────────────────────────────────────────────────────────────────────────────
# 5. VISUALISATION & REPORTING
# ─────────────────────────────────────────────────────────────────────────────

def _make_bar_chart(df: pd.DataFrame, suffix: str) -> None:
    """Horizontal bar chart: Accuracy & F1 side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle(
        "Damage Classification — Model Benchmark (damage_v1)",
        fontsize=14, fontweight="bold"
    )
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
    print(f"  {GREEN}✔  Chart saved: {path}{RESET}")


def _make_confusion_matrices(
    all_cms: dict, class_names: list[str], suffix: str
) -> None:
    """Grid of confusion matrices, one per model."""
    n = len(all_cms)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4.5))
    axes = axes.flatten()
    fig.suptitle(
        "Confusion Matrices — Damage Classification",
        fontsize=14, fontweight="bold"
    )

    # Normalised class names for display
    display_names = [c.replace("_", "\n") for c in class_names]

    for idx, (name, cm) in enumerate(all_cms.items()):
        # Also show row-normalised (recall) in annotation
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
        annot = np.array(
            [[f"{cm[r,c]}\n({cm_norm[r,c]:.0%})" for c in range(len(class_names))]
             for r in range(len(class_names))]
        )
        sns.heatmap(
            cm_norm, annot=annot, fmt="", cmap="Blues",
            xticklabels=display_names, yticklabels=display_names,
            ax=axes[idx], vmin=0, vmax=1,
        )
        axes[idx].set_title(name, fontsize=10, fontweight="bold")
        axes[idx].set_xlabel("Predicted")
        axes[idx].set_ylabel("True")

    for idx in range(n, len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()
    path = OUTPUT_DIR / f"benchmark_confusion_matrices{suffix}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  {GREEN}✔  Confusion matrices saved: {path}{RESET}")


def _make_params_heatmap(df_params: pd.DataFrame, suffix: str) -> None:
    """
    Simple table-style figure showing best hyperparams per model.
    Only the 'Model' and 'Best params' columns are used.
    """
    fig, ax = plt.subplots(figsize=(12, max(3, len(df_params) * 0.7 + 1)))
    ax.axis("off")

    rows_data = [[r["Model"], r["Best params"]] for _, r in df_params.iterrows()]
    tbl = ax.table(
        cellText=rows_data,
        colLabels=["Model", "Best hyperparameters (GridSearchCV)"],
        cellLoc="left",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.auto_set_column_width([0, 1])

    # Header style
    for col in range(2):
        tbl[(0, col)].set_facecolor("#2d2d2d")
        tbl[(0, col)].set_text_props(color="white", fontweight="bold")

    # Alternating row colours
    for row in range(1, len(rows_data) + 1):
        bg = "#f5f5f5" if row % 2 == 0 else "white"
        for col in range(2):
            tbl[(row, col)].set_facecolor(bg)

    ax.set_title("Best Hyperparameters per Model", fontweight="bold", pad=12)
    plt.tight_layout()
    path = OUTPUT_DIR / f"benchmark_params{suffix}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  {GREEN}✔  Params table saved: {path}{RESET}")


def save_results(
    df_results: pd.DataFrame,
    df_params:  pd.DataFrame,
    all_cms:    dict,
    class_names: list[str],
    tag: str,
    use_grid: bool,
) -> None:
    """Save all CSVs and PNGs."""
    print(f"\n{CYAN}{BOLD}[4/4] Saving results …{RESET}")
    suffix = f"_{tag}" if tag else ""

    # CSV — metrics
    csv_path = OUTPUT_DIR / f"benchmark_results{suffix}.csv"
    df_results.to_csv(csv_path, index=False)
    print(f"  {GREEN}✔  Results CSV: {csv_path}{RESET}")

    # CSV — best params
    if use_grid:
        params_path = OUTPUT_DIR / f"benchmark_params{suffix}.csv"
        df_params.to_csv(params_path, index=False)
        print(f"  {GREEN}✔  Params  CSV: {params_path}{RESET}")

    _make_bar_chart(df_results, suffix)
    _make_confusion_matrices(all_cms, class_names, suffix)
    if use_grid:
        _make_params_heatmap(df_params, suffix)


# ─────────────────────────────────────────────────────────────────────────────
# 6. CONSOLE SUMMARY
# ─────────────────────────────────────────────────────────────────────────────

def print_summary(df: pd.DataFrame, df_params: pd.DataFrame, use_grid: bool) -> None:
    """Pretty-print the benchmark table and best model."""
    width = 88
    print(f"\n{BOLD}{'═'*width}{RESET}")
    print(f"{BOLD}  DAMAGE BENCHMARK — Sorted by F1 (weighted){RESET}")
    print(f"{BOLD}{'═'*width}{RESET}")
    print(
        f"  {'Model':<22} {'Accuracy':>9} {'F1':>8} "
        f"{'CV F1':>8} {'Latency':>12} {'Size':>10}"
    )
    print(f"  {'─'*22} {'─'*9} {'─'*8} {'─'*8} {'─'*12} {'─'*10}")

    for i, (_, row) in enumerate(df.iterrows()):
        marker = f"{GREEN}★{RESET}" if i == 0 else " "
        cv_f1  = row["CV F1 (best)"]
        cv_str = f"{cv_f1:>8.3f}" if isinstance(cv_f1, float) else f"{'—':>8}"
        print(
            f"{marker} {row['Model']:<22} "
            f"{row['Accuracy']:>9.3f} "
            f"{row['F1 (weighted)']:>8.3f} "
            f"{cv_str} "
            f"{row['Latency (ms/img)']:>9.3f} ms "
            f"{row['Model size (KB)']:>7.1f} KB"
        )

    print(f"{BOLD}{'═'*width}{RESET}\n")
    best = df.iloc[0]
    print(f"  {GREEN}{BOLD}Best model : {best['Model']}{RESET}")
    print(f"  Accuracy  : {best['Accuracy']:.1%}  "
          f"F1 : {best['F1 (weighted)']:.1%}  "
          f"Latency : {best['Latency (ms/img)']:.2f} ms/img\n")

    if use_grid and not df_params.empty:
        print(f"{BOLD}  Best hyperparameters:{RESET}")
        for _, row in df_params.iterrows():
            print(f"    {row['Model']:<24} → {row['Best params']}")
        print()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Damage classification benchmark with hyperparameter grid search."
    )
    parser.add_argument(
        "--classes", nargs="+", default=DEFAULT_CLASSES,
        help=f"Sub-folders of data/raw/ to use as classes "
             f"(default: {' '.join(DEFAULT_CLASSES)})"
    )
    parser.add_argument(
        "--tag", type=str, default="damage_v1",
        help="Tag appended to output filenames (default: damage_v1)"
    )
    parser.add_argument(
        "--no-grid", dest="use_grid", action="store_false",
        help="Skip GridSearchCV and use fixed default parameters (faster)"
    )
    parser.set_defaults(use_grid=True)
    args = parser.parse_args()

    # ── Header ────────────────────────────────────────────────────────────────
    print(f"\n{CYAN}{BOLD}{'═'*65}{RESET}")
    print(f"{CYAN}{BOLD}  Damage Classification Benchmark{RESET}")
    print(f"{CYAN}{BOLD}  Tag     : {args.tag}{RESET}")
    print(f"{CYAN}{BOLD}  Classes : {', '.join(args.classes)}{RESET}")
    print(f"{CYAN}{BOLD}  Mode    : {'GridSearchCV (cv=' + str(CV_FOLDS) + ')' if args.use_grid else 'Fixed params'}{RESET}")
    print(f"{CYAN}{BOLD}{'═'*65}{RESET}")

    # 1. Load
    images, labels = load_dataset(args.classes)
    if not images:
        print(f"{RED}No images found. Check data/raw/ sub-folders.{RESET}")
        return

    # 2. Features
    X = extract_features(images)

    # 3. Encode & split
    le = LabelEncoder()
    y  = le.fit_transform(labels)
    class_names = list(le.classes_)

    dist = {c: int((y == i).sum()) for i, c in enumerate(class_names)}
    print(f"  Class distribution : {dist}\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y,
    )
    print(f"  Train : {len(X_train)} samples | Test : {len(X_test)} samples\n")

    # Scale (critical for SVM, KNN, LR)
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # 4. Benchmark
    df_results, df_params, all_cms = run_benchmark(
        X_train, X_test, y_train, y_test,
        class_names, args.use_grid,
    )

    # 5. Save & display
    save_results(df_results, df_params, all_cms, class_names, args.tag, args.use_grid)
    print_summary(df_results, df_params, args.use_grid)


if __name__ == "__main__":
    main()
