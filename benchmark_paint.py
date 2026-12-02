#!/usr/bin/env python3
"""
benchmark_paint.py — Paint TYPE Classification Benchmark
=========================================================

Benchmarks multiple ML classifiers with hyperparameter grid search
(GridSearchCV, StratifiedKFold) on four paint types:
    * vinylique   — Peinture vinylique
    * stucco      — Peinture de type stucco
    * glycero     — Peinture glycerophtalique
    * khayal      — Peinture khayal

Features extracted per image (all via OpenCV — no scikit-image):
    * HOG  (Histogram of Oriented Gradients)  — shape / edge texture
    * Color Histogram (HSV, 3 channels)       — colour distribution
    * LBP  (Local Binary Patterns, uniform)   — surface micro-texture

Models benchmarked:
    KNN | Naive Bayes | Random Forest | SVM (RBF) | SVM (Linear)
    Logistic Regression | Decision Tree | XGBoost

Usage:
    python benchmark_paint.py                      # full GridSearchCV
    python benchmark_paint.py --no-grid            # fast run, fixed params
    python benchmark_paint.py --tag v2             # custom output tag
    python benchmark_paint.py --classes vinylique stucco  # subset of classes

Outputs (in outputs/):
    benchmark_paint_results_<tag>.csv
    benchmark_paint_params_<tag>.csv
    benchmark_paint_chart_<tag>.png
    benchmark_paint_radar_<tag>.png
    benchmark_paint_confusion_<tag>.png
    benchmark_paint_params_<tag>.png
    best_model_paint_<tag>.pkl

Pourquoi XGBoost n'etait pas la avant ?
    Le module xgboost n'etait pas installe dans l'environnement Python.
    Il est maintenant inclus. Installez-le avec : pip install xgboost

Author : ImageCap Internship
"""

from __future__ import annotations

import sys
import os

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

import time
import pickle
import argparse
import warnings
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

import cv2

from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
    _XGBOOST_AVAILABLE = True
except ImportError:
    _XGBOOST_AVAILABLE = False
    print("[!] XGBoost not found — run `pip install xgboost` to include it.")

from sklearn.model_selection import (
    train_test_split, GridSearchCV, StratifiedKFold
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix
)

warnings.filterwarnings("ignore")

# ANSI colours
BOLD   = "\033[1m"
GREEN  = "\033[92m"
CYAN   = "\033[96m"
YELLOW = "\033[93m"
RED    = "\033[91m"
RESET  = "\033[0m"

# Configuration
BASE_DIR   = Path(__file__).resolve().parent
RAW_DIR    = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

IMG_SIZE    = (128, 128)
TEST_SIZE   = 0.20
RANDOM_SEED = 42
CV_FOLDS    = 5

DEFAULT_CLASSES = ["vinylique", "stucco", "glycero", "khayal"]

CLASS_DISPLAY = {
    "vinylique": "Vinylique",
    "stucco":    "Stucco",
    "glycero":   "Glycerophtalique",
    "khayal":    "Khayal",
}


# =============================================================================
# 1. DATA LOADING
# =============================================================================

def load_dataset(classes: list[str]) -> tuple[list[np.ndarray], list[str]]:
    """
    Load images from data/raw/<class>/ for each class in `classes`.
    Returns (images, labels).
    """
    print(f"\n{CYAN}{BOLD}[1/4] Loading paint dataset ...{RESET}")
    EXTS = {".jpg", ".jpeg", ".png", ".jfif", ".bmp", ".webp", ".tiff"}

    images: list[np.ndarray] = []
    labels: list[str]        = []
    stats:  dict[str, int]   = {}

    for cls in classes:
        folder = RAW_DIR / cls
        if not folder.exists():
            print(f"  {YELLOW}WARNING: Folder not found: {folder}{RESET}")
            stats[cls] = 0
            continue

        files = [
            f for f in sorted(folder.iterdir())
            if f.is_file() and f.suffix.lower() in EXTS
        ]

        loaded = 0
        for f in files:
            img = cv2.imread(str(f))
            if img is None:
                continue
            images.append(cv2.resize(img, IMG_SIZE))
            labels.append(cls)
            loaded += 1

        stats[cls] = loaded

    print(f"\n  {'Class':<24} {'Folder':<12} {'Images':>8}")
    print(f"  {'─'*24} {'─'*12} {'─'*8}")
    for cls, n in stats.items():
        display = CLASS_DISPLAY.get(cls, cls)
        bar = chr(9608) * (n // 5)
        print(f"  {display:<24} {cls:<12} {n:>6}  {bar}")
    print(f"  {'─'*24} {'─'*12} {'─'*8}")
    total = sum(stats.values())
    print(f"  {'TOTAL':<24} {'':12} {total:>6}")
    print(f"\n  {GREEN}OK  {total} images loaded across {len(classes)} classes{RESET}\n")

    if total == 0:
        raise RuntimeError(
            f"No images found. Expected sub-folders: {classes} in {RAW_DIR}"
        )

    return images, labels


# =============================================================================
# 2. FEATURE EXTRACTION  (OpenCV only — HOG + HSV hist + LBP)
# =============================================================================

_HOG_CELL  = 16
_HOG_BLOCK = 2
_HOG_NBINS = 9

_hog_descriptor = cv2.HOGDescriptor(
    _winSize    = (IMG_SIZE[1], IMG_SIZE[0]),
    _blockSize  = (_HOG_BLOCK * _HOG_CELL, _HOG_BLOCK * _HOG_CELL),
    _blockStride= (_HOG_CELL, _HOG_CELL),
    _cellSize   = (_HOG_CELL, _HOG_CELL),
    _nbins      = _HOG_NBINS,
)

_LBP_P = 24
_LBP_R = 3


def _build_uniform_lut(P: int) -> np.ndarray:
    codes   = np.arange(2 ** P, dtype=np.uint32)
    shifted = ((codes << 1) | (codes >> (P - 1))) & ((2 ** P) - 1)
    xor     = codes ^ shifted

    def _popcount_u32(a):
        bc   = np.zeros(len(a), dtype=np.int32)
        lut8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)
        for shift in (0, 8, 16, 24):
            bc += lut8[(a >> shift) & 0xFF]
        return bc

    transitions = _popcount_u32(xor)
    return np.where(transitions <= 2, transitions, P + 1).astype(np.int32)


_LBP_LUT = _build_uniform_lut(_LBP_P)


def _lbp_opencv(gray: np.ndarray, P: int = _LBP_P, R: int = _LBP_R) -> np.ndarray:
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
    HOG + HSV Color Histogram + Uniform LBP per image.
    Returns X of shape (n_samples, n_features).
    HOG (1764) + HSV hist (96) + LBP hist (26) = 1886 features total.
    """
    print(f"{CYAN}{BOLD}[2/4] Extracting features (OpenCV) ...{RESET}")
    feature_vectors = []

    for i, img in enumerate(images):
        gray     = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hog_feat = _hog_descriptor.compute(gray).flatten()

        hsv      = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hist_h   = cv2.calcHist([hsv], [0], None, [32], [0, 180]).flatten()
        hist_s   = cv2.calcHist([hsv], [1], None, [32], [0, 256]).flatten()
        hist_v   = cv2.calcHist([hsv], [2], None, [32], [0, 256]).flatten()
        color_feat = np.concatenate([hist_h, hist_s, hist_v])

        lbp      = _lbp_opencv(gray)
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=26, range=(0, 26))
        lbp_feat = lbp_hist.astype(float)

        feature_vectors.append(np.concatenate([hog_feat, color_feat, lbp_feat]))

        if (i + 1) % 20 == 0 or (i + 1) == len(images):
            print(f"  {i+1}/{len(images)} images processed", end="\r")

    X = np.array(feature_vectors)
    print(f"\n  {GREEN}OK  Feature matrix: {X.shape[0]} samples x {X.shape[1]} features{RESET}\n")
    return X


# =============================================================================
# 3. MODEL DEFINITIONS — hyperparameter grids
# =============================================================================

def get_model_configs(n_classes: int, include_xgb: bool = True) -> list[dict]:
    """
    Return model config list.
    Each entry: name, estimator, param_grid (GridSearchCV), fixed (--no-grid).
    XGBoost is included only if the package is available AND include_xgb=True.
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
            "fixed": {"n_neighbors": 5, "metric": "euclidean", "weights": "uniform"},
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
                "n_estimators":      [50, 100, 200],
                "max_depth":         [None, 10, 20],
                "max_features":      ["sqrt", "log2"],
                "min_samples_split": [2, 5],
            },
            "fixed": {
                "n_estimators": 100, "max_depth": None,
                "max_features": "sqrt", "min_samples_split": 2,
            },
        },
        {
            "name": "SVM (RBF)",
            "estimator": SVC(kernel="rbf", random_state=RANDOM_SEED, probability=True),
            "param_grid": {
                "C":     [0.1, 1, 10, 100],
                "gamma": ["scale", "auto", 0.001, 0.01],
            },
            "fixed": {"C": 10, "gamma": "scale"},
        },
        {
            "name": "SVM (Linear)",
            "estimator": SVC(kernel="linear", random_state=RANDOM_SEED, probability=True),
            "param_grid": {
                "C": [0.01, 0.1, 1, 10],
            },
            "fixed": {"C": 1},
        },
        {
            "name": "Logistic Regression",
            "estimator": LogisticRegression(max_iter=2000, random_state=RANDOM_SEED),
            "param_grid": {
                "C":       [0.01, 0.1, 1, 10],
                "solver":  ["lbfgs", "saga"],
                "penalty": ["l2"],
            },
            "fixed": {"C": 1, "solver": "lbfgs", "penalty": "l2"},
        },
        {
            "name": "Decision Tree",
            "estimator": DecisionTreeClassifier(random_state=RANDOM_SEED),
            "param_grid": {
                "max_depth":         [None, 5, 10, 20],
                "criterion":         ["gini", "entropy"],
                "min_samples_split": [2, 5, 10],
            },
            "fixed": {"max_depth": None, "criterion": "gini", "min_samples_split": 2},
        },
    ]

    # XGBoost — inclus si disponible ET si --no-xgboost n'est pas passe
    if _XGBOOST_AVAILABLE and include_xgb:
        objective = "binary:logistic" if n_classes == 2 else "multi:softmax"
        xgb_extra = {"num_class": n_classes} if n_classes > 2 else {}
        configs.append({
            "name": "XGBoost",
            "estimator": XGBClassifier(
                objective    = objective,
                random_state = RANDOM_SEED,
                eval_metric  = "mlogloss",
                verbosity    = 0,
                n_jobs       = -1,
                **xgb_extra,
            ),
            "param_grid": {
                "n_estimators":      [100, 200, 300],
                "max_depth":         [3, 5, 7],
                "learning_rate":     [0.05, 0.1, 0.2],
                "subsample":         [0.8, 1.0],
                "colsample_bytree":  [0.8, 1.0],
                "reg_alpha":         [0, 0.1],
                "reg_lambda":        [1, 2],
            },
            "fixed": {
                "n_estimators": 200, "max_depth": 5,
                "learning_rate": 0.1, "subsample": 0.8,
                "colsample_bytree": 0.8,
            },
        })

    return configs


# =============================================================================
# 4. BENCHMARK WITH OPTIONAL GRID SEARCH
# =============================================================================

def run_benchmark(
    X_train: np.ndarray,
    X_test:  np.ndarray,
    y_train: np.ndarray,
    y_test:  np.ndarray,
    class_names: list[str],
    use_grid: bool,
    include_xgb: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict, object, str]:
    """
    Train and evaluate each model (optionally with GridSearchCV).

    Returns: df_results, df_params, all_cms, best_model, best_name
    """
    mode_str = f"GridSearchCV (cv={CV_FOLDS})" if use_grid else "fixed params"
    print(f"{CYAN}{BOLD}[3/4] Running benchmark ({mode_str}) ...{RESET}\n")

    n_classes = len(class_names)
    configs   = get_model_configs(n_classes, include_xgb=include_xgb)
    cv        = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    results    = []
    params_log = []
    all_cms    = {}
    best_f1    = -1.0
    best_model = None
    best_name  = ""

    for cfg in configs:
        name      = cfg["name"]
        estimator = cfg["estimator"]

        print(f"  {BOLD}{name:<22}{RESET}", end=" ... ", flush=True)
        t_start = time.perf_counter()

        if use_grid and cfg["param_grid"]:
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
            fitted_model = gs.best_estimator_
            best_params  = gs.best_params_
            cv_f1        = gs.best_score_
        else:
            try:
                estimator.set_params(**cfg["fixed"])
            except Exception:
                pass
            estimator.fit(X_train, y_train)
            fitted_model = estimator
            best_params  = cfg["fixed"]
            cv_f1        = None

        train_time = time.perf_counter() - t_start

        t0     = time.perf_counter()
        y_pred = fitted_model.predict(X_test)
        infer_time = (time.perf_counter() - t0) / len(X_test) * 1000

        acc = accuracy_score(y_test, y_pred)
        f1  = f1_score(y_test, y_pred, average="weighted")
        cm  = confusion_matrix(y_test, y_pred, labels=list(range(n_classes)))

        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
        recalls = cm_norm.diagonal()

        model_kb  = len(pickle.dumps(fitted_model)) / 1024
        all_cms[name] = cm

        if f1 > best_f1:
            best_f1    = f1
            best_model = fitted_model
            best_name  = name

        results.append({
            "Model":            name,
            "Accuracy":         round(acc, 4),
            "F1 (weighted)":    round(f1, 4),
            "CV F1 (best)":     round(cv_f1, 4) if cv_f1 is not None else "—",
            "Train time (s)":   round(train_time, 2),
            "Latency (ms/img)": round(infer_time, 3),
            "Model size (KB)":  round(model_kb, 1),
            **{f"Recall_{c}": round(recalls[i], 3) for i, c in enumerate(class_names)},
        })

        params_log.append({
            "Model":       name,
            "Best params": str(best_params),
            **{f"param_{k}": v for k, v in best_params.items()},
        })

        cv_str = f"  cv_F1={cv_f1:.3f}" if cv_f1 is not None else ""
        print(f"{GREEN}OK{RESET}  acc={acc:.3f}  f1={f1:.3f}{cv_str}  ({train_time:.1f}s)")

    df_results = (pd.DataFrame(results)
                  .sort_values("F1 (weighted)", ascending=False)
                  .reset_index(drop=True))
    df_params  = pd.DataFrame(params_log)
    return df_results, df_params, all_cms, best_model, best_name


# =============================================================================
# 5. VISUALISATION & REPORTING
# =============================================================================

def _make_bar_chart(df: pd.DataFrame, tag: str, suffix: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(
        f"Paint Type Classification — Model Benchmark  [{tag}]",
        fontsize=14, fontweight="bold"
    )
    palette = plt.cm.plasma(np.linspace(0.15, 0.85, len(df)))

    for ax, col, title in zip(
        axes,
        ["Accuracy", "F1 (weighted)"],
        ["Accuracy per Model", "Weighted F1 Score per Model"],
    ):
        ax.barh(df["Model"], df[col], color=palette)
        ax.set_xlabel(col, fontsize=11)
        ax.set_title(title, fontweight="bold", fontsize=12)
        ax.set_xlim(0, 1.08)
        ax.axvline(x=df[col].max(), color="red", lw=1, ls="--", alpha=0.4,
                   label=f"Best: {df[col].max():.3f}")
        for i, v in enumerate(df[col]):
            ax.text(v + 0.008, i, f"{v:.3f}", va="center", fontsize=9)
        ax.legend(fontsize=8)

    plt.tight_layout()
    path = OUTPUT_DIR / f"benchmark_paint_chart{suffix}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  {GREEN}OK  Bar chart:          {path}{RESET}")


def _make_radar_chart(df: pd.DataFrame, tag: str, suffix: str) -> None:
    """
    Radar / spider chart comparing models across:
        Accuracy, F1, Speed (inverted latency), Compactness (inverted size)
    """
    metrics = ["Accuracy", "F1 (weighted)", "Speed", "Compactness"]

    df = df.copy()
    lat_vals  = df["Latency (ms/img)"].replace("—", np.nan).astype(float)
    size_vals = df["Model size (KB)"].replace("—", np.nan).astype(float)
    max_lat   = lat_vals.max()
    max_size  = size_vals.max()
    df["Speed"]       = 1.0 - lat_vals / (max_lat + 1e-9)
    df["Compactness"] = 1.0 - size_vals / (max_size + 1e-9)

    N      = len(metrics)
    angles = [n / N * 2 * math.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.set_theta_offset(math.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, size=11, fontweight="bold")
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], size=8, color="grey")
    ax.grid(color="grey", linestyle="--", alpha=0.4)

    colors = plt.cm.tab10(np.linspace(0, 1, len(df)))

    for i, (_, row) in enumerate(df.iterrows()):
        values = [row[m] for m in metrics]
        values += values[:1]
        ax.plot(angles, values, "o-", lw=2, color=colors[i], label=row["Model"])
        ax.fill(angles, values, alpha=0.07, color=colors[i])

    ax.set_title(
        f"Model Comparison — Paint Types  [{tag}]",
        fontsize=13, fontweight="bold", pad=20,
    )
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=9)

    plt.tight_layout()
    path = OUTPUT_DIR / f"benchmark_paint_radar{suffix}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  {GREEN}OK  Radar chart:        {path}{RESET}")


def _make_confusion_matrices(
    all_cms: dict,
    class_names: list[str],
    tag: str,
    suffix: str,
) -> None:
    n    = len(all_cms)
    cols = 4
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4.5))
    axes = axes.flatten() if n > 1 else [axes]
    fig.suptitle(
        f"Confusion Matrices — Paint Type Classification  [{tag}]",
        fontsize=14, fontweight="bold",
    )

    display_names = [CLASS_DISPLAY.get(c, c) for c in class_names]

    for idx, (name, cm) in enumerate(all_cms.items()):
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
        annot   = np.array([
            [f"{cm[r,c]}\n({cm_norm[r,c]:.0%})"
             for c in range(len(class_names))]
            for r in range(len(class_names))
        ])
        sns.heatmap(
            cm_norm, annot=annot, fmt="", cmap="Blues",
            xticklabels=display_names, yticklabels=display_names,
            ax=axes[idx], vmin=0, vmax=1,
        )
        axes[idx].set_title(name, fontsize=10, fontweight="bold")
        axes[idx].set_xlabel("Predicted", fontsize=9)
        axes[idx].set_ylabel("True", fontsize=9)
        axes[idx].tick_params(axis="x", rotation=30, labelsize=8)
        axes[idx].tick_params(axis="y", rotation=0,  labelsize=8)

    for idx in range(n, len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()
    path = OUTPUT_DIR / f"benchmark_paint_confusion{suffix}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  {GREEN}OK  Confusion matrices: {path}{RESET}")


def _make_params_table(df_params: pd.DataFrame, suffix: str) -> None:
    fig, ax = plt.subplots(figsize=(14, max(3, len(df_params) * 0.8 + 1.2)))
    ax.axis("off")

    rows_data = [[r["Model"], r["Best params"]] for _, r in df_params.iterrows()]
    tbl = ax.table(
        cellText  = rows_data,
        colLabels = ["Model", "Best hyperparameters (GridSearchCV)"],
        cellLoc   = "left",
        loc       = "center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.auto_set_column_width([0, 1])

    for col in range(2):
        tbl[(0, col)].set_facecolor("#1a1a2e")
        tbl[(0, col)].set_text_props(color="white", fontweight="bold")
    for row in range(1, len(rows_data) + 1):
        bg = "#eaf0fb" if row % 2 == 0 else "white"
        for col in range(2):
            tbl[(row, col)].set_facecolor(bg)

    ax.set_title(
        "Best Hyperparameters per Model — Paint Classification",
        fontweight="bold", pad=12,
    )
    plt.tight_layout()
    path = OUTPUT_DIR / f"benchmark_paint_params{suffix}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  {GREEN}OK  Params table:       {path}{RESET}")


def save_results(
    df_results:  pd.DataFrame,
    df_params:   pd.DataFrame,
    all_cms:     dict,
    class_names: list[str],
    best_model:  object,
    scaler:      StandardScaler,
    tag:         str,
    use_grid:    bool,
) -> None:
    print(f"\n{CYAN}{BOLD}[4/4] Saving results ...{RESET}")
    suffix = f"_{tag}" if tag else ""

    csv_path = OUTPUT_DIR / f"benchmark_paint_results{suffix}.csv"
    df_results.to_csv(csv_path, index=False)
    print(f"  {GREEN}OK  Results CSV:        {csv_path}{RESET}")

    if use_grid:
        params_csv = OUTPUT_DIR / f"benchmark_paint_params{suffix}.csv"
        df_params.to_csv(params_csv, index=False)
        print(f"  {GREEN}OK  Params CSV:         {params_csv}{RESET}")

    _make_bar_chart(df_results, tag, suffix)
    _make_radar_chart(df_results, tag, suffix)
    _make_confusion_matrices(all_cms, class_names, tag, suffix)
    if use_grid:
        _make_params_table(df_params, suffix)

    # Bundle: model + scaler + class list → one pickle
    pkl_path = OUTPUT_DIR / f"best_model_paint{suffix}.pkl"
    bundle   = {"model": best_model, "scaler": scaler, "classes": class_names}
    with open(pkl_path, "wb") as f:
        pickle.dump(bundle, f)
    print(f"  {GREEN}OK  Best model pickle:  {pkl_path}{RESET}")


# =============================================================================
# 6. CONSOLE SUMMARY
# =============================================================================

def print_summary(
    df: pd.DataFrame,
    df_params: pd.DataFrame,
    class_names: list[str],
    use_grid: bool,
) -> None:
    width = 95
    print(f"\n{BOLD}{'='*width}{RESET}")
    print(f"{BOLD}  PAINT TYPE BENCHMARK — Sorted by F1 (weighted){RESET}")
    print(f"{BOLD}{'='*width}{RESET}")
    print(
        f"  {'Model':<22} {'Accuracy':>9} {'F1':>8} "
        f"{'CV F1':>8} {'Latency':>12} {'Size':>10}"
    )
    print(f"  {'-'*22} {'-'*9} {'-'*8} {'-'*8} {'-'*12} {'-'*10}")

    for i, (_, row) in enumerate(df.iterrows()):
        marker = f"{GREEN}*{RESET}" if i == 0 else " "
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

    print(f"{BOLD}{'='*width}{RESET}\n")

    best = df.iloc[0]
    print(f"  {GREEN}{BOLD}Best model : {best['Model']}{RESET}")
    print(
        f"  Accuracy  : {best['Accuracy']:.1%}  |  "
        f"F1 : {best['F1 (weighted)']:.1%}  |  "
        f"Latency : {best['Latency (ms/img)']:.2f} ms/img\n"
    )

    recall_cols = [c for c in df.columns if c.startswith("Recall_")]
    if recall_cols:
        print(f"  {BOLD}Per-class recall (best model):{RESET}")
        for col in recall_cols:
            cls     = col.replace("Recall_", "")
            display = CLASS_DISPLAY.get(cls, cls)
            val     = best[col]
            bar     = chr(9608) * int(val * 20)
            print(f"    {display:<24} {val:.3f}  {bar}")
        print()

    if use_grid and not df_params.empty:
        print(f"  {BOLD}Best hyperparameters found:{RESET}")
        for _, row in df_params.iterrows():
            print(f"    {row['Model']:<24} -> {row['Best params']}")
        print()


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark ML classifiers for paint-type classification "
            "(vinylique / stucco / glycero / khayal) with optional GridSearchCV.\n"
            "XGBoost is automatically included when the xgboost package is installed."
        )
    )
    parser.add_argument(
        "--classes", nargs="+", default=DEFAULT_CLASSES,
        help=f"Sub-folder names in data/raw/ (default: {' '.join(DEFAULT_CLASSES)})",
    )
    parser.add_argument(
        "--tag", type=str, default="paint_v1",
        help="Tag appended to all output filenames (default: paint_v1)",
    )
    parser.add_argument(
        "--no-grid", dest="use_grid", action="store_false",
        help="Skip GridSearchCV — use fixed default parameters (much faster)",
    )
    parser.add_argument(
        "--no-xgboost", dest="include_xgb", action="store_false",
        help="Exclude XGBoost from the benchmark (useful when its grid search is too slow)",
    )
    parser.set_defaults(use_grid=True, include_xgb=True)
    args = parser.parse_args()

    print(f"\n{CYAN}{BOLD}{'='*65}{RESET}")
    print(f"{CYAN}{BOLD}  Paint Type Classification — Benchmark{RESET}")
    print(f"{CYAN}{BOLD}  Tag     : {args.tag}{RESET}")
    print(f"{CYAN}{BOLD}  Classes : {', '.join(args.classes)}{RESET}")
    mode = f"GridSearchCV (cv={CV_FOLDS})" if args.use_grid else "Fixed params"
    print(f"{CYAN}{BOLD}  Mode    : {mode}{RESET}")
    if not _XGBOOST_AVAILABLE:
        xgb_status = "NO  (pip install xgboost)"
    elif not args.include_xgb:
        xgb_status = "excluded (--no-xgboost)"
    else:
        xgb_status = "YES (included)"
    print(f"{CYAN}{BOLD}  XGBoost : {xgb_status}{RESET}")
    print(f"{CYAN}{BOLD}{'='*65}{RESET}")

    images, labels = load_dataset(args.classes)
    X = extract_features(images)

    le = LabelEncoder()
    y  = le.fit_transform(labels)
    class_names = list(le.classes_)

    dist = {CLASS_DISPLAY.get(c, c): int((y == i).sum())
            for i, c in enumerate(class_names)}
    print(f"  Class distribution : {dist}\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size    = TEST_SIZE,
        random_state = RANDOM_SEED,
        stratify     = y,
    )
    print(f"  Train : {len(X_train)} samples | Test : {len(X_test)} samples\n")

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    df_results, df_params, all_cms, best_model, best_name = run_benchmark(
        X_train, X_test, y_train, y_test,
        class_names, args.use_grid,
        include_xgb=args.include_xgb,
    )

    save_results(
        df_results, df_params, all_cms,
        class_names, best_model, scaler,
        args.tag, args.use_grid,
    )

    print_summary(df_results, df_params, class_names, args.use_grid)

    print(f"  {GREEN}{BOLD}Done! All outputs saved to: {OUTPUT_DIR.resolve()}{RESET}\n")


if __name__ == "__main__":
    main()
