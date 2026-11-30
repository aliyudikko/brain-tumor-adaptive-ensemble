## FILE: src/metrics.py

"""Metrics, calibration, attention analysis and plotting."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support, roc_auc_score, roc_curve,
)

ATTN_KEYS = ("alpha_D", "alpha_E", "alpha_C")
ATTN_NAMES = ("DenseNet201", "EfficientNetV2-S", "ConvNeXt-Tiny")


def to_serializable(obj: Any) -> Any:
    """Recursively convert numpy types / NaN into JSON-safe values (NaN -> None)."""
    if isinstance(obj, dict):
        return {str(k): to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_serializable(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return None if math.isnan(float(obj)) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


# --------------------------------------------------------------------------- #
# Scalar metrics
# --------------------------------------------------------------------------- #
def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    """Top-label Expected Calibration Error with equal-width confidence bins."""
    conf = y_prob.max(axis=1)
    correct = (y_prob.argmax(axis=1) == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Multiclass Brier score (mean over samples of the squared error summed over classes)."""
    onehot = np.eye(y_prob.shape[1])[y_true]
    return float(np.mean(np.sum((y_prob - onehot) ** 2, axis=1)))


def negative_log_likelihood(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-12) -> float:
    """Mean negative log-likelihood of the true class."""
    p = np.clip(y_prob[np.arange(len(y_true)), y_true], eps, 1.0)
    return float(-np.mean(np.log(p)))


def multiclass_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    """One-vs-rest ROC-AUC (macro and support-weighted). Degenerate classes are skipped safely."""
    n, k = y_prob.shape
    onehot = np.eye(k)[y_true]
    per_class = np.full(k, np.nan)
    support = onehot.sum(axis=0)
    for c in range(k):
        if 0 < support[c] < n:
            per_class[c] = roc_auc_score(onehot[:, c], y_prob[:, c])
    valid = ~np.isnan(per_class)
    if not valid.any():
        return {"macro": float("nan"), "weighted": float("nan"), "per_class": per_class}
    return {
        "macro": float(np.mean(per_class[valid])),
        "weighted": float(np.average(per_class[valid], weights=support[valid])),
        "per_class": per_class,
    }


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> Dict[str, float]:
    """All scalar classification / ROC / calibration metrics."""
    y_pred = y_prob.argmax(axis=1)
    out: Dict[str, float] = {"accuracy": float(accuracy_score(y_true, y_pred))}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average=avg, zero_division=0)
        out[f"precision_{avg}"], out[f"recall_{avg}"], out[f"f1_{avg}"] = float(p), float(r), float(f)
    roc = multiclass_roc_auc(y_true, y_prob)
    out["roc_auc_macro_ovr"], out["roc_auc_weighted_ovr"] = roc["macro"], roc["weighted"]
    out["ece"] = expected_calibration_error(y_true, y_prob, n_bins)
    out["brier"] = brier_score(y_true, y_prob)
    out["nll"] = negative_log_likelihood(y_true, y_prob)
    return out


def classification_report_df(y_true: np.ndarray, y_pred: np.ndarray, class_names: Sequence[str]) -> pd.DataFrame:
    """Per-class precision/recall/F1/support table."""
    report = classification_report(
        y_true, y_pred, labels=list(range(len(class_names))), target_names=list(class_names),
        output_dict=True, zero_division=0,
    )
    return pd.DataFrame(report).T


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """Confusion matrix (rows = true, columns = predicted)."""
    return confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))


# --------------------------------------------------------------------------- #
# Attention analysis
# --------------------------------------------------------------------------- #
def attention_statistics(
    attn: np.ndarray, y_true: np.ndarray, class_names: Sequence[str]
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """Overall and per-class mean contribution weights (alpha_D, alpha_E, alpha_C)."""
    overall = {f"mean_{k}": float(attn[:, i].mean()) for i, k in enumerate(ATTN_KEYS)}
    rows = []
    for c, name in enumerate(class_names):
        mask = y_true == c
        row: Dict[str, Any] = {"class": name, "n": int(mask.sum())}
        for i, k in enumerate(ATTN_KEYS):
            row[f"mean_{k}"] = float(attn[mask, i].mean()) if mask.any() else float("nan")
            row[f"std_{k}"] = float(attn[mask, i].std()) if mask.any() else float("nan")
        rows.append(row)
    return overall, pd.DataFrame(rows)


def attention_by_correctness(attn: np.ndarray, correct: np.ndarray) -> Dict[str, Dict[str, float]]:
    """Mean alpha for correctly vs incorrectly classified samples (descriptive only)."""
    out: Dict[str, Dict[str, float]] = {}
    for label, mask in (("correct", correct), ("incorrect", ~correct)):
        out[label] = {"n": int(mask.sum())}
        for i, k in enumerate(ATTN_KEYS):
            out[label][f"mean_{k}"] = float(attn[mask, i].mean()) if mask.any() else float("nan")
    return out


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_confusion_matrix(cm: np.ndarray, class_names: Sequence[str], path: Path) -> None:
    """Counts and row-normalised confusion matrices side by side."""
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, data, title, fmt in ((axes[0], cm, "Confusion matrix (counts)", "d"),
                                 (axes[1], norm, "Confusion matrix (row-normalised)", ".2f")):
        im = ax.imshow(data, cmap="Blues")
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=30, ha="right")
        ax.set_yticklabels(class_names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title)
        thresh = data.max() / 2.0 if data.max() > 0 else 0.5
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                val = int(data[i, j]) if fmt == "d" else data[i, j]
                ax.text(j, i, format(val, fmt), ha="center", va="center",
                        color="white" if data[i, j] > thresh else "black")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_roc_curves(y_true: np.ndarray, y_prob: np.ndarray, class_names: Sequence[str], path: Path) -> None:
    """One-vs-rest ROC curve per class (degenerate classes skipped)."""
    onehot = np.eye(len(class_names))[y_true]
    roc = multiclass_roc_auc(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for c, name in enumerate(class_names):
        if np.isnan(roc["per_class"][c]):
            continue
        fpr, tpr, _ = roc_curve(onehot[:, c], y_prob[:, c])
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc['per_class'][c]:.4f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"One-vs-rest ROC (macro AUC={roc['macro']:.4f})")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_attention_distribution(attn: np.ndarray, path: Path) -> None:
    """Box plot and histograms of the learned contribution weights."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].boxplot([attn[:, i] for i in range(3)], labels=list(ATTN_NAMES), showmeans=True)
    axes[0].set_ylabel("Contribution weight alpha")
    axes[0].set_title("Distribution of learned branch contribution weights (test set)")
    for i, name in enumerate(ATTN_NAMES):
        axes[1].hist(attn[:, i], bins=30, alpha=0.5, label=name)
    axes[1].set_xlabel("alpha")
    axes[1].set_ylabel("Number of test samples")
    axes[1].legend()
    axes[1].set_title("Histogram of alpha")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_attention_per_class(stats_df: pd.DataFrame, path: Path) -> None:
    """Grouped bars of mean alpha per true class (error bars = std across samples)."""
    classes = stats_df["class"].tolist()
    x = np.arange(len(classes))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, (key, name) in enumerate(zip(ATTN_KEYS, ATTN_NAMES)):
        ax.bar(x + (i - 1) * width, stats_df[f"mean_{key}"], width, yerr=stats_df[f"std_{key}"],
               capsize=3, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylabel("Mean contribution weight alpha")
    ax.set_title("Mean learned branch contribution per true class (test set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_training_curves(history: pd.DataFrame, path: Path) -> None:
    """Loss, accuracy / macro-F1 and learning-rate curves."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].plot(history["epoch"], history["train_loss"], label="train")
    axes[0].plot(history["epoch"], history["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[1].plot(history["epoch"], history["train_acc"], label="train acc")
    axes[1].plot(history["epoch"], history["val_acc"], label="val acc")
    axes[1].plot(history["epoch"], history["val_f1_macro"], label="val macro-F1")
    axes[1].set_title("Accuracy / macro-F1")
    axes[1].legend()
    for col in [c for c in history.columns if c.startswith("lr_")]:
        axes[2].plot(history["epoch"], history[col], label=col[3:])
    axes[2].set_yscale("log")
    axes[2].set_title("Learning rates")
    axes[2].legend()
    for ax in axes:
        ax.set_xlabel("Epoch")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
