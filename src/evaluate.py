"""
evaluate.py
-----------
Model evaluation utilities for cyberbullying detection.

Produces:
    • Classification report (precision / recall / F1 per class)
    • Confusion matrix heatmap
    • Per-class bar chart comparison between models
    • ROC curves (One-vs-Rest for multi-class, if probabilities available)
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.generate_dataset import LABEL_MAP

TARGET_NAMES = list(LABEL_MAP.values())

# ──── Colour palette ──────────────────────────────────────────────────────────
PALETTE = ["#6366f1", "#f43f5e", "#10b981", "#f59e0b", "#3b82f6"]
sns.set_theme(style="whitegrid", font_scale=1.1)


def print_report(y_true, y_pred, model_name: str = "Model") -> dict:
    """Print classification report and return metrics dict."""
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="weighted")
    prec = precision_score(y_true, y_pred, average="weighted")
    rec = recall_score(y_true, y_pred, average="weighted")

    print(f"\n{'─' * 60}")
    print(f"  {model_name} — Evaluation Results")
    print(f"{'─' * 60}")
    print(f"  Accuracy:          {acc:.4f}")
    print(f"  Precision (avg):   {prec:.4f}")
    print(f"  Recall (avg):      {rec:.4f}")
    print(f"  F1 Score (avg):    {f1:.4f}")
    print(f"{'─' * 60}")
    print(classification_report(y_true, y_pred, target_names=TARGET_NAMES))

    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def plot_confusion_matrix(
    y_true,
    y_pred,
    model_name: str = "Model",
    save_dir: str = "outputs",
) -> str:
    """Plot and save a confusion matrix heatmap."""
    os.makedirs(save_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="YlOrRd",
        xticklabels=TARGET_NAMES,
        yticklabels=TARGET_NAMES,
        linewidths=0.8,
        linecolor="white",
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontweight="bold")
    ax.set_ylabel("True Label", fontweight="bold")
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=14, fontweight="bold")
    plt.tight_layout()

    path = os.path.join(save_dir, f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[✓] Confusion matrix saved → {path}")
    return path


def plot_model_comparison(metrics: dict, save_dir: str = "outputs") -> str:
    """Bar chart comparing metrics across models.

    Parameters
    ----------
    metrics : dict
        ``{model_name: {metric_name: value}}``
    """
    os.makedirs(save_dir, exist_ok=True)
    model_names = list(metrics.keys())
    metric_names = ["accuracy", "precision", "recall", "f1"]

    x = np.arange(len(metric_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, model in enumerate(model_names):
        vals = [metrics[model][m] for m in metric_names]
        bars = ax.bar(x + i * width, vals, width, label=model, color=PALETTE[i], edgecolor="white", linewidth=0.6)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylabel("Score", fontweight="bold")
    ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels([m.capitalize() for m in metric_names])
    ax.set_ylim(0, 1.08)
    ax.legend(frameon=True, shadow=True)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    path = os.path.join(save_dir, "model_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[✓] Model comparison chart saved → {path}")
    return path


def plot_class_distribution(y, title: str = "Class Distribution", save_dir: str = "outputs") -> str:
    """Bar chart of label distribution."""
    os.makedirs(save_dir, exist_ok=True)
    unique, counts = np.unique(y, return_counts=True)
    labels = [LABEL_MAP.get(u, str(u)) for u in unique]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, counts, color=PALETTE[: len(labels)], edgecolor="white", linewidth=0.8)
    for bar, c in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
                str(c), ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xlabel("Category", fontweight="bold")
    ax.set_ylabel("Count", fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    path = os.path.join(save_dir, "class_distribution.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[✓] Class distribution chart saved → {path}")
    return path
