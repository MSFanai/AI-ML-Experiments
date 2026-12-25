"""Figures for the training data, validation folds and final evaluation."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import precision_recall_curve, roc_curve

from .data import LABELS, POWER, TAU, GAMMA

INK = "#18314B"
TEAL = "#007D76"
RUST = "#BB471B"
MUTED = "#52657A"
GRID = "#DFE7EC"
COLORS = (TEAL, RUST)
STYLE = {
    "font.size": 11, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlepad": 12, "grid.color": GRID,
    "legend.frameon": False, "figure.constrained_layout.use": True,
}


def _save(fig: plt.Figure, folder: Path, name: str) -> None:
    fig.savefig(folder / f"{name}.png", dpi=160, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def _training(folder: Path, X: pd.DataFrame, y: pd.Series) -> None:
    counts = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 2.5))
    bars = ax.barh(["Stable", "Unstable"], counts, height=0.56, color=COLORS)
    ax.bar_label(bars, [f" {n:,}  ({n / len(y):.1%})" for n in counts], padding=5)
    ax.set(xlim=(0, counts.max() * 1.35), xlabel="Scenarios")
    ax.set_title(f"Training labels  /  {len(X):,} scenarios", loc="left")
    ax.invert_yaxis()
    ax.grid(axis="x")
    _save(fig, folder, "balance")

    fig, axes = plt.subplots(3, 4, figsize=(11, 7), sharey=True)
    fig.suptitle("Training inputs by class  /  share within each class", weight="bold")
    for row, (names, unit, limits) in enumerate([
        (TAU, "s", (0.5, 10)), (GAMMA, "s⁻¹", (0.05, 1)), (POWER, "s⁻²", (-2, -0.5))
    ]):
        for ax, field in zip(axes[row], names):
            for label, color in enumerate(COLORS):
                hist, edges = np.histogram(X.loc[y == label, field], bins=12, range=limits)
                ax.stairs(hist / hist.sum(), edges, color=color, lw=2,
                          label=LABELS[label].title(), linestyle="--" if label else "-")
            ax.set_title(f"{field}  ({unit})", loc="left", fontsize=11, pad=5)
            ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
            ax.set_xlim(limits)
            ax.grid(axis="y")
    axes[2, 3].axis("off")
    axes[2, 3].legend(*axes[0, 0].get_legend_handles_labels(), loc="center")
    _save(fig, folder, "distributions")


def _intervals(folder: Path, values: dict, title: str, xlabel: str, name: str) -> None:
    ordered = sorted(values, key=lambda key: values[key]["mean"], reverse=True)
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(values) + 1.5))
    low = min(values[key]["mean"] - values[key]["std"] for key in ordered)
    high = max(values[key]["mean"] + values[key]["std"] for key in ordered)
    extent = max(high - low, 0.01)
    for i, key in enumerate(ordered):
        mean, sd = values[key]["mean"], values[key]["std"]
        ax.errorbar(mean, i, xerr=sd, fmt="o", capsize=4, lw=2,
                    color=RUST if i == 0 else TEAL)
        ax.text(high + 0.05 * extent, i, f"{mean:.4f}", va="center", fontsize=10)
    ax.set(yticks=range(len(values)), yticklabels=ordered, xlabel=xlabel,
           xlim=(low - 0.05 * extent, high + 0.24 * extent), ylim=(len(values) - 0.5, -0.5))
    ax.set_title(title, loc="left")
    ax.grid(axis="x")
    if low < 0 < high:
        ax.axvline(0, color=MUTED, lw=1)
    _save(fig, folder, name)


def _matrix(folder: Path, matrix: list) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.6))
    cmap = LinearSegmentedColormap.from_list("count", ["#EEF4F7", INK])
    ax.imshow(matrix, cmap=cmap, vmin=0)
    for (i, j), count in np.ndenumerate(matrix):
        text = f"{count:,}\n{count / sum(matrix[i]):.1%}"
        color = "white" if count > np.max(matrix) * 0.55 else RUST if i != j else INK
        ax.text(j, i, text, ha="center", va="center", fontsize=15, weight="bold", color=color)
    ax.set(xticks=[0, 1], xticklabels=["Stable", "Unstable"], xlabel="Predicted class",
           yticks=[0, 1], yticklabels=["Stable", "Unstable"], ylabel="Actual class")
    ax.set_title("Final test  /  counts and row percentages")
    _save(fig, folder, "confusion")


def _curves(folder: Path, y: pd.Series, p: np.ndarray, metrics: dict) -> None:
    precision, recall, _ = precision_recall_curve(y, p)
    fpr, tpr, _ = roc_curve(y, p)
    for is_pr in (True, False):
        fig, ax = plt.subplots(figsize=(6.8, 4.8))
        if is_pr:
            ax.axhline(y.mean(), color=MUTED, ls="--", label=f"Prevalence {y.mean():.3f}")
            ax.step(recall, precision, where="post", color=TEAL, lw=2.2,
                    label=f"Average precision {metrics['average_precision']:.4f}")
            x, level = metrics["recall"], metrics["precision"]
            ax.set(xlabel="Recall", ylabel="Precision")
            title, name = "Precision and recall", "precision_recall"
        else:
            ax.plot([0, 1], [0, 1], color=MUTED, ls="--", label="Chance")
            ax.plot(fpr, tpr, lw=2.2, color=TEAL, label=f"ROC AUC {metrics['roc_auc']:.4f}")
            x, level = metrics["false_alarm_rate"], metrics["recall"]
            ax.set(xlabel="False positive rate", ylabel="True positive rate")
            title, name = "ROC curve", "roc"
        ax.scatter(x, level, s=70, color=RUST, edgecolor="white", zorder=3, label="Threshold 0.50")
        ax.set(xlim=(-0.015, 1.015), ylim=(0, 1.03))
        ax.grid()
        ax.set_title(f"{title}  /  final test", loc="left")
        ax.legend(loc="lower left" if is_pr else "lower right")
        _save(fig, folder, name)


def render(folder: Path, X_train: pd.DataFrame, y_train: pd.Series,
           y_test: pd.Series, p: np.ndarray, report: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        _training(folder, X_train, y_train)
        f1 = {k: v["validation"]["f1"] for k, v in report["candidates"].items()}
        _intervals(folder, f1, "Unstable F1  /  five training folds",
                   "Mean F1 ± one standard deviation", "comparison")
        _intervals(folder, report["importance"], "Permutation importance  /  validation fold 1",
                   "Mean drop in unstable F1 ± one standard deviation over 10 shuffles", "importance")
        _matrix(folder, report["test"]["confusion_matrix"])
        _curves(folder, y_test, p, report["test"])
