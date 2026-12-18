"""Publication figures from training summaries and held-out predictions."""

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import precision_recall_curve, roc_curve

from .config import RESULTS

TEAL, ORANGE, NAVY = "#087C78", "#C75021", "#18334B"
COLORS = [TEAL, ORANGE]
LABELS = ["Legitimate", "Spam"]
FIGURES = RESULTS / "figures"


def canvas(title, panels=1, height=4.5):
    fig = Figure(figsize=(9, height), layout="constrained", facecolor="white")
    fig.suptitle(title, x=0.01, ha="left", color=NAVY, size=16, weight="bold")
    axes = fig.subplots(1, panels, squeeze=False)[0]
    for ax in axes:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#CFD8DF")
        ax.tick_params(length=0, pad=7, colors=NAVY)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E6EBEF")
    return fig, axes


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=200, bbox_inches="tight")


def training_plots(audit, train, words, rates):
    fig, (ax,) = canvas(
        "SMS collection  /  Messages before and after deduplication", height=3
    )
    for y, key in enumerate(("unique_counts", "raw_counts")):
        left = 0
        for label, color, title in zip(("ham", "spam"), COLORS, LABELS):
            size = audit[key][label]
            ax.barh(y, size, left=left, color=color, height=0.58)
            ax.text(
                left + size / 2,
                y,
                f"{size:,}",
                ha="center",
                va="center",
                color="white",
                weight="bold",
            )
            left += size
    ax.set_yticks([0, 1], ["Unique", "Original"])
    ax.set_xlabel("Messages")
    ax.legend(
        handles=[mpl.patches.Patch(color=c, label=t) for c, t in zip(COLORS, LABELS)],
        ncols=2,
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(1, 1),
    )
    save(fig, "distribution")

    fig, (ax,) = canvas("Training messages  /  Length by class")
    for label, color, title in zip(("ham", "spam"), COLORS, LABELS):
        lengths = train.loc[train.label == label, "message"].str.len()
        ax.hist(
            lengths.clip(upper=250),
            bins=np.arange(0, 261, 10),
            color=color,
            weights=np.ones(len(lengths)) / len(lengths),
            alpha=0.74,
            label=title,
        )
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(
        xlabel="Characters per SMS  (last bin includes all lengths of 250 or more)",
        ylabel="Share within class",
    )
    ax.legend(frameon=False)
    save(fig, "length")

    fig, axes = canvas("Training messages  /  Most frequent words", 2)
    for ax, counts, color, title in zip(axes, words.values(), COLORS, LABELS):
        items = list(counts.items())[::-1]
        ax.bar_label(
            ax.barh([k for k, v in items], [v for k, v in items], color=color),
            padding=4,
        )
        ax.margins(x=0.22)
        ax.set(title=title, xlabel="Occurrences")
    save(fig, "words")

    fig, (ax,) = canvas("Training messages  /  Which patterns recur?")
    y = np.arange(len(rates))
    for offset, column, color, title in zip((-0.18, 0.18), rates, COLORS, LABELS):
        bars = ax.barh(y + offset, rates[column], color=color, height=0.32, label=title)
        labels = ["<0.1%" if 0 < v < 0.001 else f"{v:.1%}" for v in rates[column]]
        ax.bar_label(bars, labels=labels, padding=4)
    ax.set_yticks(y, rates.index)
    ax.set_xlim(0, 1.08)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False, loc="upper right")
    save(fig, "patterns")


def model_plots(ranking, report, y, score, weights):
    best = ranking.assign(family=ranking.model.str.split(" / ").str[0]).drop_duplicates(
        "family"
    )
    fig, (ax,) = canvas("Cross-validation  /  Best configuration in each family")
    for i, (metric, color) in enumerate(zip(("accuracy", "f1"), (NAVY, TEAL))):
        values = best[metric]
        bars = ax.barh(
            np.arange(len(best)) + 0.18 - i * 0.36,
            values,
            height=0.32,
            color=color,
            label=["Accuracy", "Spam F1"][i],
        )
        ax.bar_label(bars, fmt="%.3f", padding=5)
    ax.set_yticks(np.arange(len(best)), best.family)
    ax.set_xlim(0, 1.14)
    ax.set_xlabel("Mean score across five validation folds")
    ax.legend(frameon=False, ncols=2, loc="lower left", bbox_to_anchor=(0, 1))
    save(fig, "comparison")

    fig, (ax,) = canvas("Holdout  /  Classification outcomes")
    matrix = np.asarray(report["confusion"])
    ax.grid(False)
    ax.imshow(matrix, cmap="Blues", aspect="auto", vmax=matrix.max() * 1.15)
    for (i, j), count in np.ndenumerate(matrix):
        ax.text(
            j,
            i,
            str(count),
            ha="center",
            va="center",
            size=22,
            weight="bold",
            color="white" if count > matrix.max() / 2 else NAVY,
        )
    ax.set_xticks([0, 1], LABELS)
    ax.set_yticks([0, 1], LABELS)
    ax.set(xlabel="Predicted class", ylabel="Actual class")
    save(fig, "confusion")

    fp, tp, _ = roc_curve(y, score)
    precision, recall, _ = precision_recall_curve(y, score)
    fig, axes = canvas("Holdout  /  Ranking spam above legitimate messages", 2)
    axes[0].plot(fp, tp, color=TEAL, lw=2.5)
    axes[0].plot([0, 1], [0, 1], "--", color="#8696A5")
    axes[0].set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title=f"ROC area  {report['roc_auc']:.4f}",
    )
    axes[1].step(recall, precision, where="post", color=ORANGE, lw=2.5)
    axes[1].axhline(np.mean(y), ls="--", color="#8696A5", label="Spam share")
    axes[1].scatter(
        report["recall"], report["precision"], color=NAVY, zorder=3, label="Classifier"
    )
    axes[1].legend(frameon=False, loc="center left")
    axes[1].set(
        xlabel="Recall",
        ylabel="Precision",
        title=f"Average precision  {report['average_precision']:.4f}",
    )
    for ax in axes:
        ax.set(xlim=(-0.015, 1.02), ylim=(-0.015, 1.04))
    save(fig, "curves")

    if not weights.empty:
        fig, axes = canvas("Model interpretation  /  Common words by coefficient", 2)
        for ax, subset, color, title in zip(
            axes, [weights.head(10), weights.tail(10).iloc[::-1]], COLORS, LABELS
        ):
            ax.barh(subset.word[::-1], subset.weight[::-1], color=color)
            ax.set(title=title, xlabel="Signed weight")
        save(fig, "importance")
