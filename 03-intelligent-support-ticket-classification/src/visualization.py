"""Render publication figures from verified data and saved experiment results."""

import os

from .config import RESULTS, ROOT, TASKS, read_json

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".local" / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch

from .artifacts import load
from .data import explore

NAVY, TEAL, AMBER = "#183551", "#007F7B", "#B84C21"
FIGURES = RESULTS / "figures"


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=160, bbox_inches="tight", pad_inches=0.24)
    plt.close(fig)


def bars(ax, values, title, color=TEAL):
    labels = list(values)
    counts = list(values.values())
    rects = ax.barh(np.arange(len(labels)), counts, height=0.66, color=color)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(counts) * 1.19)
    ax.bar_label(rects, labels=[f"{n:,}" for n in counts], padding=4, color=NAVY, fontsize=9)
    ax.set_title(title, loc="left", pad=12)
    ax.xaxis.grid(alpha=0.2)
    ax.set_axisbelow(True)


def descriptive(raw, report):
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    bars(ax, report["categories"], "Customer messages by category")
    save(fig, "categories")
    fig, ax = plt.subplots(figsize=(10, 9), layout="constrained")
    pairs = report["intent_to_category"]
    counts = {f"{pairs[i]}   /   {i}": report["intents"][i]
              for i in sorted(pairs, key=lambda label: (pairs[label], label))}
    bars(ax, counts, "Intent counts grouped by parent category", NAVY)
    save(fig, "intents")
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    lengths = raw.instruction.str.len()
    ax.hist(lengths, bins=np.arange(0, lengths.max() + 5, 4), color=TEAL, edgecolor="white")
    ax.axvline(lengths.median(), color=AMBER, lw=2, label=f"Median {lengths.median():g}")
    ax.legend(frameon=False)
    ax.set(xlabel="Characters before normalization", ylabel="Tickets")
    ax.set_title("Length of customer messages", loc="left")
    save(fig, "lengths")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    bars(a, dict(list(report["words"].items())[:10]), "Common words")
    bars(b, dict(list(report["bigrams"].items())[:10]), "Adjacent word pairs", NAVY)
    fig.suptitle("Training vocabulary   /   occurrences after normalization")
    save(fig, "vocabulary")
    fig, ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
    bars(ax, {"Missing cells": sum(report["missing"].values()),
              "Repeated full rows": report["duplicate_rows"],
              "Repeated messages": report["duplicate_messages"],
              "Repeated normalized inputs": report["normalized_duplicates"]},
         f"Quality checks   /   {len(raw):,} rows × {len(raw.columns)} columns")
    ax.set_xlabel("Counts overlap. Repeats exclude the first occurrence.")
    save(fig, "quality")


def comparisons(validation):
    cv = validation["cv"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), layout="constrained")
    for ax, task in zip(axes, TASKS):
        rows = sorted((r for r in cv if r["task"] == task), key=lambda r: -r["mean"])
        labels = [r["model"] + "  /  " + r["features"] for r in rows]
        rects = ax.barh(labels, [r["mean"] for r in rows],
                        color=[TEAL if r["features"] == "char" else NAVY for r in rows])
        ax.bar_label(rects, fmt="%.4f", padding=3, fontsize=9)
        ax.invert_yaxis()
        ax.set(xlim=(0, 1.19), xticks=[0, 0.25, 0.5, 0.75, 1], xlabel="Mean macro F1")
        ax.set_title(task.title(), loc="left")
    fig.suptitle("Three-fold model comparison   /   training partition only")
    save(fig, "comparison")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, task in zip(axes, TASKS):
        rows = sorted((r for r in cv if r["task"] == task and r["model"] != "Dummy"),
                      key=lambda r: -r["mean"])
        for i, row in enumerate(rows):
            ax.errorbar(row["mean"], i, xerr=row["std"], fmt="o", color=TEAL,
                        ecolor=NAVY, capsize=4)
            ax.scatter(row["train_mean"], i, marker="x", color=AMBER)
        ax.set_yticks(range(len(rows)), [f'{r["model"]} / {r["features"]}' for r in rows])
        ax.invert_yaxis()
        ax.set_title(task.title(), loc="left")
        ax.set_xlabel("Macro F1   /   fitted classifiers only")
        ax.xaxis.grid(alpha=0.25)
    fig.suptitle("Validation mean ± one standard deviation   •   orange × marks training mean")
    save(fig, "cross_validation")


def confusion(task, result):
    labels = list(result["per_class"])
    matrix = np.array(result["confusion"])
    n = len(labels)
    fig, ax = plt.subplots(figsize=(9, 8) if n < 15 else (15, 14), layout="constrained")
    cells = np.where(matrix == 0, 0, np.where(np.eye(n), 1, 2))
    ax.imshow(cells, cmap=ListedColormap(["#F1F5F8", NAVY, AMBER]), vmin=0, vmax=2)
    for i, j in zip(*np.nonzero(matrix)):
        ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color="white", fontsize=9)
    ax.set_xticks(range(n), labels, rotation=60, ha="right")
    ax.set_yticks(range(n), labels)
    ax.set_xticks(np.arange(n) - 0.5, minor=True)
    ax.set_yticks(np.arange(n) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.4)
    ax.set(xlabel="Predicted", ylabel="Actual")
    ax.set_title(f"{task.title()} counts on the final test   /   orange marks errors, blank is zero",
                 pad=15)
    save(fig, f"{task}_confusion")


def features(task, model):
    vector, classifier = model.estimator.estimator
    names = vector.get_feature_names_out()
    if not hasattr(classifier, "coef_"):
        return
    labels = classifier.classes_
    fig, ax = plt.subplots(figsize=(10, 1.6 + len(labels) * 0.36), layout="constrained")
    values = np.array([np.sort(row)[-5:][::-1] for row in classifier.coef_])
    ax.imshow(values, aspect="auto", cmap="GnBu", alpha=0.38)
    for i, row in enumerate(classifier.coef_):
        for j, pos in enumerate(row.argsort()[-5:][::-1]):
            token = names[pos].replace(" ", "·")
            ax.text(j, i, f"{token}  {row[pos]:.2f}", ha="center", va="center", color=NAVY)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xticks([])
    ax.set_title(f"Highest positive {task} weights   /   · represents a space", loc="left", pad=12)
    save(fig, f"{task}_features")


def workflow():
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.set(xlim=(0, 12), ylim=(0, 4))
    ax.axis("off")
    steps = [
        ("01   Verify", "Pinned CSV • SHA-256\nSchema and label checks"),
        ("02   Partition", "Normalize and group\nStratify by intent"),
        ("03   Compare", "Fold-local TF-IDF\nSelect by macro F1"),
        ("04   Calibrate", "Refit • sigmoid scaling\nValidate review threshold"),
        ("05   Evaluate", "Reload pipelines\nScore untouched test set"),
        ("06   Recommend", "Check both predictions\nRoute or flag for review"),
    ]
    for i, (title, detail) in enumerate(steps):
        x = 2 + 4 * (i if i < 3 else 5 - i)
        y = 3 if i < 3 else 1
        color = NAVY if i < 3 else TEAL
        ax.add_patch(FancyBboxPatch((x - 1.64, y - 0.69), 3.28, 1.38,
                                   boxstyle="round,pad=0.06", color=color))
        ax.text(x, y + 0.31, title, ha="center", weight="bold", color="white", fontsize=13)
        ax.text(x, y - 0.22, detail, ha="center", va="center", color="white")
        if i < 5:
            sign = 1 if i < 3 else -1
            end = (x + 2.28 * sign, y) if i != 2 else (x, 2 - 0.25)
            begin = (x + 1.72 * sign, y) if i != 2 else (x, 2 + 0.25)
            ax.annotate("", end, begin, arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=2))
    save(fig, "workflow")


def render():
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#C0CBD6",
                         "axes.titleweight": "bold", "axes.titlesize": 13,
                         "figure.titlesize": 14, "text.color": NAVY, "axes.labelcolor": NAVY})
    raw, report = explore()
    validation = read_json(RESULTS / "validation.json")
    test = read_json(RESULTS / "test.json")
    models, info = load()
    if not validation["sha256"] == test["sha256"] == info["sha256"]:
        raise ValueError("Results and models must come from the same run")
    descriptive(raw, report)
    comparisons(validation)
    workflow()
    for task in TASKS:
        confusion(task, test[task])
        features(task, models[task])


if __name__ == "__main__":
    render()
