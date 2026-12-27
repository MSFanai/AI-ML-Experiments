"""Aggregate charts built from the same scores used for reporting."""
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import precision_recall_curve, roc_curve

INK = "#173453"
TEAL = "#00796d"
ORANGE = "#bf501a"
GREY = "#647990"


def chart(title, size=(8, 4.5)):
    fig = Figure(figsize=size, layout="constrained")
    ax = fig.subplots()
    ax.set_title(title, loc="left", pad=15, color=INK, weight="bold", fontsize=14)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e1e8ef")
    return ax


def save(ax, folder, name):
    ax.figure.savefig(folder / (name + ".png"), dpi=155)


def training_plots(r, folder, y, scores):
    ax = chart("Training flows by class", (8, 3))
    bars = ax.barh(["Benign", "Intrusion"], np.bincount(y), color=[TEAL, INK], height=.6)
    ax.bar_label(bars, labels=[f"{n:,}  ({n/len(y):.1%})" for n in np.bincount(y)], padding=5)
    ax.set_xlim(0, np.bincount(y).max() * 1.35)
    ax.set_xlabel("Flows")
    save(ax, folder, "balance")

    selection_plots(r, folder)

    ax = chart("Threshold search · out-of-fold training scores")
    fpr, tpr, _ = roc_curve(y, scores, drop_intermediate=False)
    rule = r["rule"]
    point = rule["oof"]
    ax.step(fpr, tpr, where="post", color=INK)
    ax.axvline(rule["limit"], color=ORANGE, ls="--", label="False alarm ceiling")
    ax.scatter(point["fpr"], point["intrusion"]["recall"], color=TEAL, zorder=4,
               label=f"Selected cutoff {rule['threshold']:.6g}")
    ax.set(xlim=(-.0005, .0205), ylim=(-.04, 1.05), xlabel="Benign false positive rate",
           ylabel="Intrusion recall")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="lower right")
    save(ax, folder, "threshold")


def selection_plots(r, folder):
    ax = chart("Training folds · macro F1 at default decisions", (9, 4.7))
    for i, candidate in enumerate(r["candidates"]):
        f1 = candidate["macro_f1"]
        settings = candidate["settings"]
        name = candidate["family"]
        if settings.get("class_weight"):
            name += " · balanced"
        color = TEAL if i == r["selected"] else GREY
        ax.barh(name, f1["mean"], xerr=f1["sd"], height=.63, color=color, capsize=3)
        ax.text(1.02, i, f"{f1['mean']:.5f} ± {f1['sd']:.5f}", va="center",
                transform=ax.get_yaxis_transform(), fontsize=9)
    ax.set(xlim=(0, 1.11), xticks=np.arange(0, 1.1, .2),
           xlabel="Mean ± population SD   /   teal marks selection")
    save(ax, folder, "comparison")

    ax = chart("Permutation importance · training validation fold", (9, 4))
    pairs = sorted(r["importance"]["features"].items(), key=lambda p: p[1]["mean"])[-10:]
    pairs = [(k, v) for k, v in pairs if v["mean"] > 0] or pairs
    ax.barh([k for k, _ in pairs], [v["mean"] for _, v in pairs],
            xerr=[v["sd"] for _, v in pairs], color=TEAL, capsize=3)
    ax.set_xlabel("Decrease in macro F1 after shuffling one feature (mean ± SD)")
    save(ax, folder, "importance")


def holdout_plots(r, folder, y, scores):
    m = r["holdout"]["frozen"]
    ax = chart("Holdout · frozen decisions", (6, 4.5))
    ax.grid(False)
    matrix = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    share = matrix / matrix.sum(axis=1, keepdims=True)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for (i, j), count in np.ndenumerate(matrix):
        ax.text(j, i, f"{count:,}\n{share[i,j]:.2%}", ha="center", va="center",
                fontsize=13, color="white" if share[i, j] > .5 else INK)
    ax.set_xticks([0, 1], ["Benign", "Intrusion"])
    ax.set_yticks([0, 1], ["Benign", "Intrusion"])
    ax.set(xlabel="Predicted", ylabel="Actual · row percentages")
    save(ax, folder, "confusion")

    ax = chart("Holdout · precision and recall")
    precision, recall, _ = precision_recall_curve(y, scores)
    ax.step(recall, precision, where="post", color=INK, label=f"AP {m['average_precision']:.6f}")
    ax.axhline(y.mean(), ls="--", color=GREY, label="Intrusion share")
    if m["intrusion"]["precision"] is not None:
        ax.scatter(m["intrusion"]["recall"], m["intrusion"]["precision"], color=ORANGE,
                   label="Frozen rule", zorder=4)
    ax.set(xlabel="Intrusion recall", ylabel="Intrusion precision", xlim=(-.02, 1.02))
    ax.legend(loc="lower left")
    save(ax, folder, "precision_recall")

    ax = chart("Holdout · receiver operating characteristic")
    fpr, tpr, _ = roc_curve(y, scores)
    ax.plot(fpr, tpr, color=INK, label=f"ROC AUC {m['roc_auc']:.6f}")
    ax.plot([0, 1], [0, 1], "--", color=GREY)
    ax.scatter(m["fpr"], m["intrusion"]["recall"], color=ORANGE, label="Frozen rule", zorder=4)
    ax.set(xlabel="Benign false positive rate", ylabel="Intrusion recall")
    ax.legend(loc="lower right")
    save(ax, folder, "roc")

    ax = chart("Holdout errors · false alarms and missed intrusions", (10, 6))
    items = list(r["category_errors"].items())[::-1]
    for i, (label, v) in enumerate(items):
        rate = v["rate"]
        color = ORANGE if v["class"] else TEAL
        ax.barh(i, rate or 0, color=color)
        text = "no support" if rate is None else f"{v['errors']} / {v['rows']:,}  ({rate:.2%})"
        ax.text(1.02, i, text, va="center", transform=ax.get_yaxis_transform(), color=color)
    ax.set_yticks(range(len(items)), [k + (" *" if v["sparse"] else "") for k, v in items])
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Error rate   /   teal = false alarm, orange = miss   /   * sparse")
    save(ax, folder, "category_errors")


def render(report, folder, yt, oof, y, scores):
    folder.mkdir(parents=True, exist_ok=True)
    training_plots(report, folder, yt, oof)
    holdout_plots(report, folder, y, scores)
