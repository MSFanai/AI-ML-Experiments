"""Aggregate figures for the benchmark. No transaction-level exports."""
from contextlib import contextmanager

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import precision_recall_curve, roc_curve

from .config import BUDGET
from .persistence import atomic

INK, BLUE, TEAL, ORANGE = "#152F48", "#3567AE", "#00796E", "#C64C19"
STYLE = {"font.size": 11, "text.color": INK, "axes.labelcolor": INK,
         "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": "#CBD6E0",
         "axes.spines.top": False, "axes.spines.right": False,
         "legend.frameon": False, "axes.axisbelow": True}


@contextmanager
def chart(directory, key, window, title):
    with mpl.rc_context(STYLE):
        fig = Figure(figsize=(9, 5.2), layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        ax.set_title(f"{window}   /   {title}", loc="left", fontsize=15, weight="bold", pad=16)
        ax.grid(axis="x", color="#E1E8EE")
        yield ax
        with atomic(directory / f"{key}.png") as tmp:
            fig.savefig(tmp, dpi=150, format="png", pad_inches=0.16, bbox_inches="tight")


def render(report, curve, y, score, directory):
    dev = report["windows"]["development"]
    selection = report["selection"]
    h = report["holdout"]["frozen"]
    with chart(directory, "balance", "Development", "Class imbalance") as ax:
        counts = [dev["fraud"], dev["legitimate"]]
        bars = ax.barh(["Fraud", "Legitimate"], counts, height=0.5, color=[ORANGE, BLUE])
        ax.set(xscale="log", xlabel="Transactions (log scale)", xlim=(1, max(counts) * 40))
        ax.bar_label(bars, labels=[f"{v:,}  ({v/dev['rows']:.2%})" for v in counts], padding=6)

    with chart(directory, "comparison", "Development", "Expanding-window validation") as ax:
        items = sorted(selection["candidates"].items(), key=lambda p: p[1]["mean_ap"])
        for i, (key, result) in enumerate(items):
            color = TEAL if key == selection["selected"] else BLUE
            ax.errorbar(result["mean_ap"], i, xerr=result["sd_ap"], fmt="o", capsize=5,
                        color=color, linewidth=2.5)
            ax.text(1.02, i, f"{result['mean_ap']:.4f}", va="center", color=color)
        ax.set(yticks=range(len(items)), yticklabels=[k for k, _ in items], xlim=(-0.03, 1.16),
               xticks=np.linspace(0, 1, 6), xlabel="Mean fraud AP ± one population SD across folds")

    with chart(directory, "tradeoff", "Cutoff", "Fraud recall vs. false alarms") as ax:
        ax.step(*curve, where="post", color=BLUE, lw=2)
        points = {}
        for key, policy in report["cutoff"].items():
            color = ORANGE if int(key) == BUDGET else TEAL
            ax.axvline(int(key), color=color, ls="--", lw=1.2)
            point = policy["fp_per_10000"], policy["recall"], policy["alerts"]
            points.setdefault(point, []).append(key)
        for (rate, recall, alerts), limits in points.items():
            color = ORANGE if str(BUDGET) in limits else TEAL
            label = "Limits" if len(limits) > 1 else "Limit"
            ax.scatter(rate, recall, color=color, s=60, zorder=4,
                       label=f"{label} {' and '.join(limits)}  ·  {alerts} alerts")
        ax.set(xlim=(-0.3, 15), ylim=(-0.02, 1.03), ylabel="Fraud recall",
               xlabel="False alarms per 10,000 legitimate transactions (low-rate region)")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(loc="lower right")

    with chart(directory, "confusion", "Holdout", "Frozen review rule") as ax:
        ax.grid(False)
        ax.imshow([[0, 1], [1, 0]], cmap=mpl.colors.ListedColormap(["#D5F2ED", "#FDE6DB"]),
                  aspect="auto")
        for i, key in enumerate(("tn", "fp", "fn", "tp")):
            ax.text(i % 2, i // 2, f"{key.upper()}\n{h[key]:,}", ha="center", va="center",
                    fontsize=19, weight="bold", color=TEAL if i in (0, 3) else ORANGE)
        ax.set(xticks=[0, 1], xticklabels=["No review", "Flag for review"],
               yticks=[0, 1], yticklabels=["Legitimate", "Fraud"], ylabel="Observed class")

    with chart(directory, "precision_recall", "Holdout", "Precision and recall") as ax:
        p, r, _ = precision_recall_curve(y, score)
        ax.step(r, p, where="post", lw=2, color=BLUE, label=f"AP {h['ap']:.4f}")
        ax.axhline(y.mean(), color=INK, ls="--", label=f"Prevalence {y.mean():.3%}")
        fraud = h["by_class"]["1"]
        if fraud["precision"] is not None:
            ax.scatter(fraud["recall"], fraud["precision"], color=ORANGE, s=70,
                       zorder=4, label="Frozen rule")
        ax.set(xlabel="Fraud recall", ylabel="Fraud precision", xlim=(-.01, 1.02), ylim=(-.03, 1.04))
        ax.legend(loc="center left")

    with chart(directory, "roc", "Holdout", "Receiver operating characteristic") as ax:
        fpr, tpr, _ = roc_curve(y, score)
        ax.plot(fpr, tpr, lw=2, color=BLUE, label=f"ROC AUC {h['roc_auc']:.4f}")
        ax.plot([0, 1], [0, 1], ls="--", color=INK, label="Chance")
        ax.scatter(h["fpr"], fraud["recall"], color=ORANGE, zorder=4, s=70, label="Frozen rule")
        ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(-.02, 1.02))
        ax.legend(loc="lower right")

    with chart(directory, "amounts", "Holdout", "Errors by transaction amount") as ax:
        bands = report["amount_bands"]
        idx = np.arange(len(bands))
        for key, offset, color, label in [("fn", -.18, ORANGE, "Missed fraud"),
                                          ("fp", .18, BLUE, "False alarm")]:
            bars = ax.barh(idx + offset, [b[key] for b in bands], height=.34, label=label, color=color)
            ax.bar_label(bars, padding=4)
        ax.set(yticks=idx, yticklabels=[b["band"] + (" *" if b["sparse"] else "") for b in bands],
               xlabel="Transactions    ·    * Fewer than 10 observations in either class",
               ylabel="Amount (dataset units)")
        ax.invert_yaxis()
        ax.margins(x=.15)
        ax.legend(loc="lower right")

    with chart(directory, "importance", "Last development validation fold", "Permutation importance") as ax:
        stats = report["importance"]["features"]
        top = sorted(stats, key=lambda k: stats[k]["mean"])[-10:]
        ax.barh(top, [stats[k]["mean"] for k in top], xerr=[stats[k]["sd"] for k in top],
                color=TEAL, ecolor=INK, capsize=3, height=.6)
        ax.axvline(0, color=INK, lw=.8)
        ax.set_xlabel("Mean decrease in fraud AP ± one SD across shuffles (top 10)")
