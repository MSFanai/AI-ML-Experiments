"""Draw diagnostic figures after the selection decisions have been frozen."""

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve

from .utils import COLORS, NAVY, ORANGE, TEAL, plt, save


def comparison_plots(selection, table, y, probabilities, folder):
    """Compare the eight finalists using a common default decision rule."""
    cv = selection.summary.query("finalist").iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for row in cv.itertuples():
        color = ORANGE if row.model == selection.winner else TEAL
        ax.errorbar(row.roc_auc_mean, row.model, xerr=row.roc_auc_std,
                    fmt="o", color=color, capsize=4)
        ax.text(1.01, row.model, f"{row.roc_auc_mean:.4f} ± {row.roc_auc_std:.4f}",
                ha="left", va="center", fontsize=9, color=color,
                transform=ax.get_yaxis_transform())
    ax.set(title="Five-fold validation • mean ± one standard deviation",
           xlabel="ROC-AUC", xlim=(0.475, 0.89))
    save(fig, folder, "cross_validation")

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    scores = table.set_index("model")[["roc_auc", "average_precision", "f1"]]
    scores.iloc[::-1].plot.barh(ax=ax, width=0.78, color=[NAVY, TEAL, ORANGE])
    ax.set(title="Holdout performance • F1 at 0.50", ylabel="", xlim=(0, 1))
    ax.legend(["ROC-AUC", "Average precision", "F1"], loc="upper center",
              bbox_to_anchor=(0.5, -0.07), ncol=3)
    save(fig, folder, "comparison")

    fig, axes = plt.subplots(4, 2, figsize=(7.2, 12))
    for ax, row in zip(axes.flat, table.itertuples()):
        matrix = np.array([[row.tn, row.fp], [row.fn, row.tp]])
        ConfusionMatrixDisplay(matrix, display_labels=["Stay", "Churn"]).plot(
            ax=ax, colorbar=False, cmap="Blues", values_format="d",
            im_kw={"vmin": 0, "vmax": int(y.eq(0).sum())})
        ax.set_title(row.model)
        ax.grid(False)
    fig.suptitle("Holdout confusion matrices • threshold 0.50", weight="bold")
    save(fig, folder, "confusion")

    _ranking_curves(selection.winner, table, y, probabilities, folder)


def _ranking_curves(winner, table, y, probabilities, folder):
    """Emphasize the selected model over the other seven finalists."""
    for roc in [True, False]:
        fig, ax = plt.subplots(figsize=(7.2, 6.7))
        for color, row in zip(COLORS, table.itertuples()):
            p = probabilities[row.model]
            if roc:
                x, z, _ = roc_curve(y, p)
                score = row.roc_auc
            else:
                z, x, _ = precision_recall_curve(y, p)
                score = row.average_precision
                if row.model == "Dummy":
                    z = [y.mean(), y.mean()]
                    x = [0, 1]
            selected = row.model == winner
            label = f"{row.model}  {score:.4f}"
            ax.plot(
                x, z, color=color, lw=2.3 if selected else 1.1,
                alpha=1 if selected else 0.78, zorder=4 if selected else 2,
                label=f"{label}  (selected)" if selected else label,
                linestyle="--" if row.model == "Dummy" else "-",
            )
        ax.set(xlim=(0, 1), ylim=(0, 1.02),
               xlabel="False positive rate" if roc else "Recall",
               ylabel="True positive rate" if roc else "Precision",
               title="Holdout ROC curves" if roc else "Holdout precision–recall curves")
        ax.legend(bbox_to_anchor=(0.5, -0.14), loc="upper center", ncol=2,
                  title="ROC-AUC" if roc else "Average precision")
        save(fig, folder, "roc" if roc else "precision_recall")


def decision_plots(selection, y, p, folder):
    """Display the OOF choice separately from holdout diagnostics."""
    fig, (ax, workload) = plt.subplots(2, 1, figsize=(7.2, 7.2), sharex=True)
    curve = selection.curve
    for metric in ["precision", "recall", "f1"]:
        ax.plot(curve.threshold, curve[metric], label=metric.upper())
    ax.axvline(selection.threshold, color=NAVY, linestyle="--",
               label=f"Selected {selection.threshold:.2f}")
    ax.set(title="Training decisions • out-of-fold predictions",
           ylabel="Score", ylim=(0, 1.04))
    ax.legend(loc="lower left", fontsize=9)
    workload.plot(curve.threshold, curve.contacts, label="Total contacts", color=NAVY)
    workload.plot(curve.threshold, curve.true_positives, label="Churners reached")
    workload.plot(curve.threshold, curve.false_positives, label="Unnecessary contacts")
    workload.axvline(selection.threshold, color=NAVY, linestyle="--")
    workload.set(
        title="Expected workload on the training sample",
        xlabel="Churn probability threshold", ylabel="Customers", ylim=(0, None),
    )
    workload.legend(loc="upper right", fontsize=9)
    save(fig, folder, "threshold")

    fig, ax = plt.subplots()
    observed, expected = calibration_curve(y, p, n_bins=10, strategy="quantile")
    ax.plot([0, 1], [0, 1], "--", color=NAVY, label="Perfect calibration")
    ax.plot(expected, observed, "o-", color=TEAL, label=selection.winner)
    ax.set(title="Holdout reliability • ten equal-frequency groups",
           xlabel="Mean probability", ylabel="Observed churn fraction")
    ax.legend()
    save(fig, folder, "calibration")

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y, p >= selection.threshold, display_labels=["Stay", "Churn"],
        ax=ax, cmap="Blues", colorbar=False)
    ax.grid(False)
    ax.set_title(f"{selection.winner} • holdout at {selection.threshold:.2f}")
    save(fig, folder, "selected_confusion")
