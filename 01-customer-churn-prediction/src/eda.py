"""Exploratory figures use training customers only."""

from pathlib import Path

import pandas as pd
from matplotlib.ticker import PercentFormatter

from .config import NUMERIC
from .utils import NAVY, ORANGE, TEAL, plt, save


def explore(x: pd.DataFrame, y: pd.Series, folder: Path) -> None:
    """Describe missingness, churn prevalence and univariate relationships."""
    fig, ax = plt.subplots()
    counts = y.value_counts().sort_index()
    bars = ax.bar(["Stayed", "Churned"], counts, color=[TEAL, ORANGE], width=0.55)
    labels = [f"{v:,}   ({v / len(y):.1%})" for v in counts]
    ax.bar_label(bars, labels=labels, padding=4)
    ax.set(title="Churn in the training set", ylabel="Customers",
           ylim=(0, counts.max() * 1.15))
    save(fig, folder, "target")

    fig, ax = plt.subplots(figsize=(8, 6))
    blanks = x.isna().sum().sort_values()
    bars = ax.barh(blanks.index, blanks, color=ORANGE)
    ax.bar_label(bars, padding=3)
    ax.set(title="Missing values before imputation", xlabel="Training records")
    save(fig, folder, "missing")

    fig, axes = plt.subplots(3, 1, figsize=(7.2, 8.5))
    labels = ["Tenure (months)", "Monthly charges", "Total charges"]
    for ax, col, label in zip(axes, NUMERIC, labels):
        ax.hist(x[col].dropna(), bins=24, color=TEAL, edgecolor="white")
        ax.set(xlabel=label, ylabel="Customers")
    fig.suptitle("Training distributions • observed values", weight="bold")
    save(fig, folder, "distributions")

    groups = {
        "tenure": pd.cut(x.tenure, [-1, 6, 12, 24, 48, float("inf")],
                         labels=["0–6", "7–12", "13–24", "25–48", "49+"]),
        "contract": x.Contract,
        "monthly_charges": pd.cut(
            x.MonthlyCharges, [0, 30, 50, 70, 90, float("inf")],
            labels=["≤30", ">30–50", ">50–70", ">70–90", ">90"], include_lowest=True,
        ),
    }
    titles = ["tenure (months)", "contract", "monthly charges"]
    for (name, group), title in zip(groups.items(), titles):
        rates = y.groupby(group, observed=True).agg(["mean", "size"])
        fig, ax = plt.subplots()
        bars = ax.bar(rates.index.astype(str), rates["mean"], color=TEAL, width=0.68)
        labels = [
            f"{rate:.1%}\nn={size:,d}"
            for rate, size in rates.itertuples(index=False, name=None)
        ]
        ax.bar_label(bars, labels=labels, padding=4)
        ax.set(title=f"Training churn rate by {title}", ylabel="Churn rate",
               ylim=(0, rates["mean"].max() * 1.3))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        save(fig, folder, name)

    fig, ax = plt.subplots(figsize=(7, 5))
    corr = x[NUMERIC].assign(Churn=y).corr()
    heat = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu")
    ax.grid(False)
    ax.set_xticks(range(4), corr.columns, rotation=20, ha="right")
    ax.set_yticks(range(4), corr.index)
    for i in range(4):
        for j in range(4):
            value = corr.iloc[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                    color="white" if abs(value) > 0.55 else NAVY)
    fig.colorbar(heat, ax=ax)
    ax.set_title("Pearson correlations • training set")
    save(fig, folder, "correlation")
