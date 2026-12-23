"""Render static, publication-sized diagnostics without a desktop session."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

INK = "#152d46"
BLUE = "#3666aa"
TEAL = "#007e79"
RUST = "#bc4b27"
GRAY = "#52677b"


def canvas(title, subtitle, rows=1, cols=1, height=4.7):
    fig, axes = plt.subplots(rows, cols, figsize=(11, height), squeeze=False)
    fig.subplots_adjust(left=0.10, right=0.96, bottom=0.57 / height,
                        top=1 - 1.10 / height, hspace=0.55, wspace=0.30)
    fig.text(0.045, 1 - 0.39 / height, title, fontsize=17, weight="bold", color=INK)
    fig.text(0.045, 1 - 0.70 / height, subtitle, fontsize=10.5, color=GRAY)
    for ax in axes.flat:
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=GRAY, length=0, pad=6, labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e5ecf3")
    return fig, axes.flatten()


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def workflow(folder):
    fig = plt.figure(figsize=(11, 3.1), facecolor=INK)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.text(.035, .82, "Weekly demand and replenishment", color="white", size=17, weight="bold")
    steps = [
        ("Data", "Generate or import\nValidate weekly keys"),
        ("Features", "Lag demand\nAverage past weeks"),
        ("Selection", "Tune on time folds\nRank on validation"),
        ("Evaluation", "Test next week\nReplay stock flows"),
        ("Planning", "Refit on all history\nForecast and buffer"),
    ]
    for i, (title, note) in enumerate(steps):
        x = .036 + i * .194
        box = FancyBboxPatch((x, .15), .152, .49, boxstyle="round,pad=0.011,rounding_size=0.015",
                             facecolor="#21415e", linewidth=0)
        ax.add_patch(box)
        ax.text(x + .004, .52, f"0{i+1}", color="#76d9c7", weight="bold", fontsize=9)
        ax.text(x + .004, .40, title, color="white", weight="bold", fontsize=12)
        ax.text(x + .004, .21, note, color="#dae9f2", fontsize=9, linespacing=1.5)
        if i < 4:
            ax.text(x + .173, .40, "›", color="#76d9c7", size=18, ha="center", va="center")
    save(fig, folder, "workflow")


def explore(panel, folder, source):
    summary = panel.groupby("part_id").demand.mean().sort_values(ascending=False)
    samples = summary.index[np.unique([0, len(summary) // 2, len(summary) - 1])]
    fig, axes = canvas("Weekly demand across volume levels",
                       f"{source} history   /   Units per week, independent vertical scales",
                       rows=len(samples), height=2 + 1.75 * len(samples))
    for ax, part in zip(axes, samples):
        rows = panel[panel.part_id == part]
        ax.plot(rows.date, rows.demand, color=BLUE, lw=1.2)
        ax.set_title(part, loc="left", color=INK, weight="bold", fontsize=10)
        ax.set_ylim(bottom=0)
        ax.margins(x=0)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_major_locator(mdates.YearLocator())
    save(fig, folder, "history")

    zeros = panel.demand.eq(0).groupby(panel.part_id).mean().mul(100).sort_values()
    fig, axes = canvas("How often does demand disappear?",
                       f"{source} history   /   Share of weeks with zero units, by part", height=5.6)
    ax = axes[0]
    fig.subplots_adjust(left=.18)
    if len(zeros) <= 24:
        bars = ax.barh(zeros.index, zeros, color=[TEAL if v >= 50 else BLUE for v in zeros])
        ax.bar_label(bars, fmt="%.1f%%", padding=6, color=INK, fontsize=9)
        ax.set_xlim(0, 111)
        ax.grid(False)
    else:
        ax.hist(zeros, bins=np.arange(0, 101, 5), color=TEAL, edgecolor="white")
        ax.set(xlabel="Zero-demand weeks (%)", ylabel="Parts")
    save(fig, folder, "intermittency")


def diagnostics(scored, report, folder, source):
    winner = report["selected"]
    methods = report["methods"]
    names = sorted(methods, key=lambda n: methods[n]["test"]["rmse"], reverse=True)
    fig, axes = canvas("One-week forecast error by method",
                       f"{source} test   /   Lower is better. Teal marks the validation RMSE winner.",
                       cols=2)
    fig.subplots_adjust(left=.20, wspace=.16)
    for i, metric in enumerate(["mae", "rmse"]):
        ax = axes[i]
        values = [methods[name]["test"][metric] for name in names]
        bars = ax.barh(names, values, color=[TEAL if n == winner else BLUE for n in names], height=.63)
        ax.bar_label(bars, fmt="%.2f", padding=5, fontsize=9, color=INK)
        ax.set_title(metric.upper() + "  /  units", loc="left", color=INK, fontsize=11)
        ax.grid(False)
        ax.set_xlim(0, max(values) * 1.25 or 1)
        ax.set_xticks([])
        if i:
            ax.tick_params(labelleft=False)
    save(fig, folder, "comparison")

    part = scored.groupby("part_id").demand.sum().idxmax()
    rows = scored[scored.part_id == part]
    fig, axes = canvas(f"Actual and forecast demand  /  {part}",
                       f"{source} test   /   Highest-volume part   /   Weekly units")
    ax = axes[0]
    ax.plot(rows.date, rows.demand, color=INK, label="Actual", marker=".", ms=6)
    ax.plot(rows.date, rows[winner], color=TEAL, label=winner, lw=2.1)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.set_ylim(0, max(rows.demand.max(), rows[winner].max()) * 1.25 or 1)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    save(fig, folder, "forecast")

    errors = scored[winner] - scored.demand
    fig, axes = canvas("Distribution of weekly errors",
                       f"{source} test   /   {winner} across all parts   /   Negative means underforecast")
    ax = axes[0]
    limit = max(np.ceil(abs(errors).quantile(.98)), 1)
    _, bins, bars = ax.hist(errors.clip(-limit, limit), bins=np.linspace(-limit, limit, 31),
                            edgecolor="white")
    for left, bar in zip(bins, bars):
        bar.set_facecolor(RUST if left < 0 else BLUE)
    ax.set_xlabel("Forecast minus demand (units)   /   Outer bins include all larger errors", color=GRAY)
    ax.set_ylabel("Part-weeks", color=GRAY)
    save(fig, folder, "errors")


def inventory_chart(report, folder, source):
    policies = report["inventory"]
    fig, axes = canvas("Service and inventory trade-offs",
                       f"{source} test   /   Excess is closing stock above four weeks of pre-test mean demand.",
                       cols=2, height=4.4)
    fig.subplots_adjust(left=.20, wspace=.20)
    for i, (metric, title) in enumerate([("lost_units", "Unfilled units"),
                                          ("excess_unit_weeks", "Excess unit-weeks")]):
        ax = axes[i]
        values = [v[metric] for v in policies.values()]
        bars = ax.barh(list(policies), values, color=[GRAY, BLUE, TEAL], height=.55)
        ax.invert_yaxis()
        ax.bar_label(bars, padding=5, fontsize=10, color=INK)
        ax.grid(False)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlim(0, max(values) * 1.3 or 1)
        ax.set_xticks([])
        if i:
            ax.tick_params(labelleft=False)
    save(fig, folder, "inventory")


def draw_figures(panel, scored, report, folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    source = report["source"].capitalize()
    workflow(folder)
    explore(panel, folder, source)
    diagnostics(scored, report, folder, source)
    inventory_chart(report, folder, source)
