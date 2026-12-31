"""Regenerate the four public figures from the aggregate report alone."""

import json

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from .config import RESULTS

INK = "#17324d"
TEAL = "#00796b"
ORANGE = "#bf501c"
COLORS = ["#778493", INK, "#9260aa", "#3176b5", TEAL]


def label(method):
    names = {"random": "Random", "popularity": "Popularity", "content": "Content",
             "genre_prior": "Genre prior", "cf": "CF"}
    if method in names:
        return names[method]
    parts = method.split("_")
    if parts[0] == "cf":
        return f"CF ({parts[1]})"
    if parts[0] == "blend":
        return f"Blend ({parts[1]}% content)"
    return f"Hybrid ({parts[1]}, {parts[2]})"


def representatives(section):
    scores = section["selection_scores"]
    def best(prefix):
        group = [m for m in scores if m.startswith(prefix)]
        return max(group, key=lambda m: scores[m] or 0)
    return ["random", "popularity", "content", best("cf_"), best("hybrid_")]


def canvas(title, height=4.4, panels=1):
    fig = Figure(figsize=(10, height), facecolor="white", layout="constrained")
    fig.suptitle(f"MovieLens 100K   /   {title}", color=INK, fontsize=15, weight="bold")
    axes = fig.subplots(1, panels, squeeze=False)[0]
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=INK, pad=6)
        ax.set_axisbelow(True)
    return fig, axes


def save(fig, directory, name):
    fig.savefig(directory / (name + ".png"), dpi=145, bbox_inches="tight", pad_inches=0.16)


def bars(ax, names, values, colors, axis, percentage=False):
    positions = np.arange(len(names))
    heights = [np.nan if v is None else v for v in values]
    ax.barh(positions, heights, color=colors, height=0.62)
    ax.set_yticks(positions, names)
    ax.invert_yaxis()
    ax.grid(axis="x", color="#e4eaef")
    ax.set_xlabel(axis, color=INK)
    if percentage:
        ax.set_xlim(0, 1.25)
        ax.set_xticks(np.arange(0, 1.01, 0.25))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    else:
        ax.set_xlim(0, max([v for v in values if v is not None] + [0.01])*1.28)
    for i, v in enumerate(values):
        if v is None:
            continue
        text = f"{v:.1%}" if percentage else f"{v:.4f}"
        ax.annotate(text, (v, i), xytext=(6, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=9)


def draw(report, directory):
    directory.mkdir(exist_ok=True, parents=True)
    users, movies = report["users"], report["movies"]
    methods = representatives(users)
    pools = ["random", "popularity", "genre_prior", "content", "blend_25", "blend_50", "blend_75"]
    labels = ["Random", "Popularity / CF"] + [label(m) for m in pools[2:]]
    movie_colors = [TEAL if m == movies["selected"] else INK if m == "genre_prior"
                    else "#688aa9" for m in pools]
    if movies["selected"] == "cf":
        movie_colors[1] = TEAL
    budgets = list(users["test"])
    x = list(map(int, budgets))
    fig, axes = canvas("New users · test rankings", 4.9, 2)
    for ax, metric in zip(axes, ["ndcg", "recall"]):
        for name, color, marker in zip(methods, COLORS, "os^DX"):
            y = [users["test"][b][name][metric] for b in budgets]
            ax.plot(x, y, label=label(name), marker=marker, color=color,
                    lw=2.6 if name == users["selected"] else 1.6, ms=6)
        ax.set_xticks(x)
        ax.set_xlabel("Visible ratings")
        ax.set_ylabel("NDCG@10" if metric == "ndcg" else "Recall@10")
        ax.grid(axis="y", color="#e4eaef")
        ax.set_ylim(bottom=0)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=5, frameon=False, fontsize=9)
    save(fig, directory, "new_users")

    fig, (ax,) = canvas("New movies · test rankings")
    bars(ax, labels, [movies["test"]["all"][m]["ndcg"] for m in pools],
         movie_colors, "Mean NDCG@10")
    save(fig, directory, "new_movies")

    fig, (left, right) = canvas("Catalog coverage@10 · test", 5.0, 2)
    for i, (name, color) in enumerate(zip(methods, COLORS)):
        values = [users["test"][b][name]["coverage"] for b in budgets]
        left.plot(x, values, color=color, label=label(name), marker="os^DX"[i])
    left.set_xticks(x)
    left.set_title("New users")
    left.set_xlabel("Visible ratings")
    left.legend(loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2, frameon=False, fontsize=8)
    left.set_ylabel("Share of training catalog")
    left.yaxis.set_major_formatter(PercentFormatter(1))
    left.set_ylim(bottom=0)
    left.grid(axis="y", color="#e4eaef")
    right.set_title("New movies")
    bars(right, labels, [movies["test"]["all"][m]["coverage"] for m in pools],
         movie_colors, "Share of test pool", percentage=True)
    save(fig, directory, "coverage")

    fig, (ax,) = canvas("Selected policy minus baseline · test", 4.2)
    ax.axvline(0, color=INK, lw=1, linestyle="--")
    comparisons = list(users["differences"].values()) + [movies["differences"]["all"]]
    names = [f"{b} rating{'s' if b != '1' else ''} vs popularity" for b in budgets]
    names.append("New movies vs genre prior")
    for i, row in enumerate(comparisons):
        if row["delta"] is None:
            continue
        color = TEAL if i < len(budgets) else ORANGE
        ax.hlines(i, row["lower"], row["upper"], lw=3, color=color)
        ax.scatter(row["delta"], i, color=color, s=58, zorder=3)
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.grid(axis="x", color="#e4eaef")
    ax.set_xlabel("Mean paired NDCG@10 difference with 95% bootstrap interval")
    save(fig, directory, "differences")


if __name__ == "__main__":
    draw(json.loads((RESULTS / "data.json").read_text(encoding="utf-8")), RESULTS / "figures")
