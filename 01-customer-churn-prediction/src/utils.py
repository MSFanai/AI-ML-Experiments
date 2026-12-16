"""Shared output and chart conventions for CPU-only execution."""

import json
import os
from pathlib import Path

from .config import ROOT

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import matplotlib.pyplot as plt  # noqa: E402

NAVY = "#163958"
TEAL = "#007F79"
ORANGE = "#C95629"
COLORS = [TEAL, ORANGE, "#4F6DB8", "#A34372", "#837427", "#63459B", "#397396", NAVY]


def style() -> None:
    """Use a consistent, headless plotting theme."""
    plt.switch_backend("Agg")
    plt.rcParams.update({
        "figure.figsize": (8, 4.5), "axes.spines.top": False,
        "axes.spines.right": False, "axes.titleweight": "bold",
        "axes.titlepad": 14, "axes.titlecolor": NAVY, "text.color": NAVY,
        "axes.labelcolor": NAVY, "axes.prop_cycle": plt.cycler(color=COLORS),
        "axes.grid": True, "axes.axisbelow": True, "grid.alpha": 0.18,
        "legend.frameon": False, "figure.constrained_layout.use": True,
    })


def save(fig: plt.Figure, folder: Path, name: str) -> None:
    """Write a high-resolution figure and release its memory."""
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_json(path: Path, values: dict) -> None:
    """Keep reports human readable and reject invalid JSON numbers."""
    content = json.dumps(values, indent=2, allow_nan=False)
    path.write_text(content + "\n", encoding="utf-8")
