"""Paths, independent random streams and prespecified validation grids."""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/raw/ml-100k.zip"
MODEL = ROOT / "models/new_user_v1.npz"
RESULTS = ROOT / "results"
SEED = 42
K = 10
BUDGETS = (0, 1, 3, 5)
RESAMPLES = 5000
NEIGHBORS = (20, 80, 200)
SHRINK = 10
SMOOTH = 20

# Insertion order breaks exact validation ties, simplest policy first.
# User policy parameters: neighbor limit and (popularity, content, CF) weights.
USER_GRID = {
    "popularity": (0, (1, 0, 0)),
    "content": (0, (0, 1, 0)),
    **{f"cf_{n}": (n, (0, 0, 1)) for n in NEIGHBORS},
    **{f"hybrid_{n}_{name}": (n, weights)
       for n in NEIGHBORS
       for name, weights in [
           ("balanced", (0.4, 0.2, 0.4)),
           ("popular", (0.6, 0.1, 0.3)),
           ("social", (0.2, 0.1, 0.7)),
       ]},
}
# Movie policy parameters: content weight, or None for tied baselines.
MOVIE_GRID = {"popularity": None, "cf": None, "genre_prior": 0, "content": 1,
              "blend_25": 0.25, "blend_50": 0.5, "blend_75": 0.75}


def rng(task, purpose, *indices):
    """Named stream coordinates keep draws independent of evaluation order."""
    tasks = ("users", "movies")
    purposes = ("split", "tie", "time", "random", "bootstrap")
    return np.random.default_rng([SEED, tasks.index(task), purposes.index(purpose), *indices])
