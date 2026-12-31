"""Training statistics and scorers. Evaluation labels never enter these APIs."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

from .config import MOVIE_GRID, NEIGHBORS, SHRINK, SMOOTH, USER_GRID, rng


def normalize(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x, dtype=float), where=norm > 0)


def percentiles(scores):
    """Tied candidates share their midrank. A constant adds no preference."""
    if len(scores) < 2 or np.ptp(scores) == 0:
        return np.zeros(len(scores))
    return (rankdata(scores, method="average") - 1) / (len(scores) - 1)


def top_indices(scores, tie, k):
    if not 1 <= k <= len(scores) or not np.isfinite(scores).all():
        raise ValueError("Invalid scores or insufficient candidates")
    return np.lexsort((tie, -scores))[:k]


def content(features, history_features, stars):
    profile = (stars.astype(float) - 3) @ history_features
    # Remove tiny residuals from cancellation of opposite ratings.
    if np.linalg.norm(profile) < 1e-12:
        return np.zeros(len(features))
    return features @ normalize(profile)


@dataclass(frozen=True)
class UserModel:
    ids: np.ndarray
    genres: np.ndarray
    popularity: np.ndarray
    tie: np.ndarray
    similarities: dict


def fit_users(train, flags):
    _, users = np.unique(train[:, 0], return_inverse=True)
    ids, movies = np.unique(train[:, 1], return_inverse=True)
    ratings = np.zeros((len(ids), users.max() + 1))
    ratings[movies, users] = train[:, 2]
    popularity = (ratings >= 4).sum(axis=1)
    tie = rng("users", "tie").permutation(len(ids))

    observed = (ratings > 0).astype(float)
    overlap = observed @ observed.T
    unit = normalize(ratings)
    similarity = (unit @ unit.T) * (overlap / (overlap + SHRINK))
    np.fill_diagonal(similarity, 0)
    # Each candidate row keeps its strongest training neighbors. Cache the
    # masks once for all validation configurations, users and prefix sizes.
    order = np.lexsort((np.broadcast_to(tie, similarity.shape), -similarity), axis=1)
    neighbors = {}
    for n in NEIGHBORS:
        kept = np.zeros_like(similarity)
        cols = order[:, :n]
        np.put_along_axis(kept, cols, np.take_along_axis(similarity, cols, axis=1), axis=1)
        neighbors[n] = kept
    return UserModel(ids, normalize(flags[ids, 1:]), popularity, tie, neighbors)


def user_scores(model, history, methods=USER_GRID):
    """Return eligible catalog positions and (score vector, fallback) per policy."""
    seen = np.searchsorted(model.ids, history[:, 0])
    if np.any(seen >= len(model.ids)) or not np.array_equal(model.ids[seen], history[:, 0]):
        raise ValueError("Unknown movie outside training catalog")
    mask = np.ones(len(model.ids), dtype=bool)
    mask[seen] = False
    available = np.flatnonzero(mask)
    pop = model.popularity[available]
    if tuple(methods) == ("popularity",):
        return available, {"popularity": (pop, False)}
    weights = history[:, 1].astype(float) - 3
    scale = np.abs(weights).sum()
    if not scale:
        return available, {name: (pop, name != "popularity") for name in methods}

    genre = content(model.genres[available], model.genres[seen], history[:, 1])
    signals = {"popularity": (pop, False), "content": (genre, np.ptp(genre) == 0)}
    p, g = percentiles(pop), percentiles(genre)
    for n in sorted({USER_GRID[name][0] for name in methods} - {0}):
        # Normalize by the whole prefix's absolute weight. Dividing by the
        # single matching similarity would erase the signal at budget one.
        cf = model.similarities[n][np.ix_(available, seen)] @ weights / scale
        signals[f"cf_{n}"] = cf, np.ptp(cf) == 0
        c = percentiles(cf)
        for name in methods:
            limit, (wp, wg, wc) = USER_GRID[name]
            if n == limit and name.startswith("hybrid"):
                signals[name] = wp*p + wg*g + wc*c, not (np.ptp(c) or np.ptp(g))
    return available, {name: (pop, True) if signals[name][1] else signals[name]
                       for name in methods}


@dataclass(frozen=True)
class MovieModel:
    genres: np.ndarray
    rates: np.ndarray
    global_rate: float


def fit_movies(train, flags):
    active = flags[train[:, 1], 1:].astype(float)
    positive = (train[:, 2] >= 4).astype(float)
    base = float(positive.mean())
    rates = (positive @ active + SMOOTH * base) / (active.sum(axis=0) + SMOOTH)
    return MovieModel(normalize(flags[:, 1:]), rates, base)


def movie_pool(model, ids):
    active = model.genres[ids] > 0
    counts = active.sum(axis=1)
    prior = np.divide(active @ model.rates, counts, where=counts > 0,
                      out=np.full(len(ids), model.global_rate))
    # A separate permutation for each sorted pool, shared across all methods.
    tie = rng("movies", "tie", *map(int, ids)).permutation(len(ids))
    return prior, tie


def movie_scores(model, ids, prior, history):
    genre = content(model.genres[ids], model.genres[history[:, 0]], history[:, 1])
    g, p = percentiles(genre), percentiles(prior)
    scores = {}
    for name, weight in MOVIE_GRID.items():
        if weight is None:
            scores[name] = np.zeros(len(ids))  # no counts or co-ratings
        elif weight == 0 or not np.ptp(g):
            scores[name] = prior
        elif weight == 1:
            scores[name] = genre
        else:
            scores[name] = (1 - weight)*p + weight*g
    return scores
