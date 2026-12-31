"""Select once on validation, evaluate frozen policies, save aggregates and model."""

import json
import platform
from importlib.metadata import version

import numpy as np

from . import artifact, data
from .config import (BUDGETS, K, MODEL, MOVIE_GRID, RESAMPLES, RESULTS, SEED,
                     SHRINK, SMOOTH, USER_GRID, rng)
from .metrics import Aggregate, paired
from .ranking import (fit_movies, fit_users, movie_pool, movie_scores, top_indices,
                      user_scores)
from .split import movie_cases, partition, user_cases


def evaluate(task, model, ids, cases, budget=None):
    users = task == "users"
    grid = USER_GRID if users else MOVIE_GRID
    totals = {name: Aggregate() for name in (*grid, "random")}
    if not users:
        prior, tie = movie_pool(model, ids)
    for case in cases:
        history = case.history[:budget]
        seen = set(history[:, 0])
        if users:
            positions, signals = user_scores(model, history)
            candidates, tie = ids[positions], model.tie[positions]
            scores = {name: signal[0] for name, signal in signals.items()}
        else:
            candidates = ids
            scores = movie_scores(model, ids, prior, history)
        # Couple random orders across budgets, masking only visible ratings.
        random = rng(task, "random", case.user).random(len(ids))
        scores["random"] = random[positions] if users else random
        for name, values in scores.items():
            ranked = candidates[top_indices(values, tie, K)]
            totals[name].add(case, ranked, seen)
    return totals


def choose(scores, grid):
    """First maximum in the configured simplicity order, excluding random."""
    valid = [name for name in grid if scores[name] is not None]
    return max(valid, key=scores.get) if valid else next(iter(grid))


def experiment(dataset, task):
    users = task == "users"
    rows = dataset.ratings
    entities = rows[:, 0] if users else dataset.movies
    train, valid, test = partition(entities, task)
    training = rows[np.isin(rows[:, 0 if users else 1], train)]
    grid = USER_GRID if users else MOVIE_GRID
    model = (fit_users if users else fit_movies)(training, dataset.genres)
    budgets = BUDGETS if users else (None,)
    baseline = "popularity" if users else "genre_prior"
    report = dict(split=dict(train=len(train), validation=len(valid), test=len(test),
                             training_ratings=len(training)),
                  grid=grid, comparison=baseline, test={}, differences={})

    def cohort(pool, stage):
        if users:
            ids = model.ids
            cases, counts = user_cases(rows, pool, ids)
        else:
            ids = pool
            cases, counts = movie_cases(rows, training, pool)
        counts["catalog"] = len(ids)
        counts["candidates"] = {key(b): len(ids) - (b or 0) for b in budgets}
        report[stage + "_support"] = counts
        return ids, cases

    def key(b):
        return str(b) if users else "all"

    ids, cases = cohort(valid, "validation")
    validation = {}
    for budget in budgets:
        if budget == 0:
            continue
        totals = evaluate(task, model, ids, cases, budget)
        validation[key(budget)] = {name: agg.summary(len(ids))["ndcg"]
                                   for name, agg in totals.items()}
    scores = {name: float(np.mean([v[name] for v in validation.values()])) if cases else None
              for name in (*grid, "random")}
    selected = choose(scores, grid)
    report.update(validation_ndcg=validation, selection_scores=scores, selected=selected,
                  selection_rule="first maximum" if cases else "no eligible users, first policy")

    ids, cases = cohort(test, "test")
    # Secondary descriptive contrasts. They do not enter model selection.
    report["secondary"] = {}
    for budget in budgets:
        totals = evaluate(task, model, ids, cases, budget)
        report["test"][key(budget)] = {name: agg.summary(len(ids))
                                       for name, agg in totals.items()}
        report["differences"][key(budget)] = paired(
            totals[selected], totals[baseline], rng(task, "bootstrap", budget or 0))
        if users:
            if budget == 0:
                cold = totals[selected]
            else:
                report["secondary"][f"selected_{budget}_minus_zero"] = paired(
                    totals[selected], cold, rng(task, "bootstrap", budget, 1))
        else:
            for i, reference in enumerate(("popularity", "random"), start=1):
                report["secondary"][f"selected_minus_{reference}"] = paired(
                    totals[selected], totals[reference], rng(task, "bootstrap", 0, i))
    return report, model


def benchmark(dataset):
    users, model = experiment(dataset, "users")
    movies, _ = experiment(dataset, "movies")
    return dict(
        seed=SEED, k=K, audit=dataset.audit,
        protocol=dict(
            relevance="held-out stars >= 4, binary gain, log2 discount",
            users="User holdout. Query after five in-catalog slots. Mask visible prefix only.",
            movies="Movie holdout. Five training ratings required. Rank only the stage pool.",
            coverage="distinct recommended IDs / full stage catalog",
            validation="Mean macro NDCG across nonzero budgets or full validation movie pool",
            uncertainty=f"95% paired percentile interval, {RESAMPLES} user resamples",
            user_weights=["popularity", "content", "cf"], user_grid="neighbors, weights",
            movie_grid="content weight, null for tied scores",
            cf_shrinkage=SHRINK, genre_smoothing=SMOOTH),
        versions={"python": platform.python_version(),
                  **{p: version(p) for p in ("numpy", "scipy", "matplotlib", "certifi", "pyparsing",
                                            "pytest", "ipykernel", "nbconvert")}},
        users=users, movies=movies), model


def publish(report, model, results=RESULTS, path=MODEL):
    from .plot import draw

    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    results.mkdir(parents=True, exist_ok=True)
    artifact.save(model, report["users"]["selected"], path)
    draw(report, results / "figures")
    (results / "data.json").write_text(encoded, encoding="utf-8")


def main():
    report, model = benchmark(data.load())
    report["source"] = dict(dataset="MovieLens 100K", url=data.URL,
                            publisher_md5=data.PUBLISHER_MD5, checksum_url=data.URL + ".md5",
                            observed_sha256=data.SHA256, citation="https://doi.org/10.1145/2827872")
    publish(report, model)
    for task in ("users", "movies"):
        section = report[task]
        print(task, section["selected"], section["test_support"])
        for b, methods in section["test"].items():
            print(b, methods[section["selected"]], section["differences"][b])


if __name__ == "__main__":
    main()
