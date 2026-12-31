import numpy as np
import pytest

from src.config import MOVIE_GRID, USER_GRID, rng
from src.metrics import Aggregate, measure, paired
from src.ranking import (content, fit_movies, fit_users, movie_pool, movie_scores,
                         normalize, percentiles, top_indices, user_scores)
from src.split import movie_cases, partition, user_cases
from src.train import choose


@pytest.mark.parametrize("task", ["users", "movies"])
def test_split(task):
    ids = np.arange(1, 101)
    parts = partition(ids, task)
    assert [len(p) for p in parts] == [80, 10, 10]
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), ids)
    for a, b in zip(parts, partition(ids[::-1], task)):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(partition(ids, "users")[0], partition(ids, "movies")[0])


def test_time_ties_unseen_and_prefix(dataset):
    rows = dataset.ratings.copy()
    rows[:, 3] = 1
    catalog = dataset.movies[1:]
    cases, stats = user_cases(rows, [1], catalog)
    reverse, _ = user_cases(rows[::-1], [1], catalog)
    case = cases[0]
    assert stats["unseen_interactions"] == stats["tied_timestamps"] == 1
    np.testing.assert_array_equal(case.history, reverse[0].history)
    assert not case.relevant.intersection(case.history[:, 0]) and 1 not in case.relevant
    fitted = fit_users(rows[(rows[:, 0] != 1) & (rows[:, 1] != 1)], dataset.genres)
    for b in [0, 1, 3, 5]:
        idx, _ = user_scores(fitted, case.history[:b])
        assert set(fitted.ids[idx]) == set(catalog) - set(case.history[:b, 0])


def test_hidden_ratings_users(dataset):
    train, _, held = partition(dataset.ratings[:, 0], "users")

    def run(rows):
        fitted = fit_users(rows[np.isin(rows[:, 0], train)], dataset.genres)
        case = user_cases(rows, held, fitted.ids)[0][0]
        idx, scores = user_scores(fitted, case.history[:1])
        order = {m: top_indices(v[0], fitted.tie[idx], 10) for m, v in scores.items()}
        return fitted, case, order

    a, case, before = run(dataset.ratings)
    changed = dataset.ratings.copy()
    hidden = (changed[:, 0] == case.user) & (changed[:, 1] != case.history[0, 0])
    changed[hidden, 2] = 6 - changed[hidden, 2]
    b, other, after = run(changed)
    assert case.relevant != other.relevant
    for name in ("ids", "genres", "tie", "popularity"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    for n in a.similarities:
        np.testing.assert_array_equal(a.similarities[n], b.similarities[n])
    for m in USER_GRID:
        np.testing.assert_array_equal(before[m], after[m])


def test_hidden_ratings_movies(dataset):
    train, valid, held = partition(dataset.movies, "movies")

    def run(rows):
        training = rows[np.isin(rows[:, 1], train)]
        model = fit_movies(training, dataset.genres)
        case = movie_cases(rows, training, held)[0][0]
        assert set(case.history[:, 0]) == set(train)
        assert case.relevant.issubset(held)
        prior, tie = movie_pool(model, held)
        scores = movie_scores(model, held, prior, case.history)
        orders = {m: top_indices(s, tie, 10) for m, s in scores.items()}
        np.testing.assert_array_equal(orders["popularity"], orders["cf"])
        return model, orders

    a, before = run(dataset.ratings)
    changed = dataset.ratings.copy()
    mask = np.isin(changed[:, 1], np.r_[valid, held])
    changed[mask, 2] = 6 - changed[mask, 2]
    changed[mask, 3] += 777
    b, after = run(changed)
    np.testing.assert_array_equal(a.rates, b.rates)
    assert a.global_rate == b.global_rate
    for m in MOVIE_GRID:
        np.testing.assert_array_equal(before[m], after[m])


def test_scoring_math():
    flags = np.zeros((5, 19))
    flags[1, 1] = flags[2, 2] = flags[3, 1] = 1
    train = np.array([[1, 1, 5, 1], [1, 2, 4, 1], [2, 1, 1, 1], [2, 3, 2, 1]])
    model = fit_users(train, flags)
    sim = 5 / np.sqrt(26) / 11
    assert model.similarities[20][0, 1] == pytest.approx(sim)
    _, scores = user_scores(model, np.array([[1, 1]]))
    assert scores["cf_20"][0][0] == pytest.approx(-sim)
    np.testing.assert_array_equal(model.popularity, [1, 1, 0])
    movies = fit_movies(train, flags)
    prior, _ = movie_pool(movies, np.arange(1, 5))
    np.testing.assert_allclose(prior, [11/23, 11/21, 11/23, 0.5])
    features = normalize(np.array([[1, 1], [0, 1], [0, 0]]))
    np.testing.assert_allclose(content(features, features[:1], np.array([1])),
                               [-1, -1/np.sqrt(2), 0])


def test_ties_and_fallback(model):
    np.testing.assert_array_equal(percentiles([1, 2, 2, 5]), [0, 0.5, 0.5, 1])
    np.testing.assert_array_equal(percentiles([4, 4]), [0, 0])
    np.testing.assert_array_equal(top_indices(np.zeros(3), [1, 2, 0], 2), [2, 0])
    for history in [np.empty((0, 2), dtype=int), np.array([[2, 3]])]:
        idx, scores = user_scores(model, history)
        for m, (values, fallback) in scores.items():
            np.testing.assert_array_equal(values, model.popularity[idx])
            assert fallback == (m != "popularity")
    assert user_scores(model, np.array([[10, 5]]))[1]["content"][1]
    assert np.count_nonzero(model.similarities[20], axis=1).max() <= 20


def test_metrics():
    ranked = list(range(1, 11))
    result = measure(ranked, {1, 3, 20}, set())
    assert result == pytest.approx((1.5/(1 + 1/np.log2(3) + 0.5), 2/3, 0.2, 1))
    assert measure(ranked, set(range(1, 21)), set())[0] == pytest.approx(1)
    with pytest.raises(ValueError):
        measure(ranked, {1}, {4})
    with pytest.raises(ValueError):
        measure([1]*10, {1}, set())
    assert Aggregate().summary(0)["ndcg"] is None


def test_pair_by_key():
    a, b = Aggregate(), Aggregate()
    a.values = {1: (0.8,), 2: (0.4,)}
    b.values = {2: (0.2,), 1: (0.6,)}
    result = paired(a, b, rng("users", "bootstrap"))
    assert all(v == pytest.approx(0.2) for v in result.values())
    b.values[2] = (1,)
    result = paired(a, b, rng("users", "bootstrap"))
    assert result["lower"] < 0 < result["upper"]
    assert result == paired(a, b, rng("users", "bootstrap"))
    b.values.pop(1)
    with pytest.raises(ValueError):
        paired(a, b, rng("users", "bootstrap"))


def test_selection():
    scores = dict.fromkeys(USER_GRID, 0.5)
    scores["random"] = 1
    assert choose(scores, USER_GRID) == "popularity"
    scores["content"] = 0.6
    assert choose(scores, USER_GRID) == "content"
