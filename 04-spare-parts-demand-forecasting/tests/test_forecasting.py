"""Causal feature and model checks for one-step-ahead evaluation."""

import numpy as np
import pandas as pd
import pytest

from src.data import simulate
from src.evaluate import metrics
from src.features import make_features, rolling_origins, sba, split_dates
from src.train import Forecaster, backtest


def test_folds_are_chronological():
    dates = split_dates(simulate())
    train, validation, test = dates.values()
    assert [len(d) for d in dates.values()] == [208, 52, 52]
    assert train[-1] < validation[0] < validation[-1] < test[0]
    folds = list(rolling_origins(train))
    assert [len(a) for a, _ in folds] == [130, 156, 182]
    for history, evaluation in folds:
        assert history[-1] < evaluation[0] and len(evaluation) == 26
        assert history.union(evaluation).isin(train).all()
    assert len(set().union(*(set(b) for _, b in folds))) == 78


def test_features_ignore_current_and_future_demand():
    panel = simulate()
    cutoff = panel.date.unique()[105]
    changed = panel.copy()
    changed.loc[changed.date >= cutoff, "demand"] = 999
    for_compare = []
    for data in (panel, changed):
        rows = make_features(data)
        for_compare.append(rows[rows.date <= cutoff].drop(columns="demand"))
    pd.testing.assert_frame_equal(*for_compare)


def test_lags_do_not_cross_parts_or_include_target():
    panel = simulate()
    first = panel.part_id == "FILTER-01"
    panel.loc[first, "demand"] = np.arange(first.sum())
    rows = make_features(panel.sample(frac=1, random_state=7))
    row = rows[rows.part_id == "FILTER-01"].iloc[0]
    assert row.demand == 52 and row.lag_1 == 51 and row.lag_52 == 0
    assert row.mean_4 == 49.5 and row.average == 25.5 and row.frequency == 51 / 52


def test_intermittent_forecast():
    values = pd.Series([0, 4, 0, 0, 8, 0])
    assert sba(values, 0.2) == pytest.approx([0, 0, 1.8, 1.8, 1.8, .9 * 4.8 / 2.2])
    assert sba(pd.Series([0, 0]), .1) == [0, 0]
    with pytest.raises(ValueError):
        sba(values, 0)


@pytest.mark.parametrize("method,value", [
    ("Naive", 51), ("Historical average", 25.5), ("Seasonal naive", 0),
])
def test_baselines(method, value):
    panel = simulate().query("part_id == 'FILTER-01'").copy()
    panel["demand"] = np.arange(len(panel))
    assert Forecaster(method, {}).predict(make_features(panel))[0] == value


def test_test_set_does_not_change_selection_or_first_forecast():
    panel = simulate().query("part_id == 'FUSE-01'").copy()
    dates = split_dates(panel)
    first = backtest(make_features(panel), dates)
    panel.loc[panel.date.isin(dates["test"]), "demand"] = 99
    second = backtest(make_features(panel), dates)
    assert first[0]["selected"] == second[0]["selected"]
    assert first[2] == second[2]
    for name, details in first[0]["methods"].items():
        other = second[0]["methods"][name]
        for key in ("params", "search", "validation"):
            assert details[key] == other[key]
        assert first[1][name].iloc[0] == second[1][name].iloc[0]
        assert details["test"] != other["test"]


def test_metrics_keep_zero_weeks():
    assert metrics([0, 4], [1, 2]) == pytest.approx({
        "mae": 1.5, "rmse": np.sqrt(2.5), "wape_pct": 75, "bias": -0.5,
    })
    assert metrics([0], [2]) == {"mae": 2, "rmse": 2, "wape_pct": None, "bias": 2}
    assert metrics([0], [0])["wape_pct"] is None


@pytest.mark.parametrize("y,p", [
    ([], []), ([1], [2, 3]), ([np.nan], [1]), ([1], [np.inf]), ([-1], [0]), ([0], [-1]),
])
def test_bad_scores(y, p):
    with pytest.raises(ValueError):
        metrics(y, p)
