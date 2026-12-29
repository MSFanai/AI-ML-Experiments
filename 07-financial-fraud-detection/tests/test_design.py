import numpy as np
import pandas as pd
import pytest

from src.config import FEATURES
from src.pipelines import build, fit, scores
from src.selection import rank
from src.splits import audit, folds, split


def test_time_ties_and_coverage(frame):
    shuffled = frame.sample(frac=1, random_state=11)
    blocks = split(shuffled)
    ordered = pd.concat(blocks)
    assert ordered.equals(shuffled.sort_values("Time", kind="stable"))
    assert ordered.index.is_unique
    assert all(a.Time.max() < b.Time.min() for a, b in zip(blocks, blocks[1:]))
    inverted = split(shuffled.assign(Class=1 - shuffled["Class"]))
    assert all(a.index.equals(b.index) for a, b in zip(blocks, inverted))
    with pytest.raises(ValueError):
        split(frame.assign(Time=0))
    with pytest.raises(ValueError):
        split(frame.assign(Class=1))


def test_fold_isolation_and_predictors(frame):
    dev, cutoff, test = split(frame)
    previous = set()
    for train, valid in folds(dev):
        assert train.Time.max() < valid.Time.min()
        assert set(train.index).isdisjoint(valid.index)
        assert previous.issubset(train.index)
        previous = set(train.index) | set(valid.index)
        assert previous.isdisjoint(cutoff.index) and previous.isdisjoint(test.index)
        model = fit("Logit", train.assign(id=train.index, target=train["Class"]))
        assert list(model.feature_names_in_) == FEATURES
        assert model["scale"].mean_[-1] == pytest.approx(np.log1p(train.Amount).mean())
        assert model["scale"].n_samples_seen_ == len(train)
        altered = valid.assign(Time=0, Class=0, id=-100)
        np.testing.assert_array_equal(scores(model, valid), scores(model, altered))
    assert previous == set(dev.index)
    assert build("Boost small")[-1].early_stopping is False


def test_repeats_within_and_across_windows(frame):
    rows = frame.iloc[[0, 0, 1, 0, 2, 2]].reset_index(drop=True)
    rows.Time = [0, 0, 1, 2, 3, 4]
    rows.loc[3, "Class"] = 0
    result, mask = audit(rows, 3)
    assert result["exact_extra_rows"] == 1
    assert result["predictor_extra_rows"] == 3
    assert result["contradictory_vectors"] == 1
    assert result["vectors_across_times"] == 2
    assert mask.tolist() == [False, True, True]


def test_ranking():
    results = {"Prior": dict(mean_ap=1, sd_ap=0), "Boost small": dict(mean_ap=.8, sd_ap=.2),
               "Logit": dict(mean_ap=.8, sd_ap=.2), "Forest deep": dict(mean_ap=.79, sd_ap=0)}
    assert rank(results) == "Logit"
    results["Boost small"]["sd_ap"] = .1
    assert rank(results) == "Boost small"
