import numpy as np
import pandas as pd
import pytest

from src.evaluation import choose_threshold, metrics
from src.pipelines import GRID, build
from src.schema import FEATURES, NUMERIC, SHORTCUTS, TARGET, encode
from src.selection import winner
from src.splits import group_ids, group_summary, split


def test_isolation_including_conflicts(flows):
    opposite = flows.iloc[[0]].copy()
    opposite["id.orig_p"] = 99
    opposite["flow_duration"] = -0.
    opposite["service"] = "unseen"
    opposite[TARGET] = "NMAP_FIN_SCAN"
    frame = pd.concat([flows, opposite], ignore_index=True)
    x, cat = frame[FEATURES], frame[TARGET]
    groups = group_ids(x)
    assert groups[0] == groups[-1]
    assert group_summary(groups, cat)["binary_conflicts"] == 1
    train, test, folds, report = split(x, cat)
    assert report == split(x, cat)[-1]
    for a, b in [(train, test)] + [(train[t], train[v]) for t, v in folds]:
        assert not set(a) & set(b)
        assert not set(groups[a]) & set(groups[b])
    reduced = build(GRID[1], reduced=True)
    assert not set(SHORTCUTS) & set(reduced["features"].transformers[0][2])


def test_fold_local_scaling_imputation_and_unseen(flows):
    x = flows[FEATURES].copy()
    x.loc[0, "flow_duration"] = np.nan
    x.loc[80:, "service"] = "validation-only"
    x.loc[80:, "flow_duration"] = 10000
    model = build(GRID[1]).fit(x.iloc[:80], encode(flows[TARGET])[:80])
    transforms = model["features"].named_transformers_
    idx = NUMERIC.index("flow_duration")
    assert transforms["numbers"][0].statistics_[idx] == pytest.approx(.4)
    assert transforms["numbers"][1].mean_[idx] == pytest.approx(.4)
    assert "validation-only" not in transforms["text"][1].categories_[1]
    assert model.predict_proba(x.iloc[80:]).shape == (10, 2)


def test_selection_order():
    def candidate(f1, accuracy):
        return {"macro_f1": {"mean": f1}, "balanced_accuracy": {"mean": accuracy}}
    assert winner([candidate(.5, 1), candidate(.6, .6), candidate(.6, .7),
                   candidate(.6, .7)]) == 2


def test_inclusive_limit_and_tied_scores():
    y = np.array([0] * 100 + [1, 1, 1])
    scores = np.array([.95, .6] + [.1] * 98 + [.9, .8, .6])
    result = choose_threshold(y, scores)
    assert result["threshold"] == .8
    assert result["oof"]["fpr"] == .01
    assert result["oof"]["tp"] == 2
    assert result["cutoffs"] == len(set(scores)) + 1
    assert choose_threshold([0, 0, 1], [.4, .5, .6], 1)["threshold"] == .6
    fallback = choose_threshold([0, 1], [1, 1])
    assert fallback["never_alert"] and fallback["threshold"] > 1
    assert fallback["oof"]["intrusion"]["precision"] is None


def test_confusion_and_undefined():
    r = metrics([0, 0, 0, 1, 1], [1, 0, 0, 0, 1])
    assert [r[k] for k in ("tn", "fp", "fn", "tp")] == [2, 1, 1, 1]
    assert r["per_1000"] == pytest.approx(1000 / 3)
    assert r["miss_rate"] == .5
    assert r["macro_f1"] == pytest.approx((2 / 3 + .5) / 2)
    assert metrics([1], [1], [1])["roc_auc"] is None
    assert metrics([1], [1])["fpr"] is None
