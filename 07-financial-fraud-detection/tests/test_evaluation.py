import numpy as np
import pytest

from src.evaluation import amount_bands, evaluate, wilson
from src.selection import decide, optimize


def brute(y, score, budget):
    options = [(0, 0, float("inf"))]
    for t in set(score):
        selected = score >= t
        fp = int(sum(selected & (y == 0)))
        if fp * 10000 <= budget * int(sum(y == 0)):
            options.append((int(sum(selected & (y == 1))), -fp, t))
    best = max(options)
    return best[2] if best[0] else None


def test_optimizer_reference():
    rng = np.random.default_rng(42)
    budgets = [0, 1, 5, 10, 1000, 5000, 10000]
    for n in range(2, 60):
        y = np.r_[1, 0, rng.integers(2, size=n-2)]
        scores = rng.integers(8, size=n) / 7
        answers, _ = optimize(y, scores, budgets)
        for budget in budgets:
            rule = answers[str(budget)]["rule"]
            assert rule["threshold"] == brute(y, scores, budget)
            assert decide(scores, rule).sum() == answers[str(budget)]["alerts"]


@pytest.mark.parametrize("negatives, permitted", [(1999, False), (2000, True), (2001, True)])
def test_inclusive_budget_and_tied_scores(negatives, permitted):
    y = np.r_[1, np.zeros(negatives)]
    scores = np.r_[1, 1, np.zeros(negatives - 1)]
    policy = optimize(y, scores, [5])[0]["5"]
    assert policy["alerts"] == (2 if permitted else 0)
    assert policy["zero_recall"] == (not permitted)
    if not permitted:
        assert policy["rule"] == dict(mode="no_alert", threshold=None)
        assert not decide([1.0], policy["rule"]).any()


def test_metrics_and_bands():
    y = np.array([0, 0, 1, 1, 1, 0])
    s = np.array([.6, .1, .8, .3, .7, .4])
    amounts = np.array([0, 10, 50, 100, 500, 1000])
    result = evaluate(y, s, s >= .5, amounts)
    assert [result[k] for k in ("tn", "fp", "fn", "tp")] == [2, 1, 1, 2]
    for key in ("macro_f1", "balanced_accuracy", "accuracy"):
        assert result[key] == pytest.approx(2/3)
    assert result["amounts"] == dict(total=650, flagged=550, missed=100, fraction=550/650)
    assert result["fp_per_10000"] == pytest.approx(10000/3)
    bands = amount_bands(y, s >= .5, amounts)
    assert all(b["rows"] == 1 and b["sparse"] for b in bands)
    assert sum(b["fn"] for b in bands) == 1
    assert wilson(5, 10) == pytest.approx([.236593, .763407], abs=1e-6)
    assert wilson(0, 0) is None


def test_undefined():
    result = evaluate([0], [.2], [False], [0])
    assert result["by_class"]["1"] == dict(precision=None, recall=None, f1=None)
    assert result["ap"] is result["roc_auc"] is result["amounts"]["fraction"] is None
    assert evaluate([], [], [], [])["budget_met"] is None
