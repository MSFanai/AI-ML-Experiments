"""Replenishment arithmetic, delivery timing and inventory conservation."""

import math

import pytest

from src.inventory import plan, replay, summarize


def test_continuous_and_periodic_targets():
    assert plan(2.5, 4, 3) == {
        "lead_demand": 10, "safety_stock": 10, "reorder_point": 20, "weekly_target": 24,
    }
    assert plan(0, 1, 0)["weekly_target"] == 0
    assert plan(1, 3, 2, z=0)["weekly_target"] == 4


@pytest.mark.parametrize("args", [
    (-1, 2, 1), (1, 0, 1), (1, 1.5, 0), (0, 1, -1), (math.inf, 1, 1),
    (0, 1, math.nan), (0, 1, 2, -1),
])
def test_invalid_plans(args):
    with pytest.raises(ValueError):
        plan(*args)


def test_pipeline_and_lost_sales():
    rows = replay([3, 2, 1, 0], [5] * 4, lead=2, initial=2, cap=2)
    assert rows.ordered.tolist() == [3, 2, 0, 1]
    assert rows.received.tolist() == [0, 0, 3, 2]
    assert rows.shortage.tolist() == [1, 2, 0, 0]
    assert rows.stock.tolist() == [0, 0, 2, 4]
    assert rows.excess.tolist() == [0, 0, 0, 2]
    assert 2 + rows.received.sum() == rows.stock.iloc[-1] + (rows.demand - rows.shortage).sum()
    totals = summarize(rows.assign(date=range(4)))
    assert totals["fill_pct"] == 50 and totals["stockout_part_weeks"] == 2


def test_no_demand_has_no_fill_rate():
    rows = replay([0], [0], 1, 0, 0)
    assert summarize(rows.assign(date=[1]))["fill_pct"] is None


@pytest.mark.parametrize("args", [
    ([], [], 1, 0, 0), ([2], [0], 0, 0, 0), ([-1], [3], 1, 0, 0), ([1], [1, 1], 1, 0, 0),
])
def test_bad_ledger(args):
    with pytest.raises(ValueError):
        replay(*args)
