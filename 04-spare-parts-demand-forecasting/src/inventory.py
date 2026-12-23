"""Periodic review with deterministic delivery and lost sales."""

from math import ceil, isfinite, sqrt
from numbers import Integral

import pandas as pd

Z = 1.645
COVER_WEEKS = 4


def plan(rate: float, lead: int, sigma: float, z: float = Z) -> dict:
    """Return a continuous review reference and a weekly order-up-to target."""
    if not isinstance(lead, Integral) or isinstance(lead, bool) or lead < 1:
        raise ValueError("Lead time must be a positive integer")
    if any(not isfinite(x) or x < 0 for x in (rate, sigma, z)):
        raise ValueError("Rate, uncertainty and service factor must be nonnegative and finite")
    safety = ceil(z * sigma * sqrt(lead))
    return {
        "lead_demand": rate * lead,
        "safety_stock": safety,
        "reorder_point": ceil(rate * lead + safety),
        "weekly_target": ceil(rate * (lead + 1) + z * sigma * sqrt(lead + 1)),
    }


def replay(actual, targets, lead: int, initial: int, cap: int) -> pd.DataFrame:
    """Receive, order against inventory position, then serve this week's demand."""
    if not len(actual) or len(actual) != len(targets):
        raise ValueError("Demand and target histories must be nonempty and aligned")
    if lead < 1 or any(not isinstance(x, Integral) or x < 0
                       for x in (lead, initial, cap, *actual, *targets)):
        raise ValueError("Invalid inventory quantities or lead time")
    on_hand = initial
    pipeline = [0] * lead
    records = []
    for units, target in zip(actual, targets):
        received = pipeline.pop(0)
        on_hand += received
        order = max(0, target - on_hand - sum(pipeline))
        pipeline.append(order)
        lost = max(0, units - on_hand)
        on_hand = max(0, on_hand - units)
        records.append({
            "demand": units, "received": received, "ordered": order,
            "shortage": lost, "stock": on_hand, "excess": max(0, on_hand - cap),
        })
    return pd.DataFrame(records)


def summarize(ledger: pd.DataFrame) -> dict:
    total = int(ledger.demand.sum())
    lost = int(ledger.shortage.sum())
    weeks = ledger.date.nunique()
    return {
        "demand": total, "lost_units": lost,
        "fill_pct": 100 * (1 - lost / total) if total else None,
        "stockout_part_weeks": int(ledger.shortage.gt(0).sum()),
        "excess_unit_weeks": int(ledger.excess.sum()),
        "mean_total_stock": float(ledger.stock.sum() / weeks),
    }


def compare_policies(scored, pretest_mean, sigma, winner):
    """Use identical initial stock, limits and lead times in every scenario."""
    policies = {
        "Average": ("Historical average", 0),
        "Average + buffer": ("Historical average", Z),
        "Selected + buffer": (winner, Z),
    }
    results = {}
    for policy, (method, z) in policies.items():
        ledgers = []
        for part, rows in scored.groupby("part_id"):
            lead = int(rows.lead_weeks.iloc[0])
            initial = ceil(pretest_mean[part] * lead)
            cap = ceil(pretest_mean[part] * COVER_WEEKS)
            targets = [plan(rate, lead, sigma[part], z)["weekly_target"] for rate in rows[method]]
            ledger = replay(rows.demand.tolist(), targets, lead, initial, cap)
            ledger["date"] = rows.date.to_numpy()
            ledgers.append(ledger)
        results[policy] = summarize(pd.concat(ledgers))
    return results
