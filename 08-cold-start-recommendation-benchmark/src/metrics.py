"""Full-list ranking checks and paired, user-level uncertainty."""

import numpy as np

from .config import K, RESAMPLES

DISCOUNT = 1 / np.log2(np.arange(2, K + 2))
NAMES = ("ndcg", "recall", "precision", "hit_rate")


def measure(ranked, relevant, seen):
    if len(ranked) != K or len(set(ranked)) != K or seen.intersection(ranked):
        raise ValueError("Expected ten distinct unseen recommendations")
    if not relevant:
        raise ValueError("Need at least one relevant item")
    gains = np.array([m in relevant for m in ranked])
    hits = int(gains.sum())
    ideal = DISCOUNT[:len(relevant)].sum()
    return (float(gains @ DISCOUNT / ideal), hits / len(relevant), hits / K, int(hits > 0))


class Aggregate:
    def __init__(self):
        self.values = {}
        self.catalog = set()

    def add(self, case, ranked, seen):
        if case.user in self.values:
            raise ValueError("Duplicate evaluation user")
        self.values[case.user] = measure(ranked, case.relevant, seen)
        self.catalog.update(ranked)

    def summary(self, size):
        if not self.values:
            return dict.fromkeys((*NAMES, "coverage")) | {"reason": "No eligible users"}
        means = np.mean(list(self.values.values()), axis=0)
        return dict(zip(NAMES, means.tolist()), coverage=len(self.catalog) / size)


def paired(selected, baseline, generator):
    if selected.values.keys() != baseline.values.keys():
        raise ValueError("Different cohorts")
    if not selected.values:
        return dict(delta=None, lower=None, upper=None, reason="No eligible users")
    diff = np.array([selected.values[u][0] - baseline.values[u][0]
                     for u in sorted(selected.values)])
    draws = np.empty(RESAMPLES)
    for start in range(0, RESAMPLES, 100):
        batch = draws[start:start+100]
        batch[:] = generator.choice(diff, size=(len(batch), len(diff))).mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return dict(delta=float(diff.mean()), lower=float(lo), upper=float(hi))
