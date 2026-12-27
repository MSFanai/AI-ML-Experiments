"""Deterministic group assignment and auditable partition checks."""
import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import FOLDS, OUTER, SEED
from .schema import FEATURES, REDUCED, encode


def group_ids(x, columns=REDUCED):
    # Factorization respects numeric equality (including signed zeros) and groups nulls.
    return x.groupby(columns, sort=False, dropna=False).ngroup().to_numpy()


def group_summary(groups, categories):
    counts = pd.DataFrame({"category": categories.to_numpy(), "binary": encode(categories),
                           "group": groups})
    grouped = counts.groupby("group")
    sizes = grouped.size()
    return {
        "groups": len(sizes), "largest": int(sizes.max()),
        "duplicates": int(len(groups) - len(sizes)),
        "category_conflicts": int((grouped.category.nunique() > 1).sum()),
        "binary_conflicts": int((grouped.binary.nunique() > 1).sum()),
        "groups_per_category": counts.groupby("category")["group"].nunique().to_dict(),
    }


def partitions(categories, groups, k):
    # Shuffle group IDs before the stable size/variance sort. This keeps every
    # group's category histogram attached to its own ID throughout assignment.
    _, ids = np.unique(groups, return_inverse=True)
    shuffled = np.random.default_rng(SEED).permutation(ids.max() + 1)[ids]
    splitter = StratifiedGroupKFold(n_splits=k)
    y = encode(categories)
    for train, valid in splitter.split(ids, categories, shuffled):
        if (np.intersect1d(train, valid).size or len(train) + len(valid) != len(ids)
                or np.intersect1d(groups[train], groups[valid]).size):
            raise ValueError("Invalid partition or overlapping groups")
        if any(len(np.unique(y[idx])) != 2 for idx in (train, valid)):
            raise ValueError("Both classes required on each side of every split")
        yield train, valid


def describe(categories, groups, idx):
    selection = categories.iloc[idx]
    return {
        "rows": len(idx), "fraction": len(idx) / len(groups),
        "groups": int(np.unique(groups[idx]).size),
        "categories": selection.value_counts().to_dict(),
        "classes": np.bincount(encode(selection)).tolist(),
        "indices_sha256": hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest(),
    }


def split(x, categories):
    groups = group_ids(x)
    # Choose by coverage and size only, before any model is fit.
    outer = list(partitions(categories, groups, OUTER))

    def distance(i):
        train, test = outer[i]
        coverage = sum(categories.iloc[idx].nunique() for idx in (train, test))
        return -coverage, abs(len(test) / len(x) - 1 / OUTER)

    chosen = min(range(OUTER), key=distance)
    train, test = outer[chosen]
    inner = categories.iloc[train]
    folds = list(partitions(inner, groups[train], FOLDS))
    if not np.array_equal(np.sort(np.concatenate([v for _, v in folds])), np.arange(len(train))):
        raise ValueError("Each training row must be validated exactly once")
    summary = {
        "outer_fold": chosen, "outer_sizes": [len(v) for _, v in outer],
        "full": group_summary(group_ids(x, FEATURES), categories),
        "reduced": group_summary(groups, categories),
        "train": describe(categories, groups, train),
        "holdout": describe(categories, groups, test),
        "validation": [describe(inner, groups[train], v) for _, v in folds],
        "overlap_rows": int(np.intersect1d(train, test).size),
        "overlap_groups": int(np.intersect1d(groups[train], groups[test]).size),
    }
    return train, test, folds, summary
