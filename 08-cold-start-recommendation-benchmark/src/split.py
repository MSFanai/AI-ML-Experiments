"""Entity holdouts. Only Cases contain the private evaluation labels."""

from dataclasses import dataclass

import numpy as np

from .config import K, rng


@dataclass(frozen=True)
class Case:
    user: int
    history: np.ndarray  # (movie ID, stars), slice before calling the ranker
    relevant: set


def partition(ids, task):
    shuffled = rng(task, "split").permutation(np.unique(ids))
    n = round(len(shuffled) / 10)
    cuts = [len(shuffled) - 2*n, len(shuffled) - n]
    return tuple(np.sort(group) for group in np.split(shuffled, cuts))


def histories(rows):
    """Index once instead of scanning the ratings for every evaluation user."""
    ordered = rows[np.lexsort((rows[:, 1], rows[:, 0]))]
    users, starts = np.unique(ordered[:, 0], return_index=True)
    return dict(zip(users, np.split(ordered, starts[1:])))


def user_cases(rows, users, catalog):
    held = rows[np.isin(rows[:, 0], users)]
    known = held[np.isin(held[:, 1], catalog)]
    by_user = histories(known)
    counts = dict(total=len(users), unseen_interactions=len(held) - len(known),
                  in_catalog=len(known), short_history=0, no_positive=0,
                  few_candidates=0, tied_timestamps=0)
    cases = []
    for user in users:
        events = by_user.get(user, known[:0])
        if len(events) < 5:
            counts["short_history"] += 1
            continue
        # Input is sorted by movie ID, so even equal timestamps are row-order invariant.
        tie = rng("users", "time", int(user)).permutation(len(events))
        ordered = events[np.lexsort((tie, events[:, 3]))]
        counts["tied_timestamps"] += int(len(np.unique(events[:, 3])) < len(events))
        query = ordered[5:]
        positives = set(query[query[:, 2] >= 4, 1])
        if not positives:
            counts["no_positive"] += 1
        elif len(catalog) - 5 < K:
            counts["few_candidates"] += 1
        else:
            cases.append(Case(int(user), ordered[:5, 1:3].copy(), positives))
    return summarize(cases, counts)


def movie_cases(rows, training, pool):
    train = histories(training)
    held = rows[np.isin(rows[:, 1], pool)]
    positives = histories(held[held[:, 2] >= 4])
    users = np.unique(rows[:, 0])
    counts = dict(total=len(users), held_interactions=len(held), short_history=0,
                  no_positive=0, few_candidates=0)
    cases = []
    for user in users:
        if user not in train or len(train[user]) < 5:
            counts["short_history"] += 1
        elif user not in positives:
            counts["no_positive"] += 1
        elif len(pool) < K:
            counts["few_candidates"] += 1
        else:
            cases.append(Case(int(user), train[user][:, 1:3], set(positives[user][:, 1])))
    return summarize(cases, counts)


def summarize(cases, counts):
    counts.update(eligible=len(cases), excluded=counts["total"] - len(cases),
                  relevant_items=sum(len(case.relevant) for case in cases))
    return cases, counts
