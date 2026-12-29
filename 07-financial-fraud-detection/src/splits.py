"""Chronological partitions and aggregate audits."""
import numpy as np

from .config import BLOCKS, BOUNDARIES, FEATURES


def describe_window(frame):
    fraud = int(frame["Class"].sum())
    return dict(rows=len(frame), fraud=fraud, legitimate=len(frame) - fraud,
                start=float(frame.Time.min()), end=float(frame.Time.max()))


def partition(frame, boundaries):
    ordered = frame.sort_values("Time", kind="stable")
    times = ordered.Time.to_numpy()
    if not ordered.index.is_unique or not len(times):
        raise ValueError("Need unique row indices and nonempty data.")
    # Include the entire timestamp containing the last intended row on the left.
    cuts = [0]
    for fraction in boundaries:
        position = int(len(times) * fraction)
        if not 0 < position < len(times):
            raise ValueError("Insufficient rows.")
        cuts.append(int(times.searchsorted(times[position - 1], side="right")))
    cuts.append(len(times))
    windows = [ordered.iloc[a:b] for a, b in zip(cuts, cuts[1:])]
    if any(set(w["Class"]) != {0, 1} for w in windows):
        raise ValueError("Each chronological block requires both classes.")
    if any(a.Time.max() >= b.Time.min() for a, b in zip(windows, windows[1:])):
        raise ValueError("Overlapping time windows.")
    indices = np.concatenate([w.index for w in windows])
    if not np.array_equal(indices, ordered.index.to_numpy()):
        raise ValueError("Invalid row coverage.")
    return windows


def split(frame):
    return partition(frame, BOUNDARIES)


def folds(dev):
    blocks = partition(dev, [i / BLOCKS for i in range(1, BLOCKS)])
    ordered = dev.sort_values("Time", kind="stable")
    end = len(blocks[0])
    for valid in blocks[1:]:
        yield ordered.iloc[:end], valid
        end += len(valid)


def audit(ordered, test_size):
    repeated = ordered.duplicated(FEATURES, keep=False)
    groups = ordered.loc[repeated].groupby(FEATURES, sort=False)
    extra = ordered.duplicated(FEATURES)
    # A recurrence within test alone must still count as unseen.
    previous = ordered.iloc[:-test_size]
    earlier = previous[FEATURES].drop_duplicates()
    test = ordered.iloc[-test_size:][FEATURES]
    matches = test.merge(earlier, how="left", on=FEATURES, indicator=True, validate="m:1")
    report = dict(
        shape=list(ordered.shape), dtypes=ordered.dtypes.astype(str).to_dict(),
        missing=int(ordered.isna().sum().sum()),
        nonfinite=int((~np.isfinite(ordered.to_numpy())).sum()),
        time_range=[float(ordered.Time.min()), float(ordered.Time.max())],
        classes=ordered["Class"].value_counts().sort_index().to_dict(),
        exact_extra_rows=int(ordered.duplicated().sum()),
        predictor_extra_rows=int(extra.sum()),
        repeated_vectors=int(groups.ngroups),
        vectors_across_times=int((groups.Time.nunique() > 1).sum()),
        contradictory_vectors=int((groups["Class"].nunique() > 1).sum()),
    )
    return report, matches["_merge"].eq("left_only").to_numpy()


def explore(dev):
    features = dev[FEATURES]
    return dict(fraud_fraction=float(dev["Class"].mean()),
                constant_features=features.columns[features.nunique() == 1].tolist(),
                distributions=features.describe().to_dict())
