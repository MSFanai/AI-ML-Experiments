"""Validate the pinned CSV and build mutually exclusive group partitions."""

from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import DATA, RESULTS, SEED, SOURCE, write_json
from .download_data import verify
from .preprocessing import group_key, normalize

COLUMNS = ["flags", "instruction", "category", "intent", "response"]


def mapping(frame):
    pairs = frame[["intent", "category"]].drop_duplicates()
    if pairs.intent.duplicated().any():
        raise ValueError("An intent maps to multiple categories")
    return dict(sorted(zip(pairs.intent, pairs.category)))


def validate(raw):
    if raw.empty or set(raw.columns) != set(COLUMNS) or raw.columns.has_duplicates:
        raise ValueError(f"Expected nonempty Bitext schema {COLUMNS}")
    for col in COLUMNS:
        if not raw[col].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
            raise ValueError(f"Missing or invalid values in {col}")
    if not (raw.category.str.fullmatch("[A-Z_]+").all()
            and raw.intent.str.fullmatch("[a-z_]+").all()):
        raise ValueError("Invalid label format")
    labels = mapping(raw)
    keys = raw.instruction.map(group_key)
    if raw.groupby(keys).intent.nunique().max() > 1:
        raise ValueError("Equivalent messages have inconsistent intents")
    report = {
        "source": SOURCE,
        "rows": len(raw),
        "columns": list(raw.columns),
        "missing": raw.isna().sum().to_dict(),
        "duplicate_rows": int(raw.duplicated().sum()),
        "duplicate_messages": int(raw.instruction.duplicated().sum()),
        "normalized_duplicates": int(raw.instruction.map(normalize).duplicated().sum()),
        "groups": int(keys.nunique()),
        "largest_group": int(keys.value_counts().max()),
        "categories": raw.category.value_counts().to_dict(),
        "intents": raw.intent.value_counts().to_dict(),
        "intent_to_category": labels,
        "characters": raw.instruction.str.len().describe().to_dict(),
    }
    # One vote per normalized input. More aggressive equivalences stay grouped.
    frame = raw[["instruction", "category", "intent"]].assign(group=keys)
    return frame.loc[~raw.instruction.map(normalize).duplicated()].reset_index(drop=True), report


def load_data():
    if not DATA.exists():
        raise FileNotFoundError("Run python -m src.download_data first")
    verify(DATA)
    raw = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    frame, report = validate(raw)
    if (len(raw), raw.category.nunique(), raw.intent.nunique()) != (26872, 11, 27):
        raise ValueError("Unexpected Bitext dimensions")
    return raw, frame, report


def folds(frame, count):
    # Seed tie order without decoupling group IDs from class frequencies.
    codes, unique = pd.factorize(frame.group)
    groups = np.random.default_rng(SEED).permutation(len(unique))[codes]
    splitter = StratifiedGroupKFold(n_splits=count)
    for train, held in splitter.split(frame.instruction, frame.intent, groups):
        for index in (train, held):
            if set(frame.intent.iloc[index]) != set(frame.intent):
                raise ValueError("Too few groups for stratification")
        yield train, held


def partitions(frame):
    dev, test = next(folds(frame, 5))
    train, reserve = next(folds(frame.iloc[dev], 4))
    calibration, review = next(folds(frame.iloc[dev[reserve]], 2))
    indices = {
        "train": dev[train],
        "calibration": dev[reserve[calibration]],
        "review": dev[reserve[review]],
        "test": test,
    }
    parts = {name: frame.iloc[idx].reset_index(drop=True) for name, idx in indices.items()}
    for a, b in combinations(parts.values(), 2):
        if set(a.group) & set(b.group):
            raise RuntimeError("Group leakage between partitions")
    return parts


def explore():
    raw, frame, report = load_data()
    parts = partitions(frame)
    report["partitions"] = {
        name: {"rows": len(part), "groups": part.group.nunique(),
               "intents": part.intent.value_counts().to_dict()}
        for name, part in parts.items()
    }
    # Vocabulary summaries use training messages only.
    words, phrases = Counter(), Counter()
    for message in parts["train"].instruction:
        tokens = normalize(message).split()
        words.update(tokens)
        phrases.update(f"{a} {b}" for a, b in zip(tokens, tokens[1:]))
    report.update(words=dict(words.most_common(15)), bigrams=dict(phrases.most_common(15)))
    write_json(RESULTS / "data.json", report)
    return raw, report


if __name__ == "__main__":
    _, summary = explore()
    print(summary["categories"], summary["intents"])
    print({k: v["rows"] for k, v in summary["partitions"].items()})
