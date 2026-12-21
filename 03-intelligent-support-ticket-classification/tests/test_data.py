from io import BytesIO
from itertools import combinations

import pandas as pd
import pytest

from src import download_data
from src.config import MAX_LENGTH
from src.data import folds, mapping, partitions, validate
from src.preprocessing import group_key, normalize


def test_corrupt_download_never_installed(tmp_path, monkeypatch):
    target = tmp_path / "raw.csv"
    monkeypatch.setattr(download_data, "urlopen", lambda *a, **k: BytesIO(b"bad"))
    with pytest.raises(ValueError, match="checksum"):
        download_data.download(target)
    assert not list(tmp_path.iterdir())


def test_corrupt_cache_rejected(tmp_path):
    target = tmp_path / "raw.csv"
    target.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        download_data.download(target)
    assert target.read_bytes() == b"corrupt"


def test_schema(tickets):
    with pytest.raises(ValueError, match="schema"):
        validate(tickets.drop(columns="flags"))
    with pytest.raises(ValueError, match="schema"):
        validate(tickets.iloc[:0])


@pytest.mark.parametrize("column,value", [
    ("instruction", " "), ("instruction", 42), ("response", None), ("flags", pd.NA),
    ("category", "Not A Label"), ("intent", ""), ("instruction", "???"),
])
def test_invalid_data(tickets, column, value):
    raw = tickets.copy()
    raw.at[0, column] = value
    with pytest.raises(ValueError):
        validate(raw)


def test_many_intents_one_category(tickets):
    labels = mapping(tickets)
    assert labels["cancel_order"] == labels["track_order"] == "ORDER"
    raw = tickets.copy()
    raw.at[0, "category"] = "REFUND"
    with pytest.raises(ValueError, match="multiple categories"):
        validate(raw)


def test_label_conflict(tickets):
    raw = tickets.copy()
    raw.at[0, "instruction"] = raw.instruction.iloc[-1].upper() + "!"
    with pytest.raises(ValueError, match="inconsistent"):
        validate(raw)


def test_normalization():
    assert normalize("  I\tCAN’T  pay!\n {{Order Number}} 923") == "i can't pay!"
    assert group_key("No, don't cancel #456") == group_key("no dont   cancel")
    assert group_key("do not cancel") != group_key("do cancel")


def test_duplicates_and_isolation(tickets):
    first = tickets.iloc[[0]]
    raw = pd.concat([tickets, first, first.assign(instruction=first.instruction.str.upper()),
                     first.assign(instruction=first.instruction + "!")], ignore_index=True)
    frame, report = validate(raw)
    assert report["duplicate_rows"] == 1
    assert report["normalized_duplicates"] == 2
    assert len(frame) == len(tickets) + 1
    assert frame.group.nunique() == len(tickets)
    parts = partitions(frame)
    assert sum(map(len, parts.values())) == len(frame)
    for a, b in combinations(parts.values(), 2):
        assert set(a.group).isdisjoint(b.group)
    for name, part in partitions(frame).items():
        pd.testing.assert_frame_equal(parts[name], part)
        assert set(part.intent) == set(frame.intent)
    for train, validation in folds(frame, 3):
        assert set(frame.group.iloc[train]).isdisjoint(frame.group.iloc[validation])


@pytest.mark.parametrize("message", [None, 2, [], "", "\t", "123", "{{Person}}", "a\0b",
                                      "a" * (MAX_LENGTH + 1)])
def test_invalid_messages(message):
    with pytest.raises(ValueError):
        normalize(message)
