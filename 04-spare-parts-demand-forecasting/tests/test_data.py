"""CSV contract and demand simulation."""

import pandas as pd
import pytest

from src.data import generate, load_history, read_csv, simulate


@pytest.fixture
def sample():
    return simulate().query("part_id == 'PUMP-01'").reset_index(drop=True)


def test_generator_repeats_and_round_trips(tmp_path):
    path = tmp_path / "sample.csv"
    generate(path)
    panel, audit = load_history(path)
    pd.testing.assert_frame_equal(panel, simulate())
    assert not panel.equals(simulate(seed=43))
    assert panel.part_id.nunique() == 12
    assert panel.demand.eq(0).any() and panel.demand.max() > 0
    assert audit == {"duplicates_removed": 0, "zeros_imputed": 0}


@pytest.mark.parametrize("column,value", [
    ("date", "2022-01-02"), ("date", "2023-02-30"), ("date", ""),
    ("demand", "-1"), ("demand", "1.2"), ("demand", "NaN"), ("demand", "inf"),
    ("part_id", " "), ("part_id", "=A1"), ("lead_weeks", "0"),
    ("lead_weeks", "53"), ("lead_weeks", "2.1"), ("lead_weeks", "1"),
])
def test_invalid_values(sample, tmp_path, column, value):
    path = tmp_path / "sample.csv"
    sample = sample.astype({column: "object"})
    sample.loc[0, column] = value
    sample.to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_history(path, missing_zero=True)


@pytest.mark.parametrize("body", [
    "", "part_id\n", "part_id,part_id\nA,B", "part_id\nA,B", "other\nA", "part_id\n\n",
])
def test_malformed_batch(tmp_path, body):
    path = tmp_path / "request.csv"
    path.write_text(body)
    with pytest.raises(ValueError):
        read_csv(path, ["part_id"])


def test_missing_values_and_duplicates(sample, tmp_path):
    path = tmp_path / "weekly.csv"
    sample["part_id"] = "001"
    sample["demand"] = sample.demand.astype("Int64")
    sample.loc[2, "demand"] = pd.NA
    dirty = pd.concat([sample.drop(index=1), sample.head(1)])
    dirty.sample(frac=1, random_state=4).to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_history(path)
    panel, audit = load_history(path, missing_zero=True)
    assert audit == {"duplicates_removed": 1, "zeros_imputed": 2}
    assert panel.demand.iloc[1:3].tolist() == [0, 0]
    assert panel.part_id.unique().tolist() == ["001"]
    assert panel.date.is_monotonic_increasing


def test_absent_weeks_fail_closed(sample, tmp_path):
    path = tmp_path / "weekly.csv"
    sample.drop(index=4).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Missing part-weeks"):
        load_history(path)


def test_conflicting_duplicates_and_short_history(sample, tmp_path):
    path = tmp_path / "weekly.csv"
    pd.concat([sample, sample.head(1).assign(demand=99)]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Conflicting"):
        load_history(path)
    sample.head(20).to_csv(path, index=False)
    with pytest.raises(ValueError, match="weeks"):
        load_history(path)
