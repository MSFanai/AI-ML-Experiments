"""Exercise private runs, artifact reload and both command-line request types."""

import json
import sys

import joblib
import pandas as pd
import pytest

from src import predict, run_experiment
from src.config import MIN_WEEKS
from src.data import simulate


def test_import_and_cli(tmp_path, monkeypatch, capsys):
    local = tmp_path / "private"
    monkeypatch.setattr(run_experiment, "LOCAL", local)
    monkeypatch.setattr(predict, "LOCAL", local)
    path = tmp_path / "history.csv"
    panel = simulate().query("part_id in ('SEAL-01', 'FILTER-02')").head(2 * MIN_WEEKS)
    panel.to_csv(path, index=False)
    report = run_experiment.run(path)
    assert report["source"] == "imported"
    assert report == json.loads((local / "results" / "metrics.json").read_text())
    assert len(list((local / "results" / "figures").glob("*.png"))) == 7
    model = joblib.load(local / "weekly.joblib")
    assert model["model"].name == report["selected"]
    assert len(model["history"]) == len(panel)
    output = tmp_path / "batch.csv"
    batch = tmp_path / "parts.csv"
    batch.write_text("part_id\nSEAL-01\nFILTER-02\n")
    args = ["predict", "--imported", "--csv", str(batch), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", args)
    predict.main()
    result = pd.read_csv(output)
    assert result.part_id.tolist() == ["SEAL-01", "FILTER-02"]
    assert result.source.eq("imported").all()
    assert result.date.eq(str((panel.date.max() + pd.Timedelta(weeks=1)).date())).all()
    assert result.forecast.ge(0).all()
    saved = output.read_bytes()
    with pytest.raises(SystemExit):
        predict.main()
    assert output.read_bytes() == saved
    monkeypatch.setattr(sys, "argv", ["predict", "--imported", "--part", "SEAL-01"])
    predict.main()
    assert capsys.readouterr().out.splitlines() == output.read_text().splitlines()[:2]
    for invalid in ([], ["UNKNOWN"], ["SEAL-01", "SEAL-01"]):
        with pytest.raises(ValueError):
            predict.forecast(model, invalid)


def test_zero_panel_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(run_experiment, "LOCAL", tmp_path)
    path = tmp_path / "zeros.csv"
    panel = simulate().query("part_id == 'PUMP-01'").assign(demand=0)
    panel.to_csv(path, index=False)
    report = run_experiment.run(path)
    for method in report["methods"].values():
        assert method["test"]["rmse"] == 0
        assert method["test"]["wape_pct"] is None
    for policy in report["inventory"].values():
        assert policy["fill_pct"] is None
        assert policy["lost_units"] == policy["excess_unit_weeks"] == 0
    bundle = joblib.load(tmp_path / "weekly.joblib")
    row = predict.forecast(bundle, ["PUMP-01"]).iloc[0]
    assert row.forecast == row.reorder_point == 0
