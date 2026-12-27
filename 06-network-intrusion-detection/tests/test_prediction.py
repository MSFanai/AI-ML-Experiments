import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src import predict
from src.artifact import load_bundle, save
from src.config import BUNDLE, REPORT, ROOT
from src.pipelines import GRID, build
from src.schema import FEATURES, TARGET, encode
from src.train import run


def test_bundle_roundtrip_and_compatibility(tmp_path, flows):
    path = tmp_path / "local.joblib"
    with pytest.raises(FileNotFoundError, match="src.train"):
        load_bundle(path)
    x = flows[FEATURES]
    model = build(GRID[1]).fit(x, encode(flows[TARGET]))
    save(model, .8, {}, path)
    restored = load_bundle(path)
    np.testing.assert_array_equal(model.predict_proba(x), restored["model"].predict_proba(x))
    for key, value in (("features", FEATURES[::-1]), ("threshold", float("nan")),
                       ("version", 0), ("classes", [1, 0]), ("versions", {})):
        joblib.dump({**restored, key: value}, path)
        with pytest.raises(ValueError, match="Incompatible"):
            load_bundle(path)


@pytest.mark.parametrize("value", [None, False, "12", float("inf"), float("nan"), -1, 65536, 3.5])
def test_invalid_numeric(tmp_path, value):
    row = json.loads((ROOT / "examples/single.json").read_text())
    row["id.orig_p"] = value
    path = tmp_path / "row.json"
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        predict.read_flows(path, True)


def test_wrong_columns_and_cli_status(tmp_path, capsys):
    path = tmp_path / "input.csv"
    for columns in [FEATURES[:-1], FEATURES[::-1], FEATURES + [TARGET], FEATURES + ["proto"]]:
        path.write_text(",".join(columns))
        with pytest.raises(SystemExit) as error:
            predict.main(["--csv", str(path)])
        assert error.value.code != 0
    assert "Duplicate" in capsys.readouterr().err
    path.write_text('{"proto":"tcp","proto":"udp"}')
    with pytest.raises(ValueError, match="Duplicate"):
        predict.read_flows(path, True)
    path.write_text(",".join(FEATURES) + "\n1,2")
    with pytest.raises(ValueError, match="record 1"):
        predict.read_flows(path, False)


def test_small_run_and_ordered_cli(tmp_path, flows, monkeypatch, capsys):
    report = run(flows, {"fixture": True}, tmp_path, GRID[:2])
    assert report == json.loads((tmp_path / REPORT).read_text())
    assert report["holdout"]["frozen"]["tp"] > 0
    assert len(list((tmp_path / "results/figures").glob("*.png"))) == 8
    bundle = load_bundle(tmp_path / BUNDLE)
    monkeypatch.setattr(predict, "load_bundle", lambda: bundle)
    batch = tmp_path / "flows.csv"
    single = tmp_path / "single.json"
    output = tmp_path / "scores.csv"
    x = flows[FEATURES].iloc[[7, 0, 2, 1]]
    x.to_csv(batch, index=False)
    single.write_text(x.iloc[0].to_json())
    capsys.readouterr()
    predict.main(["--json", str(single)])
    first = json.loads(capsys.readouterr().out)
    predict.main(["--csv", str(batch), "--output", str(output)])
    result = pd.read_csv(output)
    assert result.row.tolist() == [1, 2, 3, 4]
    np.testing.assert_allclose(result.intrusion_score, bundle["model"].predict_proba(x)[:, 1])
    assert result.iloc[0].to_dict() == pytest.approx(first)
    original = batch.read_bytes()
    with pytest.raises(SystemExit):
        predict.main(["--csv", str(batch), "--output", str(batch)])
    assert batch.read_bytes() == original
