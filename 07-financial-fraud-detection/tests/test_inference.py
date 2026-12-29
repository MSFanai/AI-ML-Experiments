import csv
import json
from pathlib import Path

import numpy as np
import pytest

from src import persistence
from src.config import FEATURES
from src.pipelines import fit, scores
from src.predict import batch, main, predict
from src.schema import read_csv, read_json

SINGLE = Path("examples/single.json")
BATCH = Path("examples/transactions.csv")


@pytest.fixture
def bundle(frame, tmp_path):
    path = tmp_path / "test.joblib"
    model = fit("Logit", frame)
    persistence.save_model(model, "Logit", dict(mode="threshold", threshold=.3), path)
    return model, path


def test_round_trip_and_parity(bundle, tmp_path):
    model, path = bundle
    single = read_json(SINGLE)
    inputs = read_csv(BATCH)
    assert single.equals(inputs.iloc[:1])
    saved, info = persistence.load_model(path)
    assert info["rule"]["threshold"] == .3
    np.testing.assert_array_equal(scores(saved, inputs), scores(model, inputs))
    source = tmp_path / "reordered.csv"
    inputs[FEATURES[::-1]].to_csv(source, index=False)
    out = tmp_path / "out.csv"
    assert batch(source, out, path) == 2
    with out.open() as f:
        rows = list(csv.DictReader(f))
    assert [r["row"] for r in rows] == ["1", "2"]
    np.testing.assert_allclose([float(r["fraud_score"]) for r in rows], scores(model, inputs))
    result = predict(single, path)[0]
    assert float(rows[0]["fraud_score"]) == pytest.approx(result["fraud_score"])
    assert str(result["review"]) == rows[0]["review"]
    for existing in [out, source]:
        original = existing.read_bytes()
        with pytest.raises(ValueError):
            batch(source, existing, path)
        assert existing.read_bytes() == original


def test_disabled_policy(bundle):
    model, path = bundle
    persistence.save_model(model, "Logit", dict(mode="no_alert", threshold=None), path)
    assert all(not r["review"] and r["threshold"] is None for r in predict(read_csv(BATCH), path))


def test_missing_incompatible_corrupt(bundle, monkeypatch):
    _, path = bundle
    monkeypatch.setattr(persistence, "versions", lambda: {})
    with pytest.raises(ValueError, match="incompatible"):
        persistence.load_model(path)
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="Corrupt"):
        persistence.load_model(path)
    with pytest.raises(ValueError, match="Missing"):
        persistence.load_model(path.with_suffix(".other"))


@pytest.mark.parametrize("value", [True, None, [], "5", "garbage", float("inf"), float("nan"), -1])
def test_invalid_json_value(tmp_path, value):
    obj = json.loads(SINGLE.read_text())
    obj["Amount"] = value
    path = tmp_path / "test.json"
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        read_json(path)


def test_bad_json_fields(tmp_path):
    contents = SINGLE.read_text()
    path = tmp_path / "test.json"
    for text in [contents.replace("V1", "Class"), "{}", "{", "[]",
                 contents.replace("42.5", "-1e-400"),
                 '{"V1": 5,' + contents[1:], '{"Class": 1,' + contents[1:]]:
        path.write_text(text)
        with pytest.raises(ValueError):
            read_json(path)


@pytest.mark.parametrize("problem", ["empty", "duplicate", "extra", "short", "long", "missing",
                                      "nan", "negative", "bool", "blank", "text", "infinite"])
def test_invalid_batch(problem, tmp_path, capsys):
    header, first, second = BATCH.read_text().splitlines()
    invalid = {"empty": header, "duplicate": header.replace("V2,", "V1,"),
               "extra": header + ",Class", "short": header + "\n1",
               "long": header + "\n" + first + ",0", "missing": header[3:]}
    tokens = dict(nan="NaN", negative="-10", bool="True", blank="", text="private", infinite="inf")
    body = invalid.get(problem, header + "\n" + first + "\n" +
                       second.rsplit(",", 1)[0] + "," + tokens.get(problem, ""))
    path = tmp_path / "invalid.csv"
    path.write_text(body)
    out = tmp_path / "out.csv"
    with pytest.raises(ValueError):
        read_csv(path)
    assert main(["--csv", str(path), "--output", str(out)]) != 0
    assert not out.exists()
    assert "private" not in capsys.readouterr().err


def test_strict_json_and_atomic_failure(tmp_path):
    path = tmp_path / "report.json"
    with pytest.raises(ValueError):
        persistence.save_report({"metric": float("nan")}, path)
    with pytest.raises(RuntimeError):
        with persistence.atomic(path) as temp:
            temp.write_text("partial")
            raise RuntimeError
    assert not list(tmp_path.iterdir())
