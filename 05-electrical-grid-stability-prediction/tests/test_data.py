from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from src import fetch
from src.data import FEATURES, dataset, folds, holdout, prediction_inputs, read_csv
from src.modeling import features


def test_download_only_original_and_cache(tmp_path, monkeypatch):
    cache = tmp_path / fetch.NAME
    monkeypatch.setattr(fetch, "CACHE", cache)
    archive = BytesIO()
    with ZipFile(archive, "w") as z:
        z.writestr("augmented.csv", b"other")
        z.writestr(fetch.NAME, b"original")

    def download(url, timeout):
        assert url == fetch.URL and 0 < timeout <= 60
        return BytesIO(archive.getvalue())

    monkeypatch.setattr(fetch, "urlopen", download)
    assert fetch.source_bytes() == b"original"
    monkeypatch.setattr(fetch, "urlopen", lambda *a, **kw: pytest.fail("network"))
    assert fetch.source_bytes() == b"original"
    local = tmp_path / "local.csv"
    local.write_bytes(b"local")
    assert fetch.source_bytes(local) == b"local"
    assert cache.read_bytes() == b"original"


def test_manual_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "CACHE", tmp_path / fetch.NAME)
    monkeypatch.setattr(fetch, "urlopen", lambda *a, **kw: BytesIO(b"bad"))
    with pytest.raises(ValueError, match="data/raw/Data_for_UCI_named.csv"):
        fetch.source_bytes()


def test_source_and_allowlist(source):
    raw = source.to_csv(index=False).encode()
    X, y, audit = dataset(raw)
    assert audit["sha256"] == sha256(raw).hexdigest()
    assert audit["duplicate_groups"] == 100
    assert X.columns.tolist() == FEATURES
    assert np.array_equal(y, source.stabf.eq("unstable"))
    changed = source.assign(stab=100, stabf="unstable", p1=999, extra=1)
    for summaries in (False, True):
        pd.testing.assert_frame_equal(features(source, summaries), features(changed, summaries))
        assert not set(features(source, summaries)) & {"p1", "stab", "stabf", "extra"}


@pytest.mark.parametrize(("field", "value", "message"), [
    ("stabf", "unknown", "stabf"), ("stab", np.inf, "finite"), ("g1", np.nan, "numeric"),
    ("tau1", -2, "tau1"), ("g2", 0, "g2"), ("p3", 1, "p3"), ("p1", 1, "imbalance"),
])
def test_source_validation(source, field, value, message):
    source.loc[0, field] = value
    with pytest.raises(ValueError, match=message):
        dataset(source.to_csv(index=False).encode())


def test_bad_source_shape_and_conflicts(source):
    with pytest.raises(ValueError, match="10000"):
        dataset(source.head().to_csv(index=False).encode())
    with pytest.raises(ValueError, match="Missing"):
        dataset(source.drop(columns="stab").to_csv(index=False).encode())
    source.loc[0, "stab"] *= -1
    with pytest.raises(ValueError, match="sign"):
        dataset(source.to_csv(index=False).encode())
    source.loc[0, "stabf"] = "unstable" if source.loc[0, "stab"] > 0 else "stable"
    with pytest.raises(ValueError, match="Conflicting"):
        dataset(source.to_csv(index=False).encode())


@pytest.mark.parametrize("copies", [1, 3])
def test_splits(frame, copies):
    X = pd.concat([frame] * copies, ignore_index=True)
    y = X.tau1.gt(5).astype(int)
    train, test = holdout(X, y)
    assert len(test) == len(X) // 5
    assert set(train).isdisjoint(test)
    assert set(train) | set(test) == set(range(len(X)))
    assert np.array_equal(train, holdout(X, y)[0])
    assert set(X.tau1.iloc[train]).isdisjoint(X.tau1.iloc[test])
    X, y = X.iloc[train], y.iloc[train]
    splits = folds(X, y)
    assert len(splits) == 5
    seen = []
    for (tr, val), (_, other) in zip(splits, folds(X, y)):
        assert np.array_equal(val, other)
        assert set(X.tau1.iloc[tr]).isdisjoint(X.tau1.iloc[val])
        assert set(y.iloc[tr]) == set(y.iloc[val]) == {0, 1}
        seen.extend(val)
    assert sorted(seen) == list(range(len(X)))


def test_summary_invariance(frame):
    X = features(frame, True)
    assert X.shape == (100, 19)
    shuffled = frame.rename(columns={"g2": "g4", "g4": "g2", "tau2": "tau4", "tau4": "tau2"})
    shuffled["tau1"] = 1
    shuffled["g1"] = 0.2
    pd.testing.assert_frame_equal(X.iloc[:, 11:], features(shuffled, True).iloc[:, 11:])
    np.testing.assert_allclose(X.tau_mean, (frame.tau2 + frame.tau3 + frame.tau4) / 3)
    np.testing.assert_allclose(X.g_std, frame[["g2", "g3", "g4"]].std(axis=1, ddof=0))


@pytest.mark.parametrize("raw", [b"", b"x,x\n1,2", b"x,y\n1", b"x\n1,2", b'x\n"oops'])
def test_csv_errors(raw):
    with pytest.raises(ValueError):
        read_csv(raw)


@pytest.mark.parametrize(("key", "bad"), [
    ("tau1", 10.1), ("p2", -0.1), ("g1", 0.001), ("p1", -3), ("p1", 6.5),
    ("g4", np.nan), ("tau1", -np.inf), ("p2", "oops"), ("g1", True),
    ("stab", -0.1), ("stabf", "stable"), ("unexpected", 1),
])
def test_reject_prediction_fields(frame, key, bad):
    with pytest.raises(ValueError):
        prediction_inputs(frame.assign(**{key: bad}))


def test_optional_power_and_missing_fields(frame):
    powered = frame.assign(p1=-(frame.p2 + frame.p3 + frame.p4) + 1e-12)
    pd.testing.assert_frame_equal(prediction_inputs(powered[powered.columns[::-1]]), frame)
    with pytest.raises(ValueError, match="Missing"):
        prediction_inputs(frame.drop(columns="g3"))
    with pytest.raises(ValueError, match="at least one"):
        prediction_inputs(frame.head(0))
