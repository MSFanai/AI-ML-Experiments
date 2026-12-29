import json

import numpy as np

from src.config import FEATURES
from src.persistence import load_model
from src.pipelines import scores
from src.selection import decide
from src.splits import split
from src.train import run


def test_experiment(frame, tmp_path):
    path = tmp_path / "local.joblib"
    report = run(frame, {"source": "synthetic"}, tmp_path, path, ("Prior", "Logit"))
    loaded = json.loads((tmp_path / "data.json").read_text())
    assert loaded["holdout"] == report["holdout"]
    assert len(list((tmp_path / "figures").glob("*.png"))) == 8
    model, meta = load_model(path)
    dev, _, test = split(frame)
    assert meta["features"] == FEATURES
    assert model["scale"].n_samples_seen_ == len(dev)
    assert meta["rule"] == report["frozen_rule"]
    flags = decide(scores(model, test), meta["rule"])
    assert np.sum(flags) == report["holdout"]["frozen"]["alerts"]
