"""Store a locally trained model and verify its integrity before inference."""

import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from .config import MODEL, SCHEMA
from .data_loader import validate_features
from .evaluate import classify, validate_threshold


def save_model(estimator, threshold: float, name: str, path: Path = MODEL) -> None:
    """Save a fitted pipeline and an adjacent checksum for corruption detection."""
    validate_threshold(threshold)
    bundle = {
        "pipeline": estimator,
        "threshold": threshold,
        "model": name,
        "schema": SCHEMA,
    }
    buffer = BytesIO()
    joblib.dump(bundle, buffer, compress=3)
    data = buffer.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        checksum = staged.with_suffix(".sha256")
        staged.write_bytes(data)
        checksum.write_text(hashlib.sha256(data).hexdigest(), encoding="ascii")
        staged.replace(path)
        checksum.replace(path.with_suffix(".sha256"))


def load_model() -> dict:
    """Check the exact bytes that Joblib will read. Both local files must be trusted."""
    checksum = MODEL.with_suffix(".sha256")
    if MODEL.is_symlink() or checksum.is_symlink():
        raise ValueError("Expected regular local model and checksum files")
    if not MODEL.is_file() or not checksum.is_file():
        raise FileNotFoundError(
            "Missing model or checksum. Run python -m src.run_experiment locally"
        )
    data = MODEL.read_bytes()
    if hashlib.sha256(data).hexdigest() != checksum.read_text(encoding="ascii").strip():
        raise ValueError("Model checksum mismatch. Retrain locally before scoring")

    bundle = joblib.load(BytesIO(data))
    required = {"schema", "model", "pipeline", "threshold"}
    if not isinstance(bundle, dict) or not required.issubset(bundle):
        raise ValueError("Incomplete model bundle. Retrain locally")
    if bundle["schema"] != SCHEMA:
        raise ValueError("Feature schema changed. Retrain the model locally")
    pipeline = bundle["pipeline"]
    if not np.array_equal(getattr(pipeline, "classes_", None), [0, 1]):
        raise ValueError("Expected fitted classes [0, 1] in the saved model")
    if list(pipeline.feature_names_in_) != SCHEMA["features"]:
        raise ValueError("Fitted columns disagree with the saved schema")
    validate_threshold(bundle["threshold"])
    return bundle


def decisions(p, threshold: float) -> pd.DataFrame:
    """Use the training cutoff and its midpoint for illustrative risk tiers."""
    p = np.asarray(p, dtype=float)
    flag = classify(p, threshold)
    risk = np.where(flag, "high", np.where(p >= threshold / 2, "medium", "low"))
    return pd.DataFrame({"probability": p, "prediction": flag, "risk": risk})


def predict(frame: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Score validated records in input order, retaining optional IDs for matching."""
    x = validate_features(frame)
    p = bundle["pipeline"].predict_proba(x)[:, 1]
    result = decisions(p, bundle["threshold"])
    if "customerID" in frame:
        result.insert(0, "customerID", frame.customerID.to_numpy())
    return result
