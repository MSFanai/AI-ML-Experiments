"""Shared paths, provenance and reproducibility settings."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "bitext.csv"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
SEED = 42
TASKS = ("category", "intent")
MAX_LENGTH = 2000
SOURCE = {
    "repository": "https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset",
    "revision": "430d1a89bd93bd1fa23c16f29dd53e73f0087443",
    "file": "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv",
    "license": "CDLA-Sharing-1.0",
    "sha256": "6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434",
}


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))
