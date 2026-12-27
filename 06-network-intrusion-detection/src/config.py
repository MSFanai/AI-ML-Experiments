"""Fixed choices shared by the benchmark and local CLI."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BUNDLE = Path("models/flow-v1.joblib")
REPORT = Path("results/data.json")
SEED = 42
THREADS = 2
FOLDS = 3
OUTER = 5
FPR_LIMIT = 0.01
SPARSE = 50
SAMPLE = 1500
REPEATS = 3
VERSION = 1
