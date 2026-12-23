"""Project locations and common time units."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".local"
os.environ.setdefault("MPLCONFIGDIR", str(LOCAL / "matplotlib"))
SEED = 42
YEAR = 52
FOLD = 26
FOLDS = 3
MIN_WEEKS = 2 * YEAR + FOLDS * FOLD + 2 * YEAR
SIMULATED = ROOT / "data" / "simulated.csv"
MODEL = ROOT / "models" / "weekly.joblib"
RESULTS = ROOT / "results"
