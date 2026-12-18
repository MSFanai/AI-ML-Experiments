from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/raw/sms.zip"
RESULTS = ROOT / "results"
MODEL = ROOT / "models/spam.joblib"
SEED = 42
TEST_SIZE = 0.2
FOLDS = 5
