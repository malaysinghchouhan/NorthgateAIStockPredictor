"""Configuration loader."""
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
CACHE_DIR = PROJECT_ROOT / "cache"

for _d in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, REPORTS_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

def load_config(path=None):
    if path is None:
        path = PROJECT_ROOT / "config.yaml"
    with open(path) as f:
        return yaml.safe_load(f)

CFG = load_config()
SEED = CFG.get("seed", 42)
UNIVERSE = CFG["universe"]
BENCHMARK = CFG["benchmark"]
VIX = CFG["vix"]
START_DATE = CFG["start_date"]
END_DATE = CFG["end_date"]
SEQ_LEN = CFG["sequence_length"]
TEST_SIZE = CFG["test_size"]
VAL_SIZE = CFG["val_size"]
RF_RATE = CFG["risk_free_rate"]
CAP = CFG["per_asset_cap"]
