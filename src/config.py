import logging
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "artifacts"
TARGET = "Churn"
POSITIVE = "Yes"
SEED = 42
TEST_SIZE = 0.20
N_ESTIMATORS = 300


def setup_logging() -> logging.Logger:
    """Log to console and reports/run.log."""
    REPORTS.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(REPORTS / "run.log", mode="w", encoding="utf-8"),
        ],
        force=True,
    )
    return logging.getLogger("churn")
