from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "raw_data"
PROCESSED_DIR = ROOT / "processed"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
REPORT_DIR = OUTPUT_DIR / "reports"
DATA_ZIP = RAW_DIR / "ml-32m.zip"

RANDOM_SEED = 42
SAMPLE_USERS = 12_000
TOP_CF_MOVIES = 3_000
SVD_COMPONENTS = 32
EVAL_USERS = 400
TOP_K = 10
TRAIN_END_YEAR = 2021
VALIDATION_YEAR = 2022
TEST_YEAR = 2023
