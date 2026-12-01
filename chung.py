"""Đường dẫn và hằng số dùng chung cho dự án dự đoán giá tai nghe."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
RAW_DATA_PATH = RAW_DATA_DIR / "earbuds_raw.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "bao_cao"

TARGET_COLUMN = "Price (USD)"
RANDOM_STATE = 42
