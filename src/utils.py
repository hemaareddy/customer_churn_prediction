"""Shared paths, constants, and small helper functions used across the project."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
IMAGES_DIR: Path = PROJECT_ROOT / "reports" / "images"

RAW_DATA_PATH: Path = DATA_RAW_DIR / "Telco-Customer-Churn.csv"
CLEANED_DATA_PATH: Path = DATA_PROCESSED_DIR / "cleaned_telco_churn.csv"

BASELINE_MODEL_PATH: Path = MODELS_DIR / "baseline_tree.joblib"
FINAL_MODEL_PATH: Path = MODELS_DIR / "final_pruned_tree.joblib"
RANDOM_FOREST_MODEL_PATH: Path = MODELS_DIR / "random_forest.joblib"
FEATURE_NAMES_PATH: Path = MODELS_DIR / "feature_names.joblib"

METRICS_REPORT_PATH: Path = REPORTS_DIR / "metrics_comparison.json"
RULES_REPORT_PATH: Path = REPORTS_DIR / "extracted_rules.md"

RANDOM_STATE: int = 42
TARGET_COLUMN: str = "Churn"
ID_COLUMN: str = "customerID"
TEST_SIZE: float = 0.2

NUMERIC_FEATURES: list[str] = ["tenure", "MonthlyCharges", "TotalCharges"]

BINARY_FEATURES: list[str] = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
]

NOMINAL_FEATURES: list[str] = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
]

PASSTHROUGH_FEATURES: list[str] = ["SeniorCitizen"]

ALL_FEATURES: list[str] = (
    NUMERIC_FEATURES + BINARY_FEATURES + NOMINAL_FEATURES + PASSTHROUGH_FEATURES
)


def ensure_directories() -> None:
    """Create every data/model/report directory used by the project if missing."""
    for directory in (
        DATA_RAW_DIR,
        DATA_PROCESSED_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        IMAGES_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def load_csv(path: Path) -> pd.DataFrame:
    """Load a CSV file from disk into a pandas DataFrame."""
    return pd.read_csv(path)


def save_dataframe(df: pd.DataFrame, path: Path) -> None:
    """Persist a DataFrame to CSV, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def save_model(model: Any, path: Path) -> None:
    """Persist a fitted model or artifact to disk using joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: Path) -> Any:
    """Load a joblib-serialized model or artifact from disk."""
    return joblib.load(path)


def save_json(data: dict, path: Path) -> None:
    """Persist a dictionary to disk as a formatted JSON report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file_handle:
        json.dump(data, file_handle, indent=2)


def load_json(path: Path) -> dict:
    """Load a JSON report from disk into a dictionary."""
    with open(path, "r", encoding="utf-8") as file_handle:
        return json.load(file_handle)


def map_target_to_binary(series: pd.Series) -> pd.Series:
    """Map a Yes/No churn label series to a 1/0 integer series."""
    return series.map({"Yes": 1, "No": 0}).astype(int)
