"""Data loading, cleaning, and preprocessing utilities for the churn dataset.

Only deterministic, distribution-free transforms (dropping an identifier column,
coercing a numeric field, filling a known NaN pattern, and applying a fixed
Yes/No or Male/Female mapping) happen here. Anything that must be *fit* on data
(one-hot encoding categories) lives inside the ColumnTransformer built in
`train.py` so it is fit on training folds only, avoiding leakage into the test set.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from src.utils import (
    ALL_FEATURES,
    BINARY_FEATURES,
    ID_COLUMN,
    NOMINAL_FEATURES,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
    load_csv,
    map_target_to_binary,
)

BINARY_VALUE_MAPS: dict[str, dict[str, int]] = {
    "gender": {"Male": 1, "Female": 0},
    "Partner": {"Yes": 1, "No": 0},
    "Dependents": {"Yes": 1, "No": 0},
    "PhoneService": {"Yes": 1, "No": 0},
    "PaperlessBilling": {"Yes": 1, "No": 0},
}


def load_raw_data(path: Path) -> pd.DataFrame:
    """Load the raw Telco Customer Churn CSV file into a DataFrame."""
    return load_csv(path)


def clean_identifier_and_numeric_fields(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the customerID column and coerce TotalCharges to a numeric dtype."""
    cleaned = df.drop(columns=[ID_COLUMN])
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    return cleaned


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill coerced TotalCharges NaNs with 0, matching the tenure=0 new-customer rows."""
    filled = df.copy()
    filled["TotalCharges"] = filled["TotalCharges"].fillna(0.0)
    return filled


def encode_binary_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply a fixed 0/1 mapping to binary categorical columns and the target label."""
    encoded = df.copy()
    for column, value_map in BINARY_VALUE_MAPS.items():
        encoded[column] = encoded[column].map(value_map).astype(int)
    encoded[TARGET_COLUMN] = map_target_to_binary(encoded[TARGET_COLUMN])
    return encoded


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full deterministic cleaning sequence on the raw churn DataFrame."""
    df = clean_identifier_and_numeric_fields(df)
    df = handle_missing_values(df)
    df = encode_binary_features(df)
    return df


def split_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a cleaned DataFrame into the feature matrix X and target vector y."""
    features = df[ALL_FEATURES]
    target = df[TARGET_COLUMN]
    return features, target


def stratified_train_test_split(
    features: pd.DataFrame, target: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a stratified 80/20 train/test split, preserving the churn ratio."""
    return train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        stratify=target,
        random_state=RANDOM_STATE,
    )


def build_preprocessing_transformer() -> ColumnTransformer:
    """Build the ColumnTransformer that one-hot encodes nominal features only.

    Numeric, binary, and SeniorCitizen columns are already numeric and are
    passed through unchanged. This transformer must only ever be fit inside a
    Pipeline on training data to avoid leaking test-set category information.
    """
    return ColumnTransformer(
        transformers=[
            (
                "one_hot",
                OneHotEncoder(handle_unknown="ignore"),
                NOMINAL_FEATURES,
            ),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


def run_preprocessing(raw_path: Path) -> tuple[
    pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame
]:
    """Load, clean, and split the raw dataset into train/test feature and target sets.

    Returns (X_train, X_test, y_train, y_test, cleaned_full_dataframe).
    """
    raw_df = load_raw_data(raw_path)
    cleaned_df = clean_dataset(raw_df)
    features, target = split_features_and_target(cleaned_df)
    x_train, x_test, y_train, y_test = stratified_train_test_split(features, target)
    return x_train, x_test, y_train, y_test, cleaned_df


__all__ = [
    "BINARY_FEATURES",
    "NOMINAL_FEATURES",
    "build_preprocessing_transformer",
    "clean_dataset",
    "clean_identifier_and_numeric_fields",
    "encode_binary_features",
    "handle_missing_values",
    "load_raw_data",
    "run_preprocessing",
    "split_features_and_target",
    "stratified_train_test_split",
]
