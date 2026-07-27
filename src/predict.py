"""Single-customer scoring utilities shared by main.py and the Streamlit app."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from src.data_preprocessing import BINARY_VALUE_MAPS
from src.evaluate import humanize_split_condition
from src.utils import ALL_FEATURES, FINAL_MODEL_PATH, load_model

LOW_RISK_THRESHOLD = 0.30
MEDIUM_RISK_THRESHOLD = 0.60


def load_final_model() -> Pipeline:
    """Load the final pruned decision tree pipeline saved by the training stage."""
    return load_model(FINAL_MODEL_PATH)


def get_risk_band(churn_probability: float) -> str:
    """Classify a churn probability into a Low / Medium / High risk band."""
    if churn_probability < LOW_RISK_THRESHOLD:
        return "Low"
    if churn_probability < MEDIUM_RISK_THRESHOLD:
        return "Medium"
    return "High"


def customer_dict_to_dataframe(customer: dict[str, Any]) -> pd.DataFrame:
    """Convert a single customer's raw attribute dict into a one-row feature DataFrame.

    Applies the same fixed 0/1 mapping used on binary columns during training
    (see `encode_binary_features`), since the fitted pipeline expects those
    columns to already be numeric — only the nominal columns are one-hot
    encoded inside the pipeline itself.
    """
    row = {feature: customer[feature] for feature in ALL_FEATURES}
    for column, value_map in BINARY_VALUE_MAPS.items():
        row[column] = value_map[row[column]]
    return pd.DataFrame([row], columns=ALL_FEATURES)


def get_decision_path_factors(
    pipeline: Pipeline, customer_row: pd.DataFrame, top_n: int = 5
) -> list[str]:
    """Trace the specific decision path a customer takes through the tree.

    Returns the plain-language split conditions encountered, in traversal order,
    which serve as the instance-specific 'top factors' behind the prediction.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    tree_model = pipeline.named_steps["classifier"]
    feature_names = list(preprocessor.get_feature_names_out())

    transformed_row = preprocessor.transform(customer_row)
    node_indicator = tree_model.decision_path(transformed_row)
    visited_nodes = node_indicator.indices[node_indicator.indptr[0]:node_indicator.indptr[1]]

    tree = tree_model.tree_
    factors: list[str] = []
    for node_id in visited_nodes:
        is_leaf = tree.children_left[node_id] == -1 and tree.children_right[node_id] == -1
        if is_leaf:
            continue
        feature_index = tree.feature[node_id]
        feature_name = feature_names[feature_index]
        threshold = tree.threshold[node_id]
        sample_value = transformed_row[0, feature_index]
        go_left = bool(sample_value <= threshold)
        factors.append(humanize_split_condition(feature_name, threshold, go_left))

    return factors[:top_n]


def predict_single_customer(
    pipeline: Pipeline, customer: dict[str, Any]
) -> dict[str, Any]:
    """Score one customer, returning the prediction, probability, risk band, and factors."""
    customer_row = customer_dict_to_dataframe(customer)
    churn_probability = float(pipeline.predict_proba(customer_row)[0, 1])
    prediction = int(pipeline.predict(customer_row)[0])

    return {
        "prediction": "Churn" if prediction == 1 else "No Churn",
        "churn_probability": round(churn_probability, 4),
        "risk_band": get_risk_band(churn_probability),
        "top_factors": get_decision_path_factors(pipeline, customer_row),
    }
