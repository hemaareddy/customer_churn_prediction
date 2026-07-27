"""Evaluation, visualization, rule extraction, and false-negative analysis (Steps 9-12)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree

from src.utils import BINARY_FEATURES, NOMINAL_FEATURES

FIGURE_DPI = 300


def compute_metrics(
    pipeline: Pipeline, x_test: pd.DataFrame, y_test: pd.Series
) -> dict[str, float]:
    """Compute accuracy, precision, recall, F1, and ROC-AUC for a fitted pipeline."""
    predictions = pipeline.predict(x_test)
    probabilities = pipeline.predict_proba(x_test)[:, 1]
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
    }


def build_comparison_table(
    model_metrics: dict[str, dict[str, float]]
) -> pd.DataFrame:
    """Assemble a side-by-side comparison DataFrame from a dict of model metric dicts."""
    return pd.DataFrame(model_metrics).T


def plot_confusion_matrix_for_model(
    pipeline: Pipeline,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    title: str,
    output_path: Path,
) -> Path:
    """Plot and save the confusion matrix for a fitted pipeline on the test set."""
    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay.from_estimator(
        pipeline,
        x_test,
        y_test,
        display_labels=["No Churn", "Churn"],
        cmap="Blues",
        ax=ax,
        colorbar=False,
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(fig)
    return output_path


def plot_decision_tree_diagram(
    pipeline: Pipeline, feature_names: list[str], output_path: Path
) -> Path:
    """Render and save a visualization of the fitted pruned decision tree."""
    tree_model = pipeline.named_steps["classifier"]
    fig, ax = plt.subplots(figsize=(22, 12))
    plot_tree(
        tree_model,
        feature_names=feature_names,
        class_names=["No Churn", "Churn"],
        filled=True,
        rounded=True,
        fontsize=8,
        ax=ax,
    )
    ax.set_title("Pruned Decision Tree — Customer Churn Prediction")
    fig.tight_layout()
    fig.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(fig)
    return output_path


def plot_feature_importance(
    pipeline: Pipeline, feature_names: list[str], output_path: Path, top_n: int = 15
) -> Path:
    """Render and save a horizontal bar chart of the top-N tree feature importances."""
    tree_model = pipeline.named_steps["classifier"]
    importances = pd.Series(tree_model.feature_importances_, index=feature_names)
    top_importances = importances.sort_values(ascending=False).head(top_n)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(
        x=top_importances.values,
        y=top_importances.index,
        hue=top_importances.index,
        palette="viridis",
        legend=False,
        ax=ax,
    )
    ax.set_title(f"Top {top_n} Feature Importances — Pruned Decision Tree")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    fig.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(fig)
    return output_path


def humanize_split_condition(feature_name: str, threshold: float, go_left: bool) -> str:
    """Translate a raw tree split into a plain-language condition string."""
    for nominal_column in NOMINAL_FEATURES:
        prefix = f"{nominal_column}_"
        if feature_name.startswith(prefix):
            category = feature_name[len(prefix):]
            return (
                f"{nominal_column} is NOT '{category}'"
                if go_left
                else f"{nominal_column} is '{category}'"
            )
    if feature_name in BINARY_FEATURES:
        return f"{feature_name} = No" if go_left else f"{feature_name} = Yes"
    if feature_name == "SeniorCitizen":
        return f"SeniorCitizen = {'No' if go_left else 'Yes'}"
    operator = "<=" if go_left else ">"
    return f"{feature_name} {operator} {threshold:.2f}"


def _walk_tree_paths(
    tree_model: DecisionTreeClassifier, feature_names: list[str]
) -> list[dict[str, Any]]:
    """Recursively walk every root-to-leaf path of a fitted decision tree."""
    tree = tree_model.tree_
    leaf_paths: list[dict[str, Any]] = []

    def recurse(node: int, conditions: list[str]) -> None:
        is_leaf = tree.children_left[node] == -1 and tree.children_right[node] == -1
        if is_leaf:
            class_counts = tree.value[node][0]
            no_churn_count, churn_count = class_counts[0], class_counts[1]
            total_samples = no_churn_count + churn_count
            churn_pct = (churn_count / total_samples * 100) if total_samples else 0.0
            leaf_paths.append(
                {
                    "conditions": list(conditions),
                    "n_samples": int(tree.n_node_samples[node]),
                    "churn_pct": round(float(churn_pct), 1),
                    "predicted_class": 1 if churn_count >= no_churn_count else 0,
                }
            )
            return

        feature_name = feature_names[tree.feature[node]]
        threshold = tree.threshold[node]

        left_condition = humanize_split_condition(feature_name, threshold, True)
        recurse(tree.children_left[node], conditions + [left_condition])

        right_condition = humanize_split_condition(feature_name, threshold, False)
        recurse(tree.children_right[node], conditions + [right_condition])

    recurse(0, [])
    return leaf_paths


def suggest_retention_action(conditions: list[str]) -> str:
    """Map a rule's conditions to a concrete retention recommendation via keyword rules."""
    joined_conditions = " | ".join(conditions).lower()
    suggestions: list[str] = []

    if "contract is 'month-to-month'" in joined_conditions:
        suggestions.append(
            "Offer a discounted 1- or 2-year contract upgrade to lock in loyalty."
        )
    if "tenure <=" in joined_conditions:
        suggestions.append(
            "Enroll the customer in an early-tenure onboarding and check-in program."
        )
    if "paymentmethod is 'electronic check'" in joined_conditions:
        suggestions.append(
            "Encourage a switch to automatic bank transfer or credit card payment."
        )
    if "techsupport is not 'yes'" in joined_conditions or "techsupport is 'no'" in joined_conditions:
        suggestions.append("Proactively offer a free trial of the Tech Support add-on.")
    if "internetservice is 'fiber optic'" in joined_conditions:
        suggestions.append(
            "Review fiber service quality/pricing complaints with the customer."
        )
    if "onlinesecurity is 'no'" in joined_conditions:
        suggestions.append("Bundle Online Security as a complimentary add-on.")
    if "monthlycharges >" in joined_conditions:
        suggestions.append("Offer a loyalty discount or a right-sized plan review.")

    if not suggestions:
        suggestions.append(
            "Flag the account for a personal retention call from customer success."
        )
    return " ".join(suggestions)


def extract_business_rules(
    pipeline: Pipeline,
    feature_names: list[str],
    min_rules: int = 5,
    min_leaf_samples: int = 20,
) -> list[dict[str, Any]]:
    """Extract the top human-readable churn rules from the fitted pruned tree.

    Leaves predicting churn are ranked by sample count so the most impactful,
    statistically supported rules are surfaced first.
    """
    tree_model = pipeline.named_steps["classifier"]
    leaf_paths = _walk_tree_paths(tree_model, feature_names)

    churn_leaves = [
        leaf
        for leaf in leaf_paths
        if leaf["predicted_class"] == 1 and leaf["n_samples"] >= min_leaf_samples
    ]
    churn_leaves.sort(key=lambda leaf: leaf["n_samples"], reverse=True)

    if len(churn_leaves) < min_rules:
        remaining_leaves = [leaf for leaf in leaf_paths if leaf not in churn_leaves]
        remaining_leaves.sort(key=lambda leaf: leaf["n_samples"], reverse=True)
        churn_leaves.extend(remaining_leaves[: min_rules - len(churn_leaves)])

    selected_rules = churn_leaves[: max(min_rules, 5)]

    rules: list[dict[str, Any]] = []
    for rank, leaf in enumerate(selected_rules, start=1):
        risk_label = "High Churn Risk" if leaf["predicted_class"] == 1 else "Low Churn Risk"
        rules.append(
            {
                "rule_number": rank,
                "conditions": leaf["conditions"],
                "predicted_class": "Churn" if leaf["predicted_class"] == 1 else "No Churn",
                "risk_label": risk_label,
                "n_samples": leaf["n_samples"],
                "churn_pct": leaf["churn_pct"],
                "business_interpretation": (
                    f"This segment covers {leaf['n_samples']} training customers, "
                    f"of whom {leaf['churn_pct']}% churned."
                ),
                "retention_strategy": suggest_retention_action(leaf["conditions"]),
            }
        )
    return rules


def format_rules_as_markdown(rules: list[dict[str, Any]]) -> str:
    """Render a list of extracted rule dicts as a Markdown report section."""
    lines = ["# Extracted Business Rules\n"]
    for rule in rules:
        conditions_text = "\n".join(f"    - {condition}" for condition in rule["conditions"])
        lines.append(f"## Rule {rule['rule_number']}: {rule['risk_label']}")
        lines.append("IF:")
        lines.append(conditions_text)
        lines.append(f"THEN: predicted class = **{rule['predicted_class']}**")
        lines.append(
            f"- Samples at this leaf: **{rule['n_samples']}**, "
            f"Churn rate at this leaf: **{rule['churn_pct']}%**"
        )
        lines.append(f"- Business interpretation: {rule['business_interpretation']}")
        lines.append(f"- Suggested retention strategy: {rule['retention_strategy']}\n")
    return "\n".join(lines)


def analyse_false_negatives(
    pipeline: Pipeline, x_test: pd.DataFrame, y_test: pd.Series
) -> pd.DataFrame:
    """Return the rows the model incorrectly predicted as non-churners (false negatives)."""
    predictions = pipeline.predict(x_test)
    false_negative_mask = (y_test.to_numpy() == 1) & (predictions == 0)
    false_negatives = x_test.loc[false_negative_mask].copy()
    if false_negatives.empty:
        false_negatives["actual_churn"] = pd.Series(dtype=int)
        false_negatives["predicted_churn"] = pd.Series(dtype=int)
        false_negatives["churn_probability"] = pd.Series(dtype=float)
        return false_negatives
    false_negatives["actual_churn"] = 1
    false_negatives["predicted_churn"] = 0
    false_negatives["churn_probability"] = pipeline.predict_proba(false_negatives[x_test.columns])[:, 1]
    return false_negatives


def summarise_false_negatives(
    false_negatives: pd.DataFrame, full_x_test: pd.DataFrame
) -> dict[str, Any]:
    """Summarise shared characteristics of missed churners versus the overall test set."""
    if false_negatives.empty:
        return {"count": 0, "message": "No false negatives on the held-out test set."}

    return {
        "count": len(false_negatives),
        "avg_tenure_false_negatives": round(float(false_negatives["tenure"].mean()), 1),
        "avg_tenure_overall": round(float(full_x_test["tenure"].mean()), 1),
        "avg_monthly_charges_false_negatives": round(
            float(false_negatives["MonthlyCharges"].mean()), 2
        ),
        "avg_monthly_charges_overall": round(float(full_x_test["MonthlyCharges"].mean()), 2),
        "most_common_contract": false_negatives["Contract"].mode().iat[0]
        if not false_negatives["Contract"].mode().empty
        else "N/A",
        "avg_churn_probability": round(float(false_negatives["churn_probability"].mean()), 3),
    }
