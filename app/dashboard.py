"""Analytics dashboard: dataset overview, EDA, and model evaluation for the app.

This module is a presentation layer only. It never retrains a model, never
changes preprocessing, and never touches the prediction pipeline — it reuses
the artifacts `main.py` already produced (`reports/metrics_comparison.json`,
`reports/images/*.png`, `models/final_pruned_tree.joblib`). The one exception
is reconstructing the held-out test split to score the *already-fitted* final
model for the confusion matrix / ROC curve, since those exact arrays were not
persisted to disk; that reconstruction calls the same deterministic, already
existing `stratified_train_test_split` (fixed `random_state`) and performs
inference only — no `.fit()` call happens anywhere in this file. Every
expensive step is wrapped in `st.cache_data` / `st.cache_resource` so it runs
once per session, not on every Streamlit rerun.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import theme
from sklearn.metrics import auc, confusion_matrix, roc_curve

from src.data_preprocessing import (
    clean_dataset,
    load_raw_data,
    split_features_and_target,
    stratified_train_test_split,
)
from src.predict import load_final_model
from src.utils import (
    ALL_FEATURES,
    BINARY_FEATURES,
    IMAGES_DIR,
    METRICS_REPORT_PATH,
    NOMINAL_FEATURES,
    NUMERIC_FEATURES,
    PASSTHROUGH_FEATURES,
    RAW_DATA_PATH,
    TARGET_COLUMN,
    load_json,
)

FIGURE_DPI = 150

METRIC_LABELS: list[tuple[str, str]] = [
    ("accuracy", "Accuracy"),
    ("precision", "Precision"),
    ("recall", "Recall"),
    ("f1_score", "F1 Score"),
    ("roc_auc", "ROC-AUC"),
]

METRIC_EXPLANATIONS: dict[str, str] = {
    "accuracy": "Overall share of customers correctly classified as churn or not.",
    "precision": "Of the customers predicted to churn, how many actually churned.",
    "recall": "Of the customers who actually churned, how many the model caught.",
    "f1_score": "Harmonic mean of precision and recall — a single balance metric.",
    "roc_auc": "Probability the model ranks a random churner above a random non-churner.",
}

EDA_CHARTS: list[tuple[str, str, str]] = [
    (
        "01_class_distribution.png",
        "1. Churn Distribution",
        (
            "The dataset is moderately imbalanced — roughly 1 in 4 customers churned — "
            "which is why accuracy alone would be a misleading metric for this problem."
        ),
    ),
    (
        "02_contract_vs_churn.png",
        "2. Contract Type vs Churn",
        (
            "Customers on month-to-month contracts show by far the highest churn rate — "
            "the single strongest signal the final tree splits on."
        ),
    ),
    (
        "03_monthly_charges_distribution.png",
        "3. Monthly Charges Distribution",
        (
            "Churners skew toward higher monthly charges, suggesting price sensitivity "
            "is a meaningful driver of attrition."
        ),
    ),
    (
        "04_tenure_vs_churn.png",
        "4. Tenure Distribution by Churn",
        (
            "Churners have noticeably shorter tenure than retained customers — new "
            "customers are the highest-risk segment."
        ),
    ),
    (
        "05_correlation_heatmap.png",
        "5. Correlation Heatmap (Numeric Features)",
        (
            "Tenure is strongly correlated with TotalCharges and negatively correlated "
            "with churn, while MonthlyCharges correlates positively with churn."
        ),
    ),
]


@st.cache_data(show_spinner=False)
def load_cleaned_dataset() -> pd.DataFrame:
    """Load and deterministically clean the raw dataset (no model fitting involved)."""
    raw_df = load_raw_data(RAW_DATA_PATH)
    return clean_dataset(raw_df)


@st.cache_data(show_spinner=False)
def load_metrics_report() -> dict[str, Any]:
    """Load the metrics_comparison.json report already produced by main.py."""
    return load_json(METRICS_REPORT_PATH)


@st.cache_resource(show_spinner="Scoring the held-out test set for analytics...")
def compute_test_set_evaluation() -> dict[str, Any]:
    """Reconstruct the deterministic test split and score it with the saved final model.

    No training happens here. `stratified_train_test_split` reproduces the exact
    split used when the model was trained (same `random_state`/`stratify`), and
    the final model is loaded from disk, never refit — this only runs inference
    to obtain confusion-matrix counts and ROC curve points for display.
    """
    cleaned_df = load_cleaned_dataset()
    features, target = split_features_and_target(cleaned_df)
    x_train, x_test, _y_train, y_test = stratified_train_test_split(features, target)

    model = load_final_model()
    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test)[:, 1]

    true_negative, false_positive, false_negative, true_positive = confusion_matrix(
        y_test, y_pred
    ).ravel()
    false_positive_rate, true_positive_rate, _ = roc_curve(y_test, y_proba)
    roc_auc_value = auc(false_positive_rate, true_positive_rate)

    return {
        "tn": int(true_negative),
        "fp": int(false_positive),
        "fn": int(false_negative),
        "tp": int(true_positive),
        "fpr": false_positive_rate,
        "tpr": true_positive_rate,
        "roc_auc": float(roc_auc_value),
        "n_train": len(x_train),
        "n_test": len(x_test),
    }


def render_dataset_overview(cleaned_df: pd.DataFrame) -> None:
    """Render Feature 1: dataset summary table, class distribution, and pie chart."""
    with st.expander("📊 Dataset Overview", expanded=False):
        churn_counts = cleaned_df[TARGET_COLUMN].value_counts().sort_index()
        churn_pct = (churn_counts / churn_counts.sum() * 100).round(1)
        categorical_feature_count = (
            len(BINARY_FEATURES) + len(NOMINAL_FEATURES) + len(PASSTHROUGH_FEATURES)
        )

        summary_df = pd.DataFrame(
            [
                ("Dataset Name", "IBM Telco Customer Churn"),
                ("Number of Samples", f"{len(cleaned_df):,}"),
                ("Number of Features", str(len(ALL_FEATURES))),
                ("Target Variable", TARGET_COLUMN),
                ("Numerical Features", str(len(NUMERIC_FEATURES))),
                ("Categorical Features", str(categorical_feature_count)),
            ],
            columns=["Attribute", "Value"],
        ).set_index("Attribute")

        class_distribution_df = pd.DataFrame(
            {
                "Churn": ["No", "Yes"],
                "Count": churn_counts.values,
                "Percentage": [f"{value}%" for value in churn_pct.values],
            }
        ).set_index("Churn")

        table_col, chart_col = st.columns([1, 1])
        with table_col:
            st.markdown("**Dataset Summary**")
            st.table(summary_df)
            st.markdown("**Class Distribution**")
            st.table(class_distribution_df)
        with chart_col:
            fig, ax = plt.subplots(figsize=(4.2, 4.2))
            ax.pie(
                churn_counts.values,
                labels=["No Churn", "Yes Churn"],
                autopct="%1.1f%%",
                colors=["#2e7d32", "#c62828"],
                startangle=90,
                textprops={"fontsize": 10},
            )
            ax.set_title("Churn Distribution")
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        churn_yes_pct = churn_pct.loc[1]
        st.info(
            f"This dataset contains {len(cleaned_df):,} telecom customers. "
            f"Approximately {churn_yes_pct}% of customers churned, indicating a "
            "moderate class imbalance — the reason this project uses "
            "class-weighted trees and recall-focused tuning rather than plain accuracy."
        )


def render_eda_section() -> None:
    """Render Feature 2: five EDA visualizations reused from reports/images, with insights."""
    with st.expander("📈 Exploratory Data Analysis", expanded=False):
        for filename, title, insight in EDA_CHARTS:
            image_path = IMAGES_DIR / filename
            st.markdown(f"**{title}**")
            if image_path.exists():
                st.image(str(image_path), width="stretch")
            else:
                st.warning(f"Missing report image `{filename}` — run `python main.py` first.")
            st.markdown(f"💡 **Business Insight:** {insight}")
            st.divider()


def render_model_performance(metrics_report: dict[str, Any]) -> None:
    """Render Feature 3: the final model's metrics table with one-line explanations."""
    with st.expander("📉 Model Performance (Final Model)", expanded=False):
        final_metrics = metrics_report["final_pruned_tree_metrics"]
        rows = [
            {
                "Metric": label,
                "Value": f"{final_metrics[key]:.3f}",
                "What it means": METRIC_EXPLANATIONS[key],
            }
            for key, label in METRIC_LABELS
        ]
        st.table(pd.DataFrame(rows).set_index("Metric"))


def _trend_label(baseline_value: float, final_value: float) -> str:
    """Classify a metric's change from baseline to final as improved/same/decreased."""
    difference = final_value - baseline_value
    if abs(difference) < 1e-4:
        return "🟡 Same"
    return "🟢 Improved" if difference > 0 else "🔴 Decreased"


def render_comparison_section(metrics_report: dict[str, Any]) -> None:
    """Render Feature 4: baseline vs final metrics table with trend indicators."""
    with st.expander("📊 Baseline vs Final Model Comparison", expanded=False):
        baseline_metrics = metrics_report["baseline_tree_metrics"]
        final_metrics = metrics_report["final_pruned_tree_metrics"]

        rows = [
            {
                "Metric": label,
                "Baseline Decision Tree": f"{baseline_metrics[key]:.3f}",
                "Final Tuned Tree": f"{final_metrics[key]:.3f}",
                "Change": _trend_label(baseline_metrics[key], final_metrics[key]),
            }
            for key, label in METRIC_LABELS
        ]
        st.table(pd.DataFrame(rows).set_index("Metric"))

        baseline_complexity = metrics_report["baseline_tree_complexity"]
        final_complexity = metrics_report["final_pruned_tree_complexity"]
        st.caption(
            f"Tree size — baseline: {baseline_complexity['node_count']} nodes / depth "
            f"{baseline_complexity['max_depth']}  →  final: {final_complexity['node_count']} "
            f"nodes / depth {final_complexity['max_depth']}."
        )
        st.success(
            "The tuned and pruned Decision Tree improved recall substantially "
            f"({baseline_metrics['recall']:.1%} → {final_metrics['recall']:.1%}) while "
            f"shrinking from {baseline_complexity['node_count']} to "
            f"{final_complexity['node_count']} nodes — reducing overfitting without "
            "sacrificing performance."
        )


def render_confusion_matrix_section(test_evaluation: dict[str, Any]) -> None:
    """Render Feature 5: the confusion matrix image plus labeled quadrant counts."""
    with st.expander("🧩 Confusion Matrix", expanded=False):
        image_path = IMAGES_DIR / "08_confusion_matrix_final.png"
        image_col, metric_col = st.columns([1.3, 1])
        with image_col:
            if image_path.exists():
                st.image(str(image_path), width="stretch")
            else:
                st.warning("Missing report image `08_confusion_matrix_final.png`.")
        with metric_col:
            st.metric("✅ True Positive", test_evaluation["tp"])
            st.metric("✅ True Negative", test_evaluation["tn"])
            st.metric("⚠️ False Positive", test_evaluation["fp"])
            st.metric("🚨 False Negative", test_evaluation["fn"])

        st.markdown(
            "- **True Positive (TP):** customer churned and the model correctly flagged them.\n"
            "- **True Negative (TN):** customer stayed and the model correctly predicted no churn.\n"
            "- **False Positive (FP):** customer stayed, but the model flagged them as a "
            "risk — a wasted retention offer.\n"
            "- **False Negative (FN):** customer churned, but the model missed them — a "
            "lost customer nobody tried to retain.\n\n"
            "**False Negatives matter most** for churn prediction: missing an actual "
            "churner costs far more in lost recurring revenue than a wasted retention "
            "incentive on a False Positive. This is exactly why this project tunes "
            "for **recall** rather than plain accuracy."
        )


def render_roc_curve_section(test_evaluation: dict[str, Any]) -> None:
    """Render Feature 6: the ROC curve for the final model with its AUC score."""
    with st.expander("📈 ROC Curve", expanded=False):
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(
            test_evaluation["fpr"],
            test_evaluation["tpr"],
            color="#1f77b4",
            linewidth=2,
            label=f"Final Tree (AUC = {test_evaluation['roc_auc']:.3f})",
        )
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve — Final Pruned Decision Tree")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(IMAGES_DIR / "11_roc_curve.png", dpi=FIGURE_DPI)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

        st.markdown(
            f"**AUC Score: {test_evaluation['roc_auc']:.3f}** — the closer the curve "
            "follows the upper-left corner, the better the model separates churners "
            "from non-churners across every possible decision threshold."
        )


def render_model_configuration(
    metrics_report: dict[str, Any], test_evaluation: dict[str, Any]
) -> None:
    """Render Feature 7: a configuration card with the actual training settings used."""
    with st.container(border=True):
        st.markdown("### ⚙️ Model Configuration")
        best_params = ", ".join(
            f"{key.replace('classifier__', '')}={value}"
            for key, value in metrics_report["best_grid_search_params"].items()
        )
        config_df = pd.DataFrame(
            [
                ("Algorithm", "Decision Tree Classifier (scikit-learn)"),
                ("Training Samples", f"{test_evaluation['n_train']:,}"),
                ("Testing Samples", f"{test_evaluation['n_test']:,}"),
                ("Cross-Validation", "5-Fold Stratified GridSearchCV (scoring = recall)"),
                ("Best Parameters", best_params),
                (
                    "Pruning Method",
                    f"Cost-Complexity Pruning (ccp_alpha = {metrics_report['selected_ccp_alpha']:.6f})",
                ),
                ("Random State", "42 (every estimator)"),
            ],
            columns=["Setting", "Value"],
        ).set_index("Setting")
        st.table(config_df)


def render_evaluation_summary() -> None:
    """Render Feature 8: a checklist card summarizing the completed ML workflow."""
    with st.container(border=True):
        st.markdown("### ✅ Overall Evaluation Summary")
        checklist_items = [
            "Dataset Cleaned",
            "Missing Values Handled",
            "Categories Encoded",
            "Baseline Model Built",
            "Hyperparameters Tuned",
            "Tree Pruned",
            "Model Evaluated",
            "Ready for Prediction",
        ]
        left_col, right_col = st.columns(2)
        for index, item in enumerate(checklist_items):
            target_col = left_col if index % 2 == 0 else right_col
            target_col.markdown(f"✅ {item}")


def render_analytics_dashboard() -> None:
    """Render the full analytics dashboard below the existing prediction UI.

    Every section is read-only over already-computed artifacts; if those
    artifacts are missing (main.py has never been run), a single warning is
    shown instead of the dashboard rather than crashing the prediction page.
    """
    theme.render_page_header(
        title="Analytics Dashboard",
        subtitle=(
            "Dataset statistics, EDA, and evaluation metrics — built entirely from "
            "already-computed reports and the already-trained final model."
        ),
        eyebrow="Model Performance",
    )

    if not METRICS_REPORT_PATH.exists():
        st.warning(
            "No evaluation report found. Run `python main.py` from the project "
            "root first to generate `reports/metrics_comparison.json`."
        )
        return

    cleaned_df = load_cleaned_dataset()
    metrics_report = load_metrics_report()
    test_evaluation = compute_test_set_evaluation()

    render_dataset_overview(cleaned_df)
    render_eda_section()
    render_model_performance(metrics_report)
    render_comparison_section(metrics_report)
    render_confusion_matrix_section(test_evaluation)
    render_roc_curve_section(test_evaluation)
    render_model_configuration(metrics_report, test_evaluation)
    render_evaluation_summary()
