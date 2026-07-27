"""Project documentation, evaluation checklist, and viva-prep content for the app.

Every function here is static or reuses already-computed artifacts (via
`dashboard.py`'s cached loaders) — nothing is retrained and no new
computation is duplicated across sections.
"""

from __future__ import annotations

import dashboard
import streamlit as st
from sklearn.pipeline import Pipeline

from src.utils import ALL_FEATURES, RANDOM_STATE


def _flow_box(text: str, color: str = "#455a64") -> str:
    """Build one HTML box for a vertical workflow/timeline diagram."""
    return (
        f"<div style='padding:0.55rem 0.9rem;border-radius:0.5rem;background-color:{color};"
        f"color:white;text-align:center;font-weight:bold;margin-bottom:2px;'>{text}</div>"
    )


def _flow_arrow() -> str:
    """Build one centered downward arrow between workflow boxes."""
    return "<div style='text-align:center;font-size:1.3rem;line-height:1rem;color:#9aa5b1;'>↓</div>"


@st.cache_resource(show_spinner=False)
def get_model_summary_data(_pipeline: Pipeline) -> dict[str, str]:
    """Build the Model Summary Card fields, reusing dashboard.py's cached artifacts."""
    metrics_report = dashboard.load_metrics_report()
    test_evaluation = dashboard.compute_test_set_evaluation()
    final_metrics = metrics_report["final_pruned_tree_metrics"]
    final_complexity = metrics_report["final_pruned_tree_complexity"]

    return {
        "Algorithm": "Decision Tree Classifier (scikit-learn)",
        "Dataset": "IBM Telco Customer Churn",
        "Training Samples": f"{test_evaluation['n_train']:,}",
        "Testing Samples": f"{test_evaluation['n_test']:,}",
        "Recall": f"{final_metrics['recall']:.3f}",
        "ROC-AUC": f"{final_metrics['roc_auc']:.3f}",
        "Number of Features": str(len(ALL_FEATURES)),
        "Tree Depth": str(final_complexity["max_depth"]),
        "Number of Leaf Nodes": str(final_complexity["leaf_count"]),
        "Random State": str(RANDOM_STATE),
    }


def render_model_summary_card(pipeline: Pipeline) -> None:
    """Feature 4: a professional model summary card with the actual trained values."""
    with st.container(border=True):
        st.markdown("### 🧾 Model Summary")
        summary = get_model_summary_data(pipeline)
        left_col, right_col = st.columns(2)
        items = list(summary.items())
        midpoint = (len(items) + 1) // 2
        for label, value in items[:midpoint]:
            left_col.markdown(f"**{label}:** {value}")
        for label, value in items[midpoint:]:
            right_col.markdown(f"**{label}:** {value}")


def render_evaluation_checklist() -> None:
    """Feature 3: a visual checklist demonstrating every project requirement was met."""
    with st.container(border=True):
        st.markdown("### 🎓 Project Evaluation Checklist")
        checklist_items = [
            "Dataset Loaded",
            "Data Cleaned",
            "Missing Values Handled",
            "Encoding Completed",
            "EDA Completed",
            "Baseline Model Built",
            "Hyperparameter Tuning Completed",
            "Tree Pruned",
            "Final Model Evaluated",
            "Streamlit Interface Ready",
        ]
        left_col, right_col = st.columns(2)
        for index, item in enumerate(checklist_items):
            target_col = left_col if index % 2 == 0 else right_col
            target_col.markdown(f"✅ {item}")


def render_ml_workflow() -> None:
    """Feature 5: a vertical timeline of the full machine learning workflow."""
    with st.expander("🔄 Machine Learning Workflow", expanded=False):
        steps = [
            "Dataset",
            "Preprocessing",
            "EDA",
            "Train/Test Split",
            "Baseline Model",
            "Hyperparameter Tuning",
            "Pruning",
            "Evaluation",
            "Prediction",
            "Business Recommendations",
        ]
        html_parts = [_flow_box(steps[0], "#1f4e79")]
        for step in steps[1:]:
            html_parts.append(_flow_arrow())
            html_parts.append(_flow_box(step))
        st.markdown("".join(html_parts), unsafe_allow_html=True)


_TECH_STACK: list[tuple[str, str]] = [
    ("Python", "The core language the entire project — pipeline, app, and reports — is written in."),
    ("Pandas", "Loads, cleans, and manipulates the tabular customer data (DataFrames)."),
    ("NumPy", "Backs the numeric arrays scikit-learn operates on under the hood."),
    ("Scikit-Learn", "Provides the DecisionTreeClassifier, Pipeline, ColumnTransformer, GridSearchCV, and all evaluation metrics."),
    ("Matplotlib", "Renders the tree diagram, feature-importance chart, confusion matrix, ROC curve, and the PDF report."),
    ("Seaborn", "Renders the styled EDA charts (class distribution, contract vs churn, correlation heatmap, etc.)."),
    ("Streamlit", "Powers the interactive web app — the sidebar form, dashboards, and every visualization on this page."),
    ("Joblib", "Serializes and reloads the fitted pipeline (`models/*.joblib`) without retraining."),
]


def render_technology_stack() -> None:
    """Feature 6: the technology stack with a one-line role for each library."""
    with st.expander("🛠️ Technology Stack", expanded=False):
        for name, role in _TECH_STACK:
            st.markdown(f"**{name}** — {role}")


_PROJECT_STRUCTURE: list[tuple[str, str]] = [
    ("data/", "Raw (`raw/`) and cleaned (`processed/`) versions of the Telco Customer Churn dataset."),
    ("models/", "Saved, already-trained pipelines (`baseline_tree`, `final_pruned_tree`, `random_forest`) as `.joblib` files."),
    ("src/", "The reproducible pipeline: preprocessing, EDA, training, evaluation, and single-customer prediction."),
    ("app/", "The Streamlit application: the scoring form plus the Analytics, Explainability, and Reporting dashboards."),
    ("reports/", "Generated metrics, extracted business rules, false-negative analysis, and every saved chart image."),
    ("notebooks/", "A reproducible, step-by-step Jupyter notebook mirroring the full `main.py` pipeline."),
    ("requirements.txt", "The pinned, minimal set of libraries needed to reproduce this exact environment."),
    ("README.md", "Project overview, setup instructions, results, and documentation."),
]


def render_project_structure() -> None:
    """Feature 7: an expandable, annotated view of the project folder structure."""
    with st.expander("📁 Project Structure", expanded=False):
        for path, description in _PROJECT_STRUCTURE:
            st.markdown(f"**`{path}`** — {description}")


_LIMITATIONS: list[str] = [
    (
        "Decision Trees can overfit if not carefully tuned and pruned, though this project's "
        "cost-complexity pruning was specifically designed to guard against that."
    ),
    (
        "Performance depends entirely on historical data — the model can only learn patterns "
        "that were present in the training period."
    ),
    (
        "The model cannot anticipate future, unseen business changes (e.g. a new competitor, "
        "a pricing change, or a new product) that shift customer behavior."
    ),
    (
        "Predictions are probabilistic, not certain — a 'High Risk' customer may still stay, "
        "and a 'Low Risk' customer may still churn."
    ),
    (
        "Additional features (e.g. support-ticket history, usage trends, NPS scores) could "
        "likely improve performance further."
    ),
]


def render_limitations() -> None:
    """Feature 8: an honest list of the model's limitations."""
    with st.container(border=True):
        st.markdown("### ⚠️ Model Limitations")
        for item in _LIMITATIONS:
            st.markdown(f"- {item}")


_FUTURE_IMPROVEMENTS: list[str] = [
    "Random Forest comparison (already benchmarked — see Analytics Dashboard).",
    "Gradient Boosting for a stronger, still tree-based benchmark.",
    "XGBoost / LightGBM as a further ensemble comparison.",
    "A real-time prediction API (e.g. FastAPI) alongside this Streamlit interface.",
    "Cloud deployment (e.g. Streamlit Community Cloud, Azure, or AWS).",
    "Customer segmentation to tailor retention offers beyond a single risk score.",
    "Automated retraining as new customer data becomes available.",
]


def render_future_improvements() -> None:
    """Feature 9: possible future work beyond the current project scope."""
    with st.container(border=True):
        st.markdown("### 🚀 Possible Future Work")
        for item in _FUTURE_IMPROVEMENTS:
            st.markdown(f"- {item}")


_VIVA_QUESTIONS: list[tuple[str, str]] = [
    (
        "Why Decision Tree?",
        (
            "It gives fully transparent, rule-based predictions — every decision can be "
            "traced through a specific, readable path of splits, which matches the project's "
            "need for explainable, business-actionable output rather than a black-box score."
        ),
    ),
    (
        "Why Recall?",
        (
            "The costly business error is a missed churner (false negative) — a customer who "
            "leaves with no retention attempt. Recall directly measures how many actual "
            "churners the model catches, which matches that cost structure better than "
            "accuracy."
        ),
    ),
    (
        "Why Pruning?",
        (
            "An unrestricted tree memorizes training noise (2,487 nodes here) instead of "
            "learning general patterns. Cost-complexity pruning (`ccp_alpha`) removes "
            "branches that don't improve cross-validated recall, leaving a smaller tree that "
            "generalizes better to new customers (49 nodes, higher recall than the baseline)."
        ),
    ),
    (
        "What is Class Imbalance?",
        (
            "It's when one class is much rarer than the other — here, only ~26.5% of "
            "customers churn. A model can score ~73% accuracy by always predicting "
            "'No Churn' while being completely useless, which is why "
            "`class_weight='balanced'` and recall-based tuning were used instead of plain "
            "accuracy."
        ),
    ),
    (
        "What is Feature Importance?",
        (
            "A score, per feature, of how much it reduced impurity (gini) across all the "
            "splits that used it in the tree. It ranks which customer attributes drove the "
            "model's decisions overall, without needing to read the whole tree diagram."
        ),
    ),
    (
        "What is ROC-AUC?",
        (
            "The Area Under the ROC Curve summarizes how well the model separates churners "
            "from non-churners across every possible decision threshold, not just the "
            "default 0.5. 1.0 is a perfect separator; 0.5 is random guessing; this project's "
            "final model scores 0.833."
        ),
    ),
    (
        "Difference between Precision and Recall?",
        (
            "Precision asks: of everyone the model flagged as a churner, how many actually "
            "churned? Recall asks: of everyone who actually churned, how many did the model "
            "catch? This project prioritizes recall because missing a churner is costlier "
            "than a wasted retention offer on a false alarm."
        ),
    ),
    (
        "Advantages of Decision Tree?",
        (
            "No feature scaling needed, handles numeric and categorical data natively, "
            "trains quickly, and — most importantly for this project — every prediction is "
            "fully explainable as a sequence of human-readable if/then conditions."
        ),
    ),
    (
        "Limitations?",
        (
            "A single tree can be less accurate than an ensemble (see the RandomForest "
            "benchmark), is sensitive to small changes in the training data, and can overfit "
            "if left unpruned — all reasons this project applies grid-search tuning and "
            "cost-complexity pruning rather than using a raw, unrestricted tree."
        ),
    ),
]


def render_viva_preparation() -> None:
    """Feature 14: a concise Q&A reference for a 5-10 minute project viva."""
    with st.expander("🎤 Viva Preparation", expanded=False):
        st.caption(
            "Concise, technically accurate answers to the questions most likely to come up "
            "in a project viva or evaluation."
        )
        for question, answer in _VIVA_QUESTIONS:
            with st.expander(f"❓ {question}"):
                st.markdown(answer)
