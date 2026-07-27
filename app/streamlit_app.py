"""Streamlit scoring interface for the Customer Churn Prediction model (Step 13)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(APP_DIR))

import dashboard
import explainability as xai
import project_info
import reporting
import theme

from src.predict import load_final_model, predict_single_customer
from src.utils import FINAL_MODEL_PATH

st.set_page_config(
    page_title="Customer Churn Risk Scoring",
    page_icon="📉",
    layout="wide",
)

NAV_PAGES: list[str] = ["🔮 Prediction", "📊 Analytics", "🧠 Explainability", "📚 Documentation"]


@st.cache_resource
def get_model() -> Any:
    """Load and cache the final pruned decision tree pipeline for the session."""
    return load_final_model()


def render_sidebar_navigation() -> str:
    """Render the sidebar page navigation and return the currently selected page."""
    st.sidebar.title("📉 Churn Predictor")
    return st.sidebar.radio(
        "Navigate", NAV_PAGES, key="nav_page", label_visibility="collapsed"
    )


def render_sidebar_form() -> dict[str, Any]:
    """Render the customer attribute input form, grouped into collapsible sections."""
    st.sidebar.header("Customer Profile")

    with st.sidebar.expander("👤 Demographics", expanded=True):
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior_citizen = st.selectbox(
            "Senior Citizen", [0, 1], format_func=lambda v: "Yes" if v else "No"
        )
        partner = st.selectbox("Has Partner", ["Yes", "No"])
        dependents = st.selectbox("Has Dependents", ["Yes", "No"])

    with st.sidebar.expander("📅 Account", expanded=True):
        tenure = st.slider("Tenure (months)", min_value=0, max_value=72, value=12)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

    with st.sidebar.expander("🛠️ Services", expanded=False):
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines_options = ["No phone service", "No", "Yes"] if phone_service == "No" else ["No", "Yes"]
        multiple_lines = st.selectbox("Multiple Lines", multiple_lines_options)
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

        internet_dependent_options = ["No internet service"] if internet_service == "No" else ["No", "Yes"]
        online_security = st.selectbox("Online Security", internet_dependent_options)
        online_backup = st.selectbox("Online Backup", internet_dependent_options)
        device_protection = st.selectbox("Device Protection", internet_dependent_options)
        tech_support = st.selectbox("Tech Support", internet_dependent_options)
        streaming_tv = st.selectbox("Streaming TV", internet_dependent_options)
        streaming_movies = st.selectbox("Streaming Movies", internet_dependent_options)

    with st.sidebar.expander("💳 Billing", expanded=False):
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )
        monthly_charges = st.number_input(
            "Monthly Charges ($)", min_value=0.0, max_value=200.0, value=70.0, step=0.5
        )
        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=10000.0,
            value=float(monthly_charges) * max(tenure, 1),
            step=1.0,
        )

    return {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }


def render_presentation_mode_toggle() -> None:
    """Feature 10: toggle larger spacing/typography and hide dev-only controls for screenshots."""
    if "presentation_mode" not in st.session_state:
        st.session_state["presentation_mode"] = False

    if st.button("📸 Presentation Mode", key="presentation_mode_button"):
        st.session_state["presentation_mode"] = not st.session_state["presentation_mode"]

    if st.session_state["presentation_mode"]:
        st.markdown(
            """
            <style>
            #MainMenu {visibility: hidden;}
            footer {visibility: hidden;}
            .block-container {padding-top: 2.5rem; padding-bottom: 3rem; max-width: 1200px;}
            h1 {font-size: 2.6rem !important;}
            h2 {font-size: 2.0rem !important;}
            h3 {font-size: 1.55rem !important;}
            p, li, span, label {font-size: 1.08rem !important;}
            [data-testid="stMetricValue"] {font-size: 2.1rem !important;}
            [data-testid="stMetricLabel"] {font-size: 1.0rem !important;}
            div[data-testid="stExpander"] {margin-bottom: 1.3rem;}
            </style>
            """,
            unsafe_allow_html=True,
        )
        st.caption("🎬 Presentation Mode is ON — spacing and typography enlarged for screenshots.")


def render_prediction_page(model: Any, customer: dict[str, Any]) -> None:
    """Render the Prediction page: risk card, factors/retention columns, path, and extras.

    Layout: risk explanation card at top, a responsive two-column row (Top
    Factors left, Retention Recommendations right), the Decision Path below,
    then the What-If simulator and Customer Risk Summary side by side, and
    finally the export buttons and raw-input inspector.
    """
    theme.render_page_header(
        title="Churn Risk Prediction",
        subtitle=(
            "Real-time churn scoring from the trained Decision Tree — configure a "
            "customer profile in the sidebar and click Predict Churn Risk."
        ),
        eyebrow="Customer Risk",
    )

    if "last_result" not in st.session_state:
        st.info("Fill in the customer profile on the left and click **Predict Churn Risk**.")
        return

    scored_customer = st.session_state["last_customer"]
    result = st.session_state["last_result"]

    xai.render_risk_explanation(result)

    st.markdown("")
    factors_col, retention_col = st.columns(2)
    with factors_col:
        xai.render_rich_top_factors(scored_customer, result)
    with retention_col:
        xai.render_retention_recommendations(result)

    xai.render_decision_path(model, scored_customer, result)

    whatif_col, summary_col = st.columns(2)
    with whatif_col:
        xai.render_what_if_analysis(model, scored_customer, result)
    with summary_col:
        xai.render_customer_risk_summary(model, scored_customer, result)

    reporting.render_export_section(model, scored_customer, result)

    if not st.session_state.get("presentation_mode", False):
        with st.expander("View raw input as a DataFrame row"):
            st.dataframe(pd.DataFrame([customer]))


def render_explainability_page(model: Any) -> None:
    """Render the Explainability page: tree, feature importance, rules, and viva mode."""
    theme.render_page_header(
        title="Explainability",
        subtitle=(
            "How the final pruned Decision Tree works, what it learned, and why — "
            "reused directly from the already-trained model, nothing retrained here."
        ),
        eyebrow="Model Interpretability",
    )
    xai.render_decision_tree_visualization(model)
    xai.render_feature_importance(model)
    xai.render_business_rules(model)
    xai.render_project_explainability()
    xai.render_viva_mode()


def render_documentation_page(model: Any) -> None:
    """Render the Documentation page: evaluation checklist, model summary, and reference material."""
    theme.render_page_header(
        title="Documentation",
        subtitle=(
            "Everything an evaluator needs to verify the workflow, tooling, and "
            "completeness of this project — all reused from already-computed artifacts."
        ),
        eyebrow="Project Reference",
    )
    project_info.render_evaluation_checklist()
    project_info.render_model_summary_card(model)
    project_info.render_ml_workflow()
    project_info.render_technology_stack()
    project_info.render_project_structure()
    project_info.render_limitations()
    project_info.render_future_improvements()
    project_info.render_viva_preparation()


def main() -> None:
    """Render the full Streamlit churn-scoring application."""
    theme.inject_theme()
    render_presentation_mode_toggle()

    if not FINAL_MODEL_PATH.exists():
        st.error(
            "No trained model found. Run `python main.py` from the project root first "
            "to train and save the final pruned decision tree."
        )
        st.stop()

    model = get_model()
    selected_page = render_sidebar_navigation()

    customer: dict[str, Any] | None = None
    if selected_page == "🔮 Prediction":
        customer = render_sidebar_form()
        if st.sidebar.button(
            "🔮 Predict Churn Risk", type="primary", width="stretch", key="predict_button"
        ):
            st.session_state["last_customer"] = customer
            st.session_state["last_result"] = predict_single_customer(model, customer)

    if selected_page == "🔮 Prediction":
        render_prediction_page(model, customer)
    elif selected_page == "📊 Analytics":
        dashboard.render_analytics_dashboard()
    elif selected_page == "🧠 Explainability":
        render_explainability_page(model)
    elif selected_page == "📚 Documentation":
        render_documentation_page(model)


if __name__ == "__main__":
    main()
