"""Explainable AI (XAI) features for the churn-scoring app.

Every function here is presentation/inference-only over the already-trained
final pipeline: nothing is refit, no preprocessing rule changes, and the
prediction pipeline itself is never touched. "What-if" simulation just calls
`predict_single_customer` again on a modified copy of the customer dict —
plain inference, exactly like a normal prediction, never `.fit()`.
"""

from __future__ import annotations

import re
import shutil
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import theme
from sklearn.pipeline import Pipeline

from src.evaluate import extract_business_rules
from src.predict import (
    customer_dict_to_dataframe,
    get_decision_path_factors,
    predict_single_customer,
)
from src.train import get_transformed_feature_names
from src.utils import IMAGES_DIR

FIGURE_DPI = 150

# Single source of truth for risk-band colors, defined in theme.py so KPI
# cards, badges, and charts across the app agree.
RISK_BAND_COLORS = theme.RISK_BAND_COLORS

# One knowledge base reused across Feature Importance interpretation, richer
# Top Factor cards, and Business Rules — keyed by the *raw* customer attribute
# name (i.e. the column names collected by the sidebar form).
FEATURE_BUSINESS_INSIGHTS: dict[str, dict[str, str]] = {
    "Contract": {
        "label": "Contract Type",
        "impact": "Customers without long-term contracts leave more frequently, since switching "
        "providers carries no penalty on a month-to-month plan.",
    },
    "tenure": {
        "label": "Customer Tenure",
        "impact": "Newer customers have had less time to build loyalty and are statistically far "
        "more likely to leave than long-tenured customers.",
    },
    "MonthlyCharges": {
        "label": "Monthly Charges",
        "impact": "Higher monthly charges increase the likelihood of churn because customers "
        "perceive higher cost relative to the value they receive.",
    },
    "TotalCharges": {
        "label": "Total Charges",
        "impact": "Low total spend usually reflects a new, still-undecided customer who has not "
        "yet committed to the service.",
    },
    "InternetService": {
        "label": "Internet Service Type",
        "impact": "Fiber optic customers churn more often, often linked to higher price points or "
        "service reliability complaints.",
    },
    "OnlineSecurity": {
        "label": "Online Security Add-on",
        "impact": "Customers without security add-ons are less invested in the service bundle and "
        "churn more easily.",
    },
    "OnlineBackup": {
        "label": "Online Backup Add-on",
        "impact": "Extra service add-ons raise switching costs, which tends to reduce churn "
        "likelihood.",
    },
    "DeviceProtection": {
        "label": "Device Protection Add-on",
        "impact": "Bundled protection plans increase a customer's investment in the service, "
        "reducing churn risk.",
    },
    "TechSupport": {
        "label": "Tech Support Add-on",
        "impact": "Lack of tech support leaves issues unresolved, increasing frustration and the "
        "likelihood of leaving.",
    },
    "StreamingTV": {
        "label": "Streaming TV Add-on",
        "impact": "Streaming add-ons increase day-to-day engagement with the service, which can "
        "lower churn risk.",
    },
    "StreamingMovies": {
        "label": "Streaming Movies Add-on",
        "impact": "Streaming add-ons increase day-to-day engagement with the service, which can "
        "lower churn risk.",
    },
    "MultipleLines": {
        "label": "Multiple Lines",
        "impact": "Customers with multiple lines are more embedded in the service, which tends to "
        "lower churn risk.",
    },
    "PhoneService": {
        "label": "Phone Service",
        "impact": "Bundled phone service slightly raises switching costs, marginally reducing "
        "churn risk.",
    },
    "PaymentMethod": {
        "label": "Payment Method",
        "impact": "Electronic check users churn more often than customers on automatic payment "
        "methods, often reflecting lower commitment to the service.",
    },
    "PaperlessBilling": {
        "label": "Paperless Billing",
        "impact": "Paperless billing correlates with a customer segment that churns slightly more "
        "often in this dataset.",
    },
    "Partner": {
        "label": "Partner Status",
        "impact": "Customers with a partner tend to be more settled and slightly less likely to "
        "switch providers.",
    },
    "Dependents": {
        "label": "Dependents",
        "impact": "Customers with dependents are typically more settled and less likely to churn.",
    },
    "gender": {
        "label": "Gender",
        "impact": "Gender has minimal influence on churn in this dataset.",
    },
    "SeniorCitizen": {
        "label": "Senior Citizen Status",
        "impact": "Senior citizens can have different service needs that slightly affect churn "
        "likelihood.",
    },
}

RETENTION_RECOMMENDATIONS: dict[str, list[str]] = {
    "High": [
        "💰 Offer a loyalty discount or special retention pricing.",
        "🧑‍💼 Assign a dedicated customer success representative.",
        "⬆️ Offer a free service upgrade (e.g., tech support or security add-on).",
        "📞 Contact the customer directly within 48 hours.",
    ],
    "Medium": [
        "🎁 Send a promotional offer or bundle discount.",
        "✉️ Send a personalized retention email.",
        "📋 Run a satisfaction survey to catch issues early.",
        "📅 Recommend switching to an annual contract for savings.",
    ],
    "Low": [
        "🙌 Continue standard engagement — no urgent action needed.",
        "🏆 Reward loyalty with small perks or recognition.",
        "🤝 Invite the customer to a referral program.",
        "✨ Offer premium services to increase lifetime value.",
    ],
}

_NOMINAL_PATTERN = re.compile(r"^(?P<feature>.+?) is (?P<negated>NOT )?'(?P<category>.+)'$")
_BINARY_PATTERN = re.compile(r"^(?P<feature>.+?) = (?P<value>Yes|No)$")
_NUMERIC_PATTERN = re.compile(r"^(?P<feature>.+?) (?P<operator><=|>) (?P<threshold>-?[\d.]+)$")


def parse_condition(condition: str) -> dict[str, str]:
    """Parse a `humanize_split_condition` string into its base feature and detail text."""
    nominal_match = _NOMINAL_PATTERN.match(condition)
    if nominal_match:
        category = nominal_match.group("category")
        detail = f"is NOT '{category}'" if nominal_match.group("negated") else f"is '{category}'"
        return {"base_feature": nominal_match.group("feature"), "detail": detail}

    binary_match = _BINARY_PATTERN.match(condition)
    if binary_match:
        return {
            "base_feature": binary_match.group("feature"),
            "detail": f"= {binary_match.group('value')}",
        }

    numeric_match = _NUMERIC_PATTERN.match(condition)
    if numeric_match:
        return {
            "base_feature": numeric_match.group("feature"),
            "detail": f"{numeric_match.group('operator')} {numeric_match.group('threshold')}",
        }

    return {"base_feature": condition, "detail": ""}


def base_feature_from_transformed_name(feature_name: str) -> str:
    """Map a preprocessor output column back to its original attribute name.

    E.g. `Contract_Month-to-month` -> `Contract`. Numeric/binary/passthrough
    columns pass through unchanged since the ColumnTransformer never renames them.
    """
    if feature_name in FEATURE_BUSINESS_INSIGHTS:
        return feature_name
    if "_" in feature_name:
        candidate = feature_name.rsplit("_", 1)[0]
        if candidate in FEATURE_BUSINESS_INSIGHTS:
            return candidate
    return feature_name


def _feature_insight(base_feature: str) -> dict[str, str]:
    """Look up the business-insight entry for a base feature, with a safe fallback."""
    return FEATURE_BUSINESS_INSIGHTS.get(
        base_feature,
        {"label": base_feature, "impact": "This factor contributes to the model's prediction."},
    )


def _flow_box(text: str, color: str, *, bold: bool = False) -> str:
    """Build one HTML box for the vertical decision-path flow diagram."""
    weight = "bold" if bold else "normal"
    return (
        f"<div style='padding:0.55rem 0.9rem;border-radius:0.5rem;background-color:{color};"
        f"color:white;text-align:center;font-weight:{weight};margin-bottom:2px;'>{text}</div>"
    )


def _flow_arrow() -> str:
    """Build one centered downward arrow between decision-path boxes."""
    return "<div style='text-align:center;font-size:1.3rem;line-height:1rem;color:#9aa5b1;'>↓</div>"


@st.cache_resource(show_spinner=False)
def get_feature_importance_data(_pipeline: Pipeline) -> pd.Series:
    """Read the already-fitted final tree's feature_importances_ (no retraining)."""
    feature_names = get_transformed_feature_names(_pipeline)
    tree_model = _pipeline.named_steps["classifier"]
    return pd.Series(tree_model.feature_importances_, index=feature_names).sort_values(
        ascending=False
    )


@st.cache_resource(show_spinner=False)
def get_cached_business_rules(_pipeline: Pipeline) -> list[dict[str, Any]]:
    """Extract business rules from the already-fitted final tree (tree traversal only)."""
    feature_names = get_transformed_feature_names(_pipeline)
    return extract_business_rules(_pipeline, feature_names)


def render_decision_tree_visualization(pipeline: Pipeline) -> None:
    """Feature 1: display the final pruned tree plus a plain-English explanation."""
    with st.expander("🌳 Decision Tree Visualization", expanded=False):
        image_path = IMAGES_DIR / "09_pruned_decision_tree.png"
        rendered_with_graphviz = False

        if shutil.which("dot") is not None:
            try:
                import graphviz  # noqa: F401
                from sklearn.tree import export_graphviz

                feature_names = get_transformed_feature_names(pipeline)
                tree_model = pipeline.named_steps["classifier"]
                dot_source = export_graphviz(
                    tree_model,
                    feature_names=feature_names,
                    class_names=["No Churn", "Churn"],
                    filled=True,
                    rounded=True,
                    special_characters=True,
                    impurity=True,
                )
                st.graphviz_chart(dot_source, use_container_width=True)
                st.caption("Rendered with Graphviz (higher-quality vector rendering).")
                rendered_with_graphviz = True
            except Exception:  # noqa: BLE001 - any failure just falls back to the PNG
                rendered_with_graphviz = False

        if not rendered_with_graphviz:
            if image_path.exists():
                st.image(str(image_path), width="stretch")
                st.caption(
                    "Rendered with `sklearn.tree.plot_tree` (Graphviz not detected in this "
                    "environment — install it for an optional higher-resolution rendering)."
                )
            else:
                st.warning("Missing report image `09_pruned_decision_tree.png`.")

        st.markdown(
            "**How to read this tree**\n"
            "- Each box (**node**) tests one condition, e.g. `Contract_Month-to-month <= 0.5`.\n"
            "- **gini** measures how mixed the churn/no-churn customers are at that node "
            "(0 = perfectly pure, 0.5 = maximally mixed).\n"
            "- **samples** is how many training customers reached that node.\n"
            "- **value** is the `[No Churn, Churn]` customer counts at that node.\n"
            "- **class** is the majority (predicted) label at that node.\n"
            "- Colors encode the predicted class — the darker the shade, the purer the node.\n\n"
            "**How each split contributes:** every split asks one yes/no question that best "
            "separates churners from non-churners at that point, chosen automatically to reduce "
            "gini impurity the most. Following the tree from root to leaf is literally the "
            "model's reasoning chain — no hidden math to explain, unlike a neural network.\n\n"
            "**Why pruning was applied:** an unrestricted tree can grow one branch per training "
            "customer and perfectly memorizes the training data, which fails on new customers "
            "(overfitting). Cost-complexity pruning (`ccp_alpha`) removes branches that add "
            "complexity without improving cross-validated recall, producing the small, "
            "generalizable tree shown above."
        )


def render_feature_importance(pipeline: Pipeline) -> None:
    """Feature 2: horizontal importance bar chart plus top-5 business interpretation."""
    with st.expander("⭐ Feature Importance", expanded=False):
        importances = get_feature_importance_data(pipeline)
        top_importances = importances.head(15)
        importance_pct = (top_importances / top_importances.sum() * 100).round(1)

        fig, ax = plt.subplots(figsize=(8, 6))
        bars = ax.barh(top_importances.index[::-1], top_importances.values[::-1], color="#4c9be8")
        for bar, pct in zip(bars, importance_pct.values[::-1], strict=True):
            ax.text(
                bar.get_width() + top_importances.max() * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{pct}%",
                va="center",
                fontsize=8,
            )
        ax.set_title("Feature Importance — Final Pruned Decision Tree")
        ax.set_xlabel("Importance")
        ax.set_ylabel("Feature")
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

        st.markdown(
            "The model relies primarily on these features when making churn predictions."
        )

        st.markdown("**Top 5 Most Important Features**")
        top_5 = importances.head(5)
        for feature_name, importance_value in top_5.items():
            base_feature = base_feature_from_transformed_name(feature_name)
            insight = _feature_insight(base_feature)
            with st.container(border=True):
                st.markdown(f"**{insight['label']}** — importance {importance_value:.1%}")
                st.caption(insight["impact"])


def render_decision_path(pipeline: Pipeline, customer: dict[str, Any], result: dict[str, Any]) -> None:
    """Feature 3: the exact root-to-leaf decision path for the current customer."""
    with st.expander("🧭 Decision Path", expanded=True):
        st.caption(
            "The exact sequence of yes/no questions the pruned tree asked about this "
            "customer, in order, ending in the leaf that produced the prediction below."
        )
        customer_row = customer_dict_to_dataframe(customer)
        full_path = get_decision_path_factors(pipeline, customer_row, top_n=50)

        html_parts = [_flow_box("Customer Input", "#37474f")]
        for condition in full_path:
            html_parts.append(_flow_arrow())
            html_parts.append(_flow_box(condition, "#455a64"))

        risk_color = RISK_BAND_COLORS[result["risk_band"]]
        prediction_label = "Likely to Churn" if result["prediction"] == "Churn" else "Likely to Stay"
        html_parts.append(_flow_arrow())
        html_parts.append(_flow_box(f"Prediction: {prediction_label}", risk_color, bold=True))

        st.markdown("".join(html_parts), unsafe_allow_html=True)

        if not full_path:
            st.info("This customer reached the root leaf directly — the tree has no splits for this profile.")


def render_rich_top_factors(customer: dict[str, Any], result: dict[str, Any]) -> None:
    """Feature 4: replace the plain factor list with a business-friendly explanation card per factor."""
    st.subheader("Top Factors Influencing This Prediction")
    factors = result["top_factors"]
    if not factors:
        st.write("The tree routed this customer to the root leaf with no splits.")
        return

    for condition in factors:
        parsed = parse_condition(condition)
        base_feature = parsed["base_feature"]
        insight = _feature_insight(base_feature)
        current_value = customer.get(base_feature, "N/A")
        if base_feature == "SeniorCitizen":
            current_value = "Yes" if current_value else "No"

        with st.container(border=True):
            st.markdown(f"**{insight['label']}**")
            st.caption(f"Model condition: {condition}")
            st.markdown(f"**Business Impact:** {insight['impact']}")
            st.markdown(f"**Current Customer Value:** `{current_value}`")


def render_business_rules(pipeline: Pipeline) -> None:
    """Feature 5: display at least five auto-extracted business rules as cards."""
    with st.expander("📖 Business Rules Learned by the Model", expanded=False):
        st.caption(
            "Each rule below is a real root-to-leaf path traced from the final pruned tree — "
            "not hand-written, but automatically extracted from how the model actually splits."
        )
        rules = get_cached_business_rules(pipeline)
        for rule in rules:
            with st.container(border=True):
                st.markdown(f"### Rule {rule['rule_number']}")
                conditions_text = "  \n**AND** ".join(rule["conditions"])
                st.markdown(f"**IF** {conditions_text}")
                st.markdown(f"**THEN** {rule['risk_label']} ({rule['predicted_class']})")
                st.markdown(
                    f"**Business Meaning:** {rule['business_interpretation']} "
                    f"({rule['n_samples']} training customers, {rule['churn_pct']}% churned)."
                )
                st.markdown(f"**Recommended Action:** {rule['retention_strategy']}")


def render_retention_recommendations(result: dict[str, Any]) -> None:
    """Feature 6: dynamic retention recommendations keyed off the predicted risk band."""
    risk_band = result["risk_band"]
    with st.container(border=True):
        st.markdown(f"### 🎯 Retention Recommendations — {risk_band} Risk")
        for item in RETENTION_RECOMMENDATIONS[risk_band]:
            st.markdown(f"- {item}")


_RISK_EXPLANATION_TEMPLATES: dict[str, str] = {
    "High": (
        "The customer shows strong indicators of churn risk. Factors such as {factors} "
        "significantly increase the likelihood they will leave soon."
    ),
    "Medium": (
        "The customer currently exhibits a moderate risk of leaving. While several "
        "characteristics indicate loyalty, factors such as {factors} increase churn risk."
    ),
    "Low": (
        "The customer shows a low risk of churn. Their profile — including {factors} — "
        "is consistent with long-term, loyal customers."
    ),
}


def render_risk_explanation(result: dict[str, Any]) -> None:
    """Feature 7: a KPI-card risk summary replacing the plain prediction text.

    Shows Prediction, Risk Score, Risk Category, and Confidence as the four
    headline stat cards, since these are the numbers a viewer should see
    first — everything else on the page explains *why* these four are true.
    """
    risk_band = result["risk_band"]
    risk_color = RISK_BAND_COLORS[risk_band]
    prediction_label = "Likely to Churn" if result["prediction"] == "Churn" else "Likely to Stay"
    confidence = max(result["churn_probability"], 1 - result["churn_probability"])

    theme.render_kpi_row(
        [
            {"label": "Prediction", "value": prediction_label, "icon": "🔮", "accent": risk_color},
            {
                "label": "Risk Score",
                "value": f"{result['churn_probability']:.0%}",
                "icon": "📈",
                "accent": risk_color,
            },
            {"label": "Risk Category", "value": risk_band, "icon": "🚦", "accent": risk_color},
            {"label": "Confidence", "value": f"{confidence:.0%}", "icon": "🎯"},
        ]
    )

    st.markdown("")
    top_bases = []
    for condition in result["top_factors"][:2]:
        base_feature = parse_condition(condition)["base_feature"]
        top_bases.append(_feature_insight(base_feature)["label"])
    factors_phrase = " and ".join(top_bases) if top_bases else "the customer's overall profile"

    explanation = _RISK_EXPLANATION_TEMPLATES[risk_band].format(factors=factors_phrase)
    st.markdown(f"**Explanation:** {explanation}")


def _what_if_categorical_options(customer: dict[str, Any]) -> dict[str, list[str]]:
    """Build the set of safe categorical what-if toggles for the current customer profile."""
    options = {
        "Contract": ["Month-to-month", "One year", "Two year"],
        "PaymentMethod": [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    }
    if customer.get("InternetService") != "No":
        options["OnlineSecurity"] = ["No", "Yes"]
        options["TechSupport"] = ["No", "Yes"]
    return options


def render_what_if_analysis(model: Pipeline, customer: dict[str, Any], result: dict[str, Any]) -> None:
    """Feature 8: simulate changing one feature and re-score with the existing model (no retraining)."""
    with st.expander("🔍 What If?", expanded=False):
        st.caption(
            "Simulate how changing one attribute would affect this customer's churn risk. "
            "The model is never retrained — only re-scored on the modified profile."
        )

        categorical_options = _what_if_categorical_options(customer)
        feature_choices = ["tenure", "MonthlyCharges", *categorical_options.keys()]
        chosen_feature = st.selectbox("Feature to simulate", feature_choices, key="what_if_feature")
        current_value = customer[chosen_feature]

        if chosen_feature == "tenure":
            new_value: Any = st.slider(
                "New tenure (months)", 0, 72, int(current_value), key="what_if_tenure_value"
            )
        elif chosen_feature == "MonthlyCharges":
            new_value = st.number_input(
                "New Monthly Charges ($)",
                min_value=18.0,
                max_value=150.0,
                value=float(current_value),
                step=1.0,
                key="what_if_monthly_value",
            )
        else:
            category_options = categorical_options[chosen_feature]
            default_index = (
                category_options.index(current_value) if current_value in category_options else 0
            )
            new_value = st.selectbox(
                f"New {chosen_feature}",
                category_options,
                index=default_index,
                key="what_if_category_value",
            )

        if st.button("Simulate", key="what_if_simulate_button"):
            simulated_customer = dict(customer)
            simulated_customer[chosen_feature] = new_value
            simulated_result = predict_single_customer(model, simulated_customer)

            current_risk = result["churn_probability"]
            simulated_risk = simulated_result["churn_probability"]
            delta = simulated_risk - current_risk

            current_col, simulated_col = st.columns(2)
            current_col.metric("Current Risk", f"{current_risk:.0%}")
            simulated_col.metric(
                "Simulated Risk",
                f"{simulated_risk:.0%}",
                delta=f"{delta:+.1%}",
                delta_color="inverse",
            )

            if delta < -0.01:
                st.success(
                    f"Changing **{chosen_feature}** from **{current_value}** to **{new_value}** "
                    f"would REDUCE churn risk by {abs(delta):.0%}."
                )
            elif delta > 0.01:
                st.error(
                    f"Changing **{chosen_feature}** from **{current_value}** to **{new_value}** "
                    f"would INCREASE churn risk by {delta:.0%}."
                )
            else:
                st.info(
                    f"Changing **{chosen_feature}** from **{current_value}** to **{new_value}** "
                    "has little effect on churn risk."
                )


def render_customer_risk_summary(
    pipeline: Pipeline, customer: dict[str, Any], result: dict[str, Any]
) -> None:
    """Feature 9: a single color-coded professional summary card for the current customer."""
    with st.container(border=True):
        st.markdown("### 🗂️ Customer Risk Summary")
        risk_band = result["risk_band"]
        risk_color = RISK_BAND_COLORS[risk_band]
        confidence = max(result["churn_probability"], 1 - result["churn_probability"])
        prediction_label = "Likely to Churn" if result["prediction"] == "Churn" else "Likely to Stay"

        customer_row = customer_dict_to_dataframe(customer)
        full_path = get_decision_path_factors(pipeline, customer_row, top_n=50)
        top_5_factors = full_path[:5]

        detail_col, factor_col = st.columns([2, 1])
        with detail_col:
            st.markdown(f"**Prediction:** {prediction_label}")
            st.markdown(f"**Risk Score:** {result['churn_probability']:.0%}")
            st.markdown(
                f"**Risk Category:** <span style='background-color:{risk_color};color:white;"
                f"padding:2px 10px;border-radius:6px;font-weight:bold;'>{risk_band}</span>",
                unsafe_allow_html=True,
            )
            st.markdown(f"**Model Confidence:** {confidence:.0%}")
            st.markdown(f"**Decision Path Length:** {len(full_path)} condition(s)")
        with factor_col:
            st.markdown("**Top 5 Factors**")
            if top_5_factors:
                for factor in top_5_factors:
                    st.markdown(f"- {factor}")
            else:
                st.markdown("_No splits — root leaf._")

        recommendation = RETENTION_RECOMMENDATIONS[risk_band][0]
        st.markdown(f"**Business Recommendation:** {recommendation}")


def render_project_explainability() -> None:
    """Feature 10: a plain-English explanation of how the model works, for non-technical readers."""
    with st.expander("🧠 How the Model Makes Decisions", expanded=False):
        st.markdown(
            "**What is a Decision Tree?**\n"
            "A Decision Tree is a flowchart of yes/no questions about a customer "
            "(e.g. *\"Is the contract month-to-month?\"*). Starting at the top, each answer "
            "sends the customer down one branch until it reaches a final answer: churn or "
            "no churn.\n\n"
            "**Why Decision Trees are interpretable**\n"
            "Every prediction can be traced back through the exact questions that were asked — "
            "there is no hidden mathematics. Anyone can follow the same path a customer took "
            "and see exactly why the model reached its conclusion, which is why this project "
            "chose a Decision Tree over a black-box model.\n\n"
            "**What pruning means**\n"
            "Left alone, a tree keeps asking questions until every training customer has their "
            "own tiny branch — memorizing the training data instead of learning general "
            "patterns. Pruning trims away branches that don't meaningfully improve predictions "
            "on new customers, leaving a smaller, more reliable tree.\n\n"
            "**Why feature importance matters**\n"
            "Feature importance ranks which customer attributes the tree relied on most across "
            "all its questions. It tells the business *where to focus* — e.g. contract type "
            "matters far more than gender — without needing to read the whole tree.\n\n"
            "**Why business rules are useful**\n"
            "Each root-to-leaf path in the tree is, in plain language, a rule a retention team "
            "can act on directly (e.g. *\"new customers on month-to-month contracts are high "
            "risk\"*) — turning the model into a checklist rather than a mysterious score."
        )


_VIVA_TALKING_POINTS: list[tuple[str, str]] = [
    (
        "Why a Decision Tree was chosen",
        (
            "The project requires transparent, explainable decisions a retention team can act "
            "on — a Decision Tree exposes its exact reasoning as a sequence of readable "
            "if/then splits, unlike an ensemble or neural network."
        ),
    ),
    (
        "Advantages",
        (
            "No feature scaling required, handles both numeric and categorical data naturally, "
            "trains fast, and every prediction is traceable to a specific, human-readable path."
        ),
    ),
    (
        "Limitations",
        (
            "A single tree can be less accurate than ensembles (see the RandomForest "
            "benchmark), is sensitive to small data changes, and can overfit if left unpruned "
            "— which is exactly why tuning and cost-complexity pruning were applied."
        ),
    ),
    (
        "Why Recall is important",
        (
            "A missed churner (false negative) is the costly error — that customer leaves with "
            "no retention attempt. Recall measures how many actual churners the model catches, "
            "which matches the business's real cost structure better than plain accuracy."
        ),
    ),
    (
        "Why class imbalance matters",
        (
            "Only ~26.5% of customers churn. A model that always predicts 'No Churn' would "
            "score ~73% accuracy while catching zero churners — `class_weight='balanced'` "
            "forces the tree to pay attention to the minority class instead of ignoring it."
        ),
    ),
    (
        "Why pruning improves generalization",
        (
            "The unrestricted baseline tree had 2,487 nodes and memorized training noise; the "
            "pruned tree has 49 nodes yet scores higher on every held-out metric — proof that "
            "removing overfit branches generalizes better, not just simplifies the diagram."
        ),
    ),
    (
        "Why business rules are valuable",
        (
            "They translate the model's internal logic into concrete, auditable statements "
            "non-technical stakeholders can question, trust, and turn directly into retention "
            "campaigns — closing the gap between a prediction and a business action."
        ),
    ),
]


def render_viva_mode() -> None:
    """Feature 11: a toggleable evaluation-mode panel of talking points for demos."""
    if "viva_mode_active" not in st.session_state:
        st.session_state["viva_mode_active"] = False

    if st.button("🎓 Evaluation Mode", key="viva_mode_button"):
        st.session_state["viva_mode_active"] = not st.session_state["viva_mode_active"]

    if st.session_state["viva_mode_active"]:
        with st.container(border=True):
            st.markdown("## 🎓 Evaluation / Viva Talking Points")
            for title, explanation in _VIVA_TALKING_POINTS:
                st.markdown(f"**{title}**")
                st.markdown(explanation)
                st.markdown("")
