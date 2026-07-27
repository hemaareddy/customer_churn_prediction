"""PDF and CSV export for a single customer prediction (Features 1-2).

Pure reporting over an already-computed prediction result: no retraining, no
preprocessing changes, no pipeline changes. The PDF is built with
matplotlib's `PdfPages` backend so no new dependency is added to
`requirements.txt` — matplotlib is already a required project library.
"""

from __future__ import annotations

import io
import textwrap
from datetime import datetime
from typing import Any

import pandas as pd
import streamlit as st
from explainability import RETENTION_RECOMMENDATIONS, get_cached_business_rules
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from project_info import get_model_summary_data
from sklearn.pipeline import Pipeline

from src.predict import customer_dict_to_dataframe, get_decision_path_factors

PROJECT_NAME = "Customer Churn Prediction — Decision Tree Classifier"
PAGE_SIZE_INCHES = (8.27, 11.69)  # A4 portrait
_TOP_Y = 0.90
_BOTTOM_Y = 0.06
_LEFT_X = 0.08

# Emoji used elsewhere in the Streamlit UI aren't in matplotlib's default PDF font
# (DejaVu Sans) and render as missing-glyph boxes, so they're stripped for the PDF only.
_EMOJI_CHARS = "💰🧑💼⬆📞🎁✉📋📅🙌🏆🤝✨❓🎓🧠📉🗂🧭🔍⭐🌳🛠📁🚀🎤📤📄📥📸✅⚠"
_INVISIBLE_CHARS = "️‍"


def _strip_emoji(text: str) -> str:
    """Remove emoji and zero-width joiner/variation-selector characters for PDF rendering."""
    cleaned = "".join(
        character for character in text if character not in _EMOJI_CHARS and character not in _INVISIBLE_CHARS
    )
    return " ".join(cleaned.split())


def _wrap(text: str, width: int = 100) -> str:
    """Wrap a long string to a fixed character width for consistent PDF layout."""
    return "\n".join(textwrap.wrap(_strip_emoji(str(text)), width=width)) or str(text)


def _block_lines(block: tuple[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Expand one content block into individually measured (text, style) lines."""
    kind = block[0]

    if kind == "heading":
        return [(block[1], {"fontsize": 12, "fontweight": "bold", "color": "#1f4e79", "height": 0.032})]

    if kind == "kv":
        lines = []
        for label, value in block[1]:
            wrapped_value = _wrap(f"{label}: {value}", 92)
            n_lines = wrapped_value.count("\n") + 1
            lines.append((wrapped_value, {"fontsize": 9, "height": 0.020 * n_lines}))
        return lines

    if kind == "paragraph":
        wrapped = _wrap(block[1], 100)
        n_lines = wrapped.count("\n") + 1
        return [(wrapped, {"fontsize": 9, "height": 0.020 * n_lines})]

    if kind == "bullets":
        lines = []
        for item in block[1]:
            wrapped = _wrap(f"-  {item}", 96)
            n_lines = wrapped.count("\n") + 1
            lines.append((wrapped, {"fontsize": 9, "height": 0.020 * n_lines}))
        return lines

    if kind == "spacer":
        return [("", {"fontsize": 1, "height": block[1]})]

    return []


def _paginate(blocks: list[tuple[str, Any]]) -> list[list[tuple[str, dict[str, Any], float]]]:
    """Flow all blocks into pages, breaking whenever content would run off the bottom."""
    all_lines: list[tuple[str, dict[str, Any]]] = []
    for block in blocks:
        all_lines.extend(_block_lines(block))

    pages: list[list[tuple[str, dict[str, Any], float]]] = []
    current_page: list[tuple[str, dict[str, Any], float]] = []
    y_cursor = _TOP_Y
    for text, style in all_lines:
        height = style["height"]
        if y_cursor - height < _BOTTOM_Y and current_page:
            pages.append(current_page)
            current_page = []
            y_cursor = _TOP_Y
        current_page.append((text, style, y_cursor))
        y_cursor -= height
    if current_page:
        pages.append(current_page)
    return pages


def find_triggered_rule(
    rules: list[dict[str, Any]], decision_path: list[str]
) -> dict[str, Any] | None:
    """Find the extracted business rule whose exact leaf matches this customer's path."""
    for rule in rules:
        if rule["conditions"] == decision_path:
            return rule
    return None


def _build_report_blocks(
    pipeline: Pipeline,
    customer: dict[str, Any],
    result: dict[str, Any],
    model_summary: dict[str, str],
) -> list[tuple[str, Any]]:
    """Assemble the ordered content blocks that make up the prediction report."""
    customer_row = customer_dict_to_dataframe(customer)
    full_path = get_decision_path_factors(pipeline, customer_row, top_n=50)
    rules = get_cached_business_rules(pipeline)
    triggered_rule = find_triggered_rule(rules, full_path)

    prediction_label = "Likely to Churn" if result["prediction"] == "Churn" else "Likely to Stay"
    risk_band = result["risk_band"]

    blocks: list[tuple[str, Any]] = [
        ("heading", "1. Customer Input"),
        ("kv", list(customer.items())),
        ("spacer", 0.015),
        ("heading", "2. Prediction Result"),
        (
            "kv",
            [
                ("Prediction", prediction_label),
                ("Churn Risk Score", f"{result['churn_probability']:.1%}"),
                ("Risk Category", risk_band),
            ],
        ),
        ("spacer", 0.015),
        ("heading", "3. Top Factors"),
        ("bullets", result["top_factors"] or ["No splits — root leaf reached directly."]),
        ("spacer", 0.015),
        ("heading", "4. Decision Path"),
        (
            "bullets",
            [f"Step {i}: {condition}" for i, condition in enumerate(full_path, start=1)]
            or ["Root leaf — no splits."],
        ),
        ("spacer", 0.015),
        ("heading", "5. Business Rule Triggered"),
    ]

    if triggered_rule:
        blocks.append(
            (
                "kv",
                [
                    ("Rule Number", triggered_rule["rule_number"]),
                    ("Predicted Class", triggered_rule["predicted_class"]),
                    ("Training Samples at Leaf", triggered_rule["n_samples"]),
                    ("Leaf Churn Rate", f"{triggered_rule['churn_pct']}%"),
                ],
            )
        )
        blocks.append(("paragraph", f"Business Meaning: {triggered_rule['business_interpretation']}"))
        blocks.append(("paragraph", f"Recommended Action: {triggered_rule['retention_strategy']}"))
    else:
        blocks.append(
            (
                "paragraph",
                (
                    "This customer's exact path did not match one of the top extracted "
                    "rules; see the Decision Path above for the model's full reasoning."
                ),
            )
        )

    blocks.extend(
        [
            ("spacer", 0.015),
            ("heading", "6. Retention Recommendations"),
            ("bullets", RETENTION_RECOMMENDATIONS[risk_band]),
            ("spacer", 0.015),
            ("heading", "7. Model Information"),
            ("kv", list(model_summary.items())),
        ]
    )
    return blocks


def generate_pdf_report(
    pipeline: Pipeline,
    customer: dict[str, Any],
    result: dict[str, Any],
    model_summary: dict[str, str],
    generated_at: str,
) -> bytes:
    """Render a multi-page PDF prediction report and return it as raw bytes."""
    blocks = _build_report_blocks(pipeline, customer, result, model_summary)
    pages = _paginate(blocks)
    total_pages = len(pages)

    buffer = io.BytesIO()
    with PdfPages(buffer) as pdf:
        for page_num, page_lines in enumerate(pages, start=1):
            fig = Figure(figsize=PAGE_SIZE_INCHES)
            fig.text(0.5, 0.965, PROJECT_NAME, ha="center", fontsize=13, fontweight="bold")
            fig.text(0.5, 0.945, f"Generated: {generated_at}", ha="center", fontsize=8, color="#555555")
            fig.add_artist(
                Line2D([0.06, 0.94], [0.93, 0.93], transform=fig.transFigure, color="#888888", linewidth=0.6)
            )

            for text, style, y_position in page_lines:
                fig.text(
                    _LEFT_X,
                    y_position,
                    text,
                    fontsize=style["fontsize"],
                    fontweight=style.get("fontweight", "normal"),
                    color=style.get("color", "black"),
                    va="top",
                )

            fig.add_artist(
                Line2D([0.06, 0.94], [0.045, 0.045], transform=fig.transFigure, color="#888888", linewidth=0.6)
            )
            fig.text(
                0.5,
                0.025,
                f"{PROJECT_NAME}  |  Page {page_num} of {total_pages}",
                ha="center",
                fontsize=7,
                color="#777777",
            )
            pdf.savefig(fig)

    buffer.seek(0)
    return buffer.getvalue()


def generate_csv_export(customer: dict[str, Any], result: dict[str, Any], generated_at: str) -> bytes:
    """Build a single-row CSV of the customer input, prediction, risk, and timestamp."""
    row = dict(customer)
    row["Prediction"] = "Churn" if result["prediction"] == "Churn" else "No Churn"
    row["Churn_Risk_Score"] = result["churn_probability"]
    row["Risk_Level"] = result["risk_band"]
    row["Timestamp"] = generated_at
    return pd.DataFrame([row]).to_csv(index=False).encode("utf-8")


def render_export_section(pipeline: Pipeline, customer: dict[str, Any], result: dict[str, Any]) -> None:
    """Feature 1-2: render the PDF report and CSV export download buttons."""
    st.markdown("### 📤 Export This Prediction")
    now = datetime.now().astimezone()
    generated_at = now.strftime("%Y-%m-%d %H:%M:%S %Z")
    file_stamp = now.strftime("%Y%m%d_%H%M%S")
    model_summary = get_model_summary_data(pipeline)

    pdf_col, csv_col = st.columns(2)
    with pdf_col:
        pdf_bytes = generate_pdf_report(pipeline, customer, result, model_summary, generated_at)
        st.download_button(
            "📄 Download Prediction Report",
            data=pdf_bytes,
            file_name=f"churn_prediction_report_{file_stamp}.pdf",
            mime="application/pdf",
            key="download_pdf_report",
        )
    with csv_col:
        csv_bytes = generate_csv_export(customer, result, generated_at)
        st.download_button(
            "📥 Download Prediction CSV",
            data=csv_bytes,
            file_name=f"churn_prediction_{file_stamp}.csv",
            mime="text/csv",
            key="download_csv_export",
        )
