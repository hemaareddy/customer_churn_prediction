"""Shared visual design system for the Streamlit app (presentation only).

This module injects one CSS stylesheet and provides two small HTML-based
components (a page header and a KPI stat-card row). It changes *only* how
things look — no model, pipeline, session-state, or business-logic code
lives here or is touched by it.

The CSS selectors below target Streamlit's actual internal `data-testid`
attributes, confirmed by inspecting the installed `streamlit` package's
compiled frontend bundle and Python source directly (not guessed), so they
degrade gracefully rather than silently no-op if a future Streamlit upgrade
renames an internal test id: every rule is additive/cosmetic, so in the
worst case a selector simply stops matching and the page falls back to
Streamlit's own default look for that element.
"""

from __future__ import annotations

import streamlit as st

# Reuse the exact risk-band colors already used elsewhere in the app
# (explainability.py, dashboard.py) so KPI cards, badges, and charts agree.
RISK_BAND_COLORS: dict[str, str] = {
    "Low": "#2e7d32",
    "Medium": "#f9a825",
    "High": "#c62828",
}

_THEME_CSS = """
<style>
:root {
    --app-bg: #f7f8fa;
    --card-bg: #ffffff;
    --card-border: #e5e7eb;
    --card-shadow: 0 1px 2px rgba(16,24,40,0.04), 0 1px 3px rgba(16,24,40,0.08);
    --radius-sm: 8px;
    --radius-md: 10px;
    --radius-lg: 14px;
    --text-primary: #101828;
    --text-secondary: #667085;
    --accent: #4f46e5;
    --accent-hover: #4338ca;
    --accent-tint: #eef2ff;
}

/* ---------- Base canvas & typography ---------- */
[data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background-color: var(--app-bg);
}
html, body, [class*="css"] {
    font-family: -apple-system, "Segoe UI", Inter, Roboto, Helvetica, Arial, sans-serif;
}
[data-testid="stMainBlockContainer"] {
    max-width: 1440px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}
h1, h2, h3 { color: var(--text-primary); letter-spacing: -0.01em; }
[data-testid="stCaptionContainer"], .stCaption { color: var(--text-secondary) !important; }

/* ---------- Page header component (theme.render_page_header) ---------- */
.app-page-header { margin-bottom: 1.4rem; }
.app-page-eyebrow {
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--accent);
    margin-bottom: 0.25rem;
}
.app-page-title {
    font-size: 1.9rem;
    font-weight: 700;
    color: var(--text-primary);
    margin: 0 0 0.2rem 0;
    line-height: 1.25;
}
.app-page-subtitle {
    font-size: 0.98rem;
    color: var(--text-secondary);
    margin: 0;
}

/* ---------- KPI stat cards (theme.render_kpi_row) ---------- */
.app-kpi-card {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-left: 4px solid var(--accent);
    border-radius: var(--radius-md);
    box-shadow: var(--card-shadow);
    padding: 1.05rem 1.2rem;
    min-height: 104px;
}
.app-kpi-icon { font-size: 1.25rem; margin-bottom: 0.3rem; }
.app-kpi-label {
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-secondary);
    margin-bottom: 0.3rem;
}
.app-kpi-value {
    font-size: 1.55rem;
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.2;
    word-break: break-word;
}

/* ---------- Native st.metric, restyled as a compact card ---------- */
[data-testid="stMetric"] {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: var(--radius-md);
    box-shadow: var(--card-shadow);
    padding: 0.85rem 1.1rem;
}
[data-testid="stMetricLabel"] {
    color: var(--text-secondary);
    font-weight: 600;
    text-transform: uppercase;
    font-size: 0.72rem;
    letter-spacing: 0.05em;
}
[data-testid="stMetricValue"] { color: var(--text-primary); font-weight: 700; }

/* ---------- Expanders styled as cards ---------- */
[data-testid="stExpander"] {
    border: 1px solid var(--card-border);
    border-radius: var(--radius-md);
    box-shadow: var(--card-shadow);
    background: var(--card-bg);
    margin-bottom: 0.85rem;
}
[data-testid="stExpander"] summary { font-weight: 600; color: var(--text-primary); }

/* ---------- Buttons ---------- */
[data-testid^="stBaseButton-"], [data-testid="stDownloadButton"] {
    border-radius: var(--radius-sm);
    font-weight: 600;
}
[data-testid="stBaseButton-primary"] {
    background-color: var(--accent);
    border-color: var(--accent);
}
[data-testid="stBaseButton-primary"]:hover {
    background-color: var(--accent-hover);
    border-color: var(--accent-hover);
}

/* ---------- Sidebar shell ---------- */
[data-testid="stSidebar"] {
    background: var(--card-bg);
    border-right: 1px solid var(--card-border);
}
[data-testid="stSidebar"] h1 {
    font-size: 1.1rem;
    font-weight: 700;
    padding-bottom: 0.4rem;
}

/* ---------- Sidebar navigation (st.sidebar.radio reskinned as a nav list) ---------- */
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] { gap: 1px; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] {
    border-radius: var(--radius-sm);
    padding: 0.15rem 0.5rem;
}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {
    background-color: var(--app-bg);
}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked) {
    background-color: var(--accent-tint);
}
[data-testid="stSidebar"] [data-testid="stRadioOption"] * {
    font-weight: 500;
    color: var(--text-primary);
}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked) * {
    color: var(--accent);
    font-weight: 700;
}

/* ---------- Predict button pinned to the bottom of the sidebar ---------- */
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stBaseButton-primary"]) {
    position: sticky;
    bottom: 0;
    background: var(--card-bg);
    padding-top: 0.6rem;
    padding-bottom: 0.6rem;
    z-index: 999;
}

/* ---------- Responsive: narrower laptop widths ---------- */
@media (max-width: 1200px) {
    .app-kpi-value { font-size: 1.3rem; }
    .app-page-title { font-size: 1.6rem; }
}

/* ---------- Dark-mode safety net (app is designed primarily for light theme) ---------- */
@media (prefers-color-scheme: dark) {
    :root {
        --app-bg: #0e1117;
        --card-bg: #171a21;
        --card-border: #2a2e37;
        --text-primary: #f2f3f5;
        --text-secondary: #9aa1ac;
        --accent-tint: #232a4d;
    }
}
</style>
"""


def inject_theme() -> None:
    """Inject the shared design-system stylesheet. Call once, near the top of `main()`."""
    st.markdown(_THEME_CSS, unsafe_allow_html=True)


def render_page_header(title: str, subtitle: str = "", eyebrow: str = "") -> None:
    """Render a consistent page title block (eyebrow label, title, subtitle)."""
    eyebrow_html = f'<div class="app-page-eyebrow">{eyebrow}</div>' if eyebrow else ""
    subtitle_html = f'<p class="app-page-subtitle">{subtitle}</p>' if subtitle else ""
    st.markdown(
        f"""
        <div class="app-page-header">
            {eyebrow_html}
            <h1 class="app-page-title">{title}</h1>
            {subtitle_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(cards: list[dict[str, str]]) -> None:
    """Render a responsive row of premium KPI stat cards.

    Each card dict supports keys: "label" (required), "value" (required),
    "icon" (optional emoji/text), and "accent" (optional CSS color for the
    card's left border, defaults to the theme accent color).
    """
    columns = st.columns(len(cards))
    for column, card in zip(columns, cards, strict=True):
        accent = card.get("accent", "var(--accent)")
        icon_html = f'<div class="app-kpi-icon">{card["icon"]}</div>' if card.get("icon") else ""
        with column:
            st.markdown(
                f"""
                <div class="app-kpi-card" style="border-left-color:{accent};">
                    {icon_html}
                    <div class="app-kpi-label">{card["label"]}</div>
                    <div class="app-kpi-value">{card["value"]}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
