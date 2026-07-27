"""Exploratory data analysis visualizations for the churn dataset (Step 4)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.utils import IMAGES_DIR, NUMERIC_FEATURES, TARGET_COLUMN

sns.set_theme(style="whitegrid")
FIGURE_DPI = 300


def compute_churn_rate(df: pd.DataFrame) -> float:
    """Compute the proportion of customers whose Churn value is 1 (Yes)."""
    return float(df[TARGET_COLUMN].mean())


def plot_class_distribution(df: pd.DataFrame, output_dir: Path = IMAGES_DIR) -> Path:
    """Plot and save a bar chart of the churn vs non-churn class distribution."""
    fig, ax = plt.subplots(figsize=(6, 5))
    counts = df[TARGET_COLUMN].map({0: "No", 1: "Yes"}).value_counts()
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, ax=ax, legend=False)
    ax.set_title("Customer Churn Class Distribution")
    ax.set_xlabel("Churn")
    ax.set_ylabel("Number of Customers")
    for index, value in enumerate(counts.values):
        ax.text(index, value + 20, str(value), ha="center", fontweight="bold")
    fig.tight_layout()
    output_path = output_dir / "01_class_distribution.png"
    fig.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(fig)
    return output_path


def plot_contract_vs_churn(df: pd.DataFrame, output_dir: Path = IMAGES_DIR) -> Path:
    """Plot and save a grouped bar chart of churn rate by contract type."""
    fig, ax = plt.subplots(figsize=(7, 5))
    plot_df = df.copy()
    plot_df[TARGET_COLUMN] = plot_df[TARGET_COLUMN].map({0: "No", 1: "Yes"})
    sns.countplot(data=plot_df, x="Contract", hue=TARGET_COLUMN, ax=ax)
    ax.set_title("Churn Count by Contract Type")
    ax.set_xlabel("Contract Type")
    ax.set_ylabel("Number of Customers")
    ax.legend(title="Churn")
    fig.tight_layout()
    output_path = output_dir / "02_contract_vs_churn.png"
    fig.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(fig)
    return output_path


def plot_monthly_charges_distribution(
    df: pd.DataFrame, output_dir: Path = IMAGES_DIR
) -> Path:
    """Plot and save an overlaid histogram of monthly charges split by churn status."""
    fig, ax = plt.subplots(figsize=(7, 5))
    plot_df = df.copy()
    plot_df[TARGET_COLUMN] = plot_df[TARGET_COLUMN].map({0: "No", 1: "Yes"})
    sns.histplot(
        data=plot_df,
        x="MonthlyCharges",
        hue=TARGET_COLUMN,
        kde=True,
        element="step",
        ax=ax,
    )
    ax.set_title("Monthly Charges Distribution by Churn Status")
    ax.set_xlabel("Monthly Charges ($)")
    ax.set_ylabel("Number of Customers")
    fig.tight_layout()
    output_path = output_dir / "03_monthly_charges_distribution.png"
    fig.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(fig)
    return output_path


def plot_tenure_vs_churn(df: pd.DataFrame, output_dir: Path = IMAGES_DIR) -> Path:
    """Plot and save a boxplot of customer tenure grouped by churn status."""
    fig, ax = plt.subplots(figsize=(6, 5))
    plot_df = df.copy()
    plot_df[TARGET_COLUMN] = plot_df[TARGET_COLUMN].map({0: "No", 1: "Yes"})
    sns.boxplot(data=plot_df, x=TARGET_COLUMN, y="tenure", hue=TARGET_COLUMN, ax=ax, legend=False)
    ax.set_title("Customer Tenure by Churn Status")
    ax.set_xlabel("Churn")
    ax.set_ylabel("Tenure (months)")
    fig.tight_layout()
    output_path = output_dir / "04_tenure_vs_churn.png"
    fig.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(fig)
    return output_path


def plot_correlation_heatmap(df: pd.DataFrame, output_dir: Path = IMAGES_DIR) -> Path:
    """Plot and save a correlation heatmap for the numeric features and the target."""
    fig, ax = plt.subplots(figsize=(6, 5))
    corr_columns = NUMERIC_FEATURES + [TARGET_COLUMN]
    correlation = df[corr_columns].corr()
    sns.heatmap(correlation, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Heatmap: Numeric Features vs Churn")
    fig.tight_layout()
    output_path = output_dir / "05_correlation_heatmap.png"
    fig.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(fig)
    return output_path


def plot_payment_method_vs_churn(
    df: pd.DataFrame, output_dir: Path = IMAGES_DIR
) -> Path:
    """Plot and save a grouped bar chart of churn count by payment method."""
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_df = df.copy()
    plot_df[TARGET_COLUMN] = plot_df[TARGET_COLUMN].map({0: "No", 1: "Yes"})
    sns.countplot(data=plot_df, x="PaymentMethod", hue=TARGET_COLUMN, ax=ax)
    ax.set_title("Churn Count by Payment Method")
    ax.set_xlabel("Payment Method")
    ax.set_ylabel("Number of Customers")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(title="Churn")
    fig.tight_layout()
    output_path = output_dir / "06_payment_method_vs_churn.png"
    fig.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(fig)
    return output_path


def generate_all_eda_plots(df: pd.DataFrame, output_dir: Path = IMAGES_DIR) -> list[Path]:
    """Generate and save every EDA visualization, returning their output paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_class_distribution(df, output_dir),
        plot_contract_vs_churn(df, output_dir),
        plot_monthly_charges_distribution(df, output_dir),
        plot_tenure_vs_churn(df, output_dir),
        plot_correlation_heatmap(df, output_dir),
        plot_payment_method_vs_churn(df, output_dir),
    ]
