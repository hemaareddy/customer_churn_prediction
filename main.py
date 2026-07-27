"""End-to-end orchestration script for the Customer Churn Prediction project.

Running this script reproduces every deliverable in the project spec: cleaned
data, EDA plots, a baseline tree, a tuned + cost-complexity-pruned final tree,
an optional RandomForest benchmark, evaluation reports, tree/feature-importance
visuals, extracted business rules, a false-negative analysis, and sample
predictions on unseen input. All estimators use random_state=42.

Usage:
    python main.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import evaluate, predict, train
from src.data_preprocessing import run_preprocessing
from src.eda import compute_churn_rate, generate_all_eda_plots
from src.utils import (
    BASELINE_MODEL_PATH,
    CLEANED_DATA_PATH,
    FINAL_MODEL_PATH,
    IMAGES_DIR,
    METRICS_REPORT_PATH,
    RANDOM_FOREST_MODEL_PATH,
    RAW_DATA_PATH,
    REPORTS_DIR,
    RULES_REPORT_PATH,
    ensure_directories,
    save_dataframe,
    save_json,
    save_model,
)

SAMPLE_UNSEEN_CUSTOMERS: list[dict[str, Any]] = [
    {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.5,
        "TotalCharges": 171.0,
    },
    {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 60,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "MonthlyCharges": 55.0,
        "TotalCharges": 3300.0,
    },
]


def print_section(title: str) -> None:
    """Print a formatted section header to the console for readable script output."""
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def run_full_pipeline() -> None:
    """Execute every project step from raw data loading through final reporting."""
    ensure_directories()

    print_section("Step 1-3: Load, clean, and preprocess the dataset")
    x_train, x_test, y_train, y_test, cleaned_df = run_preprocessing(RAW_DATA_PATH)
    save_dataframe(cleaned_df, CLEANED_DATA_PATH)
    print(f"Cleaned dataset saved to {CLEANED_DATA_PATH} (shape={cleaned_df.shape})")

    print_section("Step 4: Analyse churn rate and generate EDA visualizations")
    churn_rate = compute_churn_rate(cleaned_df)
    print(f"Overall churn rate: {churn_rate:.2%}")
    eda_paths = generate_all_eda_plots(cleaned_df)
    for path in eda_paths:
        print(f"  saved {path}")

    print_section("Step 5: Stratified train/test split")
    print(f"Train shape: {x_train.shape}, Test shape: {x_test.shape}")

    print_section("Step 6: Train unrestricted baseline tree")
    baseline_pipeline = train.train_baseline_tree(x_train, y_train)
    baseline_complexity = train.count_tree_complexity(baseline_pipeline)
    print(f"Baseline tree complexity: {baseline_complexity}")

    print_section("Step 7: Tune hyperparameters with GridSearchCV (scoring=recall)")
    grid_search = train.tune_hyperparameters(x_train, y_train)
    print(f"Best CV recall: {grid_search.best_score_:.4f}")
    print(f"Best params: {grid_search.best_params_}")
    tuned_pipeline = grid_search.best_estimator_

    print_section("Step 8: Apply cost-complexity pruning to the tuned tree")
    best_alpha = train.select_best_ccp_alpha(tuned_pipeline, x_train, y_train)
    print(f"Selected ccp_alpha: {best_alpha:.6f}")
    final_pipeline = train.fit_pruned_tree(tuned_pipeline, best_alpha, x_train, y_train)
    final_complexity = train.count_tree_complexity(final_pipeline)
    print(f"Final pruned tree complexity: {final_complexity}")

    print_section("Optional extension: RandomForestClassifier benchmark")
    forest_pipeline = train.train_random_forest(x_train, y_train)

    print_section("Step 9: Evaluate baseline vs final model on the held-out test set")
    baseline_metrics = evaluate.compute_metrics(baseline_pipeline, x_test, y_test)
    final_metrics = evaluate.compute_metrics(final_pipeline, x_test, y_test)
    forest_metrics = evaluate.compute_metrics(forest_pipeline, x_test, y_test)

    comparison_table = evaluate.build_comparison_table(
        {
            "baseline_tree": baseline_metrics,
            "final_pruned_tree": final_metrics,
            "random_forest_optional": forest_metrics,
        }
    )
    print(comparison_table)

    report_payload = {
        "churn_rate": churn_rate,
        "baseline_tree_metrics": baseline_metrics,
        "baseline_tree_complexity": baseline_complexity,
        "final_pruned_tree_metrics": final_metrics,
        "final_pruned_tree_complexity": final_complexity,
        "random_forest_metrics": forest_metrics,
        "best_grid_search_params": grid_search.best_params_,
        "selected_ccp_alpha": best_alpha,
    }
    save_json(report_payload, METRICS_REPORT_PATH)
    save_dataframe(comparison_table.reset_index(names="model"), REPORTS_DIR / "metrics_comparison.csv")
    print(f"Metrics report saved to {METRICS_REPORT_PATH}")

    evaluate.plot_confusion_matrix_for_model(
        baseline_pipeline,
        x_test,
        y_test,
        "Confusion Matrix — Baseline Tree",
        IMAGES_DIR / "07_confusion_matrix_baseline.png",
    )
    evaluate.plot_confusion_matrix_for_model(
        final_pipeline,
        x_test,
        y_test,
        "Confusion Matrix — Final Pruned Tree",
        IMAGES_DIR / "08_confusion_matrix_final.png",
    )

    print_section("Step 10: Visualise the pruned tree and feature importance")
    feature_names = train.get_transformed_feature_names(final_pipeline)
    evaluate.plot_decision_tree_diagram(
        final_pipeline, feature_names, IMAGES_DIR / "09_pruned_decision_tree.png"
    )
    evaluate.plot_feature_importance(
        final_pipeline, feature_names, IMAGES_DIR / "10_feature_importance.png"
    )

    print_section("Step 11: Extract at least five human-readable business rules")
    rules = evaluate.extract_business_rules(final_pipeline, feature_names)
    rules_markdown = evaluate.format_rules_as_markdown(rules)
    RULES_REPORT_PATH.write_text(rules_markdown, encoding="utf-8")
    print(f"Extracted {len(rules)} rules -> saved to {RULES_REPORT_PATH}")

    print_section("Step 12: Analyse false negatives")
    false_negatives = evaluate.analyse_false_negatives(final_pipeline, x_test, y_test)
    false_negative_summary = evaluate.summarise_false_negatives(false_negatives, x_test)
    print(false_negative_summary)
    save_json(false_negative_summary, REPORTS_DIR / "false_negative_summary.json")
    save_dataframe(false_negatives, REPORTS_DIR / "false_negatives.csv")

    print_section("Step 13: Sample predictions on unseen input")
    save_model(final_pipeline, FINAL_MODEL_PATH)
    save_model(baseline_pipeline, BASELINE_MODEL_PATH)
    save_model(forest_pipeline, RANDOM_FOREST_MODEL_PATH)

    sample_results = []
    for customer in SAMPLE_UNSEEN_CUSTOMERS:
        result = predict.predict_single_customer(final_pipeline, customer)
        sample_results.append(result)
        print(result)
    save_json({"sample_predictions": sample_results}, REPORTS_DIR / "sample_predictions.json")

    print_section("Step 14: Retention recommendations")
    print("See reports/extracted_rules.md for rule-to-action retention recommendations.")

    print_section("Pipeline complete")
    print(f"Final model saved to {FINAL_MODEL_PATH}")


if __name__ == "__main__":
    run_full_pipeline()
