"""Model training: baseline tree, grid-search tuning, and cost-complexity pruning."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.data_preprocessing import build_preprocessing_transformer
from src.utils import RANDOM_STATE

PARAM_GRID: dict[str, list[Any]] = {
    "classifier__max_depth": [3, 4, 5, 6, 7, 8, 10, None],
    "classifier__min_samples_split": [2, 5, 10, 20],
    "classifier__min_samples_leaf": [1, 5, 10, 15],
    "classifier__criterion": ["gini", "entropy"],
}

MIN_PRUNED_TREE_LEAVES = 8


def build_pipeline(classifier: Any) -> Pipeline:
    """Assemble a Pipeline that chains the ColumnTransformer with a classifier."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessing_transformer()),
            ("classifier", classifier),
        ]
    )


def train_baseline_tree(x_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Fit an unrestricted DecisionTreeClassifier baseline with balanced class weights."""
    baseline_classifier = DecisionTreeClassifier(
        class_weight="balanced", random_state=RANDOM_STATE
    )
    pipeline = build_pipeline(baseline_classifier)
    pipeline.fit(x_train, y_train)
    return pipeline


def tune_hyperparameters(
    x_train: pd.DataFrame, y_train: pd.Series
) -> GridSearchCV:
    """Grid-search tree hyperparameters using cross-validated recall as the objective."""
    base_classifier = DecisionTreeClassifier(
        class_weight="balanced", random_state=RANDOM_STATE
    )
    pipeline = build_pipeline(base_classifier)
    cross_validator = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_STATE
    )
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=PARAM_GRID,
        scoring="recall",
        cv=cross_validator,
        n_jobs=-1,
        refit=True,
    )
    grid_search.fit(x_train, y_train)
    return grid_search


def _transform_training_data(
    tuned_pipeline: Pipeline, x_train: pd.DataFrame
) -> np.ndarray:
    """Apply a fitted pipeline's preprocessor step to raw training features."""
    preprocessor = tuned_pipeline.named_steps["preprocessor"]
    return preprocessor.transform(x_train)


def _count_leaves(fitted_tree: DecisionTreeClassifier) -> int:
    """Count the leaf nodes of a fitted DecisionTreeClassifier."""
    children_left = fitted_tree.tree_.children_left
    return int(np.sum(children_left == -1))


def select_best_ccp_alpha(
    tuned_pipeline: Pipeline,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    min_leaves: int = MIN_PRUNED_TREE_LEAVES,
) -> float:
    """Cross-validate the tuned tree's ccp_alpha path and return the best-recall alpha.

    The project brief asks pruning to "trade simplicity against churn recall"
    rather than chase recall in isolation — a maximally pruned single-leaf tree
    trivially reaches recall=1.0 by predicting churn for everyone, which is
    useless. So candidates are first filtered to alphas whose resulting tree
    keeps at least `min_leaves` leaves (enough structure to support the >= 5
    required business rules); the best mean CV recall is then selected among
    that filtered set, with ties broken toward the larger (simpler) alpha.
    """
    best_tree = tuned_pipeline.named_steps["classifier"]
    x_train_transformed = _transform_training_data(tuned_pipeline, x_train)

    path_tree = clone(best_tree)
    path_tree.set_params(ccp_alpha=0.0)
    path_tree.fit(x_train_transformed, y_train)
    pruning_path = path_tree.cost_complexity_pruning_path(x_train_transformed, y_train)
    candidate_alphas = np.unique(pruning_path.ccp_alphas)
    candidate_alphas = candidate_alphas[candidate_alphas >= 0]

    leaf_counts = []
    for alpha in candidate_alphas:
        structural_tree = clone(best_tree)
        structural_tree.set_params(ccp_alpha=float(alpha))
        structural_tree.fit(x_train_transformed, y_train)
        leaf_counts.append(_count_leaves(structural_tree))
    leaf_counts_array = np.array(leaf_counts)

    eligible_mask = leaf_counts_array >= min_leaves
    if not eligible_mask.any():
        eligible_mask = leaf_counts_array == leaf_counts_array.max()
    eligible_alphas = candidate_alphas[eligible_mask]

    cross_validator = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_STATE
    )
    mean_recalls = []
    for alpha in eligible_alphas:
        candidate_tree = clone(best_tree)
        candidate_tree.set_params(ccp_alpha=float(alpha))
        scores = cross_val_score(
            candidate_tree,
            x_train_transformed,
            y_train,
            cv=cross_validator,
            scoring="recall",
            n_jobs=-1,
        )
        mean_recalls.append(scores.mean())

    mean_recalls_array = np.array(mean_recalls)
    best_recall = mean_recalls_array.max()
    tolerance = 1e-9
    best_indices = np.where(mean_recalls_array >= best_recall - tolerance)[0]
    best_index = best_indices[-1]
    return float(eligible_alphas[best_index])


def fit_pruned_tree(
    tuned_pipeline: Pipeline,
    best_alpha: float,
    x_train: pd.DataFrame,
    y_train: pd.Series,
) -> Pipeline:
    """Refit a fresh pipeline using the tuned tree's hyperparameters plus ccp_alpha."""
    tuned_tree = tuned_pipeline.named_steps["classifier"]
    pruned_classifier = clone(tuned_tree)
    pruned_classifier.set_params(ccp_alpha=best_alpha)
    pruned_pipeline = build_pipeline(pruned_classifier)
    pruned_pipeline.fit(x_train, y_train)
    return pruned_pipeline


def train_random_forest(x_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Fit a RandomForestClassifier benchmark pipeline for the optional extension."""
    forest_classifier = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    pipeline = build_pipeline(forest_classifier)
    pipeline.fit(x_train, y_train)
    return pipeline


def get_transformed_feature_names(pipeline: Pipeline) -> list[str]:
    """Retrieve the output feature names produced by a fitted pipeline's preprocessor."""
    preprocessor = pipeline.named_steps["preprocessor"]
    return list(preprocessor.get_feature_names_out())


def count_tree_complexity(pipeline: Pipeline) -> dict[str, int]:
    """Report the node count and max depth of the DecisionTreeClassifier in a pipeline."""
    tree_model = pipeline.named_steps["classifier"]
    return {
        "node_count": int(tree_model.tree_.node_count),
        "leaf_count": _count_leaves(tree_model),
        "max_depth": int(tree_model.get_depth()),
    }
