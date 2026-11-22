"""Ganga Warriors - Industry 4.0 machine-failure prioritization analysis.

Run from the repository root:
    python code/run_analysis.py

This pipeline compares a class-weighted logistic regression and a
class-weighted decision tree on the same held-out test set, then creates
inspection-capacity summaries for both. AI4I is synthetic; this is not a
validated real-factory maintenance model.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "ai4i2020.csv"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = ROOT / "figures"
TARGET = "Machine failure"
FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
NUMERIC_FEATURES = [name for name in FEATURES if name != "Type"]
CATEGORICAL_FEATURES = ["Type"]
RANDOM_STATE = 42
VALIDATION_RANDOM_STATE = 43
TEST_SIZE = 0.20
CAPACITY_FRACTIONS = [0.05, 0.10, 0.20, 0.30]
DECISION_TREE_PARAM_GRID = {
    "classifier__max_depth": [2, 3, 4, 5, 6, 8, None],
    "classifier__min_samples_leaf": [5, 10, 20, 40],
}


def load_dataset() -> pd.DataFrame:
    """Load the supplied AI4I CSV and perform basic validation."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Keep data/ai4i2020.csv in the repository."
        )

    data = pd.read_csv(DATA_PATH)
    required = set(FEATURES + [TARGET])
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Unexpected dataset schema; missing columns: {missing}")
    if data[TARGET].isna().any():
        raise ValueError(f"Target column {TARGET!r} contains missing values.")
    if not set(data[TARGET].unique()).issubset({0, 1}):
        raise ValueError("The target must be binary (0 or 1).")
    return data


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Build training-only imputation and encoding for the shared predictors."""
    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(steps=numeric_steps)
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def build_logistic_regression() -> Pipeline:
    """Preprocessing plus class-weighted logistic regression."""
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor(scale_numeric=True)),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2_000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_decision_tree(
    max_depth: int | None = None, min_samples_leaf: int = 10
) -> Pipeline:
    """Preprocessing plus class-weighted decision tree.

    Standardization is omitted because a tree splits on feature order, not
    feature scale. Imputation and one-hot encoding match the logistic pipeline.
    """
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor(scale_numeric=False)),
            (
                "classifier",
                DecisionTreeClassifier(
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def split_training_validation(
    X_train: pd.DataFrame, y_train: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create the fit/validation split used only inside the training data."""
    return train_test_split(
        X_train,
        y_train,
        test_size=0.25,
        random_state=VALIDATION_RANDOM_STATE,
        stratify=y_train,
    )


def choose_f2_threshold(y_validation: pd.Series, scores: np.ndarray) -> float:
    """Choose the threshold that maximises F2 on the validation subset."""
    precision, recall, thresholds = precision_recall_curve(y_validation, scores)
    if len(thresholds) == 0:
        return 0.5

    # precision_recall_curve returns one more precision/recall point than thresholds.
    f2_scores = (5 * precision[:-1] * recall[:-1]) / (
        4 * precision[:-1] + recall[:-1] + 1e-12
    )
    best_index = int(np.nanargmax(f2_scores))
    return float(thresholds[best_index])


def tune_decision_tree(
    X_fit: pd.DataFrame, y_fit: pd.Series
) -> tuple[dict[str, Any], float]:
    """Tune tree depth and leaf size with training-only cross-validation."""
    search = GridSearchCV(
        build_decision_tree(),
        param_grid=DECISION_TREE_PARAM_GRID,
        scoring="average_precision",
        cv=StratifiedKFold(
            n_splits=5, shuffle=True, random_state=RANDOM_STATE
        ),
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_fit, y_fit)
    best_params = {
        "max_depth": search.best_params_["classifier__max_depth"],
        "min_samples_leaf": search.best_params_["classifier__min_samples_leaf"],
    }
    return best_params, float(search.best_score_)


def evaluate_model(
    model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, threshold: float
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Evaluate one fitted model once on the held-out test set."""
    scores = model.predict_proba(X_test)[:, 1]
    predictions = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, scores)),
        "average_precision": float(average_precision_score(y_test, scores)),
        "brier_score": float(brier_score_loss(y_test, scores)),
        "confusion_matrix_labels_tn_fp_fn_tp": [int(tn), int(fp), int(fn), int(tp)],
    }
    return metrics, scores, predictions


def save_plots(
    data: pd.DataFrame,
    y_test: pd.Series,
    logistic_scores: np.ndarray,
    tree_scores: np.ndarray,
) -> None:
    """Regenerate the exploratory and held-out capacity charts."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # Class distribution.
    counts = data[TARGET].value_counts().reindex([0, 1], fill_value=0)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    bars = ax.bar(["No failure", "Failure"], [counts.loc[0], counts.loc[1]])
    ax.set_title("Machine-failure class distribution")
    ax.set_ylabel("Number of observations")
    for bar, value in zip(bars, [counts.loc[0], counts.loc[1]]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 60,
            f"{value:,}",
            ha="center",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "01_class_distribution.png", dpi=180)
    plt.close(fig)

    # Tool wear and torque distributions by outcome.
    for filename, column, label in [
        ("02_tool_wear_by_failure.png", "Tool wear [min]", "Tool wear (minutes)"),
        ("03_torque_by_failure.png", "Torque [Nm]", "Torque (Nm)"),
    ]:
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        values = [
            data.loc[data[TARGET] == 0, column],
            data.loc[data[TARGET] == 1, column],
        ]
        ax.boxplot(values, tick_labels=["No failure", "Failure"], showfliers=False)
        ax.set_title(f"{label} by failure outcome")
        ax.set_ylabel(label)
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / filename, dpi=180)
        plt.close(fig)

    # Failure rate by machine type.
    type_rates = (
        data.groupby("Type", observed=True)[TARGET].mean().reindex(["H", "M", "L"])
    )
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    bars = ax.bar(type_rates.index, type_rates.values)
    ax.set_title("Failure rate by machine type")
    ax.set_xlabel("Machine type")
    ax.set_ylabel("Failure rate")
    ax.set_ylim(0, float(type_rates.max()) * 1.25)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.1%}"))
    for bar, value in zip(bars, type_rates.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.0004,
            f"{value:.2%}",
            ha="center",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "04_failure_rate_by_type.png", dpi=180)
    plt.close(fig)

    # Risk coverage on the held-out test set only.
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Random ranking")
    for label, scores, color in [
        ("Logistic regression", logistic_scores, "#1f77b4"),
        ("Decision tree", tree_scores, "#d62728"),
    ]:
        ranked_labels = np.asarray(y_test)[np.argsort(-scores)]
        review_fraction = np.arange(1, len(ranked_labels) + 1) / len(ranked_labels)
        failure_capture = np.cumsum(ranked_labels) / max(1, ranked_labels.sum())
        ax.plot(review_fraction, failure_capture, color=color, label=label)
    ax.set_title("Held-out failure capture by review capacity")
    ax.set_xlabel("Fraction of test observations reviewed")
    ax.set_ylabel("Fraction of test failures captured")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "05_heldout_coverage_curve.png", dpi=180)
    plt.close(fig)


def capacity_capture(
    y_test: pd.Series, test_scores: np.ndarray, number_reviewed: int
) -> tuple[float, int, int, int, int, int]:
    """Count failures captured at a capacity, handling tied risk scores fairly.

    A tree assigns identical scores to many observations. If the cut-off falls
    inside a tie group, an arbitrary row order can change the count. We return
    the expected count under uniform selection among tied observations, plus
    the minimum and maximum possible counts.
    """
    actual = np.asarray(y_test)
    scores = np.asarray(test_scores)
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_actual = actual[order]

    cutoff = sorted_scores[number_reviewed - 1]
    above = sorted_scores > cutoff
    above_count = int(above.sum())
    above_failures = int(sorted_actual[above].sum())

    tied = sorted_scores == cutoff
    tie_size = int(tied.sum())
    tie_failures = int(sorted_actual[tied].sum())
    tie_slots = number_reviewed - above_count

    expected = above_failures
    if tie_size:
        expected += tie_slots * (tie_failures / tie_size)
    minimum = above_failures + max(0, tie_slots - (tie_size - tie_failures))
    maximum = above_failures + min(tie_slots, tie_failures)
    return expected, int(minimum), int(maximum), tie_size, tie_failures, tie_slots


def build_capacity_scenarios(
    y_test: pd.Series, test_scores: np.ndarray, model_name: str
) -> pd.DataFrame:
    """Measure captured and missed failures at capacity levels for one model."""
    rows: list[dict[str, Any]] = []
    total_failures = int(y_test.sum())
    for fraction in CAPACITY_FRACTIONS:
        number_reviewed = max(1, int(math.ceil(fraction * len(y_test))))
        (
            failures_captured,
            capture_min,
            capture_max,
            tie_size,
            tie_failures,
            tie_slots,
        ) = capacity_capture(y_test, test_scores, number_reviewed)
        false_alarms = number_reviewed - failures_captured
        rows.append(
            {
                "model": model_name,
                "top_fraction_reviewed": fraction,
                "test_observations_reviewed": number_reviewed,
                "failures_captured": failures_captured,
                "capture_min": capture_min,
                "capture_max": capture_max,
                "missed_failures": total_failures - failures_captured,
                "total_test_failures": total_failures,
                "failure_capture_rate": failures_captured / max(1, total_failures),
                "random_expected_capture_rate": fraction,
                "capture_lift_over_random": (
                    (failures_captured / max(1, total_failures)) / fraction
                ),
                "precision_in_review_queue": failures_captured / number_reviewed,
                "false_alarms_in_review_queue": false_alarms,
                "inspections_per_failure_captured": (
                    number_reviewed / failures_captured if failures_captured else None
                ),
                "tie_group_size_at_cutoff": tie_size,
                "tie_failures_at_cutoff": tie_failures,
                "tie_slots_selected": tie_slots,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """Run the complete analysis and write all reproducible outputs."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_dataset()
    X = data[FEATURES].copy()
    y = data[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    X_fit, X_validation, y_fit, y_validation = split_training_validation(
        X_train, y_train
    )

    # Logistic regression: threshold only, using the shared validation split.
    logistic_validation_model = build_logistic_regression().fit(X_fit, y_fit)
    logistic_threshold = choose_f2_threshold(
        y_validation,
        logistic_validation_model.predict_proba(X_validation)[:, 1],
    )

    # Decision tree: hyperparameters and threshold both chosen without test data.
    tree_params, tree_cv_average_precision = tune_decision_tree(X_fit, y_fit)
    tree_validation_model = build_decision_tree(**tree_params).fit(X_fit, y_fit)
    tree_threshold = choose_f2_threshold(
        y_validation,
        tree_validation_model.predict_proba(X_validation)[:, 1],
    )

    logistic_model = build_logistic_regression().fit(X_train, y_train)
    tree_model = build_decision_tree(**tree_params).fit(X_train, y_train)

    logistic_metrics, logistic_scores, logistic_predictions = evaluate_model(
        logistic_model, X_test, y_test, logistic_threshold
    )
    tree_metrics, tree_scores, tree_predictions = evaluate_model(
        tree_model, X_test, y_test, tree_threshold
    )

    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    baseline_predictions = baseline.predict(X_test)
    baseline_scores = baseline.predict_proba(X_test)[:, 1]
    baseline_metrics = {
        "accuracy": float(accuracy_score(y_test, baseline_predictions)),
        "precision": float(
            precision_score(y_test, baseline_predictions, zero_division=0)
        ),
        "recall": float(recall_score(y_test, baseline_predictions, zero_division=0)),
        "f1": float(f1_score(y_test, baseline_predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, baseline_scores)),
        "average_precision": float(
            average_precision_score(y_test, baseline_scores)
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    # Stability check on training rows only; the test set is never used here.
    logistic_cv_scores = cross_val_score(
        build_logistic_regression(),
        X_train,
        y_train,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
    )
    tree_cv_scores = cross_val_score(
        build_decision_tree(**tree_params),
        X_train,
        y_train,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
    )

    metrics = {
        "dataset_rows": int(len(data)),
        "dataset_columns": int(data.shape[1]),
        "failure_count": int(y.sum()),
        "nonfailure_count": int((y == 0).sum()),
        "failure_rate_pct": float(y.mean() * 100),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "random_state": RANDOM_STATE,
        "threshold_selection": "F2-maximizing threshold selected on a validation subset drawn only from training data",
        "threshold_selected_on_validation_for_f2": float(logistic_threshold),
        "decision_tree_threshold_selected_on_validation_for_f2": float(
            tree_threshold
        ),
        "decision_tree_tuning": {
            "method": "GridSearchCV with 5-fold stratified cross-validation on the 6,000-row fit subset; average precision scoring",
            "param_grid": {
                "max_depth": DECISION_TREE_PARAM_GRID["classifier__max_depth"],
                "min_samples_leaf": DECISION_TREE_PARAM_GRID[
                    "classifier__min_samples_leaf"
                ],
            },
            "best_params": tree_params,
            "best_cv_average_precision": tree_cv_average_precision,
        },
        "logistic_regression_balanced": logistic_metrics,
        "decision_tree_balanced": tree_metrics,
        "dummy_most_frequent": baseline_metrics,
        "five_fold_cv_roc_auc_mean": float(logistic_cv_scores.mean()),
        "five_fold_cv_roc_auc_std": float(logistic_cv_scores.std()),
        "decision_tree_five_fold_cv_roc_auc_mean": float(tree_cv_scores.mean()),
        "decision_tree_five_fold_cv_roc_auc_std": float(tree_cv_scores.std()),
        "cv_note": "5-fold stratified CV on the 8,000 training rows only; the test rows are not used for tuning, threshold selection, or CV reporting.",
        "capacity_tie_handling": "When a capacity cut-off falls inside a group of tied risk scores, failures_captured is the expected count under uniform selection among tied observations; capture_min and capture_max bound the possible counts.",
        "features_used": FEATURES,
        "excluded_from_predictors": [
            "UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"
        ],
        "dataset_limitation": "Synthetic benchmark; not validated real-factory performance.",
        "score_limitation": "Class-weighted scores are used for ranking and are not claimed to be calibrated real-world probabilities.",
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    comparison_rows = [
        {"model": "Majority-class baseline", **baseline_metrics},
        {
            "model": "Class-weighted logistic regression",
            **{
                key: value
                for key, value in logistic_metrics.items()
                if key
                in [
                    "accuracy",
                    "precision",
                    "recall",
                    "f1",
                    "roc_auc",
                    "average_precision",
                    "brier_score",
                ]
            },
        },
        {
            "model": "Class-weighted decision tree",
            **{
                key: value
                for key, value in tree_metrics.items()
                if key
                in [
                    "accuracy",
                    "precision",
                    "recall",
                    "f1",
                    "roc_auc",
                    "average_precision",
                    "brier_score",
                ]
            },
        },
    ]
    pd.DataFrame(comparison_rows).to_csv(
        OUTPUT_DIR / "model_metrics.csv", index=False
    )

    pd.DataFrame(
        {
            "original_row_index": X_test.index,
            "actual_machine_failure": y_test.to_numpy(),
            "logistic_regression_risk_score": logistic_scores,
            "logistic_regression_predicted_failure_at_validation_threshold": logistic_predictions,
            "decision_tree_risk_score": tree_scores,
            "decision_tree_predicted_failure_at_validation_threshold": tree_predictions,
        }
    ).sort_values("logistic_regression_risk_score", ascending=False).to_csv(
        OUTPUT_DIR / "heldout_predictions.csv", index=False
    )

    scenarios = pd.concat(
        [
            build_capacity_scenarios(
                y_test, logistic_scores, "Class-weighted logistic regression"
            ),
            build_capacity_scenarios(
                y_test, tree_scores, "Class-weighted decision tree"
            ),
        ],
        ignore_index=True,
    )
    scenarios.to_csv(
        OUTPUT_DIR / "heldout_maintenance_priority_scenarios.csv", index=False
    )

    # Save the training-split pipelines for the optional single-row viva demo.
    joblib.dump(logistic_model, OUTPUT_DIR / "logistic_regression_model.joblib")
    joblib.dump(tree_model, OUTPUT_DIR / "decision_tree_model.joblib")

    # Export coefficients from the transformed feature space. These are associations, not causes.
    transformed_names = logistic_model.named_steps["preprocess"].get_feature_names_out()
    coefficients = logistic_model.named_steps["classifier"].coef_[0]
    pd.DataFrame(
        {
            "transformed_feature": transformed_names,
            "coefficient": coefficients,
            "odds_ratio_per_transformed_unit": np.exp(np.clip(coefficients, -20, 20)),
        }
    ).sort_values("coefficient", ascending=False).to_csv(
        OUTPUT_DIR / "model_coefficients.csv", index=False
    )

    # Export impurity-based tree importances. These are descriptive, not causal.
    tree_transformed_names = tree_model.named_steps[
        "preprocess"
    ].get_feature_names_out()
    pd.DataFrame(
        {
            "transformed_feature": tree_transformed_names,
            "importance": tree_model.named_steps["classifier"].feature_importances_,
        }
    ).sort_values("importance", ascending=False).to_csv(
        OUTPUT_DIR / "decision_tree_feature_importance.csv", index=False
    )

    for filename, metric in [
        ("confusion_matrix.csv", logistic_metrics),
        ("decision_tree_confusion_matrix.csv", tree_metrics),
    ]:
        tn, fp, fn, tp = metric["confusion_matrix_labels_tn_fp_fn_tp"]
        pd.DataFrame(
            {
                "actual": ["No failure", "No failure", "Failure", "Failure"],
                "predicted": ["No failure", "Failure", "No failure", "Failure"],
                "count": [tn, fp, fn, tp],
            }
        ).to_csv(OUTPUT_DIR / filename, index=False)

    save_plots(data, y_test, logistic_scores, tree_scores)

    print("Analysis completed successfully.")
    print(json.dumps(metrics, indent=2))
    print("\nHeld-out inspection-capacity scenarios:")
    print(scenarios.to_string(index=False))
    print(f"\nOutputs: {OUTPUT_DIR}")
    print(f"Figures: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
