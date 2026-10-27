"""Ganga Warriors - Industry 4.0 machine-failure prioritization analysis.

Run from the repository root:
    python code/run_analysis.py

This pipeline evaluates an interpretable classifier on a held-out test set and
creates inspection-capacity summaries. AI4I is synthetic; this is not a validated
real-factory maintenance model.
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
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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
TEST_SIZE = 0.20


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


def build_model() -> Pipeline:
    """Build a preprocessing + class-weighted logistic-regression pipeline."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocessing),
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


def choose_threshold_from_validation(
    X_train: pd.DataFrame, y_train: pd.Series
) -> float:
    """Select an F2 threshold using only a validation subset of training data."""
    X_fit, X_validation, y_fit, y_validation = train_test_split(
        X_train,
        y_train,
        test_size=0.25,
        random_state=43,
        stratify=y_train,
    )
    validation_model = build_model()
    validation_model.fit(X_fit, y_fit)
    validation_scores = validation_model.predict_proba(X_validation)[:, 1]

    precision, recall, thresholds = precision_recall_curve(
        y_validation, validation_scores
    )
    if len(thresholds) == 0:
        return 0.5

    # precision_recall_curve returns one more precision/recall point than thresholds.
    f2_scores = (5 * precision[:-1] * recall[:-1]) / (
        4 * precision[:-1] + recall[:-1] + 1e-12
    )
    best_index = int(np.nanargmax(f2_scores))
    return float(thresholds[best_index])


def save_plots(data: pd.DataFrame, y_test: pd.Series, test_scores: np.ndarray) -> None:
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
    ranked_labels = np.asarray(y_test)[np.argsort(-test_scores)]
    review_fraction = np.arange(1, len(ranked_labels) + 1) / len(ranked_labels)
    failure_capture = np.cumsum(ranked_labels) / max(1, ranked_labels.sum())
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot([0, 1], [0, 1], "--", label="Random ranking")
    ax.plot(review_fraction, failure_capture, label="Model-ranked holdout")
    ax.set_title("Held-out failure capture by review capacity")
    ax.set_xlabel("Fraction of test observations reviewed")
    ax.set_ylabel("Fraction of test failures captured")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "05_heldout_coverage_curve.png", dpi=180)
    plt.close(fig)


def build_capacity_scenarios(
    y_test: pd.Series, test_scores: np.ndarray
) -> pd.DataFrame:
    """Measure captured failures at capacity levels using held-out scores."""
    ranked = pd.DataFrame(
        {"actual_failure": y_test.to_numpy(), "risk_score": test_scores}
    ).sort_values("risk_score", ascending=False).reset_index(drop=True)

    rows: list[dict[str, Any]] = []
    total_failures = int(y_test.sum())
    for fraction in [0.05, 0.10, 0.20, 0.30]:
        number_reviewed = max(1, int(math.ceil(fraction * len(ranked))))
        selected = ranked.iloc[:number_reviewed]
        failures_captured = int(selected["actual_failure"].sum())
        rows.append(
            {
                "top_fraction_reviewed": fraction,
                "test_observations_reviewed": number_reviewed,
                "failures_captured": failures_captured,
                "total_test_failures": total_failures,
                "failure_capture_rate": failures_captured / max(1, total_failures),
                "precision_in_review_queue": float(selected["actual_failure"].mean()),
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
    threshold = choose_threshold_from_validation(X_train, y_train)

    model = build_model()
    model.fit(X_train, y_train)
    test_scores = model.predict_proba(X_test)[:, 1]
    test_predictions = (test_scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_test, test_predictions, labels=[0, 1]
    ).ravel()

    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    baseline_predictions = baseline.predict(X_test)
    baseline_scores = baseline.predict_proba(X_test)[:, 1]

    cv_scores = cross_val_score(
        build_model(),
        X,
        y,
        scoring="roc_auc",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=-1,
    )

    model_metrics = {
        "accuracy": float(accuracy_score(y_test, test_predictions)),
        "precision": float(precision_score(y_test, test_predictions, zero_division=0)),
        "recall": float(recall_score(y_test, test_predictions, zero_division=0)),
        "f1": float(f1_score(y_test, test_predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, test_scores)),
        "average_precision": float(average_precision_score(y_test, test_scores)),
        "brier_score": float(brier_score_loss(y_test, test_scores)),
        "confusion_matrix_labels_tn_fp_fn_tp": [int(tn), int(fp), int(fn), int(tp)],
    }
    baseline_metrics = {
        "accuracy": float(accuracy_score(y_test, baseline_predictions)),
        "precision": float(precision_score(y_test, baseline_predictions, zero_division=0)),
        "recall": float(recall_score(y_test, baseline_predictions, zero_division=0)),
        "f1": float(f1_score(y_test, baseline_predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, baseline_scores)),
    }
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
        "threshold_selected_on_validation_for_f2": float(threshold),
        "logistic_regression_balanced": model_metrics,
        "dummy_most_frequent": baseline_metrics,
        "five_fold_cv_roc_auc_mean": float(cv_scores.mean()),
        "five_fold_cv_roc_auc_std": float(cv_scores.std()),
        "features_used": FEATURES,
        "excluded_from_predictors": [
            "UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF", "Failure Type"
        ],
        "dataset_limitation": "Synthetic benchmark; not validated real-factory performance.",
        "score_limitation": "Class-weighted scores are used for ranking and are not claimed to be calibrated real-world probabilities.",
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    pd.DataFrame(
        [
            {"model": "Majority-class baseline", **baseline_metrics},
            {
                "model": "Class-weighted logistic regression",
                **{
                    key: value
                    for key, value in model_metrics.items()
                    if key in ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]
                },
            },
        ]
    ).to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)

    pd.DataFrame(
        {
            "original_row_index": X_test.index,
            "actual_machine_failure": y_test.to_numpy(),
            "risk_score": test_scores,
            "predicted_failure_at_validation_threshold": test_predictions,
        }
    ).sort_values("risk_score", ascending=False).to_csv(
        OUTPUT_DIR / "heldout_predictions.csv", index=False
    )

    scenarios = build_capacity_scenarios(y_test, test_scores)
    scenarios.to_csv(OUTPUT_DIR / "heldout_maintenance_priority_scenarios.csv", index=False)

    # Save the training-split pipeline for the optional single-row viva demo.
    joblib.dump(model, OUTPUT_DIR / "logistic_regression_model.joblib")

    # Export coefficients from the transformed feature space. These are associations, not causes.
    transformed_names = model.named_steps["preprocess"].get_feature_names_out()
    coefficients = model.named_steps["classifier"].coef_[0]
    pd.DataFrame(
        {
            "transformed_feature": transformed_names,
            "coefficient": coefficients,
            "odds_ratio_per_transformed_unit": np.exp(np.clip(coefficients, -20, 20)),
        }
    ).sort_values("coefficient", ascending=False).to_csv(
        OUTPUT_DIR / "model_coefficients.csv", index=False
    )

    pd.DataFrame(
        {
            "actual": ["No failure", "No failure", "Failure", "Failure"],
            "predicted": ["No failure", "Failure", "No failure", "Failure"],
            "count": [int(tn), int(fp), int(fn), int(tp)],
        }
    ).to_csv(OUTPUT_DIR / "confusion_matrix.csv", index=False)

    save_plots(data, y_test, test_scores)

    print("Analysis completed successfully.")
    print(json.dumps(metrics, indent=2))
    print("\nHeld-out inspection-capacity scenarios:")
    print(scenarios.to_string(index=False))
    print(f"\nOutputs: {OUTPUT_DIR}")
    print(f"Figures: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
