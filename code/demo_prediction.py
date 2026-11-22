"""Interactive demo for a viva: score one machine row with both saved pipelines.
Run `python code/run_analysis.py` once first, then:
python code/demo_prediction.py --type L --air-temp 300 --process-temp 310 --rpm 1500 --torque 45 --tool-wear 100
These are demonstration scores on the synthetic AI4I benchmark, not real-world calibrated failure probabilities.
"""
from pathlib import Path
import argparse
import json
import math

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LOGISTIC_MODEL_PATH = ROOT / "outputs" / "logistic_regression_model.joblib"
TREE_MODEL_PATH = ROOT / "outputs" / "decision_tree_model.joblib"
METRICS_PATH = ROOT / "outputs" / "metrics.json"


def finite_nonnegative(name, value):
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return value


def main():
    parser = argparse.ArgumentParser(description="Demonstrate machine-failure risk scoring")
    parser.add_argument("--type", choices=["L", "M", "H"], required=True, help="machine type")
    parser.add_argument("--air-temp", type=float, required=True, help="air temperature in Kelvin")
    parser.add_argument("--process-temp", type=float, required=True, help="process temperature in Kelvin")
    parser.add_argument("--rpm", type=float, required=True, help="rotational speed in rpm")
    parser.add_argument("--torque", type=float, required=True, help="torque in Nm")
    parser.add_argument("--tool-wear", type=float, required=True, help="tool wear in minutes")
    args = parser.parse_args()

    required = [LOGISTIC_MODEL_PATH, TREE_MODEL_PATH, METRICS_PATH]
    if not all(path.exists() for path in required):
        raise SystemExit("Models not found. From the repository root, run: python code/run_analysis.py")

    row = pd.DataFrame([{
        "Type": args.type,
        "Air temperature [K]": finite_nonnegative("Air temperature", args.air_temp),
        "Process temperature [K]": finite_nonnegative("Process temperature", args.process_temp),
        "Rotational speed [rpm]": finite_nonnegative("Rotational speed", args.rpm),
        "Torque [Nm]": finite_nonnegative("Torque", args.torque),
        "Tool wear [min]": finite_nonnegative("Tool wear", args.tool_wear),
    }])
    logistic_model = joblib.load(LOGISTIC_MODEL_PATH)
    tree_model = joblib.load(TREE_MODEL_PATH)
    metrics = json.loads(METRICS_PATH.read_text())
    logistic_threshold = float(metrics["threshold_selected_on_validation_for_f2"])
    tree_threshold = float(metrics["decision_tree_threshold_selected_on_validation_for_f2"])
    logistic_score = float(logistic_model.predict_proba(row)[0, 1])
    tree_score = float(tree_model.predict_proba(row)[0, 1])

    print("\nGanga Warriors | Machine Failure Demo")
    print("-------------------------------------")
    print(row.to_string(index=False))
    print(f"\nLogistic regression score: {logistic_score:.4f}")
    print(f"  Validation-selected threshold: {logistic_threshold:.4f}")
    print(f"  Decision: {'Flag for inspection' if logistic_score >= logistic_threshold else 'Not flagged'}")
    print(f"\nDecision tree score: {tree_score:.4f}")
    print(f"  Validation-selected threshold: {tree_threshold:.4f}")
    print(f"  Decision: {'Flag for inspection' if tree_score >= tree_threshold else 'Not flagged'}")
    print("\nImportant: these are class-weighted model scores from the synthetic AI4I benchmark,")
    print("not calibrated real-world failure probabilities or a substitute for engineering judgement.")


if __name__ == "__main__":
    main()
