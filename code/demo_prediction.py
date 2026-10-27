"""Interactive demo for a viva: score one machine row with the saved pipeline.
Run `python code/run_analysis.py` once first, then:
python code/demo_prediction.py --type L --air-temp 300 --process-temp 310 --rpm 1500 --torque 45 --tool-wear 100
This is a demonstration score on the synthetic AI4I benchmark, not a real-world calibrated failure probability.
"""
from pathlib import Path
import argparse, json, math
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "outputs" / "logistic_regression_model.joblib"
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

    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        raise SystemExit("Model not found. From the repository root, run: python code/run_analysis.py")

    row = pd.DataFrame([{
        "Type": args.type,
        "Air temperature [K]": finite_nonnegative("Air temperature", args.air_temp),
        "Process temperature [K]": finite_nonnegative("Process temperature", args.process_temp),
        "Rotational speed [rpm]": finite_nonnegative("Rotational speed", args.rpm),
        "Torque [Nm]": finite_nonnegative("Torque", args.torque),
        "Tool wear [min]": finite_nonnegative("Tool wear", args.tool_wear),
    }])
    model = joblib.load(MODEL_PATH)
    metrics = json.loads(METRICS_PATH.read_text())
    threshold = float(metrics["threshold_selected_on_validation_for_f2"])
    score = float(model.predict_proba(row)[0, 1])
    label = "Flag for inspection" if score >= threshold else "Not flagged at the selected threshold"

    print("\nGanga Warriors | Machine Failure Demo")
    print("-------------------------------------")
    print(row.to_string(index=False))
    print(f"\nModel score for ranking: {score:.4f}")
    print(f"Validation-selected decision threshold: {threshold:.4f}")
    print(f"Demo decision: {label}")
    print("\nImportant: this is a class-weighted model score from the synthetic AI4I benchmark,")
    print("not a calibrated real-world failure probability or a substitute for engineering judgement.")

if __name__ == "__main__":
    main()
