from pathlib import Path
import argparse
import json
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "model.joblib"
FEATURES_PATH = ROOT / "artifacts" / "feature_columns.json"

def predict(record, threshold=0.50):
    if not MODEL_PATH.exists() or not FEATURES_PATH.exists():
        raise FileNotFoundError("Model not found. Run `python train.py` first.")
    required = json.loads(FEATURES_PATH.read_text())
    missing = [name for name in required if name not in record]
    if missing:
        raise ValueError(f"Missing required feature(s): {missing}")
    # Ignore extra keys (including duration); inference uses only approved features.
    row = pd.DataFrame([{name: record[name] for name in required}])
    model = joblib.load(MODEL_PATH)
    probability_yes = float(model.predict_proba(row)[0, 1])
    label = "yes" if probability_yes >= threshold else "no"
    return {"prediction": label, "probability_yes": round(probability_yes, 4),
            "threshold": threshold}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict term-deposit subscription.")
    parser.add_argument("--input", default=str(ROOT / "sample_input.json"),
                        help="Path to JSON customer record")
    parser.add_argument("--threshold", type=float, default=0.50)
    args = parser.parse_args()
    record = json.loads(Path(args.input).read_text())
    print(json.dumps(predict(record, args.threshold), indent=2))
