from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from .data import engineer_features


ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "credit_scoring_model.joblib"


def load_input(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict creditworthiness from a JSON input file.")
    parser.add_argument("--input", required=False, help="Path to a JSON file with application data.")
    parser.add_argument("--template", action="store_true", help="Print a template JSON structure.")
    args = parser.parse_args()

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    feature_columns = bundle["feature_columns"]

    if args.template:
        template = {column: None for column in feature_columns}
        print(json.dumps(template, indent=2))
        return

    if not args.input:
        raise SystemExit("Please provide --input path or use --template.")

    payload = load_input(Path(args.input))
    row = {column: payload.get(column, None) for column in feature_columns}
    frame = pd.DataFrame([row])
    frame = engineer_features(frame)

    probability = float(model.predict_proba(frame)[:, 1][0])
    prediction = int(probability >= 0.5)

    label = "creditworthy" if prediction == 1 else "not creditworthy"
    print(json.dumps({"prediction": label, "probability": round(probability, 4)}, indent=2))


if __name__ == "__main__":
    main()
