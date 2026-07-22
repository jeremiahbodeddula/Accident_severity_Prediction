import argparse

from pathlib import Path

import joblib
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict traffic accident severity from CSV input.")
    parser.add_argument("--model", required=True,
                        help="Path to trained model .joblib file.")
    parser.add_argument("--input", required=True,
                        help="Path to input CSV with feature columns.")
    parser.add_argument("--output", required=True,
                        help="Path to output CSV for predictions.")
    args = parser.parse_args()

    model_path = Path(args.model)
    input_path = Path(args.input)
    output_path = Path(args.output)

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    package = joblib.load(model_path)
    model = package["model"]
    label_encoder = package["label_encoder"]
    feature_columns = package["feature_columns"]

    input_df = pd.read_csv(input_path)

    missing_cols = [c for c in feature_columns if c not in input_df.columns]
    if missing_cols:
        raise ValueError(
            f"Input data is missing required feature columns: {missing_cols}")

    X = input_df[feature_columns].copy()
    y_pred_idx = model.predict(X)
    y_pred_label = label_encoder.inverse_transform(y_pred_idx)

    output_df = input_df.copy()
    output_df["predicted_class_index"] = y_pred_idx
    output_df["predicted_severity"] = y_pred_label

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        for i, class_name in enumerate(label_encoder.classes_):
            output_df[f"probability_{class_name}"] = proba[:, i]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_path, index=False)

    print(f"Prediction complete. Output saved to: {output_path}")


if __name__ == "__main__":
    main()
