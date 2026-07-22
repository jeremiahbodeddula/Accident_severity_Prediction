"""
Prepare traffic accident data for model training.
Merges Accident_Information and Vehicle_Information, selects features, handles missing values.
"""
import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare accident data for training.")
    parser.add_argument(
        "--accidents",
        default="artifacts/Accident_Information.csv",
        help="Path to Accident_Information.csv",
    )
    parser.add_argument(
        "--vehicles",
        default="artifacts/Vehicle_Information.csv",
        help="Path to Vehicle_Information.csv",
    )
    parser.add_argument(
        "--output",
        default="data/accidents.csv",
        help="Path to output training CSV.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Limit rows for quick testing (None = all).",
    )
    args = parser.parse_args()

    print(f"Loading {args.accidents}...")
    accidents = pd.read_csv(
        args.accidents, nrows=args.max_rows, low_memory=False)

    print(f"Loading {args.vehicles}...")
    vehicles = pd.read_csv(
        args.vehicles, nrows=args.max_rows, low_memory=False)

    print(f"Accidents shape: {accidents.shape}")
    print(f"Vehicles shape: {vehicles.shape}")

    # Aggregate vehicle-level features to accident level
    vehicle_agg = vehicles.groupby("Accident_Index").agg(
        {
            "Age_of_Vehicle": "mean",
            "Engine_Capacity_.CC.": "mean",
            # Count male drivers
            "Sex_of_Driver": lambda x: (x == "Male").sum(),
            "Age_Band_of_Driver": "first",
        }
    ).rename(columns={"Sex_of_Driver": "Male_Driver_Count"})

    print("Merging accident and vehicle data...")
    df = accidents.merge(vehicle_agg, left_on="Accident_Index",
                         right_index=True, how="left")

    # Select features
    feature_cols = [
        "Number_of_Vehicles",
        "Number_of_Casualties",
        "Speed_limit",
        "Weather_Conditions",
        "Light_Conditions",
        "Road_Surface_Conditions",
        "Road_Type",
        "Urban_or_Rural_Area",
        "Junction_Detail",
        "Age_of_Vehicle",
        "Engine_Capacity_.CC.",
        "Male_Driver_Count",
        "Age_Band_of_Driver",
    ]

    target = "Accident_Severity"

    # Keep only available columns
    available_cols = [c for c in feature_cols if c in df.columns]
    df_train = df[available_cols + [target]].copy()

    print(f"Training set shape: {df_train.shape}")
    print(f"\nTarget distribution:")
    print(df_train[target].value_counts())

    print(f"\nMissing values (%):")
    missing = (df_train.isna().sum() / len(df_train)
               * 100).sort_values(ascending=False)
    print(missing[missing > 0])

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_train.to_csv(output_path, index=False)

    print(f"\nTraining data saved to {output_path}")


if __name__ == "__main__":
    main()
