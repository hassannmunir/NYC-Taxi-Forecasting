"""
Step 3: Naive Baseline
=========================
NYC Taxi Demand Forecasting - Yellow Taxi, February 2026

Purpose:
Build a simple, common-sense baseline prediction BEFORE any real model.
This is the benchmark every later model must beat. The logic mirrors the
project brief's own example: "last Monday 9am had 300 pickups, so guess
300 again this Monday 9am."

Our version: "the same hour, 7 days ago, had X pickups, so guess X
again." This reuses the lag_168 feature from Step 2, which is now
available for every February row thanks to the January history we
brought in during Step 1 - no rows need to be sacrificed for this.
"""

import pandas as pd
import os
import numpy as np


def load_features(filepath: str) -> pd.DataFrame:
    """
    Load the feature table produced by Step 2.

    Args:
        filepath: Path to features.csv

    Returns:
        DataFrame containing pickup_count and lag_168 (among others).

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if the required columns are missing.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"File not found: {filepath}. Did you run Step 2 first?"
        )

    df = pd.read_csv(filepath, parse_dates=["pickup_hour"])

    if not {"pickup_count", "lag_168"}.issubset(df.columns):
        raise ValueError("features.csv is missing 'pickup_count' or 'lag_168'.")

    return df


def build_naive_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create the naive baseline prediction column.

    Why lag_168: the project brief's baseline example ("last Monday 9am")
    is exactly "same hour, same weekday, one week ago" - which is what
    lag_168 represents (168 hours = 7 days back). We compared this
    against a daily-lag baseline (lag_24) and found the weekly lag was
    clearly more accurate, confirming that weekly demand cycles (e.g.
    Friday vs Tuesday) matter more here than simple day-to-day repetition.

    Args:
        df: DataFrame with pickup_count and lag_168 columns.

    Returns:
        DataFrame with a new 'baseline_prediction' column.
    """
    df = df.copy()
    df["baseline_prediction"] = df["lag_168"]
    return df


def evaluate_baseline(df: pd.DataFrame) -> dict:
    """
    Compute RMSE and MAE for the naive baseline, as required by the brief.

    Why only RMSE and MAE: the project brief explicitly restricts
    evaluation to these two metrics, so we don't compute anything else
    (like R-squared) to keep the comparison consistent with later steps.

    Args:
        df: DataFrame with pickup_count (actual) and baseline_prediction.

    Returns:
        Dictionary with 'rmse' and 'mae' keys.
    """
    actual = df["pickup_count"]
    predicted = df["baseline_prediction"]

    errors = actual - predicted
    rmse = np.sqrt((errors ** 2).mean())
    mae = errors.abs().mean()

    return {"rmse": rmse, "mae": mae}


def main():
    input_path = "Data/features.csv"
    output_path = "Data/baseline_results.csv"

    try:
        df = load_features(input_path)
        print(f"Loaded features: {df.shape[0]} rows")

        df = build_naive_baseline(df)

        metrics = evaluate_baseline(df)
        print(f"\nNaive Baseline Performance:")
        print(f"  RMSE: {metrics['rmse']:.2f}")
        print(f"  MAE:  {metrics['mae']:.2f}")

        df[["pickup_hour", "pickup_count", "baseline_prediction"]].to_csv(
            output_path, index=False
        )
        print(f"\nSaved: {output_path}")

        print("\nSample rows (actual vs baseline guess):")
        print(df[["pickup_hour", "pickup_count", "baseline_prediction"]].head())

    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()