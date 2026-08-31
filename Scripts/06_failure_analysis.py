"""
Step 7-8: Failure Analysis
==============================
NYC Taxi Demand Forecasting - Yellow Taxi, February 2026

Purpose:
Actively hunt for patterns in where the model is wrong, rather than just
reporting an overall error number. We look for at least 2 specific
failure cases: is the model consistently wrong on certain days, certain
hours, or in a way that points to a clear, explainable cause?

We analyze Linear Regression here since it was the best-performing model
(lowest MAE) from Step 5.
"""

import pandas as pd
import os


def load_predictions(filepath: str) -> pd.DataFrame:
    """
    Load the test-set predictions saved by Step 5.

    Args:
        filepath: Path to model_predictions.csv

    Returns:
        DataFrame with actual values and predictions from both models.

    Raises:
        FileNotFoundError: if the file does not exist.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"File not found: {filepath}. Did you run Step 5 first?"
        )
    return pd.read_csv(filepath, parse_dates=["pickup_hour"])


def add_error_columns(df: pd.DataFrame, model_col: str) -> pd.DataFrame:
    """
    Add absolute and percentage error columns for a given model's predictions.

    Why both absolute and percentage error: absolute error (in raw pickup
    counts) tells us the scale of the mistake, while percentage error
    tells us how big that mistake is relative to typical demand at that
    hour - a 500-pickup miss matters a lot more at 2 AM than at 6 PM.

    Args:
        df: DataFrame with pickup_count (actual) and a prediction column.
        model_col: Name of the column containing this model's predictions.

    Returns:
        DataFrame with 'abs_error' and 'pct_error' columns added.
    """
    df = df.copy()
    df["abs_error"] = (df["pickup_count"] - df[model_col]).abs()
    df["pct_error"] = (df["abs_error"] / df["pickup_count"]) * 100
    return df


def add_day_name(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a human-readable day name, used to spot day-of-week patterns.

    Args:
        df: DataFrame with a pickup_hour datetime column.

    Returns:
        DataFrame with a 'day_name' column (e.g. 'Friday').
    """
    df = df.copy()
    df["day_name"] = df["pickup_hour"].dt.day_name()
    return df


def summarize_by_day(df: pd.DataFrame) -> pd.DataFrame:
    """
    Average absolute error grouped by day of week.

    Why: helps answer "is the model always wrong on a specific day?"

    Args:
        df: DataFrame with abs_error and day_name columns.

    Returns:
        DataFrame with mean absolute error per day, sorted worst-first.
    """
    summary = df.groupby("day_name")["abs_error"].mean().reset_index()
    summary = summary.sort_values("abs_error", ascending=False).reset_index(drop=True)
    return summary


def summarize_by_hour(df: pd.DataFrame) -> pd.DataFrame:
    """
    Average absolute error grouped by hour of day.

    Why: helps answer "is the model always wrong at a specific time?"

    Args:
        df: DataFrame with abs_error and hour columns.

    Returns:
        DataFrame with mean absolute error per hour, sorted worst-first.
    """
    df = df.copy()
    df["hour"] = df["pickup_hour"].dt.hour
    summary = df.groupby("hour")["abs_error"].mean().reset_index()
    summary = summary.sort_values("abs_error", ascending=False).reset_index(drop=True)
    return summary


def main():
    input_path = "Data/model_predictions.csv"
    model_col = "linear_regression_prediction"  # best model from Step 5

    try:
        df = load_predictions(input_path)
        print(f"Loaded predictions: {df.shape[0]} rows")

        df = add_error_columns(df, model_col)
        df = add_day_name(df)

        # --- Worst individual hours ---
        worst_hours = df.sort_values("abs_error", ascending=False).head(10)
        print("\n--- Top 10 Worst Predicted Hours ---")
        print(worst_hours[["pickup_hour", "day_name", "pickup_count",
                            model_col, "abs_error", "pct_error"]].to_string(index=False))

        # --- Pattern by day of week ---
        day_summary = summarize_by_day(df)
        print("\n--- Average Error by Day of Week ---")
        print(day_summary.to_string(index=False))

        # --- Pattern by hour of day ---
        hour_summary = summarize_by_hour(df)
        print("\n--- Average Error by Hour of Day (top 5 worst hours) ---")
        print(hour_summary.head(5).to_string(index=False))

        # --- Overall stats for context ---
        print(f"\nOverall mean absolute error: {df['abs_error'].mean():.2f}")
        print(f"Overall mean pct error: {df['pct_error'].mean():.2f}%")

        df.to_csv("Data/failure_analysis.csv", index=False)
        print("\nSaved: Data/failure_analysis.csv")

    except FileNotFoundError as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()