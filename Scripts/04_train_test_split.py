"""
Step 4: Train/Test Split
===========================
NYC Taxi Demand Forecasting - Yellow Taxi, February 2026

Purpose:
Split the feature table into training and testing sets, following the
project brief's own example (train on the first ~3 weeks, test on the
last week). The split is done by date, not randomly.

Why not a random split:
This is time-series data. If we randomly mixed rows between train and
test, the model could end up training on hours that come AFTER some of
its test hours - effectively letting it "see the future" before being
asked to predict it. A real taxi operator never has next week's data
when forecasting this week, so the split must respect time order:
everything before the cutoff is train, everything after is test.
"""

import pandas as pd
import os


def load_features(filepath: str) -> pd.DataFrame:
    """
    Load the feature table produced by Step 2.

    Args:
        filepath: Path to features.csv

    Returns:
        DataFrame with pickup_hour and all engineered features.

    Raises:
        FileNotFoundError: if the file does not exist.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"File not found: {filepath}. Did you run Step 2 first?"
        )
    return pd.read_csv(filepath, parse_dates=["pickup_hour"])


def split_train_test(df: pd.DataFrame, split_date: str) -> tuple:
    """
    Split the data chronologically into train and test sets.

    Why this exact cutoff: the project brief's own example splits ~21
    training days against ~7-10 testing days. Applying the same shape to
    our February data: train on Feb 1-21, test on Feb 22-28.

    Args:
        df: Full feature table, sorted by pickup_hour.
        split_date: The first date (as 'YYYY-MM-DD') to include in test.
                    Everything before this date goes to train.

    Returns:
        A tuple (train_df, test_df).
    """
    train_df = df[df["pickup_hour"] < split_date].reset_index(drop=True)
    test_df = df[df["pickup_hour"] >= split_date].reset_index(drop=True)
    return train_df, test_df


def main():
    input_path = "Data/features.csv"
    train_output = "Data/train.csv"
    test_output = "Data/test.csv"
    split_date = "2026-02-22"  # test set starts here (Feb 22-28 inclusive)

    try:
        df = load_features(input_path)
        print(f"Loaded features: {df.shape[0]} rows")
        print(f"Full range: {df['pickup_hour'].min()} to {df['pickup_hour'].max()}")

        train_df, test_df = split_train_test(df, split_date)

        print(f"\nTrain set: {train_df.shape[0]} rows "
              f"({train_df['pickup_hour'].min()} to {train_df['pickup_hour'].max()})")
        print(f"Test set:  {test_df.shape[0]} rows "
              f"({test_df['pickup_hour'].min()} to {test_df['pickup_hour'].max()})")

        train_pct = train_df.shape[0] / df.shape[0] * 100
        test_pct = test_df.shape[0] / df.shape[0] * 100
        print(f"\nSplit ratio: {train_pct:.1f}% train / {test_pct:.1f}% test")

        train_df.to_csv(train_output, index=False)
        test_df.to_csv(test_output, index=False)
        print(f"\nSaved: {train_output}")
        print(f"Saved: {test_output}")

    except FileNotFoundError as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()