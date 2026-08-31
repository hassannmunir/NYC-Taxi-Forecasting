"""
Step 2: Feature Engineering
=============================
NYC Taxi Demand Forecasting - Yellow Taxi, February 2026

Purpose:
Build features from the cleaned hourly pickup data that can help predict
next-hour demand. Each feature is justified based on patterns found in
the earlier EDA report (Task 1), not chosen arbitrarily.

Note on January history:
The input file (from Step 1) includes 7 days of January history before
February, purely so that a 7-day-ago lag (lag_168) can be computed for
every February hour without losing any February rows. After all features
are built, we trim the table back down to February only - January rows
were only ever meant to support lag calculations, not to be modeled
themselves.
"""

import pandas as pd
import os


def load_clean_data(filepath: str) -> pd.DataFrame:
    """
    Load the cleaned hourly pickup data produced by Step 1.

    Args:
        filepath: Path to clean_hourly_pickups.csv

    Returns:
        DataFrame with pickup_hour (datetime) and pickup_count, covering
        both the January history window and all of February.

    Raises:
        FileNotFoundError: if the file does not exist.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"File not found: {filepath}. Did you run Step 1 first?"
        )

    df = pd.read_csv(filepath, parse_dates=["pickup_hour"])
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add calendar-based features derived from the pickup timestamp.

    Why these features:
    - hour: EDA found demand peaks sharply around 6 PM, so the hour of
      day is one of the strongest signals for predicting pickup volume.
    - day_of_week: the EDA heatmap showed demand varies by weekday, not
      just by hour, so the model needs to see which day it is.
    - is_weekend: EDA found weekend behavior (fares, trip patterns)
      differs from weekdays, so a simple weekend flag lets the model
      separate these two regimes without needing day_of_week alone.

    Args:
        df: DataFrame with a pickup_hour datetime column.

    Returns:
        DataFrame with hour, day_of_week, and is_weekend columns added.
    """
    df = df.copy()
    df["hour"] = df["pickup_hour"].dt.hour
    df["day_of_week"] = df["pickup_hour"].dt.dayofweek  # Monday=0 ... Sunday=6
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add lag features: past pickup counts at fixed offsets back in time.

    Why these features:
    - lag_1 (1 hour ago): demand changes gradually hour to hour, so the
      most recent hour is usually the single best predictor of the next.
    - lag_24 (24 hours ago, same hour yesterday): daily demand patterns
      repeat (e.g. every day has a morning lull and an evening peak), so
      "same hour yesterday" captures that repeating daily shape.
    - lag_168 (168 hours = 7 days ago, same hour same weekday last week):
      mirrors the project brief's own baseline example ("last Monday
      9am"). We tested this against a daily-only baseline (lag_24) and
      found the weekly lag was a noticeably better predictor (lower
      MAE/RMSE), confirming weekly demand cycles matter more than daily
      ones in this data. Thanks to the January history brought in during
      Step 1, this feature can now be computed for every February hour
      without dropping any rows.

    Args:
        df: DataFrame sorted by pickup_hour, with a pickup_count column.

    Returns:
        DataFrame with lag_1, lag_24, lag_168 columns added.
    """
    df = df.copy()
    df["lag_1"] = df["pickup_count"].shift(1)
    df["lag_24"] = df["pickup_count"].shift(24)
    df["lag_168"] = df["pickup_count"].shift(168)
    return df


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add rolling average features over recent windows.

    Why these features:
    - rolling_avg_3 (average of last 3 hours): smooths out short-term
      noise and captures whether demand is currently trending up or down,
      which a single lag value can't show on its own.
    - rolling_avg_24 (average of last 24 hours): represents the general
      demand level for the past full day, giving the model a sense of
      "how busy has today been overall" rather than just one moment.

    Args:
        df: DataFrame sorted by pickup_hour, with a pickup_count column.

    Returns:
        DataFrame with rolling_avg_3 and rolling_avg_24 columns added.
        We shift by 1 first so that the rolling window only uses past
        hours, never the current hour's own count (which would leak
        the answer into the feature).
    """
    df = df.copy()
    shifted = df["pickup_count"].shift(1)  # exclude current hour from its own average
    df["rolling_avg_3"] = shifted.rolling(window=3).mean()
    df["rolling_avg_24"] = shifted.rolling(window=24).mean()
    return df


def main():
    input_path = "Data/clean_hourly_pickups.csv"
    output_path = "Data/features.csv"

    try:
        df = load_clean_data(input_path)
        print(f"Loaded clean data (Jan history + Feb): {df.shape[0]} rows")

        df = add_time_features(df)
        df = add_lag_features(df)
        df = add_rolling_features(df)

        print(f"Features added. Columns now: {list(df.columns)}")

        # Now that lag_168 has been calculated using January's history,
        # we restrict the table back down to February only. January rows
        # were never meant to be modeled - they only existed to give
        # lag_168 something to look back on at the start of February.
        df = df[df["pickup_hour"] >= "2026-02-01"].reset_index(drop=True)
        print(f"Restricted to February only: {df.shape[0]} rows")

        # Sanity check: with January history in place, no February row
        # should have any missing lag/rolling values.
        before_drop = df.shape[0]
        df = df.dropna().reset_index(drop=True)
        print(f"Dropped {before_drop - df.shape[0]} rows with missing values "
              f"(should be 0 now that January history is included). "
              f"Remaining rows: {df.shape[0]}")

        df.to_csv(output_path, index=False)
        print(f"Saved: {output_path}")

        print("\nSample rows:")
        print(df.head())

    except FileNotFoundError as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()