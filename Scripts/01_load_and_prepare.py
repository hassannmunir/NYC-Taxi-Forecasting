"""
Step 1: Data Load & Setup
==========================
NYC Taxi Demand Forecasting - Yellow Taxi, February 2026

Purpose:
Load the raw hourly pickup counts, clean them, and produce one reliable
file that every later step (features, baseline, modeling) will use.

Note on January data:
We also bring in the last 7 days of January 2026 (Jan 25-31) purely as
extra history. This lets us calculate a 7-day-ago lag feature (lag_168)
for every hour in February, instead of losing the first 168 rows of
February (25% of our data) just because they had no earlier week to
look back on. Only February rows are ever used for training/testing -
January rows exist only so lag/rolling features have something to look
back on at the start of February.
"""

import pandas as pd
import os


def load_raw_data(filepath: str) -> pd.DataFrame:
    """
    Load a raw hourly pickup CSV (works for both the February file and
    the January last-week file, since both share the same two columns).

    Args:
        filepath: Path to an hourly pickup CSV.

    Returns:
        Raw DataFrame as read from disk.

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if the file is empty or missing expected columns.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")

    df = pd.read_csv(filepath)

    if df.empty:
        raise ValueError("File loaded but contains no rows.")

    if not {"pickup_hour", "pickup_count"}.issubset(df.columns):
        raise ValueError(f"Missing expected columns. Got: {list(df.columns)}")

    return df


def clean_february(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert types and restrict the February file to full February 2026 only.

    Why: the raw file has one stray hour from Jan 31 and one from Mar 1,
    left over from how hourly resampling rounded the first/last timestamps.
    These two partial hours are not full days and would distort the start
    and end of our time series, so we drop them here.

    Args:
        df: Raw February DataFrame with pickup_hour (string) and pickup_count.

    Returns:
        Cleaned DataFrame restricted to 2026-02-01 to 2026-02-28.
    """
    df = df.copy()
    df["pickup_hour"] = pd.to_datetime(df["pickup_hour"])

    start = pd.Timestamp("2026-02-01 00:00:00")
    end = pd.Timestamp("2026-02-28 23:00:00")
    df = df[(df["pickup_hour"] >= start) & (df["pickup_hour"] <= end)]

    return df.reset_index(drop=True)


def clean_january_history(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert types and restrict the January file to exactly Jan 25-31, 2026.

    Why: we only need 7 full days of history before February 1st, so that
    a lag_168 (7-day-ago) feature can be computed for every February hour.
    The raw January extract also has a trailing artifact row from Feb 1
    (same resampling boundary issue as February's file), which we drop here.

    Args:
        df: Raw January DataFrame with pickup_hour (string) and pickup_count.

    Returns:
        Cleaned DataFrame restricted to 2026-01-25 to 2026-01-31.
    """
    df = df.copy()
    df["pickup_hour"] = pd.to_datetime(df["pickup_hour"])

    start = pd.Timestamp("2026-01-25 00:00:00")
    end = pd.Timestamp("2026-01-31 23:00:00")
    df = df[(df["pickup_hour"] >= start) & (df["pickup_hour"] <= end)]

    return df.reset_index(drop=True)


def combine_and_sort(january_df: pd.DataFrame, february_df: pd.DataFrame) -> pd.DataFrame:
    """
    Stack the January history and February data into one continuous series.

    Why: lag/rolling features need one unbroken hourly sequence to look
    back on. Combining them now, before feature engineering, means Step 2
    can compute lag_168 correctly for early February hours by reaching
    back into the January rows.

    Args:
        january_df: Cleaned January history (Jan 25-31).
        february_df: Cleaned February data (Feb 1-28).

    Returns:
        A single DataFrame, sorted by time, with both periods combined.
    """
    combined = pd.concat([january_df, february_df], ignore_index=True)
    combined = combined.sort_values("pickup_hour").reset_index(drop=True)
    return combined


def validate_continuity(df: pd.DataFrame) -> None:
    """
    Check that there is exactly one row per hour, with no gaps, across
    the full combined range (January history + February).

    Why: lag/rolling features in Step 2 assume every hour is present.
    A silent gap would shift those features without any warning.

    Args:
        df: Combined DataFrame with a pickup_hour column.
    """
    full_range = pd.date_range(df["pickup_hour"].min(), df["pickup_hour"].max(), freq="h")
    missing = full_range.difference(df["pickup_hour"])

    if len(missing) > 0:
        print(f"WARNING: {len(missing)} missing hour(s): {list(missing)}")
    else:
        print("Continuity check passed: no missing hours.")


def main():
    feb_path = "Data/hourly_pickups_citywide.csv"
    jan_path = "Data/hourly_pickups_jan_last_week.csv"
    output_path = "Data/clean_hourly_pickups.csv"

    try:
        feb_raw = load_raw_data(feb_path)
        jan_raw = load_raw_data(jan_path)
        print(f"Loaded February raw rows: {feb_raw.shape[0]}")
        print(f"Loaded January raw rows: {jan_raw.shape[0]}")

        feb_clean = clean_february(feb_raw)
        jan_clean = clean_january_history(jan_raw)
        print(f"February after cleaning: {feb_clean.shape[0]} rows")
        print(f"January history after cleaning: {jan_clean.shape[0]} rows")

        combined = combine_and_sort(jan_clean, feb_clean)
        print(f"Combined total: {combined.shape[0]} rows")
        print(f"Range: {combined['pickup_hour'].min()} to {combined['pickup_hour'].max()}")

        validate_continuity(combined)

        combined.to_csv(output_path, index=False)
        print(f"Saved: {output_path}")

        print("\nFirst 5 rows (January history):")
        print(combined.head())
        print("\nFirst row of February (check it lines up):")
        print(combined[combined["pickup_hour"] >= "2026-02-01"].head(1))

    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()