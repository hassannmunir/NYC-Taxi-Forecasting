"""
Step 5: Modeling (Linear Regression + Random Forest)
========================================================
NYC Taxi Demand Forecasting - Yellow Taxi, February 2026

Purpose:
Train two models - Linear Regression and Random Forest - on the training
set, generate predictions on the test set, and evaluate both using RMSE
and MAE only (as required by the project brief). Both models' results
are then compared against the naive baseline from Step 3.
"""

import pandas as pd
import os
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor


# These are the columns we engineered as predictors. pickup_hour is a
# timestamp (not a number a model can use directly) and pickup_count is
# the target we are trying to predict, so neither belongs in the feature
# list - including pickup_count here would let the model "see the answer."
FEATURE_COLUMNS = [
    "hour", "day_of_week", "is_weekend",
    "lag_1", "lag_24", "lag_168",
    "rolling_avg_3", "rolling_avg_24",
]
TARGET_COLUMN = "pickup_count"


def load_train_test(train_path: str, test_path: str) -> tuple:
    """
    Load the train and test sets produced by Step 4.

    Args:
        train_path: Path to train.csv
        test_path: Path to test.csv

    Returns:
        Tuple of (train_df, test_df).

    Raises:
        FileNotFoundError: if either file does not exist.
    """
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"File not found: {train_path}. Did you run Step 4 first?")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"File not found: {test_path}. Did you run Step 4 first?")

    train_df = pd.read_csv(train_path, parse_dates=["pickup_hour"])
    test_df = pd.read_csv(test_path, parse_dates=["pickup_hour"])
    return train_df, test_df


def train_linear_regression(X_train: pd.DataFrame, y_train: pd.Series) -> LinearRegression:
    """
    Train a Linear Regression model.

    Why Linear Regression: it's the simplest possible "real" model, and
    serves as a sanity check - if a model this simple can't beat the
    naive baseline, something is likely wrong with our features rather
    than with the choice of algorithm.

    Args:
        X_train: Training features.
        y_train: Training target (actual pickup counts).

    Returns:
        A fitted LinearRegression model.

    Raises:
        ValueError: if training fails (e.g. due to malformed input data).
    """
    try:
        model = LinearRegression()
        model.fit(X_train, y_train)
        return model
    except ValueError as e:
        raise ValueError(f"Linear Regression training failed: {e}")


def train_random_forest(X_train: pd.DataFrame, y_train: pd.Series) -> RandomForestRegressor:
    """
    Train a Random Forest model.

    Why Random Forest: unlike Linear Regression, it can capture non-linear
    relationships and interactions between features (e.g. "weekend AND
    late night" behaving differently than either factor alone), which is
    plausible for demand data shaped by overlapping daily/weekly cycles.

    Args:
        X_train: Training features.
        y_train: Training target (actual pickup counts).

    Returns:
        A fitted RandomForestRegressor model.

    Raises:
        ValueError: if training fails (e.g. due to malformed input data).
    """
    try:
        # random_state fixes the randomness so results are reproducible;
        # n_estimators=100 is a standard default - enough trees for a
        # stable average without being slow on a dataset this small.
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        return model
    except ValueError as e:
        raise ValueError(f"Random Forest training failed: {e}")


def evaluate(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    """
    Compute RMSE and MAE for a set of predictions.

    Why only RMSE and MAE: the project brief restricts evaluation to
    these two metrics, so we keep every model's evaluation consistent
    with the baseline from Step 3.

    Args:
        y_true: Actual pickup counts.
        y_pred: Predicted pickup counts.

    Returns:
        Dictionary with 'rmse' and 'mae' keys.
    """
    errors = y_true - y_pred
    rmse = np.sqrt((errors ** 2).mean())
    mae = errors.abs().mean()
    return {"rmse": rmse, "mae": mae}


def main():
    train_path = "Data/train.csv"
    test_path = "Data/test.csv"
    output_path = "Data/model_predictions.csv"

    # Baseline numbers from Step 3, used here purely for the printed
    # comparison table - not recalculated, to keep one source of truth.
    baseline_rmse = 1263.42
    baseline_mae = 757.86

    try:
        train_df, test_df = load_train_test(train_path, test_path)
        print(f"Train rows: {train_df.shape[0]}, Test rows: {test_df.shape[0]}")

        X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN]
        X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN]

        # --- Linear Regression ---
        lr_model = train_linear_regression(X_train, y_train)
        lr_preds = lr_model.predict(X_test)
        lr_metrics = evaluate(y_test, lr_preds)

        # --- Random Forest ---
        rf_model = train_random_forest(X_train, y_train)
        rf_preds = rf_model.predict(X_test)
        rf_metrics = evaluate(y_test, rf_preds)

        # --- Comparison table ---
        print("\n" + "=" * 55)
        print(f"{'Model':<20}{'RMSE':>15}{'MAE':>15}")
        print("=" * 55)
        print(f"{'Naive Baseline':<20}{baseline_rmse:>15.2f}{baseline_mae:>15.2f}")
        print(f"{'Linear Regression':<20}{lr_metrics['rmse']:>15.2f}{lr_metrics['mae']:>15.2f}")
        print(f"{'Random Forest':<20}{rf_metrics['rmse']:>15.2f}{rf_metrics['mae']:>15.2f}")
        print("=" * 55)

        # --- Did each model beat the baseline? ---
        print("\nDid each model beat the naive baseline (lower MAE is better)?")
        print(f"  Linear Regression: {'YES' if lr_metrics['mae'] < baseline_mae else 'NO'} "
              f"({lr_metrics['mae']:.2f} vs {baseline_mae:.2f})")
        print(f"  Random Forest:     {'YES' if rf_metrics['mae'] < baseline_mae else 'NO'} "
              f"({rf_metrics['mae']:.2f} vs {baseline_mae:.2f})")

        # Save predictions from both models alongside actuals, so Step 7/8
        # (failure analysis) can inspect exactly where each model went wrong.
        results_df = test_df[["pickup_hour", "pickup_count"]].copy()
        results_df["baseline_prediction"] = test_df["lag_168"]
        results_df["linear_regression_prediction"] = lr_preds
        results_df["random_forest_prediction"] = rf_preds
        results_df.to_csv(output_path, index=False)
        print(f"\nSaved predictions: {output_path}")

    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()