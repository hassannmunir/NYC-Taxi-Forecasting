"""
Project Visualizations
=======================
NYC Taxi Demand Forecasting - Yellow Taxi, February 2026

Purpose:
Generate 4 charts that visually explain the project results:
1. Actual vs Linear Regression predictions (test period)
2. All models vs actual (comparison)
3. Average error by day of week (failure analysis)
4. Average error by hour of day (failure analysis)
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import os


def load_data(predictions_path: str, failure_path: str) -> tuple:
    """
    Load model predictions and failure analysis files.

    Args:
        predictions_path: Path to model_predictions.csv (from Step 5)
        failure_path: Path to failure_analysis.csv (from Step 6)

    Returns:
        Tuple of (predictions_df, failure_df)

    Raises:
        FileNotFoundError: if either file is missing.
    """
    if not os.path.exists(predictions_path):
        raise FileNotFoundError(f"Not found: {predictions_path}. Run Step 5 first.")
    if not os.path.exists(failure_path):
        raise FileNotFoundError(f"Not found: {failure_path}. Run Step 6 first.")

    preds = pd.read_csv(predictions_path, parse_dates=["pickup_hour"])
    fail = pd.read_csv(failure_path, parse_dates=["pickup_hour"])
    return preds, fail


def chart1_actual_vs_lr(preds: pd.DataFrame, ax: plt.Axes) -> None:
    """
    Line chart: actual demand vs Linear Regression prediction.

    Why this chart: shows how closely our best model (LR) tracks
    the real pickup counts across the test week, compared to the
    naive baseline which just copies last week's values.

    Args:
        preds: DataFrame with actual, baseline, and LR prediction columns.
        ax: Matplotlib axes to draw on.
    """
    ax.plot(preds["pickup_hour"], preds["pickup_count"],
            color="#0b0b0b", linewidth=2, label="Actual")
    ax.plot(preds["pickup_hour"], preds["linear_regression_prediction"],
            color="#1baf7a", linewidth=2, label="Linear Regression (MAE: 640)")
    ax.plot(preds["pickup_hour"], preds["baseline_prediction"],
            color="#c3c2b7", linewidth=1.5, linestyle="--", label="Baseline (MAE: 757)")

    ax.set_title("Actual vs Predicted — Linear Regression (best model)", fontsize=13)
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Pickups per hour", fontsize=11)
    ax.legend(fontsize=10)
    ax.tick_params(axis="x", rotation=30)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(7))
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)


def chart2_all_models(preds: pd.DataFrame, ax: plt.Axes) -> None:
    """
    Line chart: all three models vs actual on the same axes.

    Why this chart: lets the viewer see at a glance that both ML
    models outperform the baseline, and that LR and RF are close
    to each other with LR slightly better.

    Args:
        preds: DataFrame with actual and all prediction columns.
        ax: Matplotlib axes to draw on.
    """
    ax.plot(preds["pickup_hour"], preds["pickup_count"],
            color="#0b0b0b", linewidth=2, label="Actual")
    ax.plot(preds["pickup_hour"], preds["linear_regression_prediction"],
            color="#1baf7a", linewidth=2, label="Linear Regression — MAE 640")
    ax.plot(preds["pickup_hour"], preds["random_forest_prediction"],
            color="#2a78d6", linewidth=2, linestyle="--", label="Random Forest — MAE 653")
    ax.plot(preds["pickup_hour"], preds["baseline_prediction"],
            color="#c3c2b7", linewidth=1.5, linestyle=":", label="Baseline — MAE 757")

    ax.set_title("All models vs actual — test period (Feb 22–28)", fontsize=13)
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Pickups per hour", fontsize=11)
    ax.legend(fontsize=10)
    ax.tick_params(axis="x", rotation=30)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(7))
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)


def chart3_error_by_day(fail: pd.DataFrame, ax: plt.Axes) -> None:
    """
    Bar chart: average absolute error grouped by day of week.

    Why this chart: reveals the Sunday/Monday failure pattern —
    both days have ~2.7x higher error than mid-week days, which
    points directly to insufficient Sunday/Monday training data.

    Args:
        fail: DataFrame with abs_error and day_name columns.
        ax: Matplotlib axes to draw on.
    """
    # Group by day and calculate mean error, then sort worst-first
    day_order = ["Sunday", "Monday", "Tuesday", "Wednesday",
                 "Thursday", "Friday", "Saturday"]
    day_avg = fail.groupby("day_name")["abs_error"].mean().reindex(day_order)

    # Color bars by severity: high = red, medium = orange, low = green
    colors = []
    for v in day_avg:
        if v > 900:
            colors.append("#e24b4a")   # red — high error
        elif v > 500:
            colors.append("#eda100")   # amber — medium
        else:
            colors.append("#1baf7a")   # green — low error

    bars = ax.bar(day_avg.index, day_avg.values, color=colors,
                  width=0.6, zorder=2)

    # Add value labels on top of each bar
    for bar, val in zip(bars, day_avg.values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 15,
                str(round(val)),
                ha="center", va="bottom", fontsize=10, color="#52514e")

    ax.set_title("Average error by day of week — failure analysis", fontsize=13)
    ax.set_xlabel("Day", fontsize=11)
    ax.set_ylabel("Average absolute error (pickups)", fontsize=11)
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)

    # Add a note explaining the finding
    ax.text(0.98, 0.97,
            "Sun/Mon: ~2.7x higher error\nthan mid-week days",
            transform=ax.transAxes, fontsize=9,
            color="#e24b4a", ha="right", va="top")


def chart4_error_by_hour(fail: pd.DataFrame, ax: plt.Axes) -> None:
    """
    Bar chart: average absolute error grouped by hour of day.

    Why this chart: reveals the evening peak failure pattern —
    hours 17-22 (5-10 PM) are consistently the hardest to predict,
    pointing to demand volatility that current features can't capture.

    Args:
        fail: DataFrame with abs_error and pickup_hour columns.
        ax: Matplotlib axes to draw on.
    """
    fail = fail.copy()
    fail["hour"] = fail["pickup_hour"].dt.hour
    hour_avg = fail.groupby("hour")["abs_error"].mean()

    colors = []
    for v in hour_avg:
        if v > 900:
            colors.append("#e24b4a")
        elif v > 600:
            colors.append("#eda100")
        else:
            colors.append("#1baf7a")

    bars = ax.bar(hour_avg.index, hour_avg.values, color=colors,
                  width=0.7, zorder=2)

    ax.set_title("Average error by hour of day — failure analysis", fontsize=13)
    ax.set_xlabel("Hour of day (0 = midnight, 17 = 5 PM)", fontsize=11)
    ax.set_ylabel("Average absolute error (pickups)", fontsize=11)
    ax.set_xticks(range(0, 24))
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)

    # Highlight the peak problem zone
    ax.axvspan(16.5, 22.5, alpha=0.07, color="#e24b4a", zorder=1)
    ax.text(19.5, hour_avg.max() * 0.95,
            "5–10 PM\npeak zone",
            ha="center", fontsize=9, color="#e24b4a")


def main():
    preds_path = "Data/model_predictions.csv"
    fail_path = "Data/failure_analysis.csv"

    try:
        preds, fail = load_data(preds_path, fail_path)
        print("Data loaded successfully.")

        os.makedirs("Outputs", exist_ok=True)

        # ==========================
        # Chart 1: Actual vs Linear Regression
        # ==========================
        fig, ax = plt.subplots(figsize=(10, 5))
        chart1_actual_vs_lr(preds, ax)
        plt.tight_layout()
        plt.savefig("Outputs/chart1_actual_vs_lr.png", dpi=150, bbox_inches="tight")
        plt.show()
        plt.close(fig)

        # ==========================
        # Chart 2: All Models
        # ==========================
        fig, ax = plt.subplots(figsize=(10, 5))
        chart2_all_models(preds, ax)
        plt.tight_layout()
        plt.savefig("Outputs/chart2_all_models.png", dpi=150, bbox_inches="tight")
        plt.show()
        plt.close(fig)

        # ==========================
        # Chart 3: Error by Day
        # ==========================
        fig, ax = plt.subplots(figsize=(10, 5))
        chart3_error_by_day(fail, ax)
        plt.tight_layout()
        plt.savefig("Outputs/chart3_error_by_day.png", dpi=150, bbox_inches="tight")
        plt.show()
        plt.close(fig)

        # ==========================
        # Chart 4: Error by Hour
        # ==========================
        fig, ax = plt.subplots(figsize=(10, 5))
        chart4_error_by_hour(fail, ax)
        plt.tight_layout()
        plt.savefig("Outputs/chart4_error_by_hour.png", dpi=150, bbox_inches="tight")
        plt.show()
        plt.close(fig)

        print("\nAll charts generated successfully!")
        print("Charts saved in the Outputs folder.")

    except FileNotFoundError as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()