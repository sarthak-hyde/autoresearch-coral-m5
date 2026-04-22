"""Baseline solution for the demand forecasting task.

Predicts daily units per SKU for the 21-day horizon specified in test.csv.
Uses a per-SKU moving-average of the last 28 training days.

Must define run(train_path, test_path) -> pd.DataFrame with columns
[sku, timestamp, units].
"""

import pandas as pd


WINDOW_DAYS = 28


def run(train_path: str, test_path: str) -> pd.DataFrame:
    """Forecast units for every (sku, timestamp) in test.csv.

    Args:
        train_path: Path to training CSV with columns [sku, timestamp, units].
        test_path: Path to test CSV with columns [sku, timestamp] (no units).

    Returns:
        DataFrame with columns [sku, timestamp, units].
    """
    train = pd.read_csv(train_path, parse_dates=["timestamp"])
    test = pd.read_csv(test_path, parse_dates=["timestamp"])

    train = train.sort_values(["sku", "timestamp"])
    last_window = (
        train.groupby("sku")
        .tail(WINDOW_DAYS)
        .groupby("sku")["units"]
        .mean()
        .round()
        .clip(lower=0)
        .astype(int)
    )

    overall_mean = int(round(train["units"].mean()))

    result = test.copy()
    result["units"] = result["sku"].map(last_window).fillna(overall_mean).astype(int)
    result["timestamp"] = result["timestamp"].dt.strftime("%Y-%m-%d")
    return result[["sku", "timestamp", "units"]]
