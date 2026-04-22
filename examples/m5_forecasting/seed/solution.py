"""Baseline solution for M5 Forecasting - Accuracy task (28-day horizon).

Seasonal-naive-weekly baseline: for each series, repeat the last 7 training
days across the 28-day horizon (i.e. 4 weekly tiles). This is the M5 paper's
reference naive baseline and typically scores WRMSSE ~1.55.

Contract:
    run(train_path, test_path, calendar_path, sell_prices_path) -> pd.DataFrame

The returned DataFrame must have columns [id, date, sales] with one row
for every (id, date) pair in test.parquet (30,490 series × 28 days =
853,720 rows). Sales must be non-negative numeric.
"""

import pandas as pd


HORIZON = 28
SEASON = 7


def run(
    train_path: str,
    test_path: str,
    calendar_path: str,
    sell_prices_path: str,
) -> pd.DataFrame:
    train = pd.read_parquet(train_path, columns=["id", "date", "sales"])
    test = pd.read_parquet(test_path)

    train = train.sort_values(["id", "date"])
    last_week = train.groupby("id").tail(SEASON).copy()
    last_week["pos"] = last_week.groupby("id").cumcount()  # 0..6 per series

    test = test.sort_values(["id", "date"]).reset_index(drop=True)
    test["pos"] = test.groupby("id").cumcount() % SEASON  # tile 0..6 across 28 days

    preds = test.merge(
        last_week[["id", "pos", "sales"]], on=["id", "pos"], how="left"
    )
    preds["sales"] = preds["sales"].fillna(0).clip(lower=0)
    return preds[["id", "date", "sales"]]
