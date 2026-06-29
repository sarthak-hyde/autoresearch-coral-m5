"""Synthetic retail demand generator for the retail_wmape task.

Produces a realistic daily demand panel with weekly seasonality, mild annual
seasonality, gentle trend, occasional promo spikes, and a mix of high-volume
and intermittent (sparse) SKUs. Deterministic given --seed.

Outputs (relative to the task dir):
- seed/data/train.csv         [sku, timestamp, units]  (history, visible)
- seed/data/test.csv          [sku, timestamp]         (21-day horizon, no units)
- eval/answers/test.csv       [sku, timestamp, units]  (held-out ground truth)

Usage:
    uv run --with numpy --with pandas python tools/gen_data.py
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

HORIZON = 21
HISTORY_DAYS = 540
N_SKUS = 60
END_DATE = "2026-03-31"  # last training day; horizon is the 21 days after


def _sku_profile(rng: np.random.Generator, idx: int) -> dict:
    """Random but plausible per-SKU demand profile."""
    # ~30% of SKUs are intermittent/sparse, the rest are steady movers.
    sparse = rng.random() < 0.3
    if sparse:
        base = rng.uniform(0.4, 3.0)
    else:
        base = rng.uniform(6.0, 60.0)

    return {
        "sku": f"SKU_{idx:03d}",
        "base": base,
        "sparse": sparse,
        # weekend uplift (Fri-Sun heavier for retail)
        "dow_mult": np.array(
            [0.85, 0.8, 0.85, 0.95, 1.15, 1.45, 1.25]  # Mon..Sun
        )
        * rng.uniform(0.9, 1.1, size=7),
        "trend_per_year": rng.uniform(-0.1, 0.45),  # fractional growth/yr
        "annual_amp": rng.uniform(0.05, 0.3),  # annual seasonality amplitude
        "annual_phase": rng.uniform(0, 2 * np.pi),
        "promo_rate": rng.uniform(0.01, 0.06),  # share of days on promo
        "promo_mult": rng.uniform(1.5, 3.0),
        "noise": rng.uniform(0.15, 0.4),  # lognormal-ish noise scale
    }


def _series_for_sku(rng: np.random.Generator, profile: dict, dates: pd.DatetimeIndex) -> np.ndarray:
    n = len(dates)
    day_idx = np.arange(n)
    dow = dates.dayofweek.to_numpy()
    doy = dates.dayofyear.to_numpy()

    level = profile["base"] * (1.0 + profile["trend_per_year"] * (day_idx / 365.0))
    weekly = profile["dow_mult"][dow]
    annual = 1.0 + profile["annual_amp"] * np.sin(
        2 * np.pi * doy / 365.0 + profile["annual_phase"]
    )

    promo = np.where(
        rng.random(n) < profile["promo_rate"], profile["promo_mult"], 1.0
    )

    mean = level * weekly * annual * promo
    # Poisson draw gives integer counts and natural zeros for sparse SKUs.
    units = rng.poisson(np.clip(mean, 0.01, None))
    # extra multiplicative noise for non-sparse to avoid being too clean
    if not profile["sparse"]:
        jitter = rng.lognormal(mean=0.0, sigma=profile["noise"], size=n)
        units = np.round(units * jitter).astype(int)
    return np.clip(units, 0, None).astype(int)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    task_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(task_dir, "seed", "data")
    answers_dir = os.path.join(task_dir, "eval", "answers")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(answers_dir, exist_ok=True)

    end = pd.Timestamp(END_DATE)
    start = end - pd.Timedelta(days=HISTORY_DAYS - 1)
    hist_dates = pd.date_range(start, end, freq="D")
    horizon_dates = pd.date_range(
        end + pd.Timedelta(days=1), periods=HORIZON, freq="D"
    )

    train_rows = []
    test_rows = []
    answer_rows = []

    for i in range(N_SKUS):
        profile = _sku_profile(rng, i)
        full_dates = hist_dates.append(horizon_dates)
        full_units = _series_for_sku(rng, profile, full_dates)

        hist_units = full_units[: len(hist_dates)]
        future_units = full_units[len(hist_dates) :]

        sku = profile["sku"]
        for d, u in zip(hist_dates, hist_units):
            train_rows.append((sku, d.strftime("%Y-%m-%d"), int(u)))
        for d, u in zip(horizon_dates, future_units):
            test_rows.append((sku, d.strftime("%Y-%m-%d")))
            answer_rows.append((sku, d.strftime("%Y-%m-%d"), int(u)))

    train = pd.DataFrame(train_rows, columns=["sku", "timestamp", "units"])
    test = pd.DataFrame(test_rows, columns=["sku", "timestamp"])
    answers = pd.DataFrame(answer_rows, columns=["sku", "timestamp", "units"])

    train.to_csv(os.path.join(data_dir, "train.csv"), index=False)
    test.to_csv(os.path.join(data_dir, "test.csv"), index=False)
    answers.to_csv(os.path.join(answers_dir, "test.csv"), index=False)

    print(
        f"Wrote train={len(train)} rows, test={len(test)} rows, "
        f"answers={len(answers)} rows across {N_SKUS} SKUs.\n"
        f"History {start.date()}..{end.date()} | "
        f"horizon {horizon_dates[0].date()}..{horizon_dates[-1].date()}\n"
        f"Total horizon volume = {int(answers['units'].sum())} units"
    )


if __name__ == "__main__":
    main()
