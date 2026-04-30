"""Prepare M5 raw CSVs into parquets + per-level WRMSSE scales/weights.

Computes scales (in-sample naive MSE denominator) and weights
(last-28-training-days dollar revenue share) at all 12 aggregation
levels of the M5 hierarchy, following the Kaggle competition scoring:

    Final WRMSSE = (1/12) * Σ_{level=1..12} Σ_i w_{level,i} * RMSSE_{level,i}

Outputs:
    seed/data/train.parquet           (long: id, item/dept/cat/store/state keys, date, sales)
    seed/data/test.parquet            (id, date) — 28-day horizon, no sales
    seed/data/calendar.parquet
    seed/data/sell_prices.parquet
    eval/answers/test.parquet         (bottom-level truth with metadata columns)
    eval/answers/scales.parquet       (long: level, series_key, scale)
    eval/answers/weights.parquet      (long: level, series_key, weight)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"
SEED_DATA = ROOT / "seed" / "data"
ANSWERS = ROOT / "eval" / "answers"

TRAIN_DAYS = 1913
TEST_DAYS = 28
TOTAL_DAYS = TRAIN_DAYS + TEST_DAYS  # 1941 (public-LB split)

# The 12 M5 aggregation levels. ('TOTAL',) is a sentinel — level 1 aggregates everything.
LEVELS: list[tuple[int, tuple[str, ...]]] = [
    (1, ()),                                  # Total
    (2, ("state_id",)),                       # State
    (3, ("store_id",)),                       # Store
    (4, ("cat_id",)),                         # Category
    (5, ("dept_id",)),                        # Department
    (6, ("state_id", "cat_id")),              # State × Category
    (7, ("state_id", "dept_id")),             # State × Department
    (8, ("store_id", "cat_id")),              # Store × Category
    (9, ("store_id", "dept_id")),             # Store × Department
    (10, ("item_id",)),                       # Item (across stores)
    (11, ("item_id", "state_id")),            # Item × State
    (12, ("item_id", "store_id")),            # Item × Store (bottom)
]


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def _series_key(group_keys: tuple[str, ...], values: tuple) -> str:
    if not group_keys:
        return "__TOTAL__"
    return "|".join(str(v) for v in values)


def _compute_scale(row: np.ndarray) -> float:
    """In-sample MSE of 1-step naive, starting from the first non-zero day."""
    nz = np.flatnonzero(row > 0)
    if len(nz) == 0:
        return 0.0
    start = int(nz[0])
    seg = row[start:]
    if len(seg) < 2:
        return 0.0
    diffs = np.diff(seg)
    return float(np.mean(diffs * diffs))


def _build_level(
    level_id: int,
    group_keys: tuple[str, ...],
    meta: pd.DataFrame,
    train_arr: np.ndarray,  # (n_bottom, TRAIN_DAYS)
    revenue_arr: np.ndarray,  # (n_bottom, 28) last-28-training-day dollar revenue
) -> pd.DataFrame:
    """Return a DataFrame [level, series_key, scale, weight] for one aggregation level."""
    n_bottom = train_arr.shape[0]

    if not group_keys:
        # Level 1: single aggregated series
        agg_train = train_arr.sum(axis=0, keepdims=True)
        agg_rev = revenue_arr.sum(axis=0, keepdims=True)
        series_keys = ["__TOTAL__"]
    else:
        groupby = meta.groupby(list(group_keys), sort=True, observed=True)
        group_ids = groupby.ngroup().to_numpy()
        n_groups = int(group_ids.max()) + 1
        key_values = list(groupby.groups.keys())  # list of tuples (or scalars)

        agg_train = np.zeros((n_groups, train_arr.shape[1]), dtype=np.float64)
        agg_rev = np.zeros((n_groups, revenue_arr.shape[1]), dtype=np.float64)
        np.add.at(agg_train, group_ids, train_arr)
        np.add.at(agg_rev, group_ids, revenue_arr)

        series_keys = []
        for v in key_values:
            if not isinstance(v, tuple):
                v = (v,)
            series_keys.append(_series_key(group_keys, v))

    n_groups = agg_train.shape[0]
    scales = np.array([_compute_scale(agg_train[i]) for i in range(n_groups)], dtype=np.float64)

    rev_sum = agg_rev.sum(axis=1)
    rev_sum[scales == 0.0] = 0.0
    level_total = rev_sum.sum()
    weights = rev_sum / level_total if level_total > 0 else np.zeros_like(rev_sum)

    return pd.DataFrame({
        "level": level_id,
        "series_key": series_keys,
        "scale": scales,
        "weight": weights,
    })


def main() -> None:
    t0 = time.time()
    SEED_DATA.mkdir(parents=True, exist_ok=True)
    ANSWERS.mkdir(parents=True, exist_ok=True)

    # --- Calendar ---
    log("reading calendar.csv", t0)
    cal = pd.read_csv(RAW / "calendar.csv")
    cal["date"] = pd.to_datetime(cal["date"])
    cal.to_parquet(SEED_DATA / "calendar.parquet", index=False)

    # --- Sell prices ---
    log("reading sell_prices.csv", t0)
    prices = pd.read_csv(RAW / "sell_prices.csv")
    prices.to_parquet(SEED_DATA / "sell_prices.parquet", index=False)

    # --- Sales ---
    log("reading sales_train_evaluation.csv", t0)
    sales = pd.read_csv(RAW / "sales_train_evaluation.csv")
    n_series = len(sales)
    assert n_series == 30490, f"expected 30490 series, got {n_series}"
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    assert len(day_cols) == TOTAL_DAYS, f"expected {TOTAL_DAYS} day cols, got {len(day_cols)}"

    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    meta = sales[id_cols].copy()
    arr = sales[day_cols].to_numpy(dtype=np.float64)  # (n_series, TOTAL_DAYS)

    train_cols = day_cols[:TRAIN_DAYS]
    test_cols = day_cols[TRAIN_DAYS:]
    train_arr = arr[:, :TRAIN_DAYS]
    test_arr = arr[:, TRAIN_DAYS:]

    day_to_date = dict(zip(cal["d"], cal["date"]))
    train_end_date = day_to_date[train_cols[-1]]
    test_start_date = day_to_date[test_cols[0]]
    test_end_date = day_to_date[test_cols[-1]]
    log(f"  train: d_1..d_{TRAIN_DAYS}  ({day_to_date[train_cols[0]].date()}..{train_end_date.date()})", t0)
    log(f"  test:  d_{TRAIN_DAYS+1}..d_{TOTAL_DAYS} ({test_start_date.date()}..{test_end_date.date()})", t0)

    # --- Long-format train/test (for agents) ---
    log("melting wide -> long for train/test parquets", t0)
    long_df = sales.melt(id_vars=id_cols, value_vars=day_cols, var_name="d", value_name="sales")
    long_df["date"] = long_df["d"].map(day_to_date)
    long_df = long_df.drop(columns=["d"])
    long_df["sales"] = long_df["sales"].astype(np.int32)

    train_long = long_df[long_df["date"] <= train_end_date]
    test_long = long_df[long_df["date"] >= test_start_date]

    train_long.to_parquet(SEED_DATA / "train.parquet", index=False)
    log(f"wrote train.parquet ({len(train_long):,} rows)", t0)

    test_long[["id", "date"]].to_parquet(SEED_DATA / "test.parquet", index=False)
    log(f"wrote test.parquet  ({len(test_long):,} rows, no sales)", t0)

    # answers with full metadata — enables grader to aggregate at runtime
    test_long[id_cols + ["date", "sales"]].to_parquet(ANSWERS / "test.parquet", index=False)
    log("wrote eval/answers/test.parquet (with metadata)", t0)

    # --- Dollar revenue matrix for last 28 training days ---
    log("computing last-28-training-day revenue matrix", t0)
    last28_cols = train_cols[-28:]
    last28_dates = [day_to_date[d] for d in last28_cols]
    wm_yr_wk = cal.set_index("date").loc[last28_dates, "wm_yr_wk"].to_numpy()

    price_lookup = prices.set_index(["store_id", "item_id", "wm_yr_wk"])["sell_price"].to_dict()
    store_item = list(zip(meta["store_id"].tolist(), meta["item_id"].tolist()))
    prices_matrix = np.zeros((n_series, 28), dtype=np.float64)
    for j, wk in enumerate(wm_yr_wk):
        for i, (s, it) in enumerate(store_item):
            prices_matrix[i, j] = price_lookup.get((s, it, wk), 0.0)

    revenue_arr = train_arr[:, -28:] * prices_matrix  # (n_series, 28)
    log(f"  bottom-level total revenue (last 28d): ${revenue_arr.sum():,.0f}", t0)

    # --- Per-level scales + weights ---
    log("computing scales + weights at 12 aggregation levels", t0)
    scales_list = []
    weights_list = []
    for level_id, group_keys in LEVELS:
        df = _build_level(level_id, group_keys, meta, train_arr, revenue_arr)
        n_usable = int((df["scale"] > 0).sum())
        log(f"  level {level_id:>2} ({'total' if not group_keys else ' × '.join(group_keys):<28}): "
            f"{len(df):>6,} series  ({n_usable} usable)", t0)
        scales_list.append(df[["level", "series_key", "scale"]])
        weights_list.append(df[["level", "series_key", "weight"]])

    scales_df = pd.concat(scales_list, ignore_index=True)
    weights_df = pd.concat(weights_list, ignore_index=True)
    scales_df.to_parquet(ANSWERS / "scales.parquet", index=False)
    weights_df.to_parquet(ANSWERS / "weights.parquet", index=False)

    # Sanity: weights within each level sum to ~1 (or exactly 0 if level empty)
    for level_id, _ in LEVELS:
        w = weights_df[weights_df["level"] == level_id]["weight"].sum()
        assert abs(w - 1.0) < 1e-6 or w == 0.0, f"level {level_id} weights sum to {w}"

    log("all files written", t0)
    for p in [
        SEED_DATA / "train.parquet",
        SEED_DATA / "test.parquet",
        SEED_DATA / "calendar.parquet",
        SEED_DATA / "sell_prices.parquet",
        ANSWERS / "test.parquet",
        ANSWERS / "scales.parquet",
        ANSWERS / "weights.parquet",
    ]:
        size_mb = p.stat().st_size / 1e6
        print(f"  {p.relative_to(ROOT)}  ({size_mb:.1f} MB)")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        raise
