---
name: feature-engineering
description: "Build exogenous features in blocks (calendar, cyclicity, pricing). Add a block, measure lift, keep/drop, then combine surviving features via ratios/products guided by tree feature importance."
---

# Feature Engineering

Squeeze signal out of exogenous variables. Don't dump every feature you can think of into the model — work in **blocks**, measure, and iterate.

## When to Use

- You have exogenous variables (calendar, prices, promotions, weather, etc.) beyond the target's own history.
- Your model is a tree ensemble (XGBoost, LightGBM, CatBoost) — feature importance is reliable and cheap to read.
- You've exhausted the easy lag/rolling features and need to go deeper.

## Core Loop: Feature Blocks

Work one **block** at a time. A block is 3–5 related features that share a hypothesis.

1. **Baseline.** Record your current score.
2. **Add one block.** Implement 3–5 features from a single family.
3. **Measure lift.** Re-eval. Compare to baseline.
   - **No lift (or regression):** drop the entire block. Don't keep "just one feature from it" — you haven't earned the complexity.
   - **Lift:** keep the block. Note which individual features have high importance, drop the dead ones.
4. **Read feature importance.** For LightGBM: `model.feature_importance(importance_type="gain")`. For XGBoost: `model.get_score(importance_type="gain")`. Rank features — the bottom half of the block is almost always prunable.
5. **Go deeper inside the surviving features.** Build combinations (next section) from the top-importance survivors only.
6. **Pick the next block.** Repeat.

## Three Main Blocks

### 1. Event Calendar
Holiday / promotion / one-off events. The raw "event" column alone is weak — distance and interaction are where the signal lives.
- Event name / type as categorical
- `days_to_next_event`, `days_since_last_event`
- Per-event-type indicator (holiday vs sporting vs religious vs cultural)
- Event × category / department interactions (not every event moves every product)

### 2. Cyclicity (weekly / monthly / yearly)
Seasonality the model should see explicitly.
- Weekly: day-of-week (categorical), is_weekend
- Monthly: day-of-month, week-of-month, is_month_start/end
- Yearly: week-of-year, month, quarter, sin/cos(2π·day_of_year/365)
- Same-weekday-lagged means (mean of last K same-weekdays)

### 3. Pricing
Raw price is a weak feature alone — ratios and deltas carry the signal.
- `sell_price` raw
- `price_change_1w`, `price_change_4w` (momentum / promo detection)
- `price_rel_dept_median`, `price_rel_dept_max` (positioning within peers)
- `days_since_price_change` (promo onset proxy)
- `price_rel_state_mean` (cross-geography positioning)

## Feature Combinations

Once you've found which individual features have importance, **combine the top survivors**:
- **Ratios (`a / b`):** price / price_rolling_mean, sales_lag_7 / sales_lag_28, event_days / week
- **Products (`a * b`):** snap × is_food, event × category, price_change × days_since_release
- **Differences (`a - b`):** price - price_lag_4w, wday_mean - monthly_mean

Don't cross features blindly — combine only from the high-importance survivors. A ratio of two dead features is still dead.

## Rules of Thumb

- **Block integrity.** If the whole block adds zero lift, drop it all. Resist keeping "just one" unless that feature also survives on its own (re-test).
- **Importance is not causation.** A feature can have high importance and no out-of-sample lift (leakage, memorization). Lift on a held-out fold is the only ground truth.
- **Cap block size.** More than ~5 new features per iteration makes attribution impossible.
- **Record the outcome.** For every block tested, note in `{shared_dir}/notes/experiments/`: block name, features tried, baseline score, new score, kept/dropped, top importance ranks. Other agents save time.
- **Don't stack blocks blindly.** Two blocks that individually help can collide (redundant signal). Always re-test the surviving combination.
