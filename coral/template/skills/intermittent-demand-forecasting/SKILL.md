---
name: intermittent-demand-forecasting
description: "Per-series lightweight methods for the L10–L12 intermittent-demand ceiling on M5. Classification by ADI/CV², vectorized Croston / SBA / TSB / ADIDA, hurdle (two-stage) models, and rules for blending with a global LGBM."
---

# Intermittent-Demand Forecasting

Targets the **L10–L12 ceiling** (item, item×state, item×store). A single global LGBM plateaus on intermittent series around RMSSE ≈ 0.85 at those levels because the loss is dominated by series with long zero stretches and noisy counts — the global model smooths them toward a wrong mean. Per-series classical methods are cheap, different in failure mode, and specifically designed for this regime.

## When to Use

- Your leaderboard shows L1–L9 much better than L10–L12 (typical global-LGBM profile).
- A majority of bottom series have **zero-fraction > 50%** over the last 28 days.
- You want a blend component that is *uncorrelated* with your tree-based model.

Do **not** replace a global model with per-series methods — classical wins at L10–L12 but loses at L1–L9. Use as an ensemble component, weighted by diagnostics.

## Critical: "Per-Series" ≠ Python Loop

The 450s grader budget kills any naive `for series in series: fit(series)` loop over 30,490 series. Every method in this skill **must be vectorized across series**: treat the sales matrix as `(n_series, n_days)` and run the recursion once, stepping over time. A Python-level loop is only acceptable over **time** (≤1,913 iterations), never over **series** (30,490 iterations).

Budget target: all classical components combined ≤ 30s. If a method cannot be vectorized into `(n_series, n_days)` form, it is too heavy for this task.

## Step 1 — Classify Every Series

Two standard diagnostics, computed once on the training window per series:

    p_i = count(sales_{i,t} > 0) / T                   # active fraction
    ADI_i = T / count(sales_{i,t} > 0)                  # avg inter-demand interval
    demand_i = sales_{i,t} where sales_{i,t} > 0        # non-zero values only
    CV2_i = (std(demand_i) / mean(demand_i))**2         # squared CV of non-zeros

Syntetos–Boylan–Croston classification (standard in the intermittent literature):

| Regime         | ADI     | CV²     | Recommended method          |
|----------------|---------|---------|-----------------------------|
| **Smooth**     | < 1.32  | < 0.49  | Global LGBM (don't override)|
| **Erratic**    | < 1.32  | ≥ 0.49  | Global LGBM + Tweedie loss  |
| **Intermittent** | ≥ 1.32 | < 0.49 | Croston / SBA               |
| **Lumpy**      | ≥ 1.32  | ≥ 0.49  | TSB or hurdle               |

Store `regime_i` as a per-series feature — both for routing inside the ensemble and as an LGBM input.

## Step 2 — Lightweight Per-Series Methods

### Croston / SBA (the workhorse for intermittent)

Decompose history into non-zero demand sizes `z` and inter-arrival intervals `p`. Exponentially smooth each independently, forecast = `z_hat / p_hat`. SBA multiplies by `(1 − α/2)` to correct Croston's positive bias.

Vectorized sketch (all 30,490 series at once):

    # sales: (N, T) numpy array
    alpha = 0.1
    z = np.zeros(N); p = np.zeros(N); q = np.zeros(N)  # last-demand gap
    # init from first non-zero per series
    ...
    for t in range(T):                     # loop over TIME, not series
        mask = sales[:, t] > 0
        q[~mask] += 1
        z[mask] = alpha * sales[mask, t] + (1 - alpha) * z[mask]
        p[mask] = alpha * (q[mask] + 1)    + (1 - alpha) * p[mask]
        q[mask] = 0
    forecast = z / np.maximum(p, 1e-9)
    forecast_sba = forecast * (1 - alpha / 2)   # bias correction

One 28-day flat forecast per series. Extend to per-day by overlaying a weekly profile (see Step 3).

### TSB (Teunter–Syntetos–Babai)

Smooths **demand probability** `d` instead of inter-arrival interval. Better for lumpy regimes and reacts to *obsolescence* (series that have died):

    for t in range(T):
        mask = sales[:, t] > 0
        d = np.where(mask, beta + (1 - beta) * d, (1 - beta) * d)
        z[mask] = alpha * sales[mask, t] + (1 - alpha) * z[mask]
    forecast_tsb = d * z

`beta ≈ 0.1`, `alpha ≈ 0.1` is the standard starting point.

### ADIDA (Aggregate–Disaggregate)

Aggregate each series to a coarser bucket (e.g. weekly), forecast on the smoother aggregate, disaggregate back to daily with a weekday profile. The temporal aggregation hides the sparsity, so even a plain exponential smoother works. Cheap and robust — a good ensemble ingredient.

### Seasonal-Naive-Weekly with Weekday Profile

Already the seed baseline (~1.55). Don't skip — it's a valid component for series where nothing more clever wins.

## Step 3 — Two-Stage Hurdle (Often Beats Pure Classical)

Predict sparsity and magnitude separately:

1. **Stage A (probability of a sale).** Logistic LGBM on `y > 0`. Global model, all features, single fit.
2. **Stage B (magnitude | sale occurred).** Regression LGBM trained **only on rows where `y > 0`**, Tweedie or log-link.
3. **Combine.** `ŷ = P(y>0) · E[y|y>0]`.

Global in cost (two LGBMs), but aligned with the intermittent generative process. Often closes most of the L10–L12 gap on its own. A "per-series" touch: calibrate Stage A's threshold per `regime_i` bucket, not globally.

## Step 4 — Blend with the Global Model

Never ship a flat average. Weight the classical component **by series diagnostics** so it only dominates where it should:

    # per-series blend weight for the classical component
    w_classical = np.clip(zero_fraction_last_28d - 0.4, 0, 0.6)
    # → 0 weight for dense series, up to 0.6 for mostly-zero series
    ŷ = (1 - w_classical) * ŷ_lgbm + w_classical * ŷ_classical

Variants to try (in order):
1. Weight by **zero-fraction** (cheapest, usually works).
2. Weight by **regime bucket** (fixed table: smooth→0, erratic→0.1, intermittent→0.4, lumpy→0.5).
3. Per-series **per-fold** optimal weight, **clipped and smoothed** across regime groups (avoids overfitting to one series' fold noise).

Scalar global weights overfit to a single fold — don't tune them.

## Step 5 — Validate Per Level, Not Just Overall

A component that improves WRMSSE overall can regress L1 or L2 (the biggest-weight levels). Always report the per-level breakdown before accepting an ensemble:

- Compute RMSSE at each of the 12 levels on the holdout fold.
- Accept the blend only if it beats **both** components at a majority of levels **and** does not regress L1 by more than ε.
- Intermittent methods help L10–L12 and sometimes L8–L9; they rarely help L1–L5. That's fine — the blend picks up the complementary levels from the global model.

Save the per-level profile to `{shared_dir}/notes/experiments/` with the attempt hash so other agents can compare.

## Common Pitfalls

- **Python loop over 30,490 series.** The #1 killer. Loop over time only.
- **Fitting `alpha` per series.** 30,490 × grid search = over budget. Use a fixed `alpha ≈ 0.1` or fit one `alpha` per regime bucket (4 values total).
- **Forecasting a flat 28-day value.** Overlay a weekday profile (ratio of each wday's mean to the overall mean, computed per store or per dept) to recover within-week shape.
- **Zero-inflation without hurdle.** `log1p(y)` regression on sparse targets is worse than a proper two-stage model; don't conflate them.
- **Evaluating only on WRMSSE.** A component can be a great blend ingredient even if its *standalone* WRMSSE is worse — diversity matters more than solo score. Track per-level RMSSE and inter-model correlation, not just the final number.
- **Obsolescence blindness.** Items discontinued mid-history should forecast near zero. TSB handles this; Croston does not.
