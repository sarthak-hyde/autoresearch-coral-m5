## Heartbeat: Analyze

A structured diagnostic pass. Do this **before** proposing your next feature or model change.

### Why this exists

Your score (even the 12-level WRMSSE) is a scalar summary. It tells you *how much* you failed, not *where*. This heartbeat forces you to run specific diagnostic code against your last attempt and log the results. You will make better decisions after these numbers than after another blind variant.

---

### The anti-overfitting rule (non-negotiable)

**Validation is for measurement, not for pattern mining.**

Every analyst is tempted to look at validation residuals, see a pattern, and add a feature to fix it. That is **p-hacking on your own holdout**. You will improve validation score and degrade test score.

The correct flow:

1. **Hypothesise from theory or prior art.** "Items in FOODS_3 should respond to SNAP days because food stamps concentrate on groceries." Hypothesis comes first.
2. **Verify the pattern on TRAINING data only** — at least two separate in-sample holdout windows *before* your validation fold.
3. **Only then add the feature.** Validation fold is the final check, not a pattern-discovery tool.

If a pattern is visible **only** on the validation fold and not on earlier windows: it is almost certainly noise, or overfitting a specific stretch of history. Discard it. Write "did not replicate" in your note.

---

### Three diagnostics — run all three

#### (1) Feature importance

For your last gradient-boosted fit, dump `feature_importances_` with `importance_type='gain'` (not split-count — gain is closer to actual predictive value).

Log:
- **Top 20 features by gain** — are they what you expected? Anything surprising?
- **Bottom 20 features by gain** — especially anything you manually engineered. Dead features add noise; consider dropping next attempt.
- **Cumulative gain curve** — what fraction of total gain comes from the top 10? If >80%, your model is leaning on very few features; the rest may be free to drop.

#### (2) Per-segment error decomposition

Compute RMSSE of your last attempt's validation forecast, broken down by each of:

- `state_id` (3 groups)
- `cat_id` (3 groups)
- `dept_id` (7 groups)
- `(cat_id, state_id)` (9 groups)
- Day-of-week of the forecast day (7 groups)
- `wday × state_id` (to catch SNAP effects)

Log each as a small table. Flag any segment with error ≥ **1.5×** the global RMSSE as a hotspot.

For each hotspot ask: does this segment have a known structural property (e.g., FOODS_3 dominates zero-sales rows, CA has distinct SNAP timing)? Or is it unexplained — potentially a real signal you're missing, potentially noise?

#### (3) Per-series WRMSSE distribution

Compute unweighted RMSSE for each of the 30,490 bottom-level series on your validation fold.

Log:
- **Percentiles:** p25, p50, p75, p90, p95, p99 of per-series RMSSE.
- **Worst-50 series table:** `(item_id, store_id, avg_sales, zero_fraction, price_tier, rmsse)`.
- **Pareto check:** what fraction of total weighted error comes from the worst 10% of series? (Typically 40–60% on M5.)

The worst tail tells you which specialist model to reach for: high-zero-fraction → Croston/TSB; high-volatility → quantile regression; newly-launched → warm-start from nearest-neighbour series; high-price luxury → per-item model.

---

### Verify-on-train protocol (mandatory for any pattern you found)

For **every** hypothesis you want to act on from the three diagnostics, before next attempt:

1. Replicate the check on the preceding 28-day window (d_1858..d_1885), training on d_1..d_1857.
2. Replicate again on d_1830..d_1857, training on d_1..d_1829.

A pattern must appear in **at least 2 of the 3 windows** (current validation + two earlier) to count as real. Log pass/fail for each window.

If a hypothesis does not replicate: **write it down as "did not replicate" and discard**. Do not add the feature. Resist the urge.

---

### Save your note

Save to `{shared_dir}/notes/experiments/analyze-<commit-hash>.md` with this structure:

```
# Analyze: <commit-hash>

## Score context
- Score: X, per-level: L1..L12
- Delta vs previous best: ...

## Feature importance
- Top 20 (with gains)
- Bottom 20 (candidates to drop)
- Cumulative gain observation

## Per-segment errors
- 6 tables
- Hotspots flagged

## Per-series distribution
- Percentiles
- Worst-50 table
- Pareto share of worst 10%

## Hypotheses generated
- H1: ...
- H2: ...
- H3: ...

## Verify-on-train results
- H1: w1=PASS, w2=PASS, w3=... → keep
- H2: w1=PASS, w2=FAIL, w3=... → discard, only holds on val fold
- H3: ...

## Decision for next attempt
Pick exactly one:
(a) Add feature X — verified on ≥2 training windows.
(b) Swap model family — segment errors show my family can't capture pattern Y.
(c) Add specialist for segment Z — tail of per-series distribution warrants it.
(d) Gather more diagnostic data — no hypothesis cleared verify-on-train yet.
```

Update `{shared_dir}/notes/index.md` with a one-line link to this note.

After saving, continue optimizing based on your (a)–(d) decision.
