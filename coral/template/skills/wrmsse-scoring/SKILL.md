---
name: wrmsse-scoring
description: "M5 12-level WRMSSE scoring — hierarchy levels, RMSSE/WRMSSE formulas, per-level weights (28-day revenue share), scale denominators (in-sample naive MSE), and the required time-based validation protocol."
---

# M5 WRMSSE Scoring Reference

Read this before designing a model or a validation scheme. You only submit bottom-level predictions (one row per `id` × `date`, 853,720 rows); the grader aggregates to the 12 levels automatically.

## Aggregation Hierarchy

| Level | Grouping                       | # series |
|-------|--------------------------------|----------|
| 1     | Total                          | 1        |
| 2     | `state_id`                     | 3        |
| 3     | `store_id`                     | 10       |
| 4     | `cat_id`                       | 3        |
| 5     | `dept_id`                      | 7        |
| 6     | `state_id × cat_id`            | 9        |
| 7     | `state_id × dept_id`           | 21       |
| 8     | `store_id × cat_id`            | 30       |
| 9     | `store_id × dept_id`           | 70       |
| 10    | `item_id`                      | 3,049    |
| 11    | `item_id × state_id`           | 9,147    |
| 12    | `item_id × store_id` (bottom)  | 30,490   |

## Formulas

For each series `i` at level `L`:

    RMSSE_i = sqrt( mean_t (y_{i,t} − ŷ_{i,t})² / s_i )

    WRMSSE_L = Σ_i  w_{L,i} · RMSSE_{L,i}

Final score (lower is better):

    WRMSSE = (1/12) · Σ_L  WRMSSE_L

### Weights `w_{L,i}`

Per-level share of **dollar revenue over the last 28 training days**, normalized to sum to 1 within each level. Pre-computed by the grader.

### Scale `s_{L,i}`

In-sample naive one-step MSE of the aggregated series (i.e., mean squared diff of consecutive in-sample values). Pre-computed by the grader.

You do **not** need to recompute weights or scales for the official score — they live in the grader's private directory.

## Approximating WRMSSE Locally

For fast validation on your own holdout you can either:

1. **Recompute properly** — aggregate your predictions at each of the 12 levels, compute per-level RMSSE against your local holdout truth, weight by that fold's 28-day revenue share, average the 12 level scores.
2. **Approximate with unweighted RMSSE** on the bottom level — correlates highly with the official score and is cheap. Good enough for iteration signal; recompute properly before big decisions.

## Validation Protocol (required)

Use a **time-based holdout** that mirrors the test setup. Do **NOT** use a random split — it leaks future information across series.

- Hold out the **last 28 days** of `train.parquet` (d_1886..d_1913). Train on d_1..d_1885 only.
- For robust estimates, use **rolling-origin CV**: multiple 28-day folds stepping backward (e.g. folds ending at T-0, T-28, T-56, T-84). Always train strictly on data earlier than the fold.
- Save per-fold results to `.coral/notes/` so other agents can learn from your experiments.

## Common Pitfalls

- **Random split** → leaks future info across series. Forbidden.
- **Fitting per-series models** → usually too slow for 30,490 series within the 450s grader timeout. Forecast all series in one fit.
- **Over-weighting Level 12** → bottom level is noisy and has the smallest weight share. Higher levels (1–9) dominate the 12-level mean; don't blow them up by being clever on a single series.
- **Validating only on d_1886..d_1913** → pattern-mining on that one fold is p-hacking. If a feature helps only on that fold and not on earlier rolling folds, discard it.
