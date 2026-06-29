"""Write a synthetic 'recorded' CORAL run to ./results so the Live Autoresearch
dashboard has data to show without spending API credits or running agents.

It mimics the on-disk layout `coral start` produces:
    results/<task>/<run>/.coral/config.yaml
    results/<task>/<run>/.coral/public/attempts/<commit_hash>.json

The frontend's local API route (/api/coral-live) reads these directly.

Usage (from the coral repo root):
    uv run python tools/make_demo_run.py
"""

from __future__ import annotations

import json
import os
import secrets
from datetime import datetime, timedelta, timezone

TASK_SLUG = "retail-demand-forecasting-21-day-horizon-wmape"
RUN_KEY = datetime.now().strftime("%Y-%m-%d_%H%M%S")

CONFIG_YAML = """task:
  name: "Retail Demand Forecasting (21-day horizon, wMAPE)"
grader:
  direction: minimize
agents:
  count: 3
  model: opus
"""

# (agent, family/title, score, status). Lower wMAPE is better; the sequence
# intentionally includes regressions and one crash so the "revert to best"
# story lands.
ATTEMPTS = [
    ("agent-1", "Baseline: per-SKU 28-day moving average", 35.87, "scored"),
    ("agent-2", "Seasonal naive (weekly) per SKU", 31.40, "scored"),
    ("agent-1", "ETS (additive trend + weekly seasonality)", 33.10, "scored"),
    ("agent-3", "LightGBM global, lags 7/14/28 + calendar", 27.95, "scored"),
    ("agent-2", "LightGBM + promo flags + rolling means", 26.80, "scored"),
    ("agent-1", "XGBoost global, same features", 28.40, "scored"),
    ("agent-3", "LightGBM Tweedie loss for intermittency", 26.10, "scored"),
    ("agent-2", "ARIMA per high-volume SKU", 34.00, "scored"),
    ("agent-1", "LightGBM + rolling 7/28 means, tuned depth", 25.30, "scored"),
    ("agent-3", "Chronos zero-shot", 29.50, "scored"),
    ("agent-3", "Chronos fine-tune (T5-small)", 25.90, "scored"),
    ("agent-1", "LightGBM tuned (Optuna, 200 trials)", 24.60, "scored"),
    ("agent-2", "Feature-store refactor (build error)", None, "crashed"),
    ("agent-2", "XGBoost + lag interactions", 24.90, "scored"),
    ("agent-3", "Ensemble: LightGBM + Chronos fine-tune", 23.80, "scored"),
    ("agent-1", "Ensemble weighted by validation wMAPE", 24.10, "scored"),
    ("agent-3", "Ensemble + per-SKU blend (volume-weighted)", 22.90, "scored"),
]


def main() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    coral_dir = os.path.join(repo_root, "results", TASK_SLUG, RUN_KEY, ".coral")
    attempts_dir = os.path.join(coral_dir, "public", "attempts")
    os.makedirs(attempts_dir, exist_ok=True)

    with open(os.path.join(coral_dir, "config.yaml"), "w") as f:
        f.write(CONFIG_YAML)

    base = datetime.now(timezone.utc) - timedelta(minutes=len(ATTEMPTS) * 3)
    parent = None
    for i, (agent, title, score, status) in enumerate(ATTEMPTS):
        commit = secrets.token_hex(20)
        ts = (base + timedelta(minutes=i * 3)).isoformat()
        feedback = (
            f"wMAPE: {score:.3f}% | rows: 1260 | actual volume: 47440"
            if score is not None
            else "Evaluation failed: build error in feature store"
        )
        record = {
            "commit_hash": commit,
            "agent_id": agent,
            "title": title,
            "score": score,
            "status": status,
            "parent_hash": parent,
            "timestamp": ts,
            "feedback": feedback,
        }
        with open(os.path.join(attempts_dir, f"{commit}.json"), "w") as f:
            json.dump(record, f, indent=2)
        parent = commit

    scored = [s for *_, s, st in [(a, t, s, st) for a, t, s, st in ATTEMPTS] if s is not None]
    print(f"Wrote recorded run: results/{TASK_SLUG}/{RUN_KEY}/")
    print(f"  attempts: {len(ATTEMPTS)} | baseline: {ATTEMPTS[0][2]} | best: {min(scored)}")
    print("Open the Live Autoresearch page (local source) to view it.")


if __name__ == "__main__":
    main()
