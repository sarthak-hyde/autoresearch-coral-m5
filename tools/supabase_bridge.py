"""CORAL -> Supabase bridge.

Polls a run's `.coral/public/attempts/` directory and upserts the run and its
scored attempts into Supabase (tables: coral_run, coral_attempt) so the
adc-nextjs-fe dashboard can render the run live (via realtime) and replay it
later.

No new dependencies: uses CORAL's own attempt reader + httpx (a CORAL dep).

Env:
    SUPABASE_URL                 e.g. https://xxxx.supabase.co
    SUPABASE_SERVICE_ROLE_KEY    service-role key (server-side only)

Usage (from the coral repo root):
    # auto-detect the latest run under ./results
    uv run python tools/supabase_bridge.py --results-dir ./results

    # or point straight at a run's .coral dir
    uv run python tools/supabase_bridge.py --coral-dir results/<task>/<run>/.coral

    # one-shot push (no polling) — handy for pushing a finished/recorded run
    uv run python tools/supabase_bridge.py --coral-dir ... --once
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import httpx
import yaml

from coral.hub.attempts import read_attempts


def _resolve_coral_dir(args: argparse.Namespace) -> Path:
    if args.coral_dir:
        return Path(args.coral_dir).resolve()

    results = Path(args.results_dir).resolve()
    if not results.is_dir():
        sys.exit(f"results dir not found: {results}")

    # Pick the most recently modified <task>/<run>/.coral
    candidates = sorted(
        results.glob("*/*/.coral"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        sys.exit(f"no runs found under {results}")
    return candidates[0].resolve()


def _metric_from_name(name: str) -> str:
    low = name.lower()
    if "wmape" in low:
        return "wMAPE"
    if "wrmsse" in low:
        return "WRMSSE"
    if "mape" in low:
        return "MAPE"
    if "rmse" in low:
        return "RMSE"
    return "score"


def _family_from_title(title: str) -> str:
    t = (title or "").lower()
    table = [
        ("ensemble", "Ensemble"),
        ("chronos", "Chronos"),
        ("lightgbm", "LightGBM"),
        ("lgbm", "LightGBM"),
        ("xgboost", "XGBoost"),
        ("xgb", "XGBoost"),
        ("arima", "ARIMA"),
        ("prophet", "Prophet"),
        ("ets", "ETS"),
        ("seasonal", "Seasonal naive"),
        ("naive", "Naive"),
        ("moving average", "Baseline"),
        ("baseline", "Baseline"),
    ]
    for needle, label in table:
        if needle in t:
            return label
    return "Other"


def _is_manager_alive(coral_dir: Path) -> bool:
    pid_file = coral_dir / "public" / "manager.pid"
    if not pid_file.exists():
        return False
    try:
        pid = int(pid_file.read_text().strip())
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError, ValueError, OSError):
        return False


class SupabaseClient:
    def __init__(self, url: str, key: str) -> None:
        self.base = url.rstrip("/") + "/rest/v1"
        self.headers = {
            "apikey": key,
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }
        self.http = httpx.Client(timeout=30.0)

    def upsert_run(self, row: dict, on_conflict: str) -> str:
        resp = self.http.post(
            f"{self.base}/coral_run",
            params={"on_conflict": on_conflict},
            headers={
                **self.headers,
                "Prefer": "resolution=merge-duplicates,return=representation",
            },
            json=[row],
        )
        resp.raise_for_status()
        data = resp.json()
        return data[0]["id"]

    def upsert_attempts(self, rows: list[dict], on_conflict: str) -> None:
        if not rows:
            return
        resp = self.http.post(
            f"{self.base}/coral_attempt",
            params={"on_conflict": on_conflict},
            headers={
                **self.headers,
                "Prefer": "resolution=merge-duplicates,return=minimal",
            },
            json=rows,
        )
        resp.raise_for_status()


def _build_attempt_rows(run_id: str, coral_dir: Path, direction: str) -> tuple[list[dict], float | None]:
    attempts = read_attempts(coral_dir)
    attempts.sort(key=lambda a: a.timestamp)

    minimize = direction == "minimize"
    best_so_far: float | None = None
    rows: list[dict] = []

    for idx, a in enumerate(attempts):
        failed = a.score is None or a.status == "crashed"
        outcome: str
        if failed:
            outcome = "failed"
        elif best_so_far is None:
            outcome = "baseline"
            best_so_far = a.score
        else:
            improved = (a.score < best_so_far) if minimize else (a.score > best_so_far)
            if improved:
                outcome = "improved"
                best_so_far = a.score
            else:
                outcome = "regressed"

        rows.append({
            "run_id": run_id,
            "commit_hash": a.commit_hash,
            "agent_id": a.agent_id,
            "title": a.title,
            "score": a.score,
            "status": a.status,
            "parent_hash": a.parent_hash,
            "feedback": a.feedback,
            "family": _family_from_title(a.title),
            "outcome": outcome,
            "best_so_far": best_so_far if not failed else None,
            "attempt_index": idx,
            "scored_at": a.timestamp,
        })

    return rows, best_so_far


def sync_once(client: SupabaseClient, coral_dir: Path) -> tuple[int, float | None]:
    config_path = coral_dir / "config.yaml"
    config = {}
    if config_path.exists():
        config = yaml.safe_load(config_path.read_text()) or {}

    task = config.get("task", {}) or {}
    grader = config.get("grader", {}) or {}
    agents = config.get("agents", {}) or {}

    task_slug = coral_dir.parent.parent.name
    run_key = coral_dir.parent.name
    name = task.get("name", task_slug)
    direction = grader.get("direction", "minimize")
    status = "running" if _is_manager_alive(coral_dir) else "completed"

    run_row = {
        "task_slug": task_slug,
        "run_key": run_key,
        "name": name,
        "metric": _metric_from_name(name),
        "direction": direction,
        "status": status,
        "agent_count": agents.get("count"),
        "model": agents.get("model"),
    }
    run_id = client.upsert_run(run_row, on_conflict="task_slug,run_key")

    rows, best = _build_attempt_rows(run_id, coral_dir, direction)
    client.upsert_attempts(rows, on_conflict="run_id,commit_hash")

    # Update run aggregates now that we know totals.
    baseline = rows[0]["score"] if rows else None
    client.upsert_run(
        {
            **run_row,
            "baseline_score": baseline,
            "best_score": best,
            "total_attempts": len(rows),
        },
        on_conflict="task_slug,run_key",
    )
    return len(rows), best


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream a CORAL run into Supabase.")
    parser.add_argument("--coral-dir", help="Path to a run's .coral directory")
    parser.add_argument("--results-dir", default="./results", help="Results dir to auto-detect latest run")
    parser.add_argument("--interval", type=float, default=3.0, help="Poll interval in seconds")
    parser.add_argument("--once", action="store_true", help="Push once and exit (no polling)")
    args = parser.parse_args()

    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        sys.exit("Set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY in the environment.")

    coral_dir = _resolve_coral_dir(args)
    print(f"Bridging run: {coral_dir.parent.parent.name}/{coral_dir.parent.name}")
    print(f"  .coral: {coral_dir}")

    client = SupabaseClient(url, key)

    if args.once:
        count, best = sync_once(client, coral_dir)
        print(f"Pushed {count} attempts (best={best}).")
        return

    print(f"Polling every {args.interval}s. Ctrl-C to stop.")
    try:
        while True:
            try:
                count, best = sync_once(client, coral_dir)
                alive = _is_manager_alive(coral_dir)
                print(
                    f"[{time.strftime('%H:%M:%S')}] synced {count} attempts | "
                    f"best={best} | manager={'alive' if alive else 'stopped'}"
                )
            except httpx.HTTPStatusError as e:
                print(f"  supabase error {e.response.status_code}: {e.response.text[:300]}")
            except Exception as e:  # noqa: BLE001 — keep the loop alive for a live demo
                print(f"  sync error: {e}")
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nstopped.")


if __name__ == "__main__":
    main()
