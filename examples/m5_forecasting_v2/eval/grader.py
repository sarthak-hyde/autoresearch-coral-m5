"""M5 Forecasting - Accuracy grader (full 12-level WRMSSE).

Computes the Kaggle-spec WRMSSE:

    Final_WRMSSE = (1/12) * Σ_{level=1..12} Σ_i w_{level,i} * RMSSE_{level,i}

where weights and scale denominators at each level are pre-computed by
prepare_m5.py. The agent submits bottom-level (id × date) predictions;
this grader aggregates them at runtime for each of the 12 levels.

Contract for solution.py:
    def run(train_path, test_path, calendar_path, sell_prices_path) -> pd.DataFrame
    returns DataFrame with columns [id, date, sales], 853,720 rows.
"""

from __future__ import annotations

import json
import os
import textwrap

from coral.grader import TaskGrader
from coral.types import ScoreBundle


class Grader(TaskGrader):
    """12-level WRMSSE grader for M5."""

    def evaluate(self) -> ScoreBundle:
        program_file = self.args.get("program_file", "solution.py")
        train_file = self.args.get("train_file", "data/train.parquet")
        test_file = self.args.get("test_file", "data/test.parquet")
        calendar_file = self.args.get("calendar_file", "data/calendar.parquet")
        prices_file = self.args.get("sell_prices_file", "data/sell_prices.parquet")
        timeout = self.timeout

        program_path = os.path.join(self.codebase_path, program_file)
        train_path = os.path.join(self.codebase_path, train_file)
        test_path = os.path.join(self.codebase_path, test_file)
        calendar_path = os.path.join(self.codebase_path, calendar_file)
        prices_path = os.path.join(self.codebase_path, prices_file)

        answers_path = str(self.read_eval_path("answers/test.parquet"))
        scales_path = str(self.read_eval_path("answers/scales.parquet"))
        weights_path = str(self.read_eval_path("answers/weights.parquet"))

        for path, label in [
            (program_path, f"Program file ({program_file})"),
            (train_path, f"Training data ({train_file})"),
            (test_path, f"Test data ({test_file})"),
            (calendar_path, f"Calendar ({calendar_file})"),
            (prices_path, f"Sell prices ({prices_file})"),
            (answers_path, "Answers (eval/answers/test.parquet)"),
            (scales_path, "Scales (eval/answers/scales.parquet)"),
            (weights_path, "Weights (eval/answers/weights.parquet)"),
        ]:
            if not os.path.exists(path):
                return self.fail(f"{label} not found")

        try:
            result = _run_evaluation(
                program_path,
                train_path,
                test_path,
                calendar_path,
                prices_path,
                answers_path,
                scales_path,
                weights_path,
                timeout,
                self.get_python_command(),
            )
        except TimeoutError:
            return self.fail(f"Evaluation timed out after {timeout}s")
        except Exception as e:
            return self.fail(f"Evaluation failed: {e}")

        if "error" in result:
            return self.fail(f"Error: {result['error']}")

        wrmsse = result["wrmsse"]
        per_level = result["per_level"]
        eval_time = result.get("eval_time", 0.0)

        level_str = " ".join(f"L{k}={v:.3f}" for k, v in per_level.items())
        explanation = (
            f"WRMSSE (12-level mean): {wrmsse:.5f} | {level_str} | "
            f"time: {eval_time:.1f}s"
        )
        return self.score(wrmsse, explanation)


def _run_evaluation(
    program_path: str,
    train_path: str,
    test_path: str,
    calendar_path: str,
    prices_path: str,
    answers_path: str,
    scales_path: str,
    weights_path: str,
    timeout: int,
    python_cmd: list[str],
) -> dict:
    import subprocess

    script = textwrap.dedent(f"""\
        import json, sys, os, time
        import numpy as np
        import pandas as pd

        sys.path.insert(0, os.path.dirname({os.path.abspath(program_path)!r}))
        module_name = {os.path.splitext(os.path.basename(program_path))[0]!r}
        program = __import__(module_name)

        train_path = {train_path!r}
        test_path = {test_path!r}
        calendar_path = {calendar_path!r}
        prices_path = {prices_path!r}
        answers_path = {answers_path!r}
        scales_path = {scales_path!r}
        weights_path = {weights_path!r}

        # --- Run solution ---
        start = time.time()
        submission = program.run(train_path, test_path, calendar_path, prices_path)
        eval_time = time.time() - start

        if not isinstance(submission, pd.DataFrame):
            raise ValueError(f"run() must return a DataFrame, got {{type(submission).__name__}}")
        for col in ("id", "date", "sales"):
            if col not in submission.columns:
                raise ValueError(f"Submission missing required column: {{col}}")

        answers = pd.read_parquet(answers_path)
        submission = submission[["id", "date", "sales"]].copy()
        submission["date"] = pd.to_datetime(submission["date"])
        answers["date"] = pd.to_datetime(answers["date"])

        if len(submission) != len(answers):
            raise ValueError(
                f"Submission has {{len(submission)}} rows, expected {{len(answers)}}"
            )

        merged = answers.merge(
            submission, on=["id", "date"], how="left", suffixes=("_true", "_pred")
        )
        if merged["sales_pred"].isna().any():
            missing = merged[merged["sales_pred"].isna()][["id", "date"]].head(5).to_dict("records")
            raise ValueError(f"Submission missing (id, date) pairs. Examples: {{missing}}")

        merged["sales_pred"] = pd.to_numeric(merged["sales_pred"])
        if (merged["sales_pred"] < 0).any():
            raise ValueError("Predicted sales must be non-negative")

        # Pivot to (n_bottom, 28) matrices aligned on id and date
        truth_wide = merged.pivot(index="id", columns="date", values="sales_true").sort_index()
        pred_wide = merged.pivot(index="id", columns="date", values="sales_pred").sort_index()

        # Get bottom-level metadata in the same order as truth_wide
        bottom_meta = (
            answers[["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]]
            .drop_duplicates("id")
            .set_index("id")
            .loc[truth_wide.index]
            .reset_index()
        )

        y_true = truth_wide.to_numpy(dtype=np.float64)  # (30490, 28)
        y_pred = pred_wide.to_numpy(dtype=np.float64)

        scales_df = pd.read_parquet(scales_path)
        weights_df = pd.read_parquet(weights_path)

        LEVELS = [
            (1, ()),
            (2, ("state_id",)),
            (3, ("store_id",)),
            (4, ("cat_id",)),
            (5, ("dept_id",)),
            (6, ("state_id", "cat_id")),
            (7, ("state_id", "dept_id")),
            (8, ("store_id", "cat_id")),
            (9, ("store_id", "dept_id")),
            (10, ("item_id",)),
            (11, ("item_id", "state_id")),
            (12, ("item_id", "store_id")),
        ]

        def _series_key(group_keys, values):
            if not group_keys:
                return "__TOTAL__"
            return "|".join(str(v) for v in values)

        per_level = {{}}
        total = 0.0
        for level_id, group_keys in LEVELS:
            if not group_keys:
                agg_true = y_true.sum(axis=0, keepdims=True)
                agg_pred = y_pred.sum(axis=0, keepdims=True)
                series_keys = ["__TOTAL__"]
            else:
                groupby = bottom_meta.groupby(list(group_keys), sort=True, observed=True)
                group_ids = groupby.ngroup().to_numpy()
                key_values = list(groupby.groups.keys())
                n_groups = int(group_ids.max()) + 1

                agg_true = np.zeros((n_groups, y_true.shape[1]), dtype=np.float64)
                agg_pred = np.zeros((n_groups, y_pred.shape[1]), dtype=np.float64)
                np.add.at(agg_true, group_ids, y_true)
                np.add.at(agg_pred, group_ids, y_pred)

                series_keys = []
                for v in key_values:
                    if not isinstance(v, tuple):
                        v = (v,)
                    series_keys.append(_series_key(group_keys, v))

            level_scales = (
                scales_df[scales_df["level"] == level_id]
                .set_index("series_key")
                .loc[series_keys, "scale"]
                .to_numpy(dtype=np.float64)
            )
            level_weights = (
                weights_df[weights_df["level"] == level_id]
                .set_index("series_key")
                .loc[series_keys, "weight"]
                .to_numpy(dtype=np.float64)
            )

            mse = np.mean((agg_true - agg_pred) ** 2, axis=1)
            valid = level_scales > 0
            rmsse = np.zeros_like(mse)
            rmsse[valid] = np.sqrt(mse[valid] / level_scales[valid])
            wrmsse_level = float(np.sum(level_weights * rmsse))
            per_level[level_id] = round(wrmsse_level, 6)
            total += wrmsse_level

        final_wrmsse = total / 12.0

        print(json.dumps({{
            "wrmsse": round(final_wrmsse, 6),
            "per_level": per_level,
            "eval_time": eval_time,
        }}))
    """)
    result = subprocess.run(
        [*python_cmd, "-c", script],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip()[-2000:])
    stdout = result.stdout.strip()
    if not stdout:
        raise RuntimeError(
            f"Script produced no output.\nstderr: {result.stderr.strip()[-1000:]}"
        )
    try:
        return json.loads(stdout)
    except json.JSONDecodeError:
        for line in reversed(stdout.splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    continue
        raise RuntimeError(
            f"No valid JSON in output.\nstdout: {stdout[-500:]}\nstderr: {result.stderr.strip()[-500:]}"
        )
