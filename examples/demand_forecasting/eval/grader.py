"""Demand forecasting grader (MAPE).

Evaluates programs that forecast daily units per SKU for the 21 days
immediately following the last training timestamp. The program file must
define a run(train_path, test_path) function returning a pandas DataFrame
with columns [sku, timestamp, units].

Metric: MAPE = mean(|actual - predicted| / |actual|) * 100, computed
over rows where actual > 0 (zero-actual rows are skipped and reported).
Lower is better.
"""

from __future__ import annotations

import json
import os
import textwrap

from coral.grader import TaskGrader
from coral.types import ScoreBundle


class Grader(TaskGrader):
    """Grader for the 21-day demand forecasting task."""

    def evaluate(self) -> ScoreBundle:
        program_file = self.args.get("program_file", "solution.py")
        train_file = self.args.get("train_file", "data/train.csv")
        test_file = self.args.get("test_file", "data/test.csv")
        timeout = self.timeout

        program_path = os.path.join(self.codebase_path, program_file)
        train_path = os.path.join(self.codebase_path, train_file)
        test_path = os.path.join(self.codebase_path, test_file)
        answers_path = str(self.read_eval_path("answers/test.csv"))

        for path, label in [
            (program_path, f"Program file ({program_file})"),
            (train_path, f"Training data ({train_file})"),
            (test_path, f"Test data ({test_file})"),
            (answers_path, "Answer key (eval/answers/test.csv)"),
        ]:
            if not os.path.exists(path):
                return self.fail(f"{label} not found")

        try:
            result = _run_evaluation(
                program_path, train_path, test_path, answers_path, timeout, self.get_python_command()
            )
        except TimeoutError:
            return self.fail(f"Evaluation timed out after {timeout}s")
        except Exception as e:
            return self.fail(f"Evaluation failed: {e}")

        if "error" in result:
            return self.fail(f"Error: {result['error']}")

        mape = result["mape"]
        n_scored = result["n_scored"]
        n_skipped = result["n_skipped"]
        eval_time = result.get("eval_time", 0.0)

        explanation = (
            f"MAPE: {mape:.3f}% | scored rows: {n_scored} | "
            f"zero-actual rows skipped: {n_skipped} | time: {eval_time:.1f}s"
        )

        return self.score(mape, explanation)


def _run_evaluation(
    program_path: str,
    train_path: str,
    test_path: str,
    answers_path: str,
    timeout: int,
    python_cmd: list[str],
) -> dict:
    """Run the solution in a subprocess and grade against answer key."""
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
        answers_path = {answers_path!r}

        start = time.time()
        submission = program.run(train_path, test_path)
        eval_time = time.time() - start

        if not isinstance(submission, pd.DataFrame):
            raise ValueError(f"run() must return a DataFrame, got {{type(submission).__name__}}")
        for col in ("sku", "timestamp", "units"):
            if col not in submission.columns:
                raise ValueError(f"Submission missing required column: {{col}}")

        answers = pd.read_csv(answers_path)
        submission = submission[["sku", "timestamp", "units"]].copy()
        submission["timestamp"] = pd.to_datetime(submission["timestamp"]).dt.strftime("%Y-%m-%d")
        answers["timestamp"] = pd.to_datetime(answers["timestamp"]).dt.strftime("%Y-%m-%d")

        if len(submission) != len(answers):
            raise ValueError(
                f"Submission has {{len(submission)}} rows, expected {{len(answers)}}"
            )

        merged = answers.merge(
            submission,
            on=["sku", "timestamp"],
            how="left",
            suffixes=("_true", "_pred"),
        )
        if merged["units_pred"].isna().any():
            missing = merged[merged["units_pred"].isna()][["sku", "timestamp"]].head(5).to_dict("records")
            raise ValueError(f"Submission missing (sku, timestamp) pairs. Examples: {{missing}}")

        try:
            merged["units_pred"] = pd.to_numeric(merged["units_pred"])
        except Exception as e:
            raise ValueError(f"units column must be numeric: {{e}}")
        if (merged["units_pred"] < 0).any():
            raise ValueError("Predicted units must be non-negative")

        y_true = merged["units_true"].to_numpy(dtype=float)
        y_pred = merged["units_pred"].to_numpy(dtype=float)

        mask = y_true > 0
        n_skipped = int((~mask).sum())
        n_scored = int(mask.sum())
        if n_scored == 0:
            raise ValueError("All actual values are zero; cannot compute MAPE")

        mape = float(np.mean(np.abs(y_true[mask] - y_pred[mask]) / y_true[mask]) * 100.0)

        print(json.dumps({{
            "mape": round(mape, 5),
            "n_scored": n_scored,
            "n_skipped": n_skipped,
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
