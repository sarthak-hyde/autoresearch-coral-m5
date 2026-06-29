"""End-to-end local check for the retail_wmape grader.

Runs the actual Grader class from eval/grader.py against the seed solution and
the held-out answer key, without spawning agents or spending API credits.

Usage (from repo root):
    uv run python examples/retail_wmape/tools/harness.py
"""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path

from coral.config import CoralConfig


def main() -> None:
    task_dir = Path(__file__).resolve().parent.parent
    seed_dir = task_dir / "seed"

    config = CoralConfig.from_yaml(task_dir / "task.yaml")

    spec = importlib.util.spec_from_file_location(
        "retail_wmape_grader", str(task_dir / "eval" / "grader.py")
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    grader = module.Grader(config.grader)
    grader.private_dir = str(task_dir)

    bundle = asyncio.run(grader.grade(str(seed_dir), []))

    print("=== retail_wmape grader harness ===")
    print("aggregated score (wMAPE):", bundle.aggregated)
    score = bundle.scores.get("eval")
    if score is not None:
        print("explanation:", score.explanation)
    print("metadata:", bundle.metadata)


if __name__ == "__main__":
    main()
