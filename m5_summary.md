# M5 Demand Forecasting — Work Summary

**Author:** Sarthak Kohli
**Date:** 2026-04-21
**System:** CORAL (autonomous coding-agent orchestrator)

---

## 1. What I Built

Configured a new CORAL task — **M5 Forecasting (Accuracy)** — to measure whether autonomous Claude Code agents can produce a competitive demand-forecasting solution on Walmart's 30,490 item-store series with a 28-day horizon, evaluated on the official Kaggle 12-level WRMSSE.

**Task contract**
- Input: 1,913 days of history (~58 M rows), calendar with event/SNAP flags, weekly prices.
- Output: `solution.py` implementing `run(train_path, test_path, calendar_path, sell_prices_path) -> DataFrame[id, date, sales]`.
- Scoring: 12-level WRMSSE, lower is better. Eval timeout 1,800 s.
- Integrity rule: first-principles modelling only — no Kaggle/GitHub lookups.

**Run configuration**
| Setting | Value |
|---|---|
| Agents | 2 (parallel Claude Code subprocesses) |
| Model | Opus |
| Session timeout | 3,600 s per agent |
| Research (web/literature) | disabled |
| Heartbeats | `reflect` (per attempt), `consolidate` (every 10, global), `pivot` (on 2-attempt plateau) |

**Inter-agent coordination**
Agents do not message each other directly. They share state through `.coral/`, symlinked into every worktree:
- `attempts/` — every scored attempt is visible to all agents.
- `notes/` — Markdown experiment logs with YAML frontmatter.
- `skills/` — packaged tools any agent can reuse.

This is a stigmergic pattern — coordination through persistent artefacts, not message passing.

**Heartbeats**
A supervisor loop polls the shared attempt stream every 5 s and, when a trigger fires, interrupts the agent to inject a structured prompt — `reflect` (analyse the last attempt), `consolidate` (synthesise shared knowledge), `pivot` (abandon the current approach when stalled). Fully automatic; no manual intervention.

## 2. Early Results (first 30 min of run)

| Rank | Score (WRMSSE) | Approach |
|---|---|---|
| Baseline (seed) | 0.8697 | seasonal-naive-weekly |
| Agent-2, eval #2 | **0.6847** | global LightGBM, Tweedie loss, lags 28–56, rolling 7/28/60, SNAP + event + price |
| Agent-1, eval #2 | 0.8012 | global LightGBM, Tweedie, 400-day window |

~21 % improvement over baseline within two iterations. Both agents converged independently on global gradient-boosted trees as the first structural move. Kaggle 1st-place private-LB reference: 0.52038.

**Compute footprint**
~6 CPU cores, ~3 GB RAM at peak — within the 16 GB budget declared in the task tips.

---

## 3. Auto-Research — Karpathy's Thesis (brief)

Andrej Karpathy has publicly framed a direction of work often called *autonomous research* or, in his own terms, the emergence of an **"LLM OS"**. The core ideas, in plain form:

1. **LLMs as the CPU of a new software stack.** A large language model is the general-purpose compute unit; the surrounding harness (tools, memory, file system, browser, code execution) is the operating system around it.

2. **Research as a loop, not a one-shot.** Genuine research behaviour emerges when the model is placed inside a feedback loop — it forms a hypothesis, runs code or a tool, observes a measurable outcome, updates its mental model, tries again. Single-turn prompting is not research; iteration against a grader is.

3. **Scale of artefacts, not scale of model.** Progress comes from giving the model durable scratch space — notes, skills, committed code, scored attempts — that accumulate across iterations. The model's weights stay fixed; the environment around it gets smarter over time.

4. **Software 2.0 extended.** Where "Software 2.0" replaced hand-written code with learned weights, autonomous research replaces the *researcher* — the outer loop that decides what to try next, reads results, and adjusts — with an LLM running inside a harness.

5. **Human role shifts to environment design.** The scarce skill becomes specifying the task, building the grader, and shaping the feedback channels so the agent's loop actually converges. The agent optimises; the human designs what it optimises against.

CORAL is a concrete instantiation of this pattern: agents are the CPU, `.coral/` is the persistent file system, the grader is the reward signal, and heartbeats are the scheduled interrupts that force reflection and course-correction.

---

*Generated from run `m5-forecasting-accuracy-28-day-horizon-wrmsse/2026-04-21_001921`.*
