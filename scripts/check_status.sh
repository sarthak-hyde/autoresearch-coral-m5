#!/usr/bin/env bash
# Quick snapshot of running CORAL agents.
set -euo pipefail

cd "$(dirname "$0")/.."

CORAL="uv run --quiet coral"

echo "=== coral status ==="
$CORAL status || true

echo
echo "=== recent attempts (last 5) ==="
$CORAL log -n 5 --recent || true

echo
echo "=== leaderboard (top 10) ==="
$CORAL log -n 10 || true

echo
echo "=== tmux sessions ==="
tmux ls 2>/dev/null || echo "(no tmux sessions)"
