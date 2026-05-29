#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
echo "=== Batch simulation ==="
python -m src.batch
echo ""
echo "=== Statistics plot ==="
python -m src.stats_plot
echo ""
echo "=== Trajectory plots ==="
python -m src.traj_plot
echo ""
echo "=== Animation ==="
python -m src.animate
