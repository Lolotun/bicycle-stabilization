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
echo "=== IC grid (10 scenarios) ==="
python -m src.traj_plot --grid
echo ""
echo "=== Multi-trajectory comparison ==="
python -m src.multi_traj_plot
echo ""
echo "=== Record GIFs ==="
python -m src.animate --record
echo ""
echo "=== Live animation ==="
python -m src.animate
