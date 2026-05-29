# Bicycle Model Stabilization

Nonlinear control project comparing three controllers that stabilize a kinematic bicycle model to the origin $(x, y, \theta) = (0, 0, 0)$ from arbitrary initial conditions under a **forward-only motion constraint** ($v \ge 0$).

The three controllers are:
- **Lyapunov polar controller** — formal two-phase convergence proof via LaSalle's invariance principle
- **PD controller** — proportional-derivative heuristic, always forward, no formal guarantee
- **MPC controller** — receding-horizon optimization with a polar (Lyapunov-based) cost function

All controllers share the same kinematic bicycle model integrated with RK4 and are evaluated on 200 random initial conditions from $[-5,5]^2 \times [-\pi,\pi]$.

## Forward-only constraint

A key design challenge: $v \ge 0$ means the vehicle cannot back up to escape an unfavourable heading. When the initial heading error $|\alpha| > \pi/2$ (vehicle pointing away from the goal), all three controllers must perform a *heading correction arc* before approaching the goal:

- **Lyapunov** — saturates $v = v_{\min} = 0.15\,\text{m/s}$ during alignment, proven to converge in two phases
- **PD** — naturally produces a large forward arc due to proportional speed term
- **MPC** — uses $Q_\rho\rho^2 + Q_\alpha\alpha^2$ polar cost so the optimizer sees a gradient toward heading correction even within a short horizon; a Cartesian cost $Q_{pos}(x^2+y^2)$ fails here because any forward motion worsens position when $|\alpha|>\pi/2$, causing the solver to choose $v=0$

See [THEORY.md](THEORY.md) for derivations, the two-phase Lyapunov proof, and a detailed analysis of the MPC horizon length problem.

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash run_project.sh
```

`run_project.sh` runs the batch experiment → boxplot → trajectory plots → multi-trajectory comparison → pygame animation.

## Repository Structure

| Path | Description |
|------|-------------|
| `configs/default.yaml` | All system and controller parameters |
| `src/system.py` | Bicycle dynamics, RK4, angle wrapping |
| `src/controllers/lyapunov.py` | Lyapunov polar controller with $v_{\min}$ saturation |
| `src/controllers/pd_controller.py` | PD controller |
| `src/controllers/mpc.py` | MPC with polar cost $Q_\rho\rho^2 + Q_\alpha\alpha^2$ |
| `src/simulation.py` | Single-run simulator → `SimResult` |
| `src/batch.py` | 200-IC batch runner, saves `results/batch_results.pkl` |
| `src/stats_plot.py` | Boxplot comparison of metrics |
| `src/traj_plot.py` | 2-D trajectory + time-series plots for one demo IC |
| `src/multi_traj_plot.py` | 20 trajectories per controller on one figure, coloured by $\|\alpha_0\|$ |
| `src/animate.py` | Pygame real-time animation |
| `THEORY.md` | Full mathematical derivations |

## Running Individual Modules

```bash
# Batch simulation (Lyapunov+PD: 200 ICs; MPC: 50 ICs by default)
python3 -m src.batch

# Boxplot: figures/boxplot_comparison.png
python3 -m src.stats_plot

# Single demo IC — 2D path + time-series: figures/trajectory_2d.png, trajectory_timeseries.png
# Demo IC is set in configs/default.yaml → demo.ic
python3 -m src.traj_plot

# 20 random ICs per controller (3 subplots): figures/multi_trajectories.png
# Colour = initial heading error |α₀| — shows which ICs are hard (red ≈ π, vehicle pointing away)
python3 -m src.multi_traj_plot

# Animation — choose controller with argument or keyboard
python3 -m src.animate lyapunov   # default
python3 -m src.animate pd
python3 -m src.animate mpc
# Keys in window: 1/2/3 switch controller, SPACE restart, ESC quit
```

## Key Parameters (configs/default.yaml)

```yaml
system:
  v_min: 0.15      # minimum forward speed for Lyapunov alignment phase
  v_max: 2.0
  delta_max: 0.5   # max steering angle (rad)

mpc:
  N: 25            # horizon steps — increase for better coverage of adverse ICs,
                   # decrease to speed up batch (N<15 causes v=0 failures)
  Q_alpha: 5.0     # high heading-error weight — essential for forward-only MPC
  Q_rho: 2.0
```

## Output Figures

| File | Description |
|------|-------------|
| `figures/boxplot_comparison.png` | Side-by-side boxplots: path length, speed, angular rate, time to goal (200 ICs) |
| `figures/multi_trajectories.png` | **20 trajectories per controller**, coloured by $\|\alpha_0\|$ — key visual comparison |
| `figures/trajectory_2d.png` | 2-D paths for all three controllers from one demo IC |
| `figures/trajectory_timeseries.png` | $\rho(t)$, $\theta(t)$, $v(t)$, $\delta(t)$ time series for demo IC |
| `figures/animation_preview_*.png` | First-frame screenshots for each controller |
