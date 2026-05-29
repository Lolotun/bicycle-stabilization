import pickle
from pathlib import Path
from typing import List
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.simulation import SimResult


def _load_results() -> dict:
    p = Path(__file__).parent.parent / "results" / "batch_results.pkl"
    with open(p, "rb") as f:
        return pickle.load(f)


def _filter_finite(values: List[float]) -> List[float]:
    return [v for v in values if not np.isnan(v)]


def make_boxplot() -> None:
    results = _load_results()

    labels = ["Lyapunov", "PD", "MPC"]
    keys = ["lyapunov", "pd", "mpc"]
    colors = ["#5aa0ff", "#ffb14e", "#61d095"]
    metrics = ["path_length", "mean_v", "mean_omega", "time_to_goal"]
    titles = ["Path Length (m)", "Mean Speed (m/s)", "Mean Angular Rate (rad/s)", "Time to Goal (s)"]

    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    fig.patch.set_facecolor("white")

    for ax, metric, title in zip(axes, metrics, titles):
        data = []
        for k in keys:
            vals = [getattr(r, metric) for r in results[k]]
            if metric == "time_to_goal":
                vals = _filter_finite(vals)
            else:
                ttg = [r.time_to_goal for r in results[k]]
                vals = [v for v, t in zip(vals, ttg) if not np.isnan(t)]
            data.append(vals)

        bp = ax.boxplot(data, patch_artist=True, labels=labels)
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.8)
        for element in ("whiskers", "caps", "medians", "fliers"):
            for item in bp[element]:
                item.set_color("#333333")

        ax.set_title(title, fontsize=12)
        ax.grid(True, alpha=0.3, axis="y")
        ax.set_xlabel("")

    plt.suptitle("Controller Comparison (successful runs only)", fontsize=14, fontweight="bold")
    plt.tight_layout()

    out_path = Path(__file__).parent.parent / "figures" / "boxplot_comparison.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


if __name__ == "__main__":
    make_boxplot()
