import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import yaml

from src.system import load_config, load_system_params, wrap_angle
from src.controllers.lyapunov import LyapunovController, LyapunovParams
from src.controllers.pd_controller import PDController, PDParams
from src.controllers.mpc import MPCController, MPCParams
from src.simulation import simulate, SimResult

COLORS = {"Lyapunov": "#5aa0ff", "PD": "#ffb14e", "MPC": "#61d095"}
NAMES = ["Lyapunov", "PD", "MPC"]


def _build_controllers(cfg: dict):
    sp = load_system_params(cfg)

    lc = cfg["lyapunov"]
    lyap = LyapunovController(sp, LyapunovParams(k_rho=lc["k_rho"], k_alpha=lc["k_alpha"]))

    pc = cfg["pd"]
    pd = PDController(sp, PDParams(kp_v=pc["kp_v"], kp_w=pc["kp_w"], kd_w=pc["kd_w"]))

    mc = cfg["mpc"]
    mpc = MPCController(
        sp,
        MPCParams(
            N=mc["N"], Q_rho=mc["Q_rho"], Q_alpha=mc["Q_alpha"],
            R_v=mc["R_v"], R_delta=mc["R_delta"],
            Q_rho_f=mc["Q_rho_f"], Q_alpha_f=mc["Q_alpha_f"],
            maxiter=mc.get("maxiter", 20),
        ),
    )
    return sp, [lyap, pd, mpc]


def _rho(r: SimResult) -> np.ndarray:
    return np.sqrt(r.x ** 2 + r.y ** 2)


def _theta_wrapped(r: SimResult) -> np.ndarray:
    return np.array([wrap_angle(float(a)) for a in r.theta])


def _pad_control(arr: np.ndarray, target_len: int) -> np.ndarray:
    if len(arr) == 0:
        return np.zeros(target_len)
    return np.concatenate([arr, [arr[-1]] * (target_len - len(arr))])


def plot_trajectories() -> None:
    cfg = load_config()
    sp, controllers = _build_controllers(cfg)
    DEMO_IC = np.array(cfg.get("demo", {}).get("ic", [3.0, 3.0, 1.0]))

    print("Simulating demo runs...")
    results = []
    for name, ctrl in zip(NAMES, controllers):
        print(f"  {name}...")
        results.append(simulate(ctrl, DEMO_IC, sp))

    fig_dir = Path(__file__).parent.parent / "figures"

    # ── Figure 1: 2-D trajectory ────────────────────────────────────────────
    fig1, ax = plt.subplots(figsize=(7, 7))
    ax.set_facecolor("#f7f8fa")
    fig1.patch.set_facecolor("white")

    for name, r in zip(NAMES, results):
        ax.plot(r.x, r.y, color=COLORS[name], linewidth=2, label=name, zorder=3)
        ax.plot(r.x[0], r.y[0], "o", color=COLORS[name], markersize=8, zorder=4)
        ax.plot(r.x[-1], r.y[-1], "s", color=COLORS[name], markersize=7, zorder=4)

    ax.plot(0, 0, "k*", markersize=14, label="Goal", zorder=5)
    ax.set_xlabel("x (m)", fontsize=12)
    ax.set_ylabel("y (m)", fontsize=12)
    ax.set_title(
        f"2-D Trajectories  IC = {DEMO_IC.tolist()}",
        fontsize=13, fontweight="bold",
    )
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.4)
    ax.set_aspect("equal")
    ax.annotate("start", xy=(DEMO_IC[0], DEMO_IC[1]), xytext=(DEMO_IC[0]+0.2, DEMO_IC[1]+0.2),
                fontsize=9, color="#555555")

    plt.tight_layout()
    p1 = fig_dir / "trajectory_2d.png"
    plt.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {p1}")

    # ── Figure 2: time-series grid ──────────────────────────────────────────
    fig2 = plt.figure(figsize=(14, 9))
    fig2.patch.set_facecolor("white")
    gs = gridspec.GridSpec(2, 3, figure=fig2, hspace=0.42, wspace=0.35)

    specs = [
        (gs[0, 0], "rho (m)",        lambda r: (r.t, _rho(r))),
        (gs[0, 1], "theta (rad)",     lambda r: (r.t, _theta_wrapped(r))),
        (gs[0, 2], "v (m/s)",         lambda r: (r.t[:-1] if len(r.v_hist) < len(r.t) else r.t,
                                                   r.v_hist)),
        (gs[1, 0], "delta (rad)",     lambda r: (r.t[:-1] if len(r.delta_hist) < len(r.t) else r.t,
                                                   r.delta_hist)),
        (gs[1, 1], "V_dot proxy\n-d(rho)/dt", lambda r: (
            r.t[1:],
            -np.diff(_rho(r)) / sp.dt,
        )),
    ]

    legend_ax = fig2.add_subplot(gs[1, 2])
    legend_ax.axis("off")

    axes = []
    for spec_gs, ylabel, extractor in specs:
        ax = fig2.add_subplot(spec_gs)
        for name, r in zip(NAMES, results):
            t, y = extractor(r)
            ax.plot(t, y, color=COLORS[name], linewidth=1.8, label=name)
            if not np.isnan(r.time_to_goal):
                ax.axvline(r.time_to_goal, color=COLORS[name],
                           linewidth=1, linestyle="--", alpha=0.6)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xlabel("t (s)", fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(left=0)
        axes.append(ax)

    handles = [
        plt.Line2D([0], [0], color=COLORS[n], linewidth=2, label=n)
        for n in NAMES
    ]
    handles.append(
        plt.Line2D([0], [0], color="gray", linewidth=1, linestyle="--", label="goal reached")
    )
    legend_ax.legend(handles=handles, loc="center", fontsize=12, frameon=True,
                     title="Controller", title_fontsize=11)

    fig2.suptitle(
        f"Time-Series Comparison  IC = {DEMO_IC.tolist()}",
        fontsize=14, fontweight="bold", y=1.01,
    )
    p2 = fig_dir / "trajectory_timeseries.png"
    plt.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {p2}")


if __name__ == "__main__":
    plot_trajectories()
