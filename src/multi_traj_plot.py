from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from src.system import load_config, load_system_params, wrap_angle
from src.controllers.lyapunov import LyapunovController, LyapunovParams
from src.controllers.pd_controller import PDController, PDParams
from src.controllers.mpc import MPCController, MPCParams
from src.simulation import simulate

N_TRAJ = 20
SEED = 13


def _make_ics(n: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    ics = []
    while len(ics) < n:
        x = rng.uniform(-4.5, 4.5)
        y = rng.uniform(-4.5, 4.5)
        if np.sqrt(x**2 + y**2) < 1.2:
            continue
        th = rng.uniform(-np.pi, np.pi)
        ics.append([x, y, th])
    return np.array(ics)


def plot_multi_trajectories() -> None:
    cfg = load_config()
    sp = load_system_params(cfg)

    lc, pc, mc = cfg["lyapunov"], cfg["pd"], cfg["mpc"]

    def make_ctrl(name: str):
        if name == "Lyapunov":
            return LyapunovController(sp, LyapunovParams(k_rho=lc["k_rho"], k_alpha=lc["k_alpha"]))
        if name == "PD":
            return PDController(sp, PDParams(kp_v=pc["kp_v"], kp_w=pc["kp_w"], kd_w=pc["kd_w"]))
        return MPCController(sp, MPCParams(
            N=mc["N"], Q_rho=mc["Q_rho"], Q_alpha=mc["Q_alpha"],
            R_v=mc["R_v"], R_delta=mc["R_delta"],
            Q_rho_f=mc["Q_rho_f"], Q_alpha_f=mc["Q_alpha_f"],
            maxiter=mc.get("maxiter", 20),
        ))

    ics = _make_ics(N_TRAJ)
    rhos0 = np.sqrt(ics[:, 0]**2 + ics[:, 1]**2)
    alphas0 = np.abs(np.array([
        wrap_angle(float(np.arctan2(-ic[1], -ic[0])) - ic[2]) for ic in ics
    ]))

    cmap = cm.get_cmap("plasma")
    norm = plt.Normalize(0, np.pi)

    ctrl_names = ["Lyapunov", "PD", "MPC"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.patch.set_facecolor("white")

    for ax, name in zip(axes, ctrl_names):
        ax.set_facecolor("#f0f1f5")
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25, color="white")
        ax.set_xlim(-5.2, 5.2)
        ax.set_ylim(-5.2, 5.2)

        print(f"Simulating {name} ({N_TRAJ} trajectories)...")
        n_success = 0
        for i, ic in enumerate(ics):
            r = simulate(make_ctrl(name), ic, sp)
            color = cmap(norm(alphas0[i]))
            ax.plot(r.x, r.y, color=color, linewidth=1.3, alpha=0.75, zorder=3)
            ax.plot(r.x[0], r.y[0], "o", color=color, markersize=4.5, zorder=4)
            if not np.isnan(r.time_to_goal):
                ax.plot(r.x[-1], r.y[-1], "s", color=color, markersize=3.5, zorder=4, alpha=0.6)
                n_success += 1
            if (i + 1) % 5 == 0:
                print(f"  {i+1}/{N_TRAJ}")

        ax.plot(0, 0, "w*", markersize=14, zorder=5)
        ax.plot(0, 0, "k*", markersize=10, zorder=6)
        ax.set_xlabel("x (m)", fontsize=11)
        ax.set_ylabel("y (m)", fontsize=11)
        ax.set_title(f"{name}   {n_success}/{N_TRAJ} reached goal",
                     fontsize=12, fontweight="bold")

    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes.tolist(), shrink=0.75, pad=0.02)
    cbar.set_label("Initial heading error |α₀| (rad)", fontsize=11)
    cbar.set_ticks([0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi])
    cbar.set_ticklabels(["0", "π/4", "π/2", "3π/4", "π"])

    fig.suptitle(
        f"Trajectories from {N_TRAJ} random ICs  (colour = initial heading error)",
        fontsize=13, fontweight="bold", y=1.01,
    )

    out = Path(__file__).parent.parent / "figures" / "multi_trajectories.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved {out}")


if __name__ == "__main__":
    plot_multi_trajectories()
