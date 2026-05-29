from dataclasses import dataclass
from typing import Protocol, runtime_checkable
import numpy as np
from src.system import SystemParams, rk4_step


@runtime_checkable
class Controller(Protocol):
    def compute(self, state: np.ndarray) -> np.ndarray: ...
    def reached_goal(self, state: np.ndarray) -> bool: ...
    def reset(self) -> None: ...


@dataclass
class SimResult:
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    theta: np.ndarray
    v_hist: np.ndarray
    delta_hist: np.ndarray
    path_length: float
    mean_v: float
    mean_omega: float
    time_to_goal: float


def simulate(controller: Controller, ic: np.ndarray, params: SystemParams) -> SimResult:
    controller.reset()
    max_steps = int(params.t_max / params.dt)
    state = ic.copy().astype(float)

    t_hist = [0.0]
    x_hist = [state[0]]
    y_hist = [state[1]]
    theta_hist = [state[2]]
    v_hist: list = []
    delta_hist: list = []
    time_to_goal = float("nan")

    for step in range(max_steps):
        control = controller.compute(state)
        v_hist.append(float(control[0]))
        delta_hist.append(float(control[1]))
        state = rk4_step(state, control, params)
        t = (step + 1) * params.dt
        t_hist.append(t)
        x_hist.append(state[0])
        y_hist.append(state[1])
        theta_hist.append(state[2])
        if np.isnan(time_to_goal) and controller.reached_goal(state):
            time_to_goal = t
            break

    t_arr = np.array(t_hist)
    x_arr = np.array(x_hist)
    y_arr = np.array(y_hist)
    theta_arr = np.array(theta_hist)
    v_arr = np.array(v_hist)
    delta_arr = np.array(delta_hist)

    path_length = float(np.sum(np.sqrt(np.diff(x_arr) ** 2 + np.diff(y_arr) ** 2)))
    mean_v = float(np.mean(np.abs(v_arr))) if len(v_arr) > 0 else 0.0
    if len(theta_arr) > 1:
        theta_dot = np.diff(theta_arr) / params.dt
        mean_omega = float(np.mean(np.abs(theta_dot)))
    else:
        mean_omega = 0.0

    return SimResult(
        t=t_arr,
        x=x_arr,
        y=y_arr,
        theta=theta_arr,
        v_hist=v_arr,
        delta_hist=delta_arr,
        path_length=path_length,
        mean_v=mean_v,
        mean_omega=mean_omega,
        time_to_goal=time_to_goal,
    )


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.system import load_config, load_system_params
    from src.controllers.lyapunov import LyapunovController, LyapunovParams

    cfg = load_config()
    sp = load_system_params(cfg)
    lp = LyapunovParams(k_rho=cfg["lyapunov"]["k_rho"], k_alpha=cfg["lyapunov"]["k_alpha"])
    ctrl = LyapunovController(sp, lp)
    ic = np.array([3.0, 3.0, 1.0])
    r = simulate(ctrl, ic, sp)
    print(f"path_length={r.path_length:.3f}  time_to_goal={r.time_to_goal:.3f}")
