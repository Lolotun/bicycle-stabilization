from dataclasses import dataclass
from pathlib import Path
import numpy as np
import yaml


@dataclass
class SystemParams:
    L: float
    v_max: float
    v_min: float
    delta_max: float
    dt: float
    t_max: float


def load_config() -> dict:
    cfg_path = Path(__file__).parent.parent / "configs" / "default.yaml"
    with open(cfg_path) as f:
        return yaml.safe_load(f)


def load_system_params(cfg: dict) -> "SystemParams":
    s = cfg["system"]
    return SystemParams(
        L=s["L"],
        v_max=s["v_max"],
        v_min=s.get("v_min", 0.0),
        delta_max=s["delta_max"],
        dt=s["dt"],
        t_max=s["t_max"],
    )


def wrap_angle(angle: float) -> float:
    return (angle + np.pi) % (2 * np.pi) - np.pi


def _dynamics(state: np.ndarray, control: np.ndarray, params: SystemParams) -> np.ndarray:
    x, y, theta = state
    v, delta = control
    return np.array([
        v * np.cos(theta),
        v * np.sin(theta),
        (v / params.L) * np.tan(delta),
    ])


def rk4_step(state: np.ndarray, control: np.ndarray, params: SystemParams) -> np.ndarray:
    dt = params.dt
    k1 = _dynamics(state, control, params)
    k2 = _dynamics(state + 0.5 * dt * k1, control, params)
    k3 = _dynamics(state + 0.5 * dt * k2, control, params)
    k4 = _dynamics(state + dt * k3, control, params)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


if __name__ == "__main__":
    cfg = load_config()
    p = load_system_params(cfg)
    state = np.array([1.0, 0.0, 0.0])
    control = np.array([1.0, 0.1])
    next_state = rk4_step(state, control, p)
    print(f"state: {state}, next: {next_state}")
