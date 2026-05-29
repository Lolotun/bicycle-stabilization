from dataclasses import dataclass
import numpy as np
from src.system import SystemParams, wrap_angle


@dataclass
class LyapunovParams:
    k_rho: float
    k_alpha: float


class LyapunovController:
    def __init__(self, sys_params: SystemParams, ctrl_params: LyapunovParams) -> None:
        self._sys = sys_params
        self._ctrl = ctrl_params

    def compute(self, state: np.ndarray) -> np.ndarray:
        x, y, theta = state
        rho = np.sqrt(x ** 2 + y ** 2)
        alpha = wrap_angle(np.arctan2(-y, -x) - theta)
        v = self._ctrl.k_rho * rho * np.cos(alpha)
        omega = self._ctrl.k_alpha * alpha + self._ctrl.k_rho * np.sin(alpha) * np.cos(alpha)
        # forward-only: cos(alpha)<0 → vehicle pointing away from goal → drive slowly
        # in a circle at v_min until alpha rotates below pi/2
        v = np.clip(v, self._sys.v_min, self._sys.v_max)
        delta = np.arctan(self._sys.L * omega / (v + 1e-6))
        delta = float(np.clip(delta, -self._sys.delta_max, self._sys.delta_max))
        return np.array([float(v), delta])

    def reached_goal(self, state: np.ndarray) -> bool:
        x, y, theta = state
        rho = np.sqrt(x ** 2 + y ** 2)
        alpha = wrap_angle(np.arctan2(-y, -x) - theta)
        return bool(rho < 0.05 and abs(alpha) < 0.05)

    def reset(self) -> None:
        pass


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from src.system import load_config, load_system_params

    cfg = load_config()
    sp = load_system_params(cfg)
    lp = LyapunovParams(k_rho=cfg["lyapunov"]["k_rho"], k_alpha=cfg["lyapunov"]["k_alpha"])
    ctrl = LyapunovController(sp, lp)
    state = np.array([3.0, 3.0, 1.0])
    print(ctrl.compute(state))
