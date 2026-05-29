from dataclasses import dataclass
from typing import Optional
import numpy as np
from src.system import SystemParams, wrap_angle


@dataclass
class PDParams:
    kp_v: float
    kp_w: float
    kd_w: float


class PDController:
    def __init__(self, sys_params: SystemParams, ctrl_params: PDParams) -> None:
        self._sys = sys_params
        self._ctrl = ctrl_params
        self._prev_theta: Optional[float] = None

    def compute(self, state: np.ndarray) -> np.ndarray:
        x, y, theta = state
        rho = np.sqrt(x ** 2 + y ** 2)
        heading = np.arctan2(-y, -x)
        e_theta = wrap_angle(heading - theta)
        v = float(np.clip(self._ctrl.kp_v * rho, 0.0, self._sys.v_max))
        if self._prev_theta is not None:
            theta_dot = wrap_angle(theta - self._prev_theta) / self._sys.dt
        else:
            theta_dot = 0.0
        omega = self._ctrl.kp_w * e_theta - self._ctrl.kd_w * theta_dot
        delta = np.arctan(self._sys.L * omega / (v + 1e-6))
        delta = float(np.clip(delta, -self._sys.delta_max, self._sys.delta_max))
        self._prev_theta = float(theta)
        return np.array([v, delta])

    def reached_goal(self, state: np.ndarray) -> bool:
        x, y, theta = state
        rho = np.sqrt(x ** 2 + y ** 2)
        heading = np.arctan2(-y, -x)
        e_theta = wrap_angle(heading - theta)
        return bool(rho < 0.05 and abs(e_theta) < 0.05)

    def reset(self) -> None:
        self._prev_theta = None


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from src.system import load_config, load_system_params

    cfg = load_config()
    sp = load_system_params(cfg)
    pp = PDParams(kp_v=cfg["pd"]["kp_v"], kp_w=cfg["pd"]["kp_w"], kd_w=cfg["pd"]["kd_w"])
    ctrl = PDController(sp, pp)
    state = np.array([3.0, 3.0, 1.0])
    print(ctrl.compute(state))
