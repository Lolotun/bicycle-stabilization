from dataclasses import dataclass
from typing import Optional
import numpy as np
from scipy.optimize import minimize
from src.system import SystemParams


@dataclass
class MPCParams:
    N: int
    Q_rho: float
    Q_alpha: float
    R_v: float
    R_delta: float
    Q_rho_f: float
    Q_alpha_f: float
    maxiter: int = 20


def _wrap(a: float) -> float:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class MPCController:
    def __init__(self, sys_params: SystemParams, ctrl_params: MPCParams) -> None:
        self._sys = sys_params
        self._ctrl = ctrl_params
        self._prev_u: Optional[np.ndarray] = None

    def _cost(self, u_flat: np.ndarray, state: np.ndarray) -> float:
        N   = self._ctrl.N
        dt  = self._sys.dt
        L   = self._sys.L
        x, y, th = float(state[0]), float(state[1]), float(state[2])
        J = 0.0
        for k in range(N):
            v     = u_flat[2 * k]
            delta = u_flat[2 * k + 1]
            rho   = np.sqrt(x ** 2 + y ** 2)
            alpha = _wrap(np.arctan2(-y, -x) - th)
            J += self._ctrl.Q_rho   * rho   ** 2
            J += self._ctrl.Q_alpha * alpha ** 2
            J += self._ctrl.R_v     * v     ** 2
            J += self._ctrl.R_delta * delta ** 2
            x  = x  + v * np.cos(th) * dt
            y  = y  + v * np.sin(th) * dt
            th = th + (v / L) * np.tan(delta) * dt
        rho_f   = np.sqrt(x ** 2 + y ** 2)
        alpha_f = _wrap(np.arctan2(-y, -x) - th)
        J += self._ctrl.Q_rho_f   * rho_f   ** 2
        J += self._ctrl.Q_alpha_f * alpha_f ** 2
        return J

    def _warm_start(self, state: np.ndarray) -> np.ndarray:
        N     = self._ctrl.N
        u0    = np.zeros(2 * N)
        alpha = _wrap(np.arctan2(-state[1], -state[0]) - state[2])
        u0[0::2] = self._sys.v_max * 0.5
        u0[1::2] = np.clip(alpha, -self._sys.delta_max, self._sys.delta_max)
        return u0

    def compute(self, state: np.ndarray) -> np.ndarray:
        N  = self._ctrl.N
        u0 = (self._warm_start(state) if self._prev_u is None
              else np.concatenate([self._prev_u[2:], self._prev_u[-2:]]))
        bounds = []
        for _ in range(N):
            bounds.append((0.0, self._sys.v_max))
            bounds.append((-self._sys.delta_max, self._sys.delta_max))
        result = minimize(
            self._cost, u0, args=(state,),
            method="SLSQP", bounds=bounds,
            options={"maxiter": self._ctrl.maxiter, "ftol": 1e-4},
        )
        self._prev_u = result.x
        return result.x[:2].copy()

    def reached_goal(self, state: np.ndarray) -> bool:
        return bool(np.sqrt(state[0] ** 2 + state[1] ** 2) < 0.05)

    def reset(self) -> None:
        self._prev_u = None


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from src.system import load_config, load_system_params

    cfg = load_config()
    sp  = load_system_params(cfg)
    mc  = cfg["mpc"]
    mp  = MPCParams(
        N=mc["N"], Q_rho=mc["Q_rho"], Q_alpha=mc["Q_alpha"],
        R_v=mc["R_v"], R_delta=mc["R_delta"],
        Q_rho_f=mc["Q_rho_f"], Q_alpha_f=mc["Q_alpha_f"],
        maxiter=mc.get("maxiter", 20),
    )
    ctrl = MPCController(sp, mp)
    for ic in [[3., 3., 1.], [-3., 1., -1.], [0., 4., 2.]]:
        from src.simulation import simulate
        r = simulate(ctrl, np.array(ic), sp)
        ctrl.reset()
        print(f"IC={ic}: t={r.time_to_goal:.1f}s  path={r.path_length:.2f}m"
              if not np.isnan(r.time_to_goal) else
              f"IC={ic}: no goal  rho_f={np.sqrt(r.x[-1]**2+r.y[-1]**2):.3f}")
