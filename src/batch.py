import pickle
from pathlib import Path
from typing import Dict, List
import numpy as np
import yaml
from src.system import load_config, load_system_params
from src.controllers.lyapunov import LyapunovController, LyapunovParams
from src.controllers.pd_controller import PDController, PDParams
from src.controllers.mpc import MPCController, MPCParams
from src.simulation import simulate, SimResult


def run_batch() -> Dict[str, List[SimResult]]:
    cfg = load_config()
    sys_params = load_system_params(cfg)

    lc = cfg["lyapunov"]
    lyap_params = LyapunovParams(k_rho=lc["k_rho"], k_alpha=lc["k_alpha"])

    pc = cfg["pd"]
    pd_params = PDParams(kp_v=pc["kp_v"], kp_w=pc["kp_w"], kd_w=pc["kd_w"])

    mc = cfg["mpc"]
    mpc_params = MPCParams(
        N=mc["N"], Q_rho=mc["Q_rho"], Q_alpha=mc["Q_alpha"],
        R_v=mc["R_v"], R_delta=mc["R_delta"],
        Q_rho_f=mc["Q_rho_f"], Q_alpha_f=mc["Q_alpha_f"],
        maxiter=mc.get("maxiter", 20),
    )

    bc = cfg["batch"]
    n = bc["n_trials"]
    n_mpc = bc.get("mpc_n_trials", n)
    rng = np.random.default_rng(bc["seed"])
    x0s = rng.uniform(-5.0, 5.0, n)
    y0s = rng.uniform(-5.0, 5.0, n)
    th0s = rng.uniform(-np.pi, np.pi, n)
    ics = np.stack([x0s, y0s, th0s], axis=1)

    results: Dict[str, List[SimResult]] = {}

    print("Running Lyapunov batch...")
    lyap_res = []
    for i, ic in enumerate(ics):
        ctrl = LyapunovController(sys_params, lyap_params)
        lyap_res.append(simulate(ctrl, ic, sys_params))
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{n}")
    results["lyapunov"] = lyap_res

    print("Running PD batch...")
    pd_res = []
    for i, ic in enumerate(ics):
        ctrl = PDController(sys_params, pd_params)
        pd_res.append(simulate(ctrl, ic, sys_params))
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{n}")
    results["pd"] = pd_res

    print(f"Running MPC batch ({n_mpc} trials, N={mpc_params.N}, maxiter={mpc_params.maxiter})...")
    mpc_res = []
    for i, ic in enumerate(ics[:n_mpc]):
        ctrl = MPCController(sys_params, mpc_params)
        mpc_res.append(simulate(ctrl, ic, sys_params))
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{n_mpc}")
    results["mpc"] = mpc_res

    out_dir = Path(__file__).parent.parent / "results"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "batch_results.pkl", "wb") as f:
        pickle.dump(results, f)

    for name, res_list in results.items():
        goals = sum(1 for r in res_list if not np.isnan(r.time_to_goal))
        avg_path = np.mean([r.path_length for r in res_list])
        print(f"  {name}: {goals}/{n} reached goal, avg path={avg_path:.2f}m")

    print("Batch complete. Results saved to results/batch_results.pkl")
    return results


if __name__ == "__main__":
    run_batch()
