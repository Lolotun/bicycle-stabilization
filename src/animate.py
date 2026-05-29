import argparse
import sys
from pathlib import Path
from typing import Tuple, Optional
import numpy as np
import pygame
from src.system import load_config, load_system_params, wrap_angle
from src.controllers.lyapunov import LyapunovController, LyapunovParams
from src.controllers.pd_controller import PDController, PDParams
from src.controllers.mpc import MPCController, MPCParams
from src.simulation import simulate, SimResult

BG_COLOR    = (13,  15,  26)
GRID_COLOR  = (36,  43,  69)
TRAIL_COLOR = (121, 168, 255)
BODY_COLOR  = (217, 221, 231)
WHEEL_COLOR = (94,  243, 140)
TEXT_COLOR  = (255, 255, 255)
GOAL_COLOR  = (0,   230,  80)
TARGET_COLOR= (255, 255, 255)

CTRL_LABEL = {
    "lyapunov": "Lyapunov",
    "pd":       "PD",
    "mpc":      "MPC",
}


def _build_controller(name: str, cfg: dict):
    sp = load_system_params(cfg)
    if name == "lyapunov":
        lc = cfg["lyapunov"]
        ctrl = LyapunovController(sp, LyapunovParams(k_rho=lc["k_rho"], k_alpha=lc["k_alpha"]))
    elif name == "pd":
        pc = cfg["pd"]
        ctrl = PDController(sp, PDParams(kp_v=pc["kp_v"], kp_w=pc["kp_w"], kd_w=pc["kd_w"]))
    elif name == "mpc":
        mc = cfg["mpc"]
        ctrl = MPCController(
            sp,
            MPCParams(
                N=mc["N"], Q_rho=mc["Q_rho"], Q_alpha=mc["Q_alpha"],
                R_v=mc["R_v"], R_delta=mc["R_delta"],
                Q_rho_f=mc["Q_rho_f"], Q_alpha_f=mc["Q_alpha_f"],
                maxiter=mc.get("maxiter", 20),
            ),
        )
    else:
        raise ValueError(f"Unknown controller: {name!r}. Choose lyapunov / pd / mpc")
    return ctrl, sp


def _run_sim(name: str, cfg: dict,
             ic: Optional[np.ndarray] = None) -> Tuple[SimResult, object]:
    ctrl, sp = _build_controller(name, cfg)
    if ic is None:
        ic = np.array(cfg.get("demo", {}).get("ic", [3.0, 3.0, 1.0]))
    print(f"Simulating {CTRL_LABEL[name]}...", end=" ", flush=True)
    r = simulate(ctrl, ic, sp)
    print(f"done  (t_goal={r.time_to_goal:.2f}s)" if not np.isnan(r.time_to_goal)
          else "done  (goal not reached)")
    return r, sp


def _world_to_screen(wx: float, wy: float, cx: int, cy: int, scale: float) -> Tuple[int, int]:
    return int(cx + wx * scale), int(cy - wy * scale)


def _draw_grid(screen: pygame.Surface, cx: int, cy: int, scale: float, w: int, h: int) -> None:
    x = cx % scale
    while x < w:
        pygame.draw.line(screen, GRID_COLOR, (int(x), 0), (int(x), h))
        x += scale
    y = cy % scale
    while y < h:
        pygame.draw.line(screen, GRID_COLOR, (0, int(y)), (w, int(y)))
        y += scale


def _draw_target(screen: pygame.Surface, cx: int, cy: int) -> None:
    r = 8
    pygame.draw.line(screen, TARGET_COLOR, (cx - r, cy), (cx + r, cy), 2)
    pygame.draw.line(screen, TARGET_COLOR, (cx, cy - r), (cx, cy + r), 2)
    pygame.draw.circle(screen, TARGET_COLOR, (cx, cy), r, 2)


def _draw_bicycle(
    screen: pygame.Surface, sx: int, sy: int,
    theta: float, delta: float, L_px: float,
) -> None:
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    hw, hh = 20, 8
    poly = []
    for px, py in [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]:
        poly.append((sx + px * cos_t - py * sin_t, sy - (px * sin_t + py * cos_t)))
    pygame.draw.polygon(screen, BODY_COLOR, poly)

    fax = sx + L_px * cos_t
    fay = sy - L_px * sin_t
    wa = theta + delta
    pygame.draw.line(screen, WHEEL_COLOR,
                     (int(fax), int(fay)),
                     (int(fax + 18.0 * np.cos(wa)), int(fay - 18.0 * np.sin(wa))), 3)


def _draw_frame(
    screen: pygame.Surface, result: SimResult, ctrl_name: str,
    idx: int, cx: int, cy: int, scale: float, L: float,
    font: pygame.font.Font, goal_font: pygame.font.Font,
    show_goal: bool, w: int, h: int,
) -> None:
    screen.fill(BG_COLOR)
    _draw_grid(screen, cx, cy, scale, w, h)

    if idx > 1:
        pts = [_world_to_screen(result.x[i], result.y[i], cx, cy, scale)
               for i in range(min(idx + 1, len(result.x)))]
        pygame.draw.lines(screen, TRAIL_COLOR, False, pts, 2)

    _draw_target(screen, cx, cy)

    ridx = min(idx, len(result.x) - 1)
    xr, yr, theta = result.x[ridx], result.y[ridx], result.theta[ridx]
    sx, sy = _world_to_screen(xr, yr, cx, cy, scale)
    cidx = min(ridx, len(result.delta_hist) - 1) if len(result.delta_hist) > 0 else 0
    delta = result.delta_hist[cidx] if len(result.delta_hist) > 0 else 0.0
    v     = result.v_hist[cidx]     if len(result.v_hist)     > 0 else 0.0
    _draw_bicycle(screen, sx, sy, theta, delta, L * scale)

    rho   = np.sqrt(xr ** 2 + yr ** 2)
    alpha = wrap_angle(np.arctan2(-yr, -xr) - theta)
    for i, line in enumerate([
        f"ctrl  = {CTRL_LABEL[ctrl_name]}",
        f"t     = {result.t[ridx]:.2f} s",
        f"rho   = {rho:.3f} m",
        f"alpha = {alpha:.3f} rad",
        f"v     = {v:.3f} m/s",
        f"delta = {delta:.3f} rad",
    ]):
        screen.blit(font.render(line, True, TEXT_COLOR), (10, 10 + i * 20))

    if show_goal:
        gs = goal_font.render("GOAL", True, GOAL_COLOR)
        screen.blit(gs, gs.get_rect(center=(w // 2, h // 2)))

    pygame.display.flip()


def _goal_idx_of(r: SimResult) -> Optional[int]:
    if np.isnan(r.time_to_goal):
        return None
    for i, t in enumerate(r.t):
        if t >= r.time_to_goal - 1e-9:
            return i
    return None


def run_animation(ctrl_name: str) -> None:
    cfg = load_config()
    pg  = cfg["pygame"]
    W, H   = pg["width"], pg["height"]
    FPS    = pg["fps"]
    SCALE  = float(pg["scale"])
    CX, CY = W // 2, H // 2

    result, sp = _run_sim(ctrl_name, cfg)

    pygame.init()
    screen    = pygame.display.set_mode((W, H))
    pygame.display.set_caption(f"Bicycle Stabilization — {CTRL_LABEL[ctrl_name]}")
    clock     = pygame.time.Clock()
    font      = pygame.font.SysFont("monospace", 14)
    goal_font = pygame.font.SysFont("monospace", 48, bold=True)

    goal_idx = _goal_idx_of(result)

    _draw_frame(screen, result, ctrl_name, 0, CX, CY, SCALE, sp.L, font, goal_font, False, W, H)
    fig_dir = Path(__file__).parent.parent / "figures"
    pygame.image.save(screen, str(fig_dir / f"animation_preview_{ctrl_name}.png"))
    print(f"Saved figures/animation_preview_{ctrl_name}.png")

    idx = 0
    time_acc          = 0.0
    goal_flash_elapsed= 0.0
    show_goal         = False
    goal_triggered    = False
    running           = True

    while running:
        dt_real = clock.tick(FPS) / 1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    result, sp = _run_sim(ctrl_name, cfg)
                    goal_idx          = _goal_idx_of(result)
                    idx               = 0
                    time_acc          = 0.0
                    goal_flash_elapsed= 0.0
                    show_goal         = False
                    goal_triggered    = False
                elif event.key == pygame.K_1:
                    ctrl_name = "lyapunov"
                    result, sp = _run_sim(ctrl_name, cfg)
                    pygame.display.set_caption(f"Bicycle Stabilization — {CTRL_LABEL[ctrl_name]}")
                    goal_idx = _goal_idx_of(result)
                    idx = 0; time_acc = 0.0; goal_flash_elapsed = 0.0
                    show_goal = False; goal_triggered = False
                elif event.key == pygame.K_2:
                    ctrl_name = "pd"
                    result, sp = _run_sim(ctrl_name, cfg)
                    pygame.display.set_caption(f"Bicycle Stabilization — {CTRL_LABEL[ctrl_name]}")
                    goal_idx = _goal_idx_of(result)
                    idx = 0; time_acc = 0.0; goal_flash_elapsed = 0.0
                    show_goal = False; goal_triggered = False
                elif event.key == pygame.K_3:
                    ctrl_name = "mpc"
                    result, sp = _run_sim(ctrl_name, cfg)
                    pygame.display.set_caption(f"Bicycle Stabilization — {CTRL_LABEL[ctrl_name]}")
                    goal_idx = _goal_idx_of(result)
                    idx = 0; time_acc = 0.0; goal_flash_elapsed = 0.0
                    show_goal = False; goal_triggered = False

        frozen = goal_triggered and goal_idx is not None
        if not frozen:
            time_acc += dt_real
            while time_acc >= sp.dt and idx < len(result.t) - 1:
                idx      += 1
                time_acc -= sp.dt

        if goal_idx is not None and idx >= goal_idx and not goal_triggered:
            goal_triggered    = True
            show_goal         = True
            goal_flash_elapsed= 0.0

        if goal_triggered and show_goal:
            goal_flash_elapsed += dt_real
            if goal_flash_elapsed >= 1.0:
                show_goal = False

        _draw_frame(screen, result, ctrl_name,
                    idx, CX, CY, SCALE, sp.L, font, goal_font, show_goal, W, H)

    pygame.quit()


ICS_FOR_GIFS = {
    "easy": np.array([0.0,  3.0, -1.57]),   # |α₀| ≈ 0  — pointing at goal
    "hard": np.array([3.0,  3.0,  0.0 ]),   # |α₀| ≈ π  — pointing away
}

FRAME_SKIP = 3   # render every Nth simulation step to keep GIF size reasonable
GIF_FPS    = 15


def record_gifs() -> None:
    import os
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    from PIL import Image

    cfg = load_config()
    pg  = cfg["pygame"]
    W, H   = pg["width"], pg["height"]
    SCALE  = float(pg["scale"])
    CX, CY = W // 2, H // 2

    pygame.init()
    screen    = pygame.display.set_mode((W, H))
    font      = pygame.font.SysFont("monospace", 14)
    goal_font = pygame.font.SysFont("monospace", 48, bold=True)

    out_dir = Path(__file__).parent.parent / "figures" / "animations"
    out_dir.mkdir(parents=True, exist_ok=True)

    for ctrl_name in ["lyapunov", "pd", "mpc"]:
        for ic_label, ic in ICS_FOR_GIFS.items():
            print(f"Recording {CTRL_LABEL[ctrl_name]}/{ic_label}...", end=" ", flush=True)
            result, sp = _run_sim(ctrl_name, cfg, ic=ic)

            stop = _goal_idx_of(result) or (len(result.t) - 1)
            frame_indices = list(range(0, stop + 1, FRAME_SKIP))
            if stop not in frame_indices:
                frame_indices.append(stop)

            pil_frames = []
            for idx in frame_indices:
                show_goal = (idx == frame_indices[-1] and not np.isnan(result.time_to_goal))
                _draw_frame(screen, result, ctrl_name, idx,
                            CX, CY, SCALE, sp.L, font, goal_font, show_goal, W, H)
                arr = pygame.surfarray.array3d(screen)          # (W, H, 3)
                pil_frames.append(Image.fromarray(arr.transpose(1, 0, 2)))

            out = out_dir / f"{ctrl_name}_{ic_label}.gif"
            pil_frames[0].save(
                out, save_all=True, append_images=pil_frames[1:],
                loop=0, duration=int(1000 / GIF_FPS), optimize=False,
            )
            print(f"{len(pil_frames)} frames → {out.name}")

    pygame.quit()
    print("All GIFs saved to figures/animations/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bicycle stabilization animation")
    parser.add_argument(
        "controller",
        nargs="?",
        default="lyapunov",
        choices=["lyapunov", "pd", "mpc"],
        help="Controller to animate (default: lyapunov)",
    )
    parser.add_argument(
        "--record", action="store_true",
        help="Record GIFs for all controllers (2 ICs each) instead of running live animation",
    )
    args = parser.parse_args()
    if args.record:
        record_gifs()
    else:
        run_animation(args.controller)
