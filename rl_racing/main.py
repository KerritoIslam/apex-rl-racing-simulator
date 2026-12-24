"""Entry point and command line interface for APEX RL.

Examples (run from the project root):
    python main.py                              # open the main menu
    python main.py --track neon --mode manual   # drive directly
    python main.py --mode simulation            # autonomous demo
    python main.py --list-tracks
    python main.py --headless-demo --track green_valley
    python main.py --benchmark --steps 20000
    python main.py --screenshot shot.png --track neon --rays
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List, Optional

from rl_racing.config.game_config import EnvConfig
from rl_racing.tracks.registry import TRACK_ORDER, get_track, list_tracks


def _endless_env_config() -> EnvConfig:
    """Episode limits for continuous interactive/demo sessions."""
    return EnvConfig(
        max_episode_steps=10**9,
        max_episode_seconds=1e9,
        terminate_on_crash=False,
        terminate_on_lap=False,
        randomize_spawn=False,
        randomize_initial_speed=False,
        initial_speed=0.0,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="apex-rl",
        description="APEX RL - 2D top-down autonomous racing simulator and Gymnasium environment.",
    )
    parser.add_argument(
        "--track", "-t", default="green_valley",
        help="track key or alias: green_valley (easy) | silverstone_technical (medium) | neon_challenge (hard)",
    )
    parser.add_argument(
        "--mode", choices=["menu", "manual", "simulation", "sim"], default="menu",
        help="start directly in a mode (default: main menu)",
    )
    parser.add_argument("--list-tracks", action="store_true", help="print the track catalogue and exit")
    parser.add_argument("--headless-demo", action="store_true",
                        help="run the autonomous demo driver headless and print lap statistics")
    parser.add_argument("--laps", type=int, default=1, help="laps to complete in --headless-demo (default 1)")
    parser.add_argument("--benchmark", action="store_true",
                        help="measure headless environment throughput (steps/second)")
    parser.add_argument("--steps", type=int, default=None,
                        help="step budget for --benchmark / --headless-demo")
    parser.add_argument("--seed", type=int, default=0, help="random seed (headless modes)")
    parser.add_argument("--screenshot", metavar="PATH", default=None,
                        help="render one offscreen frame with the HUD and save it as PNG")
    parser.add_argument("--width", type=int, default=1280, help="window/frame width (default 1280)")
    parser.add_argument("--height", type=int, default=720, help="window/frame height (default 720)")
    parser.add_argument("--frames", type=int, default=110,
                        help="simulation steps driven before the --screenshot is taken")
    parser.add_argument("--arc", type=float, default=0.12,
                        help="starting position on the lap as a fraction (screenshots)")
    parser.add_argument("--rays", action="store_true", help="show sensor rays in the screenshot")
    parser.add_argument("--debug", action="store_true", help="show the debug panel in the screenshot")
    return parser


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------
def run_list_tracks() -> int:
    tracks = list_tracks()
    print(f"{'KEY':<22}{'NAME':<24}{'DIFF':<8}{'LENGTH':>8}{'WIDTH':>7}{'CP':>4}  FEATURES")
    for tr in tracks:
        s = tr.summary()
        print(
            f"{tr.key:<22}{tr.display_name:<24}{tr.difficulty:<8}"
            f"{float(s['length']):>8.0f}{float(s['road_width']):>7.0f}{int(s['checkpoints']):>4}  "
            f"{'; '.join(tr.features[:2])}"
        )
    return 0


def run_interactive(args) -> int:
    from rl_racing.game.app import RacingApp

    key = get_track(args.track).key
    mode = {"menu": "menu", "manual": "manual", "simulation": "sim", "sim": "sim"}[args.mode]
    print(f"APEX RL - {mode} mode on {get_track(key).display_name}. Press ESC for the pause menu.")
    app = RacingApp(track_key=key, mode=mode)
    app.run()
    return 0


def run_headless_demo(args) -> int:
    import numpy as np

    from rl_racing.environment.racing_env import RacingEnv
    from rl_racing.game.autopilot import DemoDriver

    env = RacingEnv(args.track, action_mode="continuous", render_mode=None,
                    env_config=_endless_env_config())
    track = env.track
    print(f"Track: {track.display_name} ({track.key}) - {track.difficulty} | "
          f"length {track.length:.0f} | width {2 * track.half_width:.0f} | "
          f"checkpoints {len(track.checkpoint_arcs)}")
    obs, info = env.reset(seed=args.seed, options={
        "randomize_spawn": False, "arc": 0.0, "lateral": 0.0, "speed": 0.0,
    })
    driver = DemoDriver(track, env.physics_config)
    max_steps = int(args.steps) if args.steps else 20000
    total_reward = 0.0
    steps = 0
    crashes = 0
    checkpoints = 0
    laps_done = 0
    t0 = time.perf_counter()
    while steps < max_steps and laps_done < args.laps:
        steer, throttle = driver.act(env.sim)
        obs, reward, terminated, truncated, info = env.step(
            np.array([steer, throttle], dtype=np.float32)
        )
        total_reward += float(reward)
        steps += 1
        if info.get("gate_passed") == "checkpoint":
            checkpoints += 1
        if info.get("crash_event"):
            crashes += 1
            print(f"  crash at arc {env.sim.progress.arc:.1f} - respawning at last gate")
            env.sim.respawn_at_last_gate()
        if info.get("lap_completed"):
            laps_done += 1
            print(f"  lap {laps_done}: {float(info['last_lap_time']):.3f} s | "
                  f"checkpoints {info['checkpoints_passed']}/{info['checkpoints_total']} | "
                  f"lap reward +{float(info['lap_reward']):.1f}")
        if terminated or truncated:
            print("  episode ended:", info.get("termination_reason") or info.get("truncation_reason"))
            break
    elapsed = time.perf_counter() - t0
    env.close()
    print(f"Summary: laps {laps_done}/{args.laps} | steps {steps} | crashes {crashes} | "
          f"checkpoints {checkpoints} | total reward {total_reward:+.2f} | "
          f"sim {elapsed:.2f} s ({steps / max(elapsed, 1e-9):,.0f} steps/s)")
    return 0 if laps_done >= args.laps and crashes == 0 else 1


def run_benchmark(args) -> int:
    import numpy as np

    from rl_racing.environment.racing_env import RacingEnv
    from rl_racing.game.autopilot import DemoDriver

    n = int(args.steps) if args.steps else 20000
    env = RacingEnv(args.track, action_mode="continuous", render_mode=None,
                    env_config=_endless_env_config())
    driver = DemoDriver(env.track, env.physics_config)
    obs, _info = env.reset(seed=args.seed, options={
        "randomize_spawn": False, "arc": 0.0, "lateral": 0.0, "speed": 0.0,
    })

    def _run(count: int) -> None:
        for _ in range(count):
            steer, throttle = driver.act(env.sim)
            obs, reward, terminated, truncated, info = env.step(
                np.array([steer, throttle], dtype=np.float32)
            )
            if info.get("crash_event"):
                env.sim.respawn_at_last_gate()

    _run(200)  # warm-up
    t0 = time.perf_counter()
    _run(n)
    elapsed = time.perf_counter() - t0
    laps = env.sim.lap_count
    env.close()
    print(f"Benchmark ({env.track.display_name}, headless): {n} env steps in {elapsed:.3f} s -> "
          f"{n / max(elapsed, 1e-9):,.0f} steps/s ({elapsed / max(n, 1) * 1e6:.1f} us/step), "
          f"{laps} laps driven")
    return 0


def run_screenshot(args) -> int:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame

    from rl_racing.config.game_config import GameSettings
    from rl_racing.environment.simulation import RaceSimulation
    from rl_racing.game.autopilot import DemoDriver
    from rl_racing.game.renderer import RacingView

    track = get_track(args.track)
    sim = RaceSimulation(track, env_config=_endless_env_config())
    sim.reset(arc=float(args.arc) * track.length, lateral=0.0, speed=0.0)
    driver = DemoDriver(track, sim.physics_config)
    view = RacingView(track, (int(args.width), int(args.height)), human=False, draw_hud=True)
    for _ in range(max(1, int(args.frames))):
        steer, throttle = driver.act(sim)
        sim.step(steer, throttle)
        if sim.car.crashed:
            sim.respawn_at_last_gate()
    view.on_reset(sim)
    settings = GameSettings(debug_panel=bool(args.debug), sensors=bool(args.rays),
                            checkpoints=args.rays or bool(args.debug))
    surface = view.render_frame(
        sim,
        dt=1.0 / 60.0,
        draw_hud=True,
        snap_camera=False,
        toggles=settings.debug_toggles(),
        mode_label="MANUAL",
        best_lap=41.532,
        show_hints=False,
        toast=None,
    )
    out_path = os.path.abspath(args.screenshot)
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    pygame.image.save(surface, out_path)
    view.close()
    print(f"Saved {int(args.width)}x{int(args.height)} screenshot of {track.display_name} to {out_path}")
    return 0


# ---------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.screenshot:
            return run_screenshot(args)
        if args.list_tracks:
            return run_list_tracks()
        if args.headless_demo:
            return run_headless_demo(args)
        if args.benchmark:
            return run_benchmark(args)
        return run_interactive(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        print(f"available tracks: {', '.join(TRACK_ORDER)}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
