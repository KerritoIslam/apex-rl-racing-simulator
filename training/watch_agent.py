"""Watch a saved DQN agent drive in the existing APEX RL game renderer.

The agent still acts on the real headless ``RacingEnv`` (same discrete action
table and 13-feature observation it was trained on).  Frames are drawn with
the game's own ``RacingView`` / HUD, so the lap timer, minimap, checkpoints,
debug overlays and toasts are identical to manual play.

Controls while watching
-----------------------
* ``Esc`` / close window: stop watching and exit cleanly
* ``F2`` sensor rays, ``F3`` checkpoints, ``F4`` racing line, ``F1`` debug panel
  (also available as CLI flags)

Examples
--------
    python -m training.watch_agent --model models/dqn/best_model.zip --track green_valley
    python -m training.watch_agent --model models/dqn/best_model.zip --track neon --episodes 2 --rays
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rl_racing.config.game_config import DebugToggles
from rl_racing.tracks.registry import get_track, resolve_track_key
from training.agents import load_agent
from training.config import DEFAULT_SEED, DEFAULT_TRACK
from training.env_factory import make_watch_env
from training.metrics import EpisodeRecorder, validate_model_for_env

SIM_DT = 1.0 / 60.0  # physics/camera frame step (matches the simulator)


def watch_agent(
    model: Any,
    *,
    track: str = DEFAULT_TRACK,
    episodes: int = 3,
    seed: int = DEFAULT_SEED,
    deterministic: bool = True,
    fps: float = 60.0,
    window_size: Tuple[int, int] = (1280, 720),
    max_steps: int = 0,
    show_rays: bool = False,
    show_centerline: bool = False,
    show_debug: bool = False,
    model_label: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Render ``model`` driving ``track`` for ``episodes`` and return stats."""
    if int(episodes) < 1:
        raise ValueError("episodes must be >= 1")
    if int(seed) < 0:
        raise ValueError("seed must be a non-negative integer")
    if float(fps) < 0:
        raise ValueError("fps must be >= 0 (0 = unlimited, no real-time pacing)")
    if int(max_steps) < 0:
        raise ValueError("max-steps must be >= 0")
    if int(window_size[0]) < 320 or int(window_size[1]) < 240:
        raise ValueError("window size must be at least 320x240")

    # Pygame / the renderer are imported lazily so training stays headless.
    import pygame

    from rl_racing.game.renderer import RacingView
    from rl_racing.game.theme import hex_to_rgb

    track_key = resolve_track_key(track)
    track_obj = get_track(track_key)
    label = model_label or "agent"
    max_steps = int(max_steps)
    episodes = int(episodes)

    env = make_watch_env(track_key)  # headless RacingEnv, fixed start line
    validate_model_for_env(model, env)
    view = RacingView(track_obj, window_size=tuple(window_size), human=True)
    toggles = DebugToggles(
        sensors=bool(show_rays),
        checkpoints=True,
        centerline=bool(show_centerline),
        boundaries=False,
        debug_panel=bool(show_debug),
        minimap=True,
    )
    accent = hex_to_rgb(track_obj.colors["ui_accent"])
    frame_period = (1.0 / float(fps)) if float(fps) > 0.0 else 0.0

    results: List[Dict[str, Any]] = []
    total_steps = 0
    total_reward = 0.0
    best_lap: Optional[float] = None
    quit_requested = False
    stop_all = False

    if verbose:
        print(
            f"[watch] model={label} | track={track_key} ({track_obj.display_name}) | "
            f"episodes={episodes} | seed={seed} | policy={'greedy' if deterministic else 'sampled'} | "
            f"fps={fps:g} | real-time renderer via RacingView"
        )
        print("[watch] close the window or press ESC to stop.")

    try:
        pygame.display.set_caption(f"APEX RL - watching {label} on {track_obj.display_name}")
        next_frame_time = time.perf_counter()

        for ep_index in range(episodes):
            ep_seed = int(seed) + ep_index
            obs, info = env.reset(seed=ep_seed)
            view.on_reset(env.sim)
            recorder = EpisodeRecorder(track_key, ep_index, ep_seed)
            recorder.observe_reset(info)

            toast = (
                "RL AGENT",
                f"watching {label} - episode {ep_index + 1}/{episodes}",
                accent,
                2.2,
            )
            toast_remaining = 2.2
            partial = False
            episode_done = False

            while True:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        quit_requested = True
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_ESCAPE:
                            quit_requested = True
                        elif event.key == pygame.K_F1:
                            toggles.debug_panel = not toggles.debug_panel
                        elif event.key == pygame.K_F2:
                            toggles.sensors = not toggles.sensors
                        elif event.key == pygame.K_F3:
                            toggles.checkpoints = not toggles.checkpoints
                        elif event.key == pygame.K_F4:
                            toggles.centerline = not toggles.centerline
                        elif event.key == pygame.K_F6:
                            toggles.minimap = not toggles.minimap

                if quit_requested:
                    partial = True
                    break

                prediction = model.predict(obs, deterministic=bool(deterministic))
                action = prediction[0] if isinstance(prediction, tuple) else prediction
                obs, reward, terminated, truncated, info = env.step(action)
                recorder.update(info, reward)
                total_reward += float(reward)
                total_steps += 1

                if info.get("lap_completed") and info.get("last_lap_time") is not None:
                    lap_t = float(info["last_lap_time"])
                    if best_lap is None or lap_t < best_lap:
                        best_lap = lap_t
                    toast = ("LAP COMPLETE", f"Lap time {lap_t:.3f} s", (120, 255, 160), 2.4)
                    toast_remaining = 2.4
                elif terminated or truncated:
                    if info.get("crashed"):
                        sub = (
                            f"hit the boundary at checkpoint "
                            f"{int(info.get('checkpoints_passed', 0))}/"
                            f"{int(info.get('checkpoints_total', 0))}"
                        )
                        toast = ("CRASHED", sub, (255, 110, 120), 2.6)
                    else:
                        toast = (
                            "TIME LIMIT",
                            f"reached {int(info.get('checkpoints_passed', 0))}/"
                            f"{int(info.get('checkpoints_total', 0))} checkpoints",
                            (255, 210, 120),
                            2.6,
                        )
                    toast_remaining = 2.6

                if toast_remaining > 0.0:
                    toast_remaining = max(0.0, toast_remaining - SIM_DT)
                active_toast = None
                if toast is not None and toast_remaining > 0.0:
                    active_toast = (toast[0], toast[1], toast[2], toast_remaining)

                view.render_frame(
                    env.sim,
                    dt=SIM_DT,
                    draw_hud=True,
                    snap_camera=False,
                    toggles=toggles,
                    mode_label="RL AGENT",
                    best_lap=best_lap,
                    show_hints=False,
                    toast=active_toast,
                    fps=(1.0 / frame_period) if frame_period > 0.0 else None,
                )
                pygame.display.flip()

                if frame_period > 0.0:
                    next_frame_time += frame_period
                    delay = next_frame_time - time.perf_counter()
                    if delay > 0.0:
                        time.sleep(delay)
                    elif delay < -0.25:
                        next_frame_time = time.perf_counter()

                episode_done = bool(terminated or truncated)
                cap_reached = max_steps > 0 and total_steps >= max_steps
                if episode_done or cap_reached:
                    partial = cap_reached and not episode_done
                    break

            if recorder.steps == 0:
                if quit_requested:
                    stop_all = True
                    break
                continue

            metrics = recorder.finalize()
            if quit_requested:
                status = "STOPPED"
            elif partial:
                status = "PARTIAL"
            elif metrics.completed:
                status = "COMPLETED"
            elif metrics.crashed:
                status = "CRASHED"
            elif metrics.truncated:
                status = "TRUNCATED"
            else:
                status = "ENDED"
            result = metrics.as_dict()
            result["status"] = status
            results.append(result)

            if verbose:
                lap_txt = f" | lap {metrics.lap_time:.3f} s" if metrics.lap_time is not None else ""
                print(
                    f"[watch] episode {ep_index + 1}/{episodes}: {status} | "
                    f"reward {metrics.total_reward:+.2f} | steps {metrics.steps} | "
                    f"checkpoints {metrics.checkpoints_passed}/{metrics.checkpoints_total}"
                    f"{lap_txt}"
                )

            if quit_requested or partial:
                stop_all = True
            if stop_all or (max_steps > 0 and total_steps >= max_steps):
                break

        if verbose:
            summary_txt = (
                f"[watch] done | watched {len(results)} episode(s) | steps {total_steps} | "
                f"total reward {total_reward:+.2f}"
            )
            if best_lap is not None:
                summary_txt += f" | best lap {best_lap:.3f} s"
            print(summary_txt)
    finally:
        try:
            view.close()
        finally:
            env.close()
        try:
            pygame.quit()
        except Exception:
            pass

    return {
        "model": label,
        "track": track_key,
        "episodes_watched": len(results),
        "completed": sum(1 for r in results if r.get("completed")),
        "crashed": sum(1 for r in results if r.get("crashed")),
        "total_steps": total_steps,
        "total_reward": total_reward,
        "best_lap": best_lap,
        "quit_requested": bool(quit_requested),
        "episodes_detail": results,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m training.watch_agent",
        description="Watch a saved DQN agent drive through the existing APEX RL renderer.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        "-m",
        required=True,
        help="Path to a saved DQN model (.zip), e.g. models/dqn/best_model.zip.",
    )
    parser.add_argument(
        "--track",
        "-t",
        default=DEFAULT_TRACK,
        help="Track key or alias: green_valley (easy), silverstone_technical (medium), neon_challenge (hard).",
    )
    parser.add_argument("--episodes", type=int, default=3, help="Number of episodes to watch.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Seed for episode resets.")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Stop after this many environment steps in total (0 = watch all requested episodes).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="PyTorch device used for inference.",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample actions from the Q-network instead of taking the greedy argmax.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=60.0,
        help="Real-time playback rate in frames per second (0 = run as fast as possible).",
    )
    parser.add_argument("--width", type=int, default=1280, help="Renderer window width.")
    parser.add_argument("--height", type=int, default=720, help="Renderer window height.")
    parser.add_argument("--rays", action="store_true", help="Show the 7 sensor rays overlay.")
    parser.add_argument("--centerline", action="store_true", help="Show the centerline racing line.")
    parser.add_argument("--debug", action="store_true", help="Show the live debug panel (observation/reward).")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        model = load_agent(args.model, device=args.device)
        watch_agent(
            model,
            track=args.track,
            episodes=args.episodes,
            seed=args.seed,
            deterministic=not args.stochastic,
            fps=args.fps,
            window_size=(args.width, args.height),
            max_steps=args.max_steps,
            show_rays=args.rays,
            show_centerline=args.centerline,
            show_debug=args.debug,
            model_label=Path(args.model).name,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
