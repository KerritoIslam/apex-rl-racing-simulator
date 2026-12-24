"""Application shell: window, main loop, menu routing and driving sessions.

The loop is split into three states:

* ``menu``      - main menu / track selection / settings screens;
* ``drive``     - manual or autonomous demo session (live simulation);
* ``paused``    - pause menu rendered over the frozen game frame.

Manual play and the simulation demo share the exact same
:class:`RaceSimulation` and renderer used by :class:`RacingEnv`, so the
playable game and the RL environment cannot diverge.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import pygame

from rl_racing.config.game_config import (
    CameraConfig,
    EnvConfig,
    GameSettings,
    RenderConfig,
    WindowConfig,
)
from rl_racing.environment.simulation import RaceSimulation
from rl_racing.game.autopilot import DemoDriver
from rl_racing.game.input_handler import InputHandler
from rl_racing.game.menu import Menu, MenuResult
from rl_racing.game.renderer import RacingView, build_car_sprite
from rl_racing.game.theme import clear_font_cache, format_time, hex_to_rgb
from rl_racing.tracks.base_track import BaseTrack
from rl_racing.tracks.registry import get_track, list_tracks
from rl_racing.utils.geometry import clamp

TOGGLE_LABELS = {
    "debug_panel": "Debug panel",
    "sensors": "Sensor rays",
    "checkpoints": "Checkpoints",
    "centerline": "Centerline",
    "boundaries": "Boundaries",
    "minimap": "Minimap",
    "hints": "Control hints",
}

CRASH_PENALTY_SECONDS = 2.0
RESPAWN_DELAY = 1.05


def session_env_config() -> EnvConfig:
    """Environment limits for an interactive (endless) session."""
    return EnvConfig(
        max_episode_steps=10**9,
        max_episode_seconds=1e9,
        terminate_on_crash=False,
        terminate_on_lap=False,
        randomize_spawn=False,
        randomize_initial_speed=False,
        initial_speed=0.0,
        physics_steps_per_action=1,
    )


class RacingApp:
    """Interactive game: menus, manual driving and the autonomous demo."""

    def __init__(
        self,
        track_key: str = "green_valley",
        mode: str = "menu",
        *,
        window_config: Optional[WindowConfig] = None,
        settings: Optional[GameSettings] = None,
        camera_config: Optional[CameraConfig] = None,
        render_config: Optional[RenderConfig] = None,
    ) -> None:
        if mode not in ("menu", "manual", "sim"):
            raise ValueError("mode must be 'menu', 'manual' or 'sim'")
        self.window_config = window_config or WindowConfig()
        self.camera_config = camera_config or CameraConfig()
        self.render_config = render_config or RenderConfig()
        self.settings = settings or GameSettings()
        self.window_size = (int(self.window_config.width), int(self.window_config.height))

        pygame.init()
        # Fonts cached before a previous pygame.quit() are invalid after a
        # fresh init (relevant for tests that create several apps in a row).
        clear_font_cache()
        pygame.display.set_caption(self.window_config.title)
        flags = pygame.RESIZABLE if self.window_config.resizable else 0
        self._screen = pygame.display.set_mode(self.window_size, flags)
        try:
            icon_src = build_car_sprite()
            pygame.display.set_icon(pygame.transform.smoothscale(icon_src, (32, 32)))
        except Exception:
            pass

        self.tracks: List[BaseTrack] = list_tracks()
        self.menu = Menu(self.tracks, self.settings, track_key)
        self.handler = InputHandler(self.settings)
        self.clock = pygame.time.Clock()

        self.mode = "menu"
        self.paused = False
        self.running = False
        self.track: Optional[BaseTrack] = None
        self.sim: Optional[RaceSimulation] = None
        self.view: Optional[RacingView] = None
        self.driver: Optional[DemoDriver] = None
        self.best_laps: Dict[str, float] = {}
        self.toast: Optional[Tuple[str, Optional[str], Tuple[int, int, int], float]] = None
        self.respawn_timer = 0.0
        self.accumulator = 0.0
        self._fps = float(self.window_config.fps)

        if mode in ("manual", "sim"):
            self._start_session(mode, track_key)
        else:
            self.menu.select_track(track_key)

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------
    def _ensure_view(self, track: BaseTrack) -> RacingView:
        if self.view is None or self.view.track.key != track.key:
            # Drop the previous view without closing the display: the menu
            # keeps using the same window.
            self.view = None
            self.view = RacingView(
                track,
                window_size=self.window_size,
                camera_config=self.camera_config,
                render_config=self.render_config,
                human=True,
                draw_hud=True,
            )
        return self.view

    def _start_session(self, mode: str, track_key: str) -> None:
        track = get_track(track_key)
        sim = RaceSimulation(track, env_config=session_env_config())
        sim.reset(arc=0.0, lateral=0.0, speed=0.0)
        view = self._ensure_view(track)
        self.track = track
        self.sim = sim
        self.mode = mode
        self.driver = DemoDriver(track, sim.physics_config) if mode == "sim" else None
        self.respawn_timer = 0.0
        self.accumulator = 0.0
        self.paused = False
        self.menu.select_track(track.key)
        self.handler.reset()

        # Snap the camera to the start line first, then apply the user's mode.
        cam = view.camera
        cam.mode = "follow"
        cam.user_zoom = float(clamp(self.settings.camera_zoom, 0.7, 1.45))
        view.on_reset(sim)
        if self.settings.camera_mode != "follow":
            cam.set_mode(self.settings.camera_mode)

        accent = hex_to_rgb(track.colors["ui_accent"])
        if mode == "sim":
            self.toast = ("SIMULATION MODE", "Autonomous demo driver active - press ESC to pause", (176, 107, 255), 2.6)
        else:
            self.toast = ("MANUAL DRIVE", f"{track.display_name} - {track.difficulty}", accent, 2.4)

    def _restart_session(self) -> None:
        if self.sim is None or self.view is None or self.track is None:
            return
        self.sim.reset(arc=0.0, lateral=0.0, speed=0.0)
        if self.driver is not None:
            self.driver.reset()
        self.view.on_reset(self.sim)
        self.respawn_timer = 0.0
        self.accumulator = 0.0
        accent = hex_to_rgb(self.track.colors["ui_accent"])
        self.toast = ("LAP RESTARTED", "Back on the start line", accent, 1.4)

    def _end_session(self) -> None:
        self.view = None
        self.sim = None
        self.driver = None
        self.track = None
        self.mode = "menu"
        self.paused = False
        self.toast = None
        self.respawn_timer = 0.0
        self.accumulator = 0.0

    def _apply_camera_settings(self) -> None:
        if self.view is None:
            return
        cam = self.view.camera
        if cam.mode != self.settings.camera_mode:
            cam.set_mode(self.settings.camera_mode)
        cam.user_zoom = float(clamp(self.settings.camera_zoom, 0.7, 1.45))

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self) -> None:
        self.running = True
        try:
            while self.running:
                raw_dt = self.clock.tick(self.window_config.fps) / 1000.0
                frame_dt = max(0.0, min(raw_dt, self.render_config.max_frame_dt))
                inst_fps = 1.0 / max(raw_dt, 1e-4)
                self._fps += (inst_fps - self._fps) * 0.08
                events = pygame.event.get()

                if self.paused:
                    self._handle_pause(events, frame_dt)
                elif self.mode == "menu" or self.sim is None or self.view is None:
                    self._handle_menu(events, frame_dt)
                else:
                    self._handle_drive(events, frame_dt)

                if pygame.display.get_surface() is not None:
                    pygame.display.flip()
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        self.view = None
        try:
            pygame.quit()
        except Exception:
            pass
        clear_font_cache()

    # ------------------------------------------------------------------
    # Menu state
    # ------------------------------------------------------------------
    def _draw_menu(self, frame_dt: float) -> None:
        self.menu.update(frame_dt)
        surface = pygame.display.get_surface() or self._screen
        self.menu.draw(surface)

    def _handle_menu(self, events, frame_dt: float) -> None:
        result: Optional[MenuResult] = None
        for event in events:
            r = self.menu.handle_event(event)
            if r is not None:
                result = r
                break
        if result is not None:
            self._handle_menu_result(result)
        if self.mode == "menu":
            self._draw_menu(frame_dt)

    def _handle_menu_result(self, result: MenuResult) -> None:
        action = result.action
        if action == "quit":
            self.running = False
        elif action == "start_manual":
            self._start_session("manual", result.track_key or self.menu.current_track.key)
        elif action == "start_sim":
            self._start_session("sim", result.track_key or self.menu.current_track.key)
        elif action == "resume":
            self.paused = False

    # ------------------------------------------------------------------
    # Driving state
    # ------------------------------------------------------------------
    def _handle_drive(self, events, frame_dt: float) -> None:
        assert self.view is not None and self.sim is not None and self.track is not None
        commands = self.handler.process_events(events, self.view.camera)
        accent = hex_to_rgb(self.track.colors["ui_accent"])
        for cmd in commands:
            if cmd == "quit":
                self.running = False
                return
            if cmd == "pause":
                self.paused = True
                self.menu.open_pause()
                self._render_pause()
                return
            if cmd == "restart":
                self._restart_session()
            elif cmd.startswith("toggle:"):
                _, attr, state = cmd.split(":", 2)
                label = TOGGLE_LABELS.get(attr, attr.replace("_", " ").title())
                col = accent if state == "on" else (148, 163, 184)
                self.toast = (f"{label}: {'ON' if state == 'on' else 'OFF'}", None, col, 1.2)
            elif cmd.startswith("camera:"):
                mode = cmd.split(":", 1)[1]
                self.toast = ("CAMERA", f"{mode.title()} view", accent, 1.2)
            elif cmd.startswith("zoom:"):
                pass

        # Advance the fixed-timestep simulation.
        sim = self.sim
        step_dt = sim.physics.dt
        if self.respawn_timer > 0.0:
            self.respawn_timer -= frame_dt
            if self.respawn_timer <= 0.0:
                sim.respawn_at_last_gate()
                self.view.snap_camera(sim)
                self.toast = ("REJOINED", "Back on track at the last checkpoint", (84, 222, 140), 1.4)
            self.accumulator = 0.0
        else:
            self.accumulator += frame_dt
            steps = 0
            while self.accumulator >= step_dt and steps < 6 and self.respawn_timer <= 0.0:
                self._step_simulation()
                self.accumulator -= step_dt
                steps += 1
            if steps >= 6:
                self.accumulator = 0.0

        # Toast fade.
        if self.toast is not None:
            title, subtitle, color, remaining = self.toast
            remaining -= frame_dt
            if remaining <= 0.0:
                self.toast = None
            else:
                self.toast = (title, subtitle, color, remaining)

        self._render_drive(frame_dt)

    def _step_simulation(self) -> None:
        sim = self.sim
        if sim is None or self.track is None:
            return
        if self.mode == "sim" and self.driver is not None:
            steer, throttle = self.driver.act(sim)
        else:
            steer, throttle = self.handler.controls()
        _obs, _reward, _terminated, _truncated, info = sim.step(steer, throttle)

        if info.get("crash_event"):
            sim.lap_time += CRASH_PENALTY_SECONDS
            self.respawn_timer = RESPAWN_DELAY
            self.toast = (
                "CRASHED",
                f"+{CRASH_PENALTY_SECONDS:.1f} s penalty - rejoining at the last checkpoint",
                (255, 84, 100),
                1.9,
            )
        if info.get("exploit_event"):
            self.toast = (
                "ILLEGAL RE-CROSSING",
                "Passed checkpoints only count once per lap",
                (255, 186, 82),
                1.8,
            )
        if info.get("lap_completed") and sim.lap_times:
            lap_time = float(sim.lap_times[-1])
            key = self.track.key
            best = self.best_laps.get(key)
            if best is None or lap_time < best:
                self.best_laps[key] = lap_time
                self.toast = ("NEW BEST LAP", format_time(lap_time), (255, 224, 102), 2.8)
            else:
                self.toast = (
                    "LAP COMPLETE",
                    f"{format_time(lap_time)}   best {format_time(best)}",
                    (84, 222, 140),
                    2.4,
                )

    def _render_drive(self, frame_dt: float, toast="auto") -> pygame.Surface:
        assert self.view is not None and self.sim is not None and self.track is not None
        self._apply_camera_settings()
        mode_label = "AUTONOMOUS" if self.mode == "sim" else "MANUAL"
        return self.view.render_frame(
            self.sim,
            dt=frame_dt,
            draw_hud=True,
            snap_camera=False,
            toggles=self.settings.debug_toggles(),
            mode_label=mode_label,
            best_lap=self.best_laps.get(self.track.key),
            show_hints=self.settings.hints,
            toast=self.toast if toast == "auto" else toast,
            fps=self._fps,
        )

    # ------------------------------------------------------------------
    # Pause state
    # ------------------------------------------------------------------
    def _render_pause(self) -> None:
        if self.view is None or self.sim is None:
            return
        self._apply_camera_settings()
        surface = self._render_drive(0.0, toast=None)
        self.menu.draw(surface)

    def _handle_pause(self, events, frame_dt: float) -> None:
        assert self.view is not None and self.sim is not None
        result: Optional[MenuResult] = None
        for event in events:
            r = self.menu.handle_event(event)
            if r is not None:
                result = r
                break
        if result is not None:
            action = result.action
            if action == "resume":
                self.paused = False
            elif action == "restart":
                self.paused = False
                self._restart_session()
            elif action == "main_menu":
                self._end_session()
                self.menu.open_main()
                self._draw_menu(frame_dt)
                return
            elif action == "quit":
                self.running = False
                return
            elif action in ("start_manual", "start_sim"):
                self.paused = False
                self._start_session("manual" if action == "start_manual" else "sim",
                                    result.track_key or self.track.key)
        if not self.running:
            return
        if self.paused and self.menu.screen == "pause":
            self.menu.update(frame_dt)
            self._render_pause()
        elif self.paused:
            # Settings opened from the pause menu.
            self.menu.update(frame_dt)
            surface = pygame.display.get_surface() or self._screen
            self.menu.draw(surface)
