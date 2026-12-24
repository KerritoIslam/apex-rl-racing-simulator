"""Headless tests for the menus and the application shell (SDL dummy driver)."""
from __future__ import annotations

import pygame
import pytest

from rl_racing.config.game_config import GameSettings, WindowConfig
from rl_racing.game.app import (
    CRASH_PENALTY_SECONDS,
    RESPAWN_DELAY,
    RacingApp,
    TOGGLE_LABELS,
    session_env_config,
)
from rl_racing.game.hud import MiniMap
from rl_racing.game.menu import (
    MAIN_ITEMS,
    PAUSE_ITEMS,
    SETTINGS_ROWS,
    Menu,
    MenuResult,
    wrap_text,
)
from rl_racing.game.theme import clear_font_cache, get_font
from rl_racing.tracks import list_tracks

SMALL_WINDOW = WindowConfig(width=960, height=600, fps=60, resizable=True)


@pytest.fixture(autouse=True)
def _pygame_ready():
    """pygame.init() is cheap and idempotent; apps quit the library on shutdown."""
    pygame.init()
    clear_font_cache()


def key(k):
    return pygame.event.Event(pygame.KEYDOWN, key=k)


def click(pos):
    return pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(int(pos[0]), int(pos[1])))


def test_menu_constants():
    assert [a for _, a in MAIN_ITEMS] == ["manual", "tracks", "sim", "settings", "quit"]
    assert [a for _, a in PAUSE_ITEMS] == ["resume", "restart", "settings", "main_menu", "quit"]
    assert len(SETTINGS_ROWS) == 10
    assert SETTINGS_ROWS[0] == ("Camera Mode", "camera_mode", "choice")
    assert SETTINGS_ROWS[-1][2] == "action"
    assert {attr for attr, _ in TOGGLE_LABELS.items()} == {
        "debug_panel", "sensors", "checkpoints", "centerline", "boundaries", "minimap", "hints"
    }
    cfg = session_env_config()
    assert cfg.max_episode_steps >= 10**8 and cfg.max_episode_seconds >= 1e9
    assert cfg.terminate_on_crash is False and cfg.terminate_on_lap is False
    assert cfg.randomize_spawn is False and cfg.initial_speed == 0.0
    assert CRASH_PENALTY_SECONDS == 2.0 and RESPAWN_DELAY > 0.0


def test_wrap_text():
    font = get_font(18)
    text = "The quick brown fox jumps over the lazy dog near the river bank"
    lines = wrap_text(font, text, 140)
    assert len(lines) > 1
    assert all(font.size(line)[0] <= 140 for line in lines)
    assert " ".join(lines) == text
    assert wrap_text(font, "", 100) == []
    assert wrap_text(font, "word", 100) == ["word"]


# ---------------------------------------------------------------------------
# Standalone Menu widget
# ---------------------------------------------------------------------------
def test_menu_navigation_main_tracks_settings_and_pause():
    pygame.init()
    clear_font_cache()
    try:
        tracks = list_tracks()
        settings = GameSettings()
        menu = Menu(tracks, settings, "green_valley")
        surface = pygame.Surface((1280, 720))

        # ---- Main screen -------------------------------------------------
        assert menu.screen == "main" and menu.current_track.key == "green_valley"
        menu.update(1 / 60.0)
        menu.draw(surface)
        assert len(menu._rects_main) == len(MAIN_ITEMS)
        assert menu._rects_main[0].collidepoint(*menu._rects_main[0].center)

        # Hover highlights the item; clicking SIMULATION MODE starts the demo.
        menu.handle_event(pygame.event.Event(pygame.MOUSEMOTION, pos=menu._rects_main[2].center))
        assert menu.main_index == 2
        result = menu.handle_event(click(menu._rects_main[2].center))
        assert result == MenuResult("start_sim", "green_valley")
        menu.handle_event(pygame.event.Event(pygame.MOUSEMOTION, pos=menu._rects_main[0].center))
        assert menu.main_index == 0

        # Wrapping keyboard navigation.
        menu.handle_event(key(pygame.K_UP))
        assert menu.main_index == len(MAIN_ITEMS) - 1
        menu.handle_event(key(pygame.K_DOWN))
        assert menu.main_index == 0
        menu.main_index = 4
        assert menu.handle_event(key(pygame.K_RETURN)) == MenuResult("quit")
        menu.main_index = 0
        assert menu.handle_event(key(pygame.K_SPACE)) == MenuResult("start_manual", "green_valley")
        assert menu.handle_event(key(pygame.K_ESCAPE)) is None

        # ---- Track selection ---------------------------------------------
        menu.main_index = 1
        assert menu.handle_event(key(pygame.K_RETURN)) is None
        assert menu.screen == "tracks"
        menu.draw(surface)
        assert len(menu._rects_tracks) == len(tracks)

        assert menu.current_track.key == "green_valley"
        menu.handle_event(key(pygame.K_LEFT))
        assert menu.current_track.key == "neon_challenge"  # wraps
        menu.handle_event(key(pygame.K_RIGHT))
        assert menu.current_track.key == "green_valley"
        menu.handle_event(key(pygame.K_RIGHT))
        assert menu.current_track.key == "silverstone_technical"
        assert menu.handle_event(key(pygame.K_RETURN)) == MenuResult(
            "start_manual", "silverstone_technical"
        )

        # Mouse: first click selects another card, second click launches it.
        menu.draw(surface)
        neon_rect = menu._rects_tracks[2]
        assert menu.handle_event(click(neon_rect.center)) is None
        assert menu.current_track.key == "neon_challenge"
        assert menu.handle_event(click(neon_rect.center)) == MenuResult(
            "start_manual", "neon_challenge"
        )
        # The drive button starts the selected track.
        assert menu._btn_drive is not None
        assert menu.handle_event(click(menu._btn_drive.center)) == MenuResult(
            "start_manual", "neon_challenge"
        )
        # The back button returns to the main menu.
        assert menu._btn_back is not None
        assert menu.handle_event(click(menu._btn_back.center)) is None
        assert menu.screen == "main"

        # Escape also leaves the track screen.
        menu.open_tracks()
        menu.handle_event(key(pygame.K_ESCAPE))
        assert menu.screen == "main"
        assert menu.handle_event(key(pygame.K_ESCAPE)) is None  # nothing to leave on main

        # ---- Settings screen ---------------------------------------------
        menu.open_settings("main")
        menu.draw(surface)
        assert menu.screen == "settings"
        assert SETTINGS_ROWS[menu.settings_index][1] == "camera_mode"
        assert settings.camera_mode == "follow"
        menu.handle_event(key(pygame.K_RIGHT))
        assert settings.camera_mode == "overview"
        menu.handle_event(key(pygame.K_LEFT))
        assert settings.camera_mode == "follow"
        menu.handle_event(key(pygame.K_LEFT))
        assert settings.camera_mode == "fixed"
        menu.handle_event(key(pygame.K_RETURN))  # activate cycles forward too
        assert settings.camera_mode == "follow"

        # Camera zoom row.
        menu.handle_event(key(pygame.K_DOWN))
        assert menu.settings_index == 1
        menu.handle_event(key(pygame.K_RIGHT))
        assert settings.camera_zoom == pytest.approx(1.05)
        for _ in range(40):
            menu.handle_event(key(pygame.K_LEFT))
        assert settings.camera_zoom == pytest.approx(0.7)
        for _ in range(3):
            menu.handle_event(key(pygame.K_RIGHT))
        assert settings.camera_zoom == pytest.approx(0.85)

        # Boolean rows: keyboard and mouse toggles.
        menu.handle_event(key(pygame.K_DOWN))  # debug_panel
        assert menu.settings_index == 2
        assert settings.debug_panel is False
        menu.handle_event(key(pygame.K_RETURN))
        assert settings.debug_panel is True
        menu.draw(surface)
        sensors_rect = menu._rects_settings[3]
        assert menu.handle_event(click(sensors_rect.center)) is None
        assert settings.sensors is True
        assert menu.settings_index == 3

        # Hover moves the selection.
        menu.handle_event(pygame.event.Event(pygame.MOUSEMOTION, pos=menu._rects_settings[5].center))
        assert menu.settings_index == 5

        # Reset to defaults (last row).
        menu.settings_index = len(SETTINGS_ROWS) - 1
        menu.draw(surface)
        menu.handle_event(key(pygame.K_RETURN))
        defaults = GameSettings()
        for field in ("camera_mode", "camera_zoom", "debug_panel", "sensors", "checkpoints",
                      "centerline", "boundaries", "minimap", "hints"):
            assert getattr(settings, field) == getattr(defaults, field), field

        # Up/down wrap around the list (the reset row stays selected after use).
        assert menu.settings_index == len(SETTINGS_ROWS) - 1
        menu.handle_event(key(pygame.K_DOWN))
        assert menu.settings_index == 0
        menu.handle_event(key(pygame.K_UP))
        assert menu.settings_index == len(SETTINGS_ROWS) - 1
        menu.handle_event(key(pygame.K_DOWN))
        assert menu.settings_index == 0

        # Escape returns to the main menu.
        menu.handle_event(key(pygame.K_ESCAPE))
        assert menu.screen == "main"

        # ---- Pause menu ---------------------------------------------------
        settings.camera_mode = "overview"
        menu.open_pause()
        menu.draw(surface)
        assert menu.screen == "pause"
        assert len(menu._rects_pause) == len(PAUSE_ITEMS)
        assert menu.handle_event(key(pygame.K_RETURN)) == MenuResult("resume")
        assert menu.handle_event(key(pygame.K_ESCAPE)) == MenuResult("resume")
        assert menu.handle_event(key(pygame.K_p)) == MenuResult("resume")
        menu.open_pause()
        menu.handle_event(key(pygame.K_DOWN))
        menu.draw(surface)
        assert menu.handle_event(click(menu._rects_pause[1].center)) == MenuResult("restart")
        menu.open_pause()
        menu.handle_event(key(pygame.K_UP))
        assert menu.pause_index == len(PAUSE_ITEMS) - 1
        assert menu.handle_event(key(pygame.K_RETURN)) == MenuResult("quit")
        menu.open_pause()
        menu.pause_index = 3
        assert menu.handle_event(key(pygame.K_RETURN)) == MenuResult("main_menu")

        # Pause -> settings -> back to pause.
        menu.open_pause()
        menu.handle_event(key(pygame.K_DOWN))
        menu.handle_event(key(pygame.K_DOWN))
        assert menu.handle_event(key(pygame.K_RETURN)) is None
        assert menu.screen == "settings" and menu.settings_return == "pause"
        assert settings.camera_mode == "overview"  # unchanged by opening settings
        menu.handle_event(key(pygame.K_ESCAPE))
        assert menu.screen == "pause"

        # Selecting another track keeps the menu consistent.
        menu.select_track("neon_challenge")
        assert menu.current_track.key == "neon_challenge"
        menu.select_track("unknown_key")
        assert menu.current_track.key == "green_valley"

        # Quit events propagate from any screen.
        assert menu.handle_event(pygame.event.Event(pygame.QUIT)) == MenuResult("quit")

        # MiniMap can render a static preview without a simulation.
        mm = MiniMap(tracks[0])
        mm.draw(surface, pygame.Rect(40, 40, 180, 180))
    finally:
        pygame.quit()
        clear_font_cache()


# ---------------------------------------------------------------------------
# RacingApp: simulation mode -> pause -> settings -> main menu
# ---------------------------------------------------------------------------
def test_app_menu_simulation_pause_and_return_to_menu():
    app = RacingApp("neon_challenge", "menu", window_config=SMALL_WINDOW)
    try:
        assert app.mode == "menu" and app.sim is None and app.view is None
        assert app.menu.screen == "main"
        assert app.menu.current_track.key == "neon_challenge"
        dt = 1.0 / 60.0

        # Draw the main menu (no events), then navigate: PLAY.. SIMULATION MODE.
        app._handle_menu([], dt)
        for _ in range(2):
            app._handle_menu([key(pygame.K_DOWN)], dt)
        assert app.menu.main_index == 2
        app._handle_menu([key(pygame.K_RETURN)], dt)

        # Session started.
        assert app.mode == "sim" and app.paused is False
        assert app.track.key == "neon_challenge"
        assert app.sim is not None and app.view is not None and app.driver is not None
        assert app.view.human is True
        assert app.view.track.key == "neon_challenge"
        assert app.sim.env_config.terminate_on_crash is False
        assert app.sim.env_config.terminate_on_lap is False
        assert app.sim.env_config.max_episode_steps >= 10**8
        assert app.toast is not None and app.toast[0] == "SIMULATION MODE"
        assert app.view.camera.mode == "follow"
        sim = app.sim

        # Advance 3 simulated seconds; the demo driver must get up to speed.
        for _ in range(180):
            app._handle_drive([], dt)
        assert sim.episode_time == pytest.approx(3.0, abs=0.06)
        assert sim.car.forward_speed() > 100.0
        assert sim.lap_time > 2.5
        assert not sim.car.crashed
        assert sim.lap_count == 0

        # ESC opens the pause menu and freezes the simulation.
        app._handle_drive([key(pygame.K_ESCAPE)], dt)
        assert app.paused is True and app.menu.screen == "pause"
        frozen = (sim.car.x, sim.car.y, sim.lap_time, sim.episode_time, sim.s_unwrapped)
        for _ in range(30):
            app._handle_pause([], dt)
        assert (sim.car.x, sim.car.y, sim.lap_time, sim.episode_time, sim.s_unwrapped) == frozen

        # Pause -> SETTINGS: change the camera mode and return.
        app._handle_pause([key(pygame.K_DOWN), key(pygame.K_DOWN), key(pygame.K_RETURN)], dt)
        assert app.menu.screen == "settings" and app.menu.settings_return == "pause"
        app._handle_pause([key(pygame.K_RIGHT)], dt)
        assert app.settings.camera_mode == "overview"
        app._handle_pause([], dt)  # draws the settings screen over the frozen frame
        app._handle_pause([key(pygame.K_ESCAPE)], dt)
        assert app.menu.screen == "pause" and app.paused is True
        app._handle_pause([key(pygame.K_ESCAPE)], dt)
        assert app.paused is False
        assert sim.episode_time == frozen[3]

        # Resuming applies the camera setting and continues the simulation.
        app._handle_drive([], dt)
        assert app.view.camera.mode == "overview"
        assert app.sim.episode_time > frozen[3]

        # Pause -> RESTART resets the lap.
        app._handle_drive([key(pygame.K_ESCAPE)], dt)
        app._handle_pause([key(pygame.K_DOWN), key(pygame.K_RETURN)], dt)
        assert app.paused is False
        assert app.sim.episode_time == 0.0
        assert app.sim.car.x == pytest.approx(app.track.spawn_pose(0.0, 0.0)[0])
        assert app.toast[0] == "LAP RESTARTED"
        assert app.view.camera.mode == "overview"  # user camera preference kept

        # Pause -> MAIN MENU tears down the session.
        for _ in range(20):
            app._handle_drive([], dt)
        app._handle_drive([key(pygame.K_ESCAPE)], dt)
        app._handle_pause([key(pygame.K_DOWN), key(pygame.K_DOWN), key(pygame.K_DOWN),
                           key(pygame.K_RETURN)], dt)
        assert app.mode == "menu" and app.sim is None and app.view is None
        assert app.driver is None and app.track is None and app.paused is False
        assert app.menu.screen == "main"
        app._handle_menu([], dt)  # draws main menu again
    finally:
        app.shutdown()
    assert app.view is None


# ---------------------------------------------------------------------------
# RacingApp: manual driving, debug hotkeys, crash penalty / respawn, restart
# ---------------------------------------------------------------------------
def test_app_manual_crash_respawn_restart_and_quit():
    app = RacingApp("green_valley", "manual", window_config=SMALL_WINDOW)
    try:
        assert app.mode == "manual" and app.driver is None
        assert app.sim is not None and app.sim.episode_time == 0.0
        assert app.toast is not None and app.toast[0] == "MANUAL DRIVE"
        sim = app.sim

        # Debug hotkeys flip the shared settings; the last toast wins.
        app._handle_drive([key(pygame.K_F2), key(pygame.K_F3)], 0.0)
        assert app.settings.sensors is True and app.settings.checkpoints is False
        assert app.toast[0] == "Checkpoints: OFF"
        app._handle_drive([key(pygame.K_h)], 0.0)
        assert app.settings.hints is False and app.toast[0] == "Control hints: OFF"
        app._handle_drive([key(pygame.K_h), key(pygame.K_F2)], 0.0)
        assert app.settings.hints is True and app.settings.sensors is False

        # Camera cycling and zooming via keys.
        app._handle_drive([key(pygame.K_TAB)], 0.0)
        assert app.view.camera.mode == "overview" and app.toast[0] == "CAMERA"
        assert app.settings.camera_mode == "overview"

        # Simulate a driver holding accelerate + full right until the car crashes.
        dt = 1.0 / 30.0
        app.handler.controls = lambda: (1.0, 1.0)
        frames = 0
        while not sim.car.crashed and frames < 600:
            app._handle_drive([], dt)
            frames += 1
        assert sim.car.crashed, "expected the car to hit the boundary"
        assert app.respawn_timer > 0.0
        assert app.toast is not None and app.toast[0] == "CRASHED"
        assert "+2.0 s" in app.toast[1]
        assert sim.last_reward.crash_penalty == -20.0
        assert sim.last_reward.off_track_penalty == -10.0
        lap_time_at_crash = sim.lap_time
        assert lap_time_at_crash > CRASH_PENALTY_SECONDS
        episode_time_at_crash = sim.episode_time
        crashed_pos = (sim.car.x, sim.car.y)

        # While waiting to respawn nothing advances and the car stays put.
        seen_delay_frames = 0
        while app.respawn_timer > 0.0 and seen_delay_frames < 300:
            app._handle_drive([], dt)
            seen_delay_frames += 1
        assert seen_delay_frames <= int(RESPAWN_DELAY / dt) + 2
        assert not sim.car.crashed
        assert sim.car.speed() == 0.0
        assert app.toast is not None and app.toast[0] == "REJOINED"
        # The replay penalty time is kept; the clock resumes from the respawn.
        assert sim.lap_time == pytest.approx(lap_time_at_crash, abs=dt * 2)
        assert sim.episode_time == pytest.approx(episode_time_at_crash, abs=1e-9)
        # Respawned on the centerline.
        assert sim.progress.distance < 1.0
        x, y, _heading = app.track.spawn_pose(0.0, 0.0)
        assert (x, y) != crashed_pos
        # The next frame drives the car again from the respawn point.
        app.handler.controls = lambda: (0.0, 0.0)
        app._handle_drive([], dt)
        assert sim.episode_time > episode_time_at_crash
        assert sim.car.speed() == 0.0

        # R restarts the lap from the start line.
        app._handle_drive([key(pygame.K_r)], dt)
        assert sim.episode_time < 0.2
        assert sim.lap_time < 0.2
        assert sim.lap_count == 0 and not sim.car.crashed
        assert app.respawn_timer == 0.0
        assert app.toast is not None and app.toast[0] == "LAP RESTARTED"

        # QUIT ends the loop.
        app.running = True
        app._handle_drive([pygame.event.Event(pygame.QUIT)], dt)
        assert app.running is False
    finally:
        app.shutdown()


def test_app_invalid_mode_raises():
    with pytest.raises(ValueError):
        RacingApp("green_valley", "spectate")


def test_app_run_loop_exits_on_quit_event():
    app = RacingApp("green_valley", "sim", window_config=SMALL_WINDOW)
    try:
        pygame.event.post(pygame.event.Event(pygame.QUIT))
        app.run()
        assert app.running is False
        assert app.mode == "sim"
    finally:
        app.shutdown()


def test_app_run_loop_in_menu_exits_on_quit_event():
    app = RacingApp("green_valley", "menu", window_config=SMALL_WINDOW)
    try:
        pygame.event.post(pygame.event.Event(pygame.QUIT))
        app.run()
        assert app.running is False
        assert app.mode == "menu"
    finally:
        app.shutdown()
