"""Game layer tests: camera, theme helpers, input handling, renderer, autopilot."""
from __future__ import annotations

import math

import numpy as np
import pygame
import pytest

from rl_racing.config.game_config import CameraConfig, DebugToggles, GameSettings
from rl_racing.environment.simulation import RaceSimulation
from rl_racing.game.autopilot import DemoDriver
from rl_racing.game.camera import Camera
from rl_racing.game.input_handler import InputHandler
from rl_racing.game.renderer import RacingView, build_car_shadow, build_car_sprite
from rl_racing.game.theme import (
    clear_font_cache,
    ellipsize,
    format_time,
    get_font,
    hex_to_rgb,
    mix,
    rgba,
)


@pytest.fixture(scope="module", autouse=True)
def pygame_context():
    pygame.init()
    clear_font_cache()
    yield
    pygame.quit()


# ---------------------------------------------------------------------------
# Theme helpers
# ---------------------------------------------------------------------------
def test_hex_to_rgb_accepts_strings_and_sequences():
    assert hex_to_rgb("#ff8040") == (255, 128, 64)
    assert hex_to_rgb("ff8040") == (255, 128, 64)
    assert hex_to_rgb("#00ff00") == (0, 255, 0)
    assert hex_to_rgb((10, 20, 30)) == (10, 20, 30)
    assert hex_to_rgb([10, 20, 30, 40]) == (10, 20, 30)
    assert rgba("#102030", 128) == (16, 32, 48, 128)
    assert rgba((1, 2, 3)) == (1, 2, 3, 255)


def test_mix_interpolates():
    assert mix((0, 0, 0), (100, 200, 40), 0.0) == (0, 0, 0)
    assert mix((0, 0, 0), (100, 200, 40), 1.0) == (100, 200, 40)
    assert mix((0, 0, 0), (100, 200, 40), 0.5) == (50, 100, 20)
    assert mix("#000000", "#ffffff", 0.25) == (63, 63, 63)


def test_format_time():
    assert format_time(None) == "--:--.---"
    assert format_time(0.0) == "0:00.000"
    assert format_time(1.5) == "0:01.500"
    assert format_time(61.2345) == "1:01.234"
    assert format_time(3599.999) == "59:59.999"
    assert format_time(-3.0) == "0:00.000"
    assert format_time(65.0) == format_time(65.0)


def test_font_cache_and_ellipsize():
    font = get_font(20)
    assert get_font(20) is font
    assert get_font(21) is not font
    assert get_font(20, bold=True) is not font
    long_text = "APEX RL - Autonomous Racing Simulator and Gymnasium Environment"
    short = ellipsize(font, long_text, 120)
    assert font.size(short)[0] <= 120
    assert short.endswith("...") or short.endswith("…")
    assert ellipsize(font, "short", 500) == "short"
    clear_font_cache()
    assert get_font(20) is not font


def test_build_car_assets():
    sprite = build_car_sprite()
    shadow = build_car_shadow()
    assert isinstance(sprite, pygame.Surface)
    assert isinstance(shadow, pygame.Surface)
    assert sprite.get_width() > 20 and sprite.get_height() > 10
    assert shadow.get_size() == sprite.get_size()
    # The sprite is not empty.
    arr = pygame.surfarray.array_alpha(sprite) if sprite.get_flags() & pygame.SRCALPHA else None
    colors = pygame.surfarray.array3d(sprite)
    assert colors.std() > 5.0
    _ = arr


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------
def test_camera_follow_and_transforms(tracks):
    track = tracks["green_valley"]
    cam = Camera(CameraConfig())
    cam.configure(track)
    cam.set_viewport(1280, 720)
    assert cam.mode == "follow"
    cam.snap((100.0, 200.0))
    assert cam.center == pytest.approx([100.0, 200.0])
    assert cam.zoom == pytest.approx(0.9 * (track.default_zoom / 0.9))
    # world_to_screen and screen_to_world are inverses.
    for x, y in [(0.0, 0.0), (100.0, 200.0), (-450.0, 900.0)]:
        sx, sy = cam.world_to_screen(x, y)
        wx, wy = cam.screen_to_world(sx, sy)
        assert (wx, wy) == pytest.approx((x, y))
    assert cam.world_to_screen(100.0, 200.0) == pytest.approx((640.0, 360.0))
    # Array version matches the scalar version.
    pts = np.array([[0.0, 0.0], [100.0, 200.0], [-450.0, 900.0]])
    out = cam.world_to_screen_array(pts)
    for point, mapped in zip(pts, out):
        assert tuple(mapped) == pytest.approx(cam.world_to_screen(float(point[0]), float(point[1])))
    # View rectangle covers the viewport.
    x0, y0, x1, y1 = cam.view_rect_world()
    assert x0 < cam.center[0] < x1 and y0 < cam.center[1] < y1
    assert (x1 - x0) == pytest.approx(1280.0 / cam.zoom)


def test_camera_smoothing_converges(tracks):
    cam = Camera(CameraConfig())
    cam.configure(tracks["green_valley"])
    cam.snap((0.0, 0.0))
    target = np.array([300.0, 0.0])
    cam.update(target, (0.0, 0.0), 1.0 / 60.0)
    assert 0.0 < cam.center[0] < 300.0  # eased, not teleported
    for _ in range(600):
        cam.update(target, (0.0, 0.0), 1.0 / 60.0)
    assert cam.center == pytest.approx(target, abs=0.5)
    # Larger dt moves further in a single update.
    c1 = Camera(CameraConfig())
    c1.configure(tracks["green_valley"])
    c1.snap((0.0, 0.0))
    c1.update(target, (0.0, 0.0), 0.016)
    c2 = Camera(CameraConfig())
    c2.configure(tracks["green_valley"])
    c2.snap((0.0, 0.0))
    c2.update(target, (0.0, 0.0), 0.05)
    assert c2.center[0] > c1.center[0]


def test_camera_lookahead_is_limited(tracks):
    cam = Camera(CameraConfig())
    cam.configure(tracks["green_valley"])
    cam.snap((0.0, 0.0), (10_000.0, 0.0))
    offset = cam.center - np.asarray(tracks["green_valley"].camera_bias)
    assert np.linalg.norm(offset) == pytest.approx(cam.config.max_lookahead, abs=1e-6)
    assert offset[0] > 0.0


def test_camera_modes(tracks):
    track = tracks["neon_challenge"]
    cam = Camera(CameraConfig())
    cam.configure(track)
    cam.set_viewport(1280, 720)
    cam.snap((0.0, 0.0))
    follow_zoom = cam.zoom

    assert cam.cycle_mode() == "overview"
    cam.snap((0.0, 0.0))
    assert cam.center == pytest.approx(track.center)
    # The whole circuit fits into the viewport in overview mode.
    x0, y0, x1, y1 = cam.view_rect_world()
    assert x0 <= track.xmin + 1e-6 and x1 >= track.xmax - 1e-6
    assert y0 <= track.ymin + 1e-6 and y1 >= track.ymax - 1e-6
    assert cam.zoom != pytest.approx(follow_zoom)

    assert cam.cycle_mode() == "fixed"
    # Fixed mode freezes the camera where it was (the overview centre here).
    frozen_center = cam.center.copy()
    frozen_zoom = cam.zoom
    for pos in ((123.0, 45.0), (500.0, 500.0)):
        cam.snap(pos)
        assert cam.center == pytest.approx(frozen_center)
        assert cam.zoom == pytest.approx(frozen_zoom)
        cam.update(pos, (50.0, -20.0), 0.1)
        assert cam.center == pytest.approx(frozen_center)
        assert cam.zoom == pytest.approx(frozen_zoom)

    assert cam.cycle_mode() == "follow"
    assert cam.mode == "follow"
    cam.snap((123.0, 45.0))
    assert cam.center == pytest.approx((123.0, 45.0))

    with pytest.raises(ValueError):
        cam.set_mode("chase")


def test_camera_toggle_overview_remembers_previous_mode(tracks):
    cam = Camera(CameraConfig())
    cam.configure(tracks["green_valley"])
    cam.set_mode("fixed")
    cam.snap((10.0, 10.0))
    assert cam.toggle_overview() == "overview"
    assert cam.toggle_overview() == "fixed"


def test_camera_zoom_is_clamped_and_scales_follow_zoom(tracks):
    cam = Camera(CameraConfig())
    cam.configure(tracks["green_valley"])
    base = cam.base_zoom
    cam.add_user_zoom(10.0)
    assert cam.user_zoom == pytest.approx(1.45)
    cam.add_user_zoom(-100.0)
    assert cam.user_zoom == pytest.approx(0.7)
    cam.add_user_zoom(0.3)
    cam.snap((0.0, 0.0))
    assert cam.zoom == pytest.approx(base * cam.user_zoom)


def test_camera_without_track_uses_plain_zoom():
    cam = Camera(CameraConfig())
    cam.set_viewport(1280, 720)
    cam.snap((10.0, 20.0), (100.0, 0.0))
    assert cam.center == pytest.approx((10.0, 20.0))
    assert cam.zoom == pytest.approx(cam.base_zoom)
    cam.update((90.0, 20.0), (0.0, 0.0), 0.1)
    assert cam.center[0] > 10.0


# ---------------------------------------------------------------------------
# Input handler
# ---------------------------------------------------------------------------
def key_event(key):
    return pygame.event.Event(pygame.KEYDOWN, key=key)


def test_input_handler_maps_keys_to_commands(tracks):
    settings = GameSettings()
    handler = InputHandler(settings)
    cam = Camera(CameraConfig())
    cam.configure(tracks["green_valley"])

    assert handler.process_events([pygame.event.Event(pygame.QUIT)], cam) == ["quit"]
    assert handler.process_events([key_event(pygame.K_ESCAPE)], cam) == ["pause"]
    assert handler.process_events([key_event(pygame.K_p)], cam) == ["pause"]
    assert handler.process_events([key_event(pygame.K_r)], cam) == ["restart"]

    # Debug toggles flip the shared settings and report the new state.
    sensors = settings.sensors
    assert handler.process_events([key_event(pygame.K_F2)], cam) == [
        f"toggle:sensors:{'off' if sensors else 'on'}"
    ]
    assert settings.sensors is (not sensors)
    assert handler.process_events([key_event(pygame.K_F2)], cam) == [
        f"toggle:sensors:{'on' if sensors else 'off'}"
    ]
    assert settings.sensors is sensors
    for key, attr in (
        (pygame.K_F1, "debug_panel"),
        (pygame.K_F3, "checkpoints"),
        (pygame.K_F4, "centerline"),
        (pygame.K_F5, "boundaries"),
        (pygame.K_F6, "minimap"),
        (pygame.K_h, "hints"),
    ):
        before = getattr(settings, attr)
        cmds = handler.process_events([key_event(key)], cam)
        assert getattr(settings, attr) is (not before)
        assert cmds == [f"toggle:{attr}:{'on' if not before else 'off'}"]

    # Tab cycles the camera mode and updates the settings.
    assert cam.mode == "follow"
    cmds = handler.process_events([key_event(pygame.K_TAB)], cam)
    assert cam.mode == "overview" and settings.camera_mode == "overview"
    assert cmds == ["camera:overview"]
    handler.process_events([key_event(pygame.K_TAB)], cam)
    handler.process_events([key_event(pygame.K_TAB)], cam)
    assert cam.mode == "follow" and settings.camera_mode == "follow"

    # Zoom via keyboard and mouse wheel, clamped to the allowed range.
    cam.user_zoom = 1.0
    cmds = handler.process_events([key_event(pygame.K_EQUALS)], cam)
    assert cmds == ["zoom:106"]
    assert cam.user_zoom == pytest.approx(1.06)
    assert settings.camera_zoom == pytest.approx(1.06)
    cmds = handler.process_events([key_event(pygame.K_MINUS)], cam)
    assert cmds == ["zoom:100"]
    wheel = pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=-2)
    cmds = handler.process_events([wheel], cam)
    assert cam.user_zoom == pytest.approx(0.88)
    assert cmds == ["zoom:88"]
    for _ in range(50):
        handler.process_events([key_event(pygame.K_MINUS)], cam)
    assert cam.user_zoom == 0.7
    up_wheel = pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=1)
    for _ in range(50):
        handler.process_events([up_wheel], cam)
    assert cam.user_zoom == 1.45
    assert settings.camera_zoom == 1.45


def test_input_handler_without_camera_ignores_view_keys():
    settings = GameSettings()
    handler = InputHandler(settings)
    assert handler.process_events([key_event(pygame.K_TAB)]) == []
    assert handler.process_events([key_event(pygame.K_EQUALS)]) == []
    wheel = pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=1)
    assert handler.process_events([wheel]) == []
    assert settings.camera_mode == "follow"


def test_input_handler_controls_without_keys_is_neutral():
    handler = InputHandler(GameSettings())
    assert handler.controls() == (0.0, 0.0)


# ---------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------
def test_racing_view_offscreen_renders_all_overlays(tracks):
    track = tracks["green_valley"]
    sim = RaceSimulation(track)
    sim.reset(arc=150.0, lateral=0.0, speed=120.0)
    view = RacingView(track, (960, 600), human=False, draw_hud=True)
    try:
        assert view.surface.get_size() == (960, 600)
        assert view.world_surface.get_width() > 0
        view.on_reset(sim)
        surface = view.render_frame(sim, dt=1.0 / 60.0)
        assert surface is view.surface
        assert surface.get_size() == (960, 600)
        base_pixels = pygame.surfarray.array3d(surface).copy()
        assert base_pixels.std() > 10.0

        all_on = DebugToggles(sensors=True, checkpoints=True, centerline=True, boundaries=True,
                              debug_panel=True, minimap=True)
        for _ in range(5):
            surface = view.render_frame(
                sim, dt=1.0 / 60.0, toggles=all_on, mode_label="AUTONOMOUS", best_lap=12.345,
                show_hints=True, toast=("TEST TOAST", "subtitle", (255, 200, 80), 1.5), fps=60.0,
            )
        overlaid = pygame.surfarray.array3d(surface).copy()
        assert not np.array_equal(base_pixels, overlaid)

        # HUD can be disabled entirely.
        surface = view.render_frame(sim, dt=1.0 / 60.0, draw_hud=False, snap_camera=True)
        assert surface.get_size() == (960, 600)
        # Crash visualisation renders without errors.
        sim.car.crashed = True
        view.render_frame(sim, dt=1.0 / 60.0, toggles=all_on, toast=None)
        assert sim.car.crashed  # renderer must not mutate the simulation
    finally:
        view.close()


@pytest.mark.parametrize("size", [(1280, 720), (800, 450)])
def test_racing_view_rgb_output_is_valid(tracks, size):
    track = tracks["neon_challenge"]
    sim = RaceSimulation(track)
    sim.reset(arc=0.0, lateral=0.0, speed=0.0)
    view = RacingView(track, size, human=False)
    try:
        view.on_reset(sim)
        surface = view.render_frame(sim, dt=1.0 / 60.0, toggles=DebugToggles(sensors=True))
        assert surface.get_size() == size
        rgb = pygame.surfarray.array3d(surface)
        assert rgb.shape == (size[0], size[1], 3)
        assert rgb.min() >= 0 and rgb.max() <= 255
        assert rgb.std() > 5.0
    finally:
        view.close()


# ---------------------------------------------------------------------------
# Autopilot
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("key", ["green_valley", "silverstone_technical", "neon_challenge"])
def test_demo_driver_laps_cleanly(tracks, key):
    track = tracks[key]
    sim = RaceSimulation(track, env_config=None)
    sim.env_config.terminate_on_crash = False
    sim.env_config.terminate_on_lap = False
    sim.env_config.max_episode_steps = 10**9
    sim.env_config.max_episode_seconds = 1e9
    sim.reset(arc=0.0, lateral=0.0, speed=0.0)
    driver = DemoDriver(track, sim.physics_config)
    crashes = 0
    steps = 0
    while len(sim.lap_times) < 2 and steps < 6000:
        steer, throttle = driver.act(sim)
        assert -1.0 <= steer <= 1.0
        assert -1.0 <= throttle <= 1.0
        _, _, _, _, info = sim.step(steer, throttle)
        steps += 1
        if info["crash_event"]:
            crashes += 1
            sim.respawn_at_last_gate()
    assert crashes == 0, key
    assert len(sim.lap_times) == 2, key
    assert sim.exploit_count == 0
    # The first lap starts from rest; the rolling second lap is never slower.
    first_lap, second_lap = sim.lap_times
    assert first_lap == pytest.approx(second_lap, abs=1.5)
    assert second_lap <= first_lap + 1e-6
    assert 5.0 < second_lap < 30.0
    assert sim.checkpoints_this_lap == 0
    assert sim.gate_pointer == 0
    assert sim.lap_count == 2


def test_demo_driver_starts_from_rest(tracks):
    track = tracks["green_valley"]
    sim = RaceSimulation(track)
    sim.reset(arc=0.0, lateral=0.0, speed=0.0)
    driver = DemoDriver(track)
    steer, throttle = driver.act(sim)
    assert throttle == 1.0  # full throttle when stopped
    assert -1.0 <= steer <= 1.0
    target = driver.target_speed(sim)
    assert 20.0 <= target <= 0.86 * sim.physics_config.max_speed + 1e-6
    # After one second the driver is up to speed and tracking the line.
    for _ in range(60):
        sim.step(*driver.act(sim))
    assert not sim.car.crashed
    assert sim.car.forward_speed() > 100.0
    assert abs(sim.progress.lateral) < 20.0
    assert sim.checkpoints_this_lap == 0  # first gate is ~385 units ahead
