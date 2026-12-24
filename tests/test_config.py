"""Configuration defaults and validation."""
from __future__ import annotations

import math

import pytest

from rl_racing.config import (
    CAMERA_MODES,
    DISCRETE_ACTIONS,
    CameraConfig,
    EnvConfig,
    GameConfig,
    GameSettings,
    PhysicsConfig,
    RenderConfig,
    RewardConfig,
    SensorConfig,
    WindowConfig,
)
from rl_racing.config.physics_config import PhysicsConfig as PhysicsConfigDirect
from rl_racing.config.sensor_config import SensorConfig as SensorConfigDirect


def test_default_physics_config_is_coherent():
    cfg = PhysicsConfig()
    assert math.isclose(cfg.dt, 1.0 / 60.0)
    assert 0 < cfg.max_reverse_speed < cfg.max_speed
    assert cfg.brake_deceleration > cfg.engine_acceleration > cfg.reverse_acceleration > 0
    assert cfg.steer_return_rate > cfg.steer_rate > 0
    assert 0 < cfg.collision_margin < 20
    assert cfg.to_dict()["max_speed"] == cfg.max_speed


def test_default_sensor_config():
    cfg = SensorConfig()
    assert len(cfg.angles_deg) == len(cfg.names) == 7
    assert 0.0 in cfg.angles_deg
    assert min(cfg.angles_deg) == -max(cfg.angles_deg)
    assert cfg.max_range > 0
    assert "front" in cfg.names


def test_sensor_config_accepts_custom_angles_and_clamps_names():
    cfg = SensorConfig(angles_deg=(-10.0, 0.0, 10.0), names=("only_one",))
    assert cfg.names == ("sensor_0", "sensor_1", "sensor_2")


def test_sensor_config_rejects_bad_range():
    with pytest.raises(ValueError):
        SensorConfig(max_range=0.0)
    with pytest.raises(ValueError):
        SensorConfig(max_range=-5.0)


def test_reward_defaults_have_expected_signs():
    cfg = RewardConfig()
    assert cfg.progress_scale > 0
    assert cfg.checkpoint_reward > 0 and cfg.lap_reward > cfg.checkpoint_reward
    assert cfg.crash_penalty < 0 and cfg.off_track_penalty < 0
    assert cfg.exploit_penalty < 0 and cfg.idle_penalty < 0 and cfg.wrong_way_penalty < 0
    assert 0.0 <= cfg.on_track_reward < 0.05


def test_env_config_defaults():
    cfg = EnvConfig()
    assert cfg.max_episode_steps > 0
    assert cfg.max_episode_seconds > 0
    assert cfg.terminate_on_lap and cfg.terminate_on_crash
    assert cfg.randomize_spawn
    assert 0.0 < cfg.random_spawn_lateral_fraction <= 1.0
    assert cfg.physics_steps_per_action >= 1


def test_game_config_builds_defaults():
    cfg = GameConfig()
    assert isinstance(cfg.env, EnvConfig)
    assert isinstance(cfg.camera, CameraConfig)
    assert isinstance(cfg.window, WindowConfig)
    assert isinstance(cfg.render, RenderConfig)


def test_game_settings_defaults_and_toggles():
    settings = GameSettings()
    assert settings.camera_mode == "follow"
    assert settings.camera_mode in CAMERA_MODES
    assert 0.7 <= settings.camera_zoom <= 1.45
    toggles = settings.debug_toggles()
    assert toggles.sensors is settings.sensors
    assert toggles.checkpoints is settings.checkpoints
    assert toggles.centerline is settings.centerline
    assert toggles.boundaries is settings.boundaries
    assert toggles.debug_panel is settings.debug_panel
    assert toggles.minimap is settings.minimap
    settings.sensors = True
    settings.centerline = True
    toggles = settings.debug_toggles()
    assert toggles.sensors and toggles.centerline


def test_camera_modes_are_unique_and_expected():
    assert len(set(CAMERA_MODES)) == len(CAMERA_MODES) == 3
    assert CAMERA_MODES == ("follow", "overview", "fixed")


def test_discrete_action_table():
    assert len(DISCRETE_ACTIONS) == 7
    assert DISCRETE_ACTIONS[0] == (0.0, 0.0)
    assert DISCRETE_ACTIONS[1] == (0.0, 1.0)
    assert DISCRETE_ACTIONS[2] == (0.0, -1.0)
    assert (-1.0, 1.0) in DISCRETE_ACTIONS
    assert (1.0, 1.0) in DISCRETE_ACTIONS
    for steer, throttle in DISCRETE_ACTIONS:
        assert -1.0 <= steer <= 1.0
        assert -1.0 <= throttle <= 1.0


def test_package_exports_match_modules():
    assert PhysicsConfig is PhysicsConfigDirect
    assert SensorConfig is SensorConfigDirect
