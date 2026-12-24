"""Gymnasium API tests for RacingEnv."""
from __future__ import annotations

import math

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from rl_racing.config.game_config import DISCRETE_ACTIONS, EnvConfig
from rl_racing.config.sensor_config import SensorConfig
from rl_racing.environment.observation import (
    GLOBAL_FEATURE_NAMES,
    OBSERVATION_SCHEMA_VERSION,
    observation_feature_names,
    observation_size,
)
from rl_racing.environment.racing_env import RacingEnv
from rl_racing.environment.simulation import RaceSimulation
from rl_racing.game.autopilot import DemoDriver
from rl_racing.tracks import get_track

ALL_KEYS = ("green_valley", "silverstone_technical", "neon_challenge")
OPEN_CFG = dict(
    max_episode_steps=10**9,
    max_episode_seconds=1e9,
    terminate_on_crash=False,
    terminate_on_lap=False,
    randomize_spawn=False,
)


# ---------------------------------------------------------------------------
# Spaces / metadata
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("track", ALL_KEYS)
@pytest.mark.parametrize("mode", ["discrete", "continuous"])
def test_check_env_passes(track, mode):
    env = RacingEnv(track, mode)
    try:
        check_env(env, skip_render_check=True)
    finally:
        env.close()


def test_spaces_shapes_and_dtypes():
    env = RacingEnv("green_valley", "discrete")
    assert env.action_space.n == 7
    assert env.observation_space.shape == (13,)
    assert np.all(env.observation_space.low == -1.0)
    assert np.all(env.observation_space.high == 1.0)
    assert env.observation_space.dtype == np.float32
    assert env.track_key == "green_valley"
    assert env.render_mode is None
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert obs.dtype == np.float32
    assert env.discrete_action_table == DISCRETE_ACTIONS
    env.close()

    cont = RacingEnv("neon_challenge", "continuous")
    assert cont.action_space.shape == (2,)
    assert np.all(cont.action_space.low == -1.0)
    assert np.all(cont.action_space.high == 1.0)
    obs, info = cont.reset(seed=0)
    assert cont.observation_space.contains(obs)
    cont.close()


@pytest.mark.parametrize("mode", ["discrete", "continuous"])
def test_check_env_passes_with_rgb_renderer(mode):
    env = RacingEnv("green_valley", mode, render_mode="rgb_array")
    try:
        check_env(env, skip_render_check=False)
    finally:
        env.close()


def test_feature_names_and_sizes():
    assert len(GLOBAL_FEATURE_NAMES) == 6
    assert OBSERVATION_SCHEMA_VERSION == 1
    assert observation_size(7) == 13
    names = observation_feature_names(7)
    assert names[:7] == [f"sensor_{i}" for i in range(7)]
    assert names[7:] == list(GLOBAL_FEATURE_NAMES)
    assert names[7] == "speed" and names[8] == "steering"
    env = RacingEnv("green_valley", "discrete")
    assert env.feature_names == names
    assert observation_feature_names(3) == [
        "sensor_0", "sensor_1", "sensor_2", *GLOBAL_FEATURE_NAMES
    ]
    # A custom sensor layout changes the observation dimension consistently.
    custom = SensorConfig(angles_deg=(-30.0, 0.0, 30.0), names=("l", "c", "r"))
    small = RacingEnv("green_valley", "discrete", sensor_config=custom)
    assert small.observation_space.shape == (3 + 6,)
    obs, _ = small.reset(seed=1)
    assert obs.shape == (9,)
    assert small.feature_names == observation_feature_names(3)


@pytest.mark.parametrize("mode", ["discrete", "continuous"])
def test_translate_action_discrete(mode):
    env = RacingEnv("green_valley", "discrete")
    for idx, expected in enumerate(DISCRETE_ACTIONS):
        assert env.translate_action(idx) == expected
        assert env.translate_action(np.int64(idx)) == expected
        assert env.translate_action(np.array([idx])) == expected
    for bad in (-1, 7, 100):
        with pytest.raises(ValueError):
            env.translate_action(bad)

    cont = RacingEnv("green_valley", "continuous")
    assert cont.translate_action([0.25, -0.5]) == pytest.approx((0.25, -0.5))
    assert cont.translate_action(np.array([2.0, -2.0], dtype=np.float32)) == (1.0, -1.0)
    assert cont.translate_action([-5.0, 5.0]) == (-1.0, 1.0)
    with pytest.raises(ValueError):
        cont.translate_action([0.1])
    with pytest.raises(ValueError):
        cont.translate_action([0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        cont.translate_action([float("nan"), 0.0])
    with pytest.raises(ValueError):
        cont.translate_action([0.0, float("inf")])


def test_constructor_validation():
    with pytest.raises(ValueError):
        RacingEnv("green_valley", "squashed")
    with pytest.raises(ValueError):
        RacingEnv("green_valley", "discrete", render_mode="ansi")
    with pytest.raises(ValueError):
        RacingEnv("does_not_exist", "discrete")
    track = get_track("neon_challenge")
    env = RacingEnv(track, "discrete")
    assert env.track is track
    assert env.track_key == "neon_challenge"
    assert env.track.half_width == 40.0


def test_no_pygame_view_for_headless_use():
    env = RacingEnv("green_valley", "discrete", render_mode=None)
    assert env._view is None
    env.reset(seed=0)
    assert env.step(1)[1] is not None
    assert env._view is None
    assert env.render() is None
    assert env._view is None
    env.close()
    env.close()  # idempotent


# ---------------------------------------------------------------------------
# Reset / spawn
# ---------------------------------------------------------------------------
def test_reset_returns_valid_observation_and_rich_info():
    env = RacingEnv("silverstone_technical", "discrete")
    obs, info = env.reset(seed=3)
    assert env.observation_space.contains(obs)
    assert info["reset"] is True
    assert info["track"] == "silverstone_technical"
    assert info["action_mode"] == "discrete"
    assert info["crashed"] is False and info["on_track"] is True
    assert info["lap"] == 1 and info["laps_completed"] == 0
    assert info["checkpoints_passed"] == 0
    assert info["checkpoints_total"] == env.track.checkpoint_count
    assert info["episode_time"] == 0.0 and info["lap_time"] == 0.0
    assert info["last_lap_time"] is None and info["best_lap_time"] is None
    assert info["reward"] == 0.0
    assert env.observation_space.contains(obs)
    env.close()


def test_custom_spawn_options_are_honoured():
    env = RacingEnv("green_valley", "continuous")
    obs, info = env.reset(options={"randomize_spawn": False, "arc": 100.0, "lateral": 5.0, "speed": 50.0})
    assert info["spawn"] == {"arc": pytest.approx(100.0), "lateral": pytest.approx(5.0),
                            "speed": pytest.approx(50.0)}
    x, y, heading = env.track.drift_at_arc(100.0, 5.0)
    assert env.sim.car.x == pytest.approx(x)
    assert env.sim.car.y == pytest.approx(y)
    assert env.sim.car.heading == pytest.approx(heading)
    assert env.sim.car.forward_speed() == pytest.approx(50.0)
    assert env.sim.progress.arc == pytest.approx(100.0, abs=0.5)
    assert env.sim.progress.lateral == pytest.approx(5.0, abs=0.5)
    # Lateral offsets are clamped to the safe drivable limit.
    _, info = env.reset(options={"randomize_spawn": False, "lateral": 1000.0})
    limit = env.sim._safe_lateral_limit()
    assert info["spawn"]["lateral"] == pytest.approx(limit)
    assert abs(env.sim.progress.lateral) <= limit + 1e-6
    # Negative speeds are clamped to zero (spawns always face forward).
    _, info = env.reset(options={"randomize_spawn": False, "speed": -50.0})
    assert info["spawn"]["speed"] == 0.0
    env.close()


def test_random_spawn_bounds_and_speed_randomisation():
    env = RacingEnv("green_valley", "discrete")
    limit = env.sim._safe_lateral_limit()
    frac = env.env_config.random_spawn_lateral_fraction
    arcs = []
    for seed in range(25):
        _, info = env.reset(seed=seed)
        spawn = info["spawn"]
        assert 0.0 <= spawn["arc"] < env.track.length
        assert abs(spawn["lateral"]) <= limit * frac + 1e-9
        assert spawn["speed"] == 0.0
        arcs.append(spawn["arc"])
    assert len(set(round(a, 3) for a in arcs)) > 10

    cfg = EnvConfig(randomize_initial_speed=True, max_initial_speed=80.0)
    fast = RacingEnv("green_valley", "discrete", env_config=cfg)
    for seed in range(10):
        _, info = fast.reset(seed=seed)
        assert 0.0 <= info["spawn"]["speed"] <= 80.0
    speeds = [fast.reset(seed=s)[1]["spawn"]["speed"] for s in range(10)]
    assert len(set(round(s, 3) for s in speeds)) > 5


def test_reset_options_override_randomize_spawn():
    env = RacingEnv("green_valley", "discrete")  # randomize_spawn=True by default
    _, info = env.reset(seed=7, options={"randomize_spawn": False, "arc": 0.0})
    assert info["spawn"]["arc"] == 0.0
    assert info["spawn"]["lateral"] == 0.0
    assert env.sim.car.x == pytest.approx(env.track.spawn_pose(0.0, 0.0)[0])


# ---------------------------------------------------------------------------
# Step behaviour
# ---------------------------------------------------------------------------
def test_step_types_and_info_contents():
    env = RacingEnv("green_valley", "continuous")
    env.reset(options={"randomize_spawn": False, "arc": 0.0, "lateral": 0.0, "speed": 100.0})
    obs, reward, terminated, truncated, info = env.step([0.0, 1.0])
    assert isinstance(obs, np.ndarray) and obs.shape == (13,) and obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    assert isinstance(reward, float) and math.isfinite(reward)
    assert isinstance(terminated, (bool, np.bool_)) and not terminated
    assert isinstance(truncated, (bool, np.bool_)) and not truncated
    assert info["track"] == "green_valley"
    assert info["action_mode"] == "continuous"
    assert info["reset"] is False
    assert info["steps"] == 1
    assert info["episode_time"] == pytest.approx(1.0 / 60.0)
    assert info["action"] == (0.0, 1.0)
    assert info["current_speed"] > 0.0
    assert info["speed"] == pytest.approx(info["current_speed"])
    assert info["reward"] == pytest.approx(reward)
    assert info["delta_progress"] > 0.0
    assert info["cumulative_progress"] == pytest.approx(info["delta_progress"])
    assert info["sensor_readings"].shape == (7,)
    assert np.all((info["sensor_readings"] > 0.0) & (info["sensor_readings"] <= 1.0))
    for key in ("progress_reward", "checkpoint_reward", "lap_reward", "crash_penalty",
                "off_track_penalty", "on_track_reward", "wrong_way_penalty", "idle_penalty",
                "exploit_penalty", "reward_total", "wrong_way", "exploit_event", "gate_passed",
                "lateral_position", "lateral_fraction", "next_checkpoint_index",
                "termination_reason", "truncation_reason"):
        assert key in info
    assert info["gate_passed"] is None
    assert info["termination_reason"] is None and info["truncation_reason"] is None
    env.close()


def test_observation_reflects_speed_and_steering():
    env = RacingEnv("green_valley", "continuous")
    obs0, _ = env.reset(options={"randomize_spawn": False, "arc": 0.0, "lateral": 0.0, "speed": 0.0})
    assert obs0[7] == pytest.approx(0.0)  # speed / max_speed
    assert obs0[8] == pytest.approx(0.0)  # steering / max_steer_angle
    for _ in range(30):
        obs, *_ = env.step([0.5, 1.0])
    assert obs[7] == pytest.approx(env.sim.car.forward_speed() / 420.0, abs=1e-6)
    assert obs[7] > 0.2
    assert -1.0 <= obs[8] <= 1.0
    assert env.observation_space.contains(obs)
    env.close()


def test_crash_terminates_episode_and_applies_penalties():
    cfg = EnvConfig(max_episode_steps=10**9, max_episode_seconds=1e9, randomize_spawn=False)
    env = RacingEnv("green_valley", "continuous", env_config=cfg)
    env.reset(options={"randomize_spawn": False, "arc": 0.0, "lateral": 0.0, "speed": 0.0})
    total_reward = 0.0
    for step in range(1, 1200):
        obs, reward, terminated, truncated, info = env.step([1.0, 1.0])  # full right + throttle
        total_reward += reward
        assert env.observation_space.contains(obs)
        if terminated or truncated:
            break
    assert terminated is True
    assert truncated is False
    assert info["termination_reason"] == "crash"
    assert info["crashed"] is True and info["crash_event"] is True
    assert info["on_track"] is False
    assert info["crash_penalty"] == -20.0
    assert info["off_track_penalty"] == -10.0
    assert info["on_track_reward"] == 0.0
    assert info["wrong_way_penalty"] == 0.0 and info["idle_penalty"] == 0.0
    assert reward == pytest.approx(info["reward"])
    assert reward < -25.0
    assert info["crash_excursion"] >= 0.0
    assert step < 1200
    # The car is frozen after the crash and reports the crashed state.
    obs2, reward2, term2, trunc2, info2 = env.step([0.0, 1.0])
    assert info2["crashed"] is True and info2["crash_event"] is False
    assert info2["crash_penalty"] == 0.0
    assert env.sim.car.speed() == 0.0
    env.close()


def test_discrete_actions_drive_the_car():
    env = RacingEnv("green_valley", "discrete",
                    env_config=EnvConfig(**OPEN_CFG))
    env.reset(seed=0)
    env.step(1)  # accelerate
    env.step(1)
    assert env.sim.car.forward_speed() > 0.0
    env.close()


def test_truncation_on_max_steps():
    cfg = EnvConfig(max_episode_steps=10, max_episode_seconds=1e9, randomize_spawn=False)
    env = RacingEnv("green_valley", "discrete", env_config=cfg)
    env.reset()
    for i in range(1, 11):
        obs, reward, terminated, truncated, info = env.step(0)  # no-op
        assert env.observation_space.contains(obs)
        assert not terminated
        assert info["steps"] == i
        if i < 10:
            assert not truncated
            assert info["truncation_reason"] is None
    assert truncated is True
    assert info["truncation_reason"] == "steps"
    assert env.sim.done is True
    env.close()


def test_truncation_on_time_limit():
    cfg = EnvConfig(max_episode_steps=10**9, max_episode_seconds=0.1, randomize_spawn=False)
    env = RacingEnv("green_valley", "discrete", env_config=cfg)
    env.reset()
    steps = 0
    while steps < 50:
        obs, reward, terminated, truncated, info = env.step(0)
        steps += 1
        if truncated:
            break
    assert not terminated
    assert truncated is True
    assert steps == 6  # 6 * (1/60) == 0.1 s
    assert info["truncation_reason"] == "time"
    assert info["episode_time"] == pytest.approx(0.1)
    env.close()


def test_physics_steps_per_action_substep_equivalence():
    base = dict(max_episode_steps=10**9, max_episode_seconds=1e9, randomize_spawn=False,
                terminate_on_crash=False, terminate_on_lap=False)
    single = RacingEnv("green_valley", "discrete", env_config=EnvConfig(**base))
    triple = RacingEnv("green_valley", "discrete",
                       env_config=EnvConfig(**base, physics_steps_per_action=3))
    single.reset()
    triple.reset()
    for _ in range(3):
        single.step(1)
    _, _, _, _, info_triple = triple.step(1)
    assert info_triple["steps"] == 1
    assert info_triple["episode_time"] == pytest.approx(single.sim.episode_time)
    assert info_triple["episode_time"] == pytest.approx(3.0 / 60.0)
    assert triple.sim.car.x == pytest.approx(single.sim.car.x)
    assert triple.sim.car.y == pytest.approx(single.sim.car.y)
    assert triple.sim.car.forward_speed() == pytest.approx(single.sim.car.forward_speed())
    assert info_triple["cumulative_progress"] == pytest.approx(single.sim.s_unwrapped)
    single.close()
    triple.close()


# ---------------------------------------------------------------------------
# Full lap / demo driver integration
# ---------------------------------------------------------------------------
def _discrete_demo_action(env, driver, max_speed_fraction=0.40):
    """Turn the continuous demo driver into one of the 7 discrete actions.

    The discrete table has no "brake while steering" action, so the speed is
    capped well below the grip limit to keep the bang-bang controller safe.
    """
    sim = env.sim
    steer, _throttle = driver.act(sim)
    v = max(0.0, sim.car.forward_speed())
    target = min(driver.target_speed(sim), max_speed_fraction * sim.physics_config.max_speed)
    if steer > 0.14:
        turn = 1
    elif steer < -0.14:
        turn = -1
    else:
        turn = 0
    if v < target - 8.0:
        return 6 if turn > 0 else 5 if turn < 0 else 1
    if v > target + 15.0:
        if turn == 0:
            return 2
        return 4 if turn > 0 else 3
    return 6 if turn > 0 else 5 if turn < 0 else 0


@pytest.mark.parametrize("track", ALL_KEYS)
@pytest.mark.parametrize("mode", ["continuous", "discrete"])
def test_demo_driver_completes_a_lap(track, mode):
    cfg = EnvConfig(
        max_episode_steps=20_000,
        max_episode_seconds=180.0,
        terminate_on_crash=True,
        terminate_on_lap=True,
        randomize_spawn=False,
        initial_speed=0.0,
    )
    env = RacingEnv(track, mode, env_config=cfg)
    driver = DemoDriver(env.track)
    obs, info = env.reset(options={"arc": 0.0, "lateral": 0.0, "speed": 0.0})
    total_reward = 0.0
    checkpoints = 0
    steps = 0
    while True:
        if mode == "continuous":
            action = driver.act(env.sim)
        else:
            action = _discrete_demo_action(env, driver)
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        assert env.observation_space.contains(obs)
        assert reward == pytest.approx(info["reward"])
        total_reward += reward
        assert not info["crashed"], f"{track}/{mode}: crashed at step {steps}"
        assert info["crash_penalty"] == 0.0
        assert info["exploit_event"] is False
        if info["gate_passed"] == "checkpoint":
            checkpoints += 1
            assert info["checkpoint_reward"] == 6.0
        if terminated or truncated:
            break
        assert steps < 20_000

    assert terminated is True and truncated is False
    assert info["termination_reason"] == "lap"
    assert info["lap_completed"] is True
    assert info["gate_passed"] == "lap"
    assert info["lap_reward"] == 40.0
    assert info["checkpoint_reward"] == 0.0
    assert checkpoints == env.track.checkpoint_count
    assert info["checkpoints_passed"] == env.track.checkpoint_count
    assert info["checkpoints_total"] == env.track.checkpoint_count
    assert info["laps_completed"] == 1
    assert info["lap"] == 2
    assert info["lap_time"] == 0.0
    lap_time = info["last_lap_time"]
    assert lap_time == pytest.approx(env.sim.lap_times[0])
    assert info["best_lap_time"] == lap_time
    assert info["episode_time"] >= lap_time
    assert info["episode_time"] == pytest.approx(steps / 60.0)
    assert 5.0 < lap_time < 45.0
    if mode == "continuous":
        assert lap_time < 20.0  # the tuned demo driver is considerably faster
    assert info["cumulative_progress"] == pytest.approx(env.track.length, rel=0.01)
    assert total_reward > 0.0
    # Checkpoint + lap bonuses plus progress (~0.06 per world unit) minus nothing.
    assert total_reward > env.track.length * 0.05 + 40.0
    env.close()


def test_crash_does_not_terminate_when_disabled():
    cfg = EnvConfig(max_episode_steps=10**9, max_episode_seconds=1e9, terminate_on_crash=False,
                    randomize_spawn=False)
    env = RacingEnv("green_valley", "continuous", env_config=cfg)
    env.reset()
    for _ in range(1200):
        obs, reward, terminated, truncated, info = env.step([1.0, 1.0])
        if info["crashed"]:
            break
    assert info["crashed"] is True
    assert terminated is False and truncated is False
    assert info["crash_event"] is True
    assert info["termination_reason"] is None
    assert reward < -25.0
    env.close()


def test_lap_does_not_terminate_when_disabled(tracks):
    track = tracks["green_valley"]
    cfg = EnvConfig(**OPEN_CFG)
    env = RacingEnv(track, "continuous", env_config=cfg)
    driver = DemoDriver(track)
    env.reset(options={"arc": 0.0, "lateral": 0.0, "speed": 0.0})
    for _ in range(5000):
        obs, reward, terminated, truncated, info = env.step(driver.act(env.sim))
        assert not terminated and not truncated
        if info["lap_completed"]:
            break
    assert info["lap_completed"] is True
    assert info["laps_completed"] == 1
    assert info["termination_reason"] is None
    assert info["last_lap_time"] == pytest.approx(env.sim.lap_times[0])
    assert info["checkpoint_reward"] == 0.0 and info["lap_reward"] == 40.0
    # The simulation keeps running for further laps.
    for _ in range(30):
        obs, reward, terminated, truncated, info = env.step(driver.act(env.sim))
    assert not terminated and not truncated
    assert info["laps_completed"] == 1
    assert info["lap_time"] > 0.0
    env.close()


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def test_render_rgb_array():
    env = RacingEnv("green_valley", "discrete", render_mode="rgb_array")
    env.reset(seed=0)
    frame = env.render()
    assert isinstance(frame, np.ndarray)
    assert frame.shape == (720, 1280, 3)
    assert frame.dtype == np.uint8
    assert frame.std() > 5.0
    assert env._view is not None
    env.step(1)
    frame2 = env.render()
    assert frame2.shape == (720, 1280, 3)
    assert not np.array_equal(frame, frame2)
    env.close()
    assert env._view is None


def test_render_rgb_array_custom_window_size():
    env = RacingEnv("neon_challenge", "continuous", render_mode="rgb_array", window_size=(960, 600))
    env.reset(seed=0)
    frame = env.render()
    assert frame.shape == (600, 960, 3)
    assert frame.dtype == np.uint8
    env.close()


def test_reset_after_render_keeps_view_in_sync():
    env = RacingEnv("green_valley", "discrete", render_mode="rgb_array")
    env.reset(seed=1)
    first = env.render()
    for _ in range(20):
        env.step(1)
    env.reset(seed=1)
    again = env.render()
    assert again.shape == first.shape
    # Same seed and no steps in between: the camera is snapped back to the spawn,
    # so the only differences are the wall-clock HUD pulse animations.
    diff = np.abs(first.astype(np.int16) - again.astype(np.int16))
    assert diff.mean() < 1.0
    env.close()
