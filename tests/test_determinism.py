"""Determinism and reproducibility guarantees."""
from __future__ import annotations

import time

import numpy as np
import pytest

from rl_racing.config.game_config import EnvConfig
from rl_racing.config.physics_config import PhysicsConfig
from rl_racing.environment.racing_env import RacingEnv
from rl_racing.environment.simulation import RaceSimulation
from rl_racing.game.autopilot import DemoDriver
from rl_racing.game.physics import PhysicsEngine
from rl_racing.tracks import list_tracks

ALL_KEYS = ("green_valley", "silverstone_technical", "neon_challenge")


def _run_episode(env, actions):
    obs, info = env.reset(seed=123)
    spawn = info["spawn"]
    trace = [obs.copy()]
    rewards = []
    infos = []
    for action in actions:
        obs, reward, terminated, truncated, info = env.step(action)
        trace.append(obs.copy())
        rewards.append(reward)
        infos.append(info)
        if terminated or truncated:
            break
    return np.stack(trace), rewards, infos, spawn


ACTIONS_DISCRETE = [1, 1, 1, 5, 5, 4, 1, 6, 6, 2, 2, 1, 3, 1, 1, 0, 1, 5, 1, 4] * 6
ACTIONS_CONTINUOUS = [
    (0.0, 1.0), (0.0, 1.0), (0.2, 1.0), (0.6, 0.9), (0.9, 0.4), (-0.3, 0.8),
    (-0.7, 0.6), (0.1, 1.0), (0.5, 0.7), (1.0, 0.2), (-1.0, 0.5), (0.0, -0.8),
] * 8


@pytest.mark.parametrize("mode, actions", [
    ("discrete", ACTIONS_DISCRETE),
    ("continuous", ACTIONS_CONTINUOUS),
])
def test_same_seed_same_actions_same_trajectory(mode, actions):
    a = RacingEnv("green_valley", mode)
    b = RacingEnv("green_valley", mode)
    obs_a, rew_a, info_a, spawn_a = _run_episode(a, actions)
    obs_b, rew_b, info_b, spawn_b = _run_episode(b, actions)
    assert obs_a.shape == obs_b.shape
    assert np.array_equal(obs_a, obs_b)
    assert rew_a == rew_b
    assert len(rew_a) == len(actions)
    for ia, ib in zip(info_a, info_b):
        assert ia["position"] == ib["position"]
        assert ia["velocity"] == ib["velocity"]
        assert ia["heading"] == ib["heading"]
        assert ia["cumulative_progress"] == ib["cumulative_progress"]
        assert ia["episode_time"] == ib["episode_time"]
        assert ia["gate_passed"] == ib["gate_passed"]
        assert ia["laps_completed"] == ib["laps_completed"]
        assert ia["crashed"] == ib["crashed"]
        assert ia["reward"] == ib["reward"]
        assert np.array_equal(ia["sensor_readings"], ib["sensor_readings"])
    assert spawn_a == spawn_b
    a.close()
    b.close()


def test_reset_repeats_identical_spawn_for_same_seed():
    env = RacingEnv("neon_challenge", "continuous")
    first = env.reset(seed=77)
    for _ in range(40):
        env.step([0.3, 1.0])
    second = env.reset(seed=77)
    assert np.array_equal(first[0], second[0])
    assert first[1]["spawn"] == second[1]["spawn"]
    assert first[1]["position"] == second[1]["position"]
    assert first[1]["next_checkpoint_index"] == second[1]["next_checkpoint_index"]
    # A different seed produces a different spawn (and a different observation).
    third = env.reset(seed=78)
    assert third[1]["spawn"]["arc"] != first[1]["spawn"]["arc"]
    assert not np.array_equal(first[0], third[0])
    env.close()


def test_reset_without_seed_advances_the_rng_stream():
    env = RacingEnv("green_valley", "discrete")
    _, info_a = env.reset(seed=5)
    _, info_b = env.reset()  # continues the seeded generator
    _, info_c = env.reset(seed=5)
    assert info_b["spawn"]["arc"] != info_a["spawn"]["arc"]
    assert info_c["spawn"] == info_a["spawn"]
    env.close()


def test_seeded_spawns_are_identical_across_instances_and_tracks():
    for key in ALL_KEYS:
        e1 = RacingEnv(key, "discrete")
        e2 = RacingEnv(key, "discrete")
        for seed in (0, 1, 2, 42, 123456):
            _, i1 = e1.reset(seed=seed)
            _, i2 = e2.reset(seed=seed)
            assert i1["spawn"] == i2["spawn"], (key, seed)
            assert i1["position"] == i2["position"]
        e1.close()
        e2.close()


def test_different_seeds_give_diverse_spawns():
    env = RacingEnv("green_valley", "discrete")
    arcs = [env.reset(seed=s)[1]["spawn"]["arc"] for s in range(12)]
    speeds = [env.reset(seed=s, options={"randomize_initial_speed": True})[1]["spawn"]["speed"]
              for s in range(12)]
    assert len(set(round(a, 1) for a in arcs)) >= 10
    assert len(set(round(s, 1) for s in speeds)) >= 10
    env.close()


def test_simulation_is_deterministic_with_manual_controls():
    controls = [(0.0, 1.0)] * 30 + [(0.5, 1.0)] * 20 + [(0.0, -1.0)] * 25 + [(-0.4, 0.6)] * 40
    sims = []
    for _ in range(2):
        sim = RaceSimulation("silverstone_technical", env_config=EnvConfig(randomize_spawn=False))
        sim.reset(arc=120.0, lateral=-8.0, speed=60.0)
        rows = []
        for steer, throttle in controls:
            obs, reward, terminated, truncated, info = sim.step(steer, throttle)
            rows.append((obs.copy(), reward, terminated, truncated, info["position"],
                         info["velocity"], info["heading"], info["cumulative_progress"],
                         info["lap_time"], info["crashed"], info["gate_passed"]))
        sims.append(rows)
    for row_a, row_b in zip(*sims):
        assert np.array_equal(row_a[0], row_b[0])
        assert row_a[1:] == row_b[1:]


def test_no_shared_state_between_environments():
    e1 = RacingEnv("green_valley", "continuous")
    e2 = RacingEnv("green_valley", "continuous")
    obs1, _ = e1.reset(seed=9)
    obs2, _ = e2.reset(seed=9)
    assert np.array_equal(obs1, obs2)
    assert e1.track is e2.track  # cached and immutable geometry
    center_before = e1.track.centerline.copy()
    for _ in range(100):
        e1.step([0.4, 1.0])
    # Stepping one environment never touches the other one or the shared track.
    assert e2.sim.episode_time == 0.0
    assert np.array_equal(e2.sim.observation, obs2)
    assert np.array_equal(e1.track.centerline, center_before)
    obs2_after, _ = e2.reset(seed=9)
    assert np.array_equal(obs2_after, obs2)
    e1.close()
    e2.close()


def test_tracks_are_immutable_across_consumers():
    tracks = list_tracks()
    snapshots = {t.key: (t.centerline.copy(), t.curvature.copy(), t.gates[0].position.copy())
                 for t in tracks}
    env = RacingEnv("green_valley", "continuous")
    driver = DemoDriver(env.track)
    env.reset(seed=1)
    for _ in range(300):
        env.step(driver.act(env.sim))
    RaceSimulation("neon_challenge")
    env.close()
    for track in tracks:
        cl, curv, gate = snapshots[track.key]
        assert np.array_equal(track.centerline, cl)
        assert np.array_equal(track.curvature, curv)
        assert np.array_equal(track.gates[0].position, gate)


def test_physics_has_no_wall_clock_dependence():
    def run(delay: float):
        engine = PhysicsEngine(PhysicsConfig())
        car = engine.initial_state(3.0, 4.0, 0.2, 80.0)
        for i in range(60):
            if delay:
                time.sleep(delay if i in (10, 40) else 0.0)
            engine.step(car, 0.3 if i < 30 else -0.2, 1.0 if i < 45 else -0.5)
        return (car.x, car.y, car.heading, car.vx, car.vy, car.steer)

    assert run(0.0) == run(0.005)


def test_demo_driver_actions_are_deterministic(tracks):
    for key, track in tracks.items():
        results = []
        for _ in range(2):
            sim = RaceSimulation(track, env_config=EnvConfig(randomize_spawn=False))
            sim.reset(arc=0.0, lateral=0.0, speed=0.0)
            driver = DemoDriver(track)
            actions = []
            for _ in range(250):
                steer, throttle = driver.act(sim)
                actions.append((steer, throttle))
                sim.step(steer, throttle)
            results.append((actions, sim.car.x, sim.car.y, sim.car.heading, sim.s_unwrapped))
        assert results[0] == results[1], key
