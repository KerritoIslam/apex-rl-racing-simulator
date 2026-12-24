"""Reward shaping: unit tests for RewardCalculator and checkpoint/exploit integration."""
from __future__ import annotations

import numpy as np
import pytest

from rl_racing.config.game_config import EnvConfig
from rl_racing.config.reward_config import RewardConfig
from rl_racing.environment.reward import (
    REWARD_COMPONENTS,
    RewardBreakdown,
    RewardCalculator,
    StepEvents,
)
from rl_racing.environment.simulation import RaceSimulation
from rl_racing.game.autopilot import DemoDriver

# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------
@pytest.fixture()
def cfg():
    return RewardConfig()


@pytest.fixture()
def calc(cfg):
    return RewardCalculator(cfg)


def test_zero_breakdown():
    zero = RewardBreakdown.zero()
    assert zero.total == 0.0
    for name in REWARD_COMPONENTS:
        assert getattr(zero, name) == 0.0
    data = zero.as_dict()
    assert data["reward_total"] == 0.0
    for name in REWARD_COMPONENTS:
        assert data[name] == 0.0


def test_neutral_step_on_track(calc, cfg):
    b = calc.compute(StepEvents())
    assert b.progress_reward == 0.0
    assert b.on_track_reward == cfg.on_track_reward
    assert b.total == pytest.approx(cfg.on_track_reward)
    for name in ("checkpoint_reward", "lap_reward", "crash_penalty", "off_track_penalty",
                 "wrong_way_penalty", "idle_penalty", "exploit_penalty"):
        assert getattr(b, name) == 0.0


def test_progress_is_linear_and_signed(calc, cfg):
    forward = calc.compute(StepEvents(delta_progress=10.0))
    backward = calc.compute(StepEvents(delta_progress=-10.0))
    assert forward.progress_reward == pytest.approx(cfg.progress_scale * 10.0)
    assert backward.progress_reward == pytest.approx(-cfg.progress_scale * 10.0)
    assert forward.progress_reward == -backward.progress_reward
    assert forward.total == pytest.approx(cfg.progress_scale * 10.0 + cfg.on_track_reward)


@pytest.mark.parametrize("gate, field, value", [
    ("checkpoint", "checkpoint_reward", 6.0),
    ("lap", "lap_reward", 40.0),
    (None, None, 0.0),
    ("bogus", None, 0.0),
])
def test_gate_bonuses(calc, gate, field, value):
    b = calc.compute(StepEvents(gate_passed=gate))
    for name in ("checkpoint_reward", "lap_reward"):
        assert getattr(b, name) == (value if name == field else 0.0)


def test_lap_bonus_does_not_also_grant_checkpoint(calc, cfg):
    b = calc.compute(StepEvents(gate_passed="lap"))
    assert b.lap_reward == cfg.lap_reward
    assert b.checkpoint_reward == 0.0
    assert b.total == pytest.approx(cfg.lap_reward + cfg.on_track_reward)


def test_crash_penalties(calc, cfg):
    b = calc.compute(StepEvents(crashed=True, on_track=False, delta_progress=5.0))
    assert b.crash_penalty == cfg.crash_penalty
    assert b.off_track_penalty == cfg.off_track_penalty
    assert b.on_track_reward == 0.0
    assert b.total == pytest.approx(
        cfg.progress_scale * 5.0 + cfg.crash_penalty + cfg.off_track_penalty
    )


def test_crash_suppresses_wrong_way_and_idle(calc):
    b = calc.compute(StepEvents(crashed=True, on_track=False, wrong_way_along=-500.0,
                                speed=0.0, idle_time=10.0))
    assert b.wrong_way_penalty == 0.0
    assert b.idle_penalty == 0.0
    assert b.exploit_penalty == 0.0


def test_exploit_penalty_is_independent(calc, cfg):
    b = calc.compute(StepEvents(exploit=True, gate_passed="checkpoint"))
    assert b.exploit_penalty == cfg.exploit_penalty
    assert b.checkpoint_reward == cfg.checkpoint_reward
    assert b.total == pytest.approx(cfg.exploit_penalty + cfg.checkpoint_reward + cfg.on_track_reward)


def test_wrong_way_threshold(calc, cfg):
    assert calc.compute(StepEvents(wrong_way_along=-cfg.wrong_way_min_speed)).wrong_way_penalty == 0.0
    assert calc.compute(StepEvents(wrong_way_along=-cfg.wrong_way_min_speed + 1.0)).wrong_way_penalty == 0.0
    assert calc.compute(StepEvents(wrong_way_along=-cfg.wrong_way_min_speed - 1.0)).wrong_way_penalty == cfg.wrong_way_penalty
    assert calc.compute(StepEvents(wrong_way_along=400.0)).wrong_way_penalty == 0.0
    assert calc.compute(StepEvents(wrong_way_along=-400.0)).wrong_way_penalty == cfg.wrong_way_penalty


def test_idle_penalty_threshold(calc, cfg):
    assert calc.compute(StepEvents(speed=0.0, idle_time=cfg.idle_grace_seconds)).idle_penalty == 0.0
    b = calc.compute(StepEvents(speed=cfg.idle_speed_threshold - 1.0, idle_time=cfg.idle_grace_seconds + 0.1))
    assert b.idle_penalty == cfg.idle_penalty
    # Moving resets the penalty regardless of the reported idle timer.
    assert calc.compute(StepEvents(speed=cfg.idle_speed_threshold + 1.0, idle_time=99.0)).idle_penalty == 0.0


def test_breakdown_total_and_dict_are_consistent(calc):
    b = calc.compute(StepEvents(delta_progress=12.5, gate_passed="checkpoint", wrong_way_along=0.0,
                                exploit=True, speed=50.0))
    data = b.as_dict()
    assert data["reward_total"] == pytest.approx(b.total)
    assert sum(data[name] for name in REWARD_COMPONENTS) == pytest.approx(b.total)
    assert data["checkpoint_reward"] == 6.0
    assert data["exploit_penalty"] == -1.5


def test_custom_config_is_respected():
    custom = RewardConfig(progress_scale=1.0, checkpoint_reward=2.0, crash_penalty=-1.0)
    calc = RewardCalculator(custom)
    b = calc.compute(StepEvents(delta_progress=3.0, gate_passed="checkpoint", crashed=True))
    assert b.progress_reward == 3.0
    assert b.checkpoint_reward == 2.0
    assert b.crash_penalty == -1.0


# ---------------------------------------------------------------------------
# Integration with RaceSimulation
# ---------------------------------------------------------------------------
EASY_CFG = dict(
    max_episode_steps=10**9,
    max_episode_seconds=1e9,
    terminate_on_crash=False,
    terminate_on_lap=False,
    randomize_spawn=False,
)


@pytest.fixture()
def sim(tracks):
    track = tracks["green_valley"]
    simulation = RaceSimulation(track, env_config=EnvConfig(**EASY_CFG))
    simulation.reset(arc=float(track.checkpoint_arcs[0]) - 60.0, lateral=0.0, speed=150.0)
    return simulation


def drive_until(sim, driver, predicate, max_steps=900, *, reverse=False, align_throttle=False):
    """Step the simulation until ``predicate(info)`` is true; returns steps used."""
    for step in range(1, max_steps + 1):
        if reverse:
            steer, throttle = 0.0, -1.0
        elif align_throttle and sim.car.forward_speed() < 20.0:
            steer, throttle = 0.0, 1.0
        else:
            steer, throttle = driver.act(sim)
        _, _, _, _, info = sim.step(steer, throttle)
        sim.last_info = info
        if predicate(info):
            return step
    raise AssertionError("condition not reached in time")


def test_ordered_checkpoint_reward_and_info_components(tracks, sim):
    track = tracks["green_valley"]
    driver = DemoDriver(track)
    assert sim.gate_pointer == 0
    assert sim._next_gate_target() == pytest.approx(float(track.checkpoint_arcs[0]))

    steps = drive_until(sim, driver, lambda info: info["gate_passed"] is not None, max_steps=200)
    info = sim.last_info
    assert steps <= 200
    assert info["gate_passed"] == "checkpoint"
    assert info["checkpoint_reward"] == 6.0
    assert info["lap_reward"] == 0.0
    assert info["checkpoints_passed"] == 1
    assert info["checkpoints_total"] == track.checkpoint_count
    assert info["next_checkpoint_index"] == 1
    assert sim.gate_pointer == 1
    assert not info["crashed"]
    assert info["reward"] == pytest.approx(info["reward_total"])
    # All reward components are exposed in info and add up to the reward.
    assert sum(info[name] for name in REWARD_COMPONENTS) == pytest.approx(info["reward"])
    assert info["progress_reward"] == pytest.approx(0.06 * info["delta_progress"])
    assert info["on_track_reward"] == 0.01


def test_exploit_detection_when_recrossing_old_gate(tracks, sim):
    track = tracks["green_valley"]
    driver = DemoDriver(track)
    drive_until(sim, driver, lambda info: info["gate_passed"] == "checkpoint", max_steps=200)
    target = sim._last_passed_target
    assert target == pytest.approx(float(track.checkpoint_arcs[0]))
    assert sim.exploit_count == 0

    # Reverse back behind the rewarded gate: progress penalty + wrong-way warning.
    steps = drive_until(
        sim, driver, lambda info: sim.s_unwrapped < target - 30.0, max_steps=600, reverse=True
    )
    assert steps <= 600
    assert not sim.car.crashed
    assert sim._regressed
    assert sim.exploit_count == 0
    assert sim.last_info["wrong_way"] is True
    assert sim.last_info["wrong_way_penalty"] == -0.25
    assert sim.last_info["checkpoint_reward"] == 0.0

    # Driving forward through the same gate again is flagged as an exploit.
    steps = drive_until(sim, driver, lambda info: info["exploit_event"], max_steps=900,
                        align_throttle=True)
    info = sim.last_info
    assert not sim.car.crashed
    assert info["exploit_event"] is True
    assert info["exploit_events"] == 1
    assert info["exploit_penalty"] == -1.5
    assert info["checkpoint_reward"] == 0.0
    assert info["gate_passed"] is None
    assert sim.checkpoints_this_lap == 1
    assert sim.gate_pointer == 1
    assert info["reward"] < 0.0

    # The next fresh checkpoint still pays normally.
    drive_until(sim, driver, lambda info: info["gate_passed"] is not None, max_steps=1800)
    assert sim.last_info["gate_passed"] == "checkpoint"
    assert sim.last_info["checkpoint_reward"] == 6.0
    assert sim.gate_pointer == 2
    assert sim.exploit_count == 1


def test_oscillating_in_front_of_gate_cannot_farm_reward(tracks, sim):
    track = tracks["green_valley"]
    driver = DemoDriver(track)
    drive_until(sim, driver, lambda info: info["gate_passed"] == "checkpoint", max_steps=200)
    checkpoint_rewards = [sim.last_info["checkpoint_reward"]]
    target = sim._last_passed_target

    for cycle in range(1, 4):
        # Back behind the gate.
        drive_until(sim, driver, lambda info: sim.s_unwrapped < target - 30.0, max_steps=600,
                    reverse=True)
        assert sim.exploit_count == cycle - 1
        # Forward across it again: flagged as an exploit, never paid as checkpoint.
        drive_until(sim, driver, lambda info: sim.s_unwrapped > target + 1.0, max_steps=600,
                    align_throttle=True)
        assert sim.exploit_count == cycle
        assert sim.last_info["checkpoint_reward"] == 0.0
        checkpoint_rewards.append(sim.last_info["checkpoint_reward"])

    assert not sim.car.crashed
    assert sim.checkpoints_this_lap == 1
    assert sim.gate_pointer == 1
    assert checkpoint_rewards == [6.0, 0.0, 0.0, 0.0]


def test_partial_out_lap_does_not_pay_lap_reward(tracks):
    track = tracks["green_valley"]
    cfg = EnvConfig(max_episode_steps=10**9, max_episode_seconds=1e9, terminate_on_crash=False,
                    terminate_on_lap=False, randomize_spawn=False)
    sim = RaceSimulation(track, env_config=cfg)
    driver = DemoDriver(track)
    m = sim.checkpoint_total
    start_arc = 0.25 * track.length
    sim.reset(arc=start_arc, lateral=0.0, speed=0.0)
    start_pointer = sim.gate_pointer
    assert 0 < start_pointer < m
    remaining = m - start_pointer

    paid_events = []
    finish_events = []
    for _ in range(6000):
        steer, throttle = driver.act(sim)
        prev_base = sim.lap_base
        _, _, _, _, info = sim.step(steer, throttle)
        assert not sim.car.crashed
        raw_finish = sim.lap_base > prev_base
        if raw_finish:
            finish_events.append(info)
        if info["gate_passed"] is not None:
            paid_events.append(info)
        if sim.lap_count >= 2:
            break

    assert sim.lap_count == 2
    assert len(sim.lap_times) == 2
    assert sim.exploit_count == 0
    assert len(finish_events) == 3  # out-lap finish + two counted laps

    # The out-lap finish crossing is not a lap: no event, no lap reward, lap counter unchanged.
    out_lap = finish_events[0]
    assert out_lap["gate_passed"] is None
    assert out_lap["lap_completed"] is False
    assert out_lap["lap_reward"] == 0.0
    assert out_lap["checkpoint_reward"] == 0.0
    assert out_lap["lap"] == 1
    assert out_lap["laps_completed"] == 0
    assert out_lap["last_lap_time"] is None
    assert out_lap["checkpoints_passed"] == 0

    for info in finish_events[1:]:
        assert info["gate_passed"] == "lap"
        assert info["lap_completed"] is True
        assert info["lap_reward"] == 40.0
        assert info["checkpoint_reward"] == 0.0
        assert info["checkpoints_passed"] == m
        assert info["checkpoints_total"] == m
        assert info["lap_time"] == 0.0
        assert info["last_lap_time"] == pytest.approx(info["best_lap_time"])

    # Ordered payments: remaining out-lap checkpoints, then (M checkpoints + lap) twice.
    assert [e["gate_passed"] for e in paid_events] == (
        ["checkpoint"] * remaining + (["checkpoint"] * m + ["lap"]) * 2
    )
    for info in paid_events:
        if info["gate_passed"] == "checkpoint":
            assert info["checkpoint_reward"] == 6.0 and info["lap_reward"] == 0.0
    # Full laps are measured from finish-line crossing to finish-line crossing.
    assert sim.lap_times[0] == pytest.approx(sim.lap_times[1], abs=0.1)
    assert 5.0 < sim.lap_times[0] < 20.0
