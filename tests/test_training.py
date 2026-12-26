"""Tests for the separate Stable-Baselines3 training framework in ``training/``."""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest

from rl_racing.config.game_config import DISCRETE_ACTIONS
from rl_racing.environment.racing_env import RacingEnv
from rl_racing.game.autopilot import DemoDriver
from rl_racing.tracks.registry import TRACK_ORDER, get_track
from training import evaluate as evaluate_cli
from training import train_dqn
from training import watch_agent as watch_cli
from training.agents import load_agent
from training.config import TrainingConfig, replay_buffer_path_for_model
from training.env_factory import (
    ACTION_MODE,
    NUM_ACTIONS,
    make_headless_env,
    make_training_env,
)
from training.metrics import (
    EpisodeMetrics,
    EvaluationReport,
    evaluate_agent,
    evaluate_on_tracks,
    format_report_table,
    summarize_track_reports,
    validate_model_for_env,
)
from training.validation import collect_validation_transitions, compute_validation_loss

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _tiny_train_argv(
    model_dir: Path,
    log_dir: Path,
    *,
    timesteps: int = 512,
    seed: int = 3,
    epoch_steps: int = 256,
    checkpoint_freq: int = 256,
    eval_episodes: int = 2,
    eval_max_steps: int = 120,
    validation_transitions: int = 32,
    log_every: int = 16,
    extra: List[str] | None = None,
) -> List[str]:
    argv = [
        "--track", "green_valley",
        "--timesteps", str(timesteps),
        "--seed", str(seed),
        "--model-dir", str(model_dir),
        "--log-dir", str(log_dir),
        "--device", "cpu",
        "--hidden-sizes", "32", "32",
        "--learning-starts", "64",
        "--batch-size", "16",
        "--buffer-size", "2000",
        "--target-update-interval", "64",
        "--exploration-fraction", "0.5",
        "--epoch-steps", str(epoch_steps),
        "--eval-episodes", str(eval_episodes),
        "--eval-max-steps", str(eval_max_steps),
        "--eval-max-seconds", "10",
        "--validation-transitions", str(validation_transitions),
        "--checkpoint-freq", str(checkpoint_freq),
        "--log-every", str(log_every),
    ]
    if extra:
        argv.extend(extra)
    return argv


@pytest.fixture(scope="module")
def trained_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("tiny_dqn")
    model_dir = root / "models" / "dqn"
    log_dir = root / "logs"
    argv = _tiny_train_argv(model_dir, log_dir)
    assert train_dqn.main(argv) == 0
    summary = json.loads((model_dir / "training_summary.json").read_text(encoding="utf-8"))
    return SimpleNamespace(root=root, model_dir=model_dir, log_dir=log_dir, argv=argv, summary=summary)


def _event_file(log_dir: Path) -> Path:
    files = sorted(Path(log_dir).rglob("events.out.tfevents*"))
    assert files, f"no TensorBoard event file found under {log_dir}"
    return files[0]


def _scalar_tags_and_values(event_dir: Path) -> Dict[str, List[Any]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    accumulator = EventAccumulator(str(event_dir))
    accumulator.Reload()
    tags = list(accumulator.Tags().get("scalars", []))
    return {tag: accumulator.Scalars(tag) for tag in tags}


def _discrete_demo_action(env: RacingEnv, driver: DemoDriver) -> int:
    """Deterministic demo-driver policy mapped onto the existing 7 actions."""
    sim = env.sim
    steer, _ = driver.act(sim)
    speed = max(0.0, sim.car.forward_speed())
    target = min(driver.target_speed(sim), 0.40 * sim.physics_config.max_speed)
    if steer > 0.14:
        turn = 1
    elif steer < -0.14:
        turn = -1
    else:
        turn = 0
    if speed < target - 8.0:
        return 6 if turn > 0 else 5 if turn < 0 else 1
    if speed > target + 15.0:
        if turn == 0:
            return 2
        return 4 if turn > 0 else 3
    return 6 if turn > 0 else 5 if turn < 0 else 0


class _ConstantAgent:
    """Model-like stub returning one fixed discrete action."""

    def __init__(self, action: int) -> None:
        self.action = int(action)

    def predict(self, obs, deterministic: bool = True):
        return np.array([self.action]), None


# ---------------------------------------------------------------------------
# Configuration and environment contract
# ---------------------------------------------------------------------------
def test_training_config_defaults_and_artifact_layout():
    cfg = TrainingConfig()
    assert cfg.track == "green_valley"
    assert cfg.timesteps == 100_000
    assert cfg.seed == 42
    assert cfg.model_dir == Path("models/dqn")
    assert cfg.log_dir == Path("logs")
    assert cfg.device == "cuda"
    assert cfg.random_spawn is False
    assert cfg.epoch_steps == 5_000
    assert cfg.eval_episodes == 5
    assert cfg.checkpoint_freq == 20_000
    assert cfg.validation_transitions == 512
    assert cfg.log_every == 1
    assert cfg.dry_run is False

    assert cfg.best_model_path == Path("models/dqn/best_model.zip")
    assert cfg.latest_model_path == Path("models/dqn/latest_model.zip")
    assert cfg.latest_replay_buffer_path == Path("models/dqn/latest_replay_buffer.pkl")
    assert cfg.final_model_path == Path("models/dqn/final_model.zip")
    assert cfg.checkpoint_dir == Path("models/dqn/checkpoints")
    assert cfg.training_log_path == Path("models/dqn/training.log")
    assert cfg.summary_path == Path("models/dqn/training_summary.json")
    assert cfg.tb_log_name == "dqn_green_valley"
    assert TrainingConfig(run_name="lr5e-4").tb_log_name == "dqn_green_valley_lr5e-4"
    assert replay_buffer_path_for_model(cfg.latest_model_path) == cfg.latest_replay_buffer_path
    assert replay_buffer_path_for_model(cfg.best_model_path) == Path("models/dqn/best_replay_buffer.pkl")

    dry = TrainingConfig(dry_run=True)
    assert dry.model_dir == Path("models/dry_run")
    assert dry.log_dir == Path("logs/dry_run")
    assert dry.effective_learning_starts == 64
    custom_dry = TrainingConfig(
        dry_run=True,
        model_dir=Path("custom/models"),
        log_dir=Path("custom/logs"),
        learning_starts=32,
    )
    assert custom_dry.model_dir == Path("custom/models")
    assert custom_dry.log_dir == Path("custom/logs")
    assert custom_dry.effective_learning_starts == 32


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timesteps": 0},
        {"seed": -1},
        {"learning_rate": 0.0},
        {"buffer_size": 0},
        {"batch_size": 200, "buffer_size": 100},
        {"gamma": 0.0},
        {"train_freq": 0},
        {"exploration_fraction": 1.5},
        {"exploration_final_eps": -0.1},
        {"epoch_steps": 0},
        {"eval_episodes": 0},
        {"validation_transitions": 0},
        {"checkpoint_freq": 0},
        {"log_every": 0},
        {"dry_run_batches": 0},
        {"hidden_sizes": ()},
        {"hidden_sizes": (32, 0)},
        {"device": "tpu"},
        {"run_name": "../escape"},
        {"track": "  "},
    ],
)
def test_training_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        TrainingConfig(**kwargs)


def test_device_resolution_never_silently_falls_back(monkeypatch):
    assert train_dqn.resolve_device("cpu").type == "cpu"
    with pytest.raises(ValueError):
        train_dqn.resolve_device("tpu")

    monkeypatch.setattr(train_dqn.torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="Refusing to fall back to CPU"):
        train_dqn.resolve_device("cuda")


def test_dry_run_effective_steps_only_covers_requested_batches():
    cfg = TrainingConfig(dry_run=True, timesteps=10_000)
    assert cfg.effective_learning_starts == 64
    assert train_dqn.effective_timesteps_for_config(cfg) == 84

    cfg2 = TrainingConfig(dry_run=True, timesteps=10_000, dry_run_batches=2)
    assert train_dqn.effective_timesteps_for_config(cfg2) == 72
    short = TrainingConfig(dry_run=True, timesteps=40)
    assert train_dqn.effective_timesteps_for_config(short) == 40


def test_validation_set_is_fixed_and_validation_loss_is_finite(trained_run):
    first = collect_validation_transitions("green_valley", transitions=24, seed=9)
    second = collect_validation_transitions("green_valley", transitions=24, seed=9)
    other = collect_validation_transitions("green_valley", transitions=24, seed=10)
    assert first.size == 24
    assert first.observations.shape == (24, 13)
    assert first.actions.shape == (24, 1)
    assert np.array_equal(first.observations, second.observations)
    assert np.array_equal(first.actions, second.actions)
    assert not np.array_equal(first.observations, other.observations)

    model = load_agent(trained_run.model_dir / "best_model.zip", device="cpu")
    loss_a = compute_validation_loss(model, first, batch_size=8)
    loss_b = compute_validation_loss(model, first, batch_size=8)
    assert np.isfinite(loss_a) and loss_a >= 0.0
    assert loss_a == pytest.approx(loss_b)


def test_env_factory_uses_existing_discrete_racing_env_and_is_headless():
    env = make_headless_env("green_valley")
    try:
        assert isinstance(env, RacingEnv)
        assert env.action_mode == ACTION_MODE == "discrete"
        assert env.render_mode is None
        assert env._view is None
        # The agent sees the actual 13-feature observation and 7-action table.
        assert env.observation_space.shape == (13,)
        assert env.observation_space.dtype == np.float32
        assert env.action_space.n == NUM_ACTIONS == len(DISCRETE_ACTIONS) == 7
        assert env.feature_names == [
            "sensor_0", "sensor_1", "sensor_2", "sensor_3", "sensor_4", "sensor_5", "sensor_6",
            "speed", "steering", "gate_angle", "gate_distance", "lateral_position",
            "curvature_ahead",
        ]
        for index, expected in enumerate(DISCRETE_ACTIONS):
            assert env.translate_action(np.array([index])) == expected

        obs, info = env.reset(seed=42)
        assert obs.shape == (13,) and obs.dtype == np.float32
        assert info["action_mode"] == "discrete"
        assert info["spawn"] == {"arc": 0.0, "lateral": 0.0, "speed": 0.0}  # start line by default
        for _ in range(5):
            obs, reward, terminated, truncated, info = env.step(np.array([1]))
            assert obs.shape == (13,)
            assert np.all(obs >= -1.0) and np.all(obs <= 1.0)
        assert env._view is None  # no renderer was ever created
    finally:
        env.close()


def test_training_env_is_vectorised_monitored_and_seed_reproducible():
    from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecMonitor

    assert ACTION_MODE == "discrete"
    vec = make_training_env("green_valley", seed=7)
    try:
        assert isinstance(vec, VecEnv)
        assert isinstance(vec, VecMonitor)
        assert isinstance(vec.venv, DummyVecEnv)
        assert vec.num_envs == 1
        assert vec.observation_space.shape == (13,)
        assert vec.action_space.n == 7
        vec.seed(7)
        obs = vec.reset()
        assert obs.shape == (1, 13)
        actions = [np.array([1]), np.array([6]), np.array([0]), np.array([1]), np.array([5])]
        trace_a = [vec.step(a) for a in actions]
    finally:
        vec.close()

    vec2 = make_training_env("green_valley", seed=7)
    try:
        vec2.seed(7)
        vec2.reset()
        trace_b = [vec2.step(a) for a in actions]
    finally:
        vec2.close()

    for (o_a, r_a, d_a, i_a), (o_b, r_b, d_b, i_b) in zip(trace_a, trace_b):
        assert np.array_equal(o_a, o_b)
        assert r_a == pytest.approx(r_b)
        assert np.array_equal(d_a, d_b)
        assert i_a[0]["position"] == pytest.approx(i_b[0]["position"])


def test_random_spawn_is_seeded_by_env_reset():
    def spawn(seed: int) -> Dict[str, float]:
        env = make_headless_env("green_valley", randomize_spawn=True)
        try:
            _, info = env.reset(seed=seed)
            return info["spawn"]
        finally:
            env.close()

    assert spawn(11) == spawn(11)
    assert spawn(11) != spawn(12)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def test_evaluation_report_aggregates_and_serialises():
    completed = EpisodeMetrics(
        track="green_valley", episode=0, seed=42, steps=1200, episode_seconds=20.0,
        total_reward=300.0, completed=True, laps_completed=1, lap_times=[20.0],
        crashed=False, crash_events=0, truncated=False, termination_reason="lap",
        truncation_reason=None, checkpoints_passed=8, checkpoints_total=8,
        checkpoint_fraction=1.0, mean_speed=160.0, max_speed=300.0,
        distance_traveled=3500.0, exploits=0,
    )
    crashed = EpisodeMetrics(
        track="green_valley", episode=1, seed=43, steps=200, episode_seconds=3.33,
        total_reward=-15.0, completed=False, laps_completed=0, lap_times=[],
        crashed=True, crash_events=1, truncated=False, termination_reason="crash",
        truncation_reason=None, checkpoints_passed=3, checkpoints_total=8,
        checkpoint_fraction=0.375, mean_speed=90.0, max_speed=180.0,
        distance_traveled=300.0, exploits=0,
    )
    report = EvaluationReport.from_episodes("green_valley", [completed, crashed], seed=42)
    assert report.episodes == 2
    assert report.completion_rate == pytest.approx(0.5)
    assert report.crash_rate == pytest.approx(0.5)
    assert report.truncation_rate == pytest.approx(0.0)
    assert report.mean_reward == pytest.approx(142.5)
    assert report.mean_episode_length == pytest.approx(700.0)
    assert report.mean_episode_seconds == pytest.approx(11.665)
    assert report.mean_checkpoints == pytest.approx(5.5)
    assert report.checkpoint_completion_rate == pytest.approx((1.0 + 0.375) / 2.0)
    assert report.lap_times == [20.0]
    assert report.mean_lap_time == report.median_lap_time == report.best_lap_time == 20.0
    assert report.std_lap_time is None  # only one completed lap
    assert report.details == [completed, crashed]

    # A completed lap with a slightly worse time must beat an episode without laps.
    report_b = EvaluationReport.from_episodes("green_valley", [completed, completed], seed=42)
    assert report_b.score() > report.score()
    better_lap = replace(completed, lap_times=[21.0])
    report_c = EvaluationReport.from_episodes("green_valley", [better_lap, better_lap], seed=42)
    assert report_b.score() > report_c.score()

    summary = report.summary_dict()
    assert "details" not in summary and "episodes_detail" not in summary
    data = report.to_dict()
    assert len(data["episodes_detail"]) == 2
    assert data["episodes_detail"][0]["lap_time"] == 20.0
    json.dumps(data)  # JSON serialisable

    # Cross-track equal-weight aggregation.
    other = EvaluationReport.from_episodes("neon_challenge", [completed, crashed], seed=42)
    other.lap_times = [25.0]
    other.mean_lap_time = other.median_lap_time = other.best_lap_time = 25.0
    overall = summarize_track_reports({"green_valley": report, "neon_challenge": other})
    assert overall["tracks"] == 2
    assert overall["episodes"] == 4
    assert overall["completion_rate"] == pytest.approx(0.5)
    assert overall["crash_rate"] == pytest.approx(0.5)
    assert overall["mean_reward"] == pytest.approx(142.5)
    assert overall["mean_checkpoints"] == pytest.approx(5.5)
    assert overall["lap_times"] == [20.0, 25.0]
    assert overall["mean_lap_time"] == pytest.approx(22.5)
    assert overall["best_lap_time"] == pytest.approx(20.0)


def test_evaluate_agent_scripted_demo_completes_laps_and_records_metrics():
    env = make_headless_env("green_valley", max_episode_steps=1600, max_episode_seconds=45.0)
    driver = DemoDriver(env.track)

    class DemoAgent:
        def predict(self, obs, deterministic=True):
            return np.array([_discrete_demo_action(env, driver)]), None

    try:
        report = evaluate_agent(DemoAgent(), env, episodes=2, seed=0, deterministic=True)
    finally:
        env.close()

    total_checkpoints = get_track("green_valley").checkpoint_count
    assert total_checkpoints == 8
    assert report.track == "green_valley"
    assert report.episodes == 2
    assert report.completion_rate == 1.0
    assert report.crash_rate == 0.0
    assert report.truncation_rate == 0.0
    assert report.mean_checkpoints == pytest.approx(8.0)
    assert report.checkpoint_completion_rate == 1.0
    assert len(report.lap_times) == 2
    assert all(5.0 < t < 45.0 for t in report.lap_times)
    assert report.mean_lap_time == pytest.approx(np.mean(report.lap_times))
    assert report.median_lap_time == pytest.approx(np.median(report.lap_times))
    assert report.best_lap_time == pytest.approx(min(report.lap_times))
    assert report.mean_reward > 200.0
    for detail in report.details:
        assert detail.completed and not detail.crashed and not detail.truncated
        assert detail.termination_reason == "lap"
        assert detail.checkpoints_passed == 8
        assert len(detail.lap_times) == 1
        assert detail.total_reward > 200.0


def test_evaluate_agent_crash_and_truncation_metrics():
    # Full throttle + full right hits the boundary quickly.
    crash_env = make_headless_env("green_valley", max_episode_steps=600, max_episode_seconds=15.0)
    try:
        crash_report = evaluate_agent(_ConstantAgent(6), crash_env, episodes=2, seed=0)
    finally:
        crash_env.close()
    assert crash_report.completion_rate == 0.0
    assert crash_report.crash_rate == 1.0
    assert crash_report.truncation_rate == 0.0
    assert crash_report.mean_reward < 0.0
    assert crash_report.mean_lap_time is None and crash_report.lap_times == []
    for detail in crash_report.details:
        assert detail.crashed and detail.crash_events == 1
        assert detail.termination_reason == "crash"
        assert not detail.completed

    # Standing still truncates at the 60-step limit, with on-track reward only.
    idle_env = make_headless_env("green_valley", max_episode_steps=60, max_episode_seconds=10.0)
    try:
        idle_report = evaluate_agent(_ConstantAgent(0), idle_env, episodes=1, seed=5)
    finally:
        idle_env.close()
    assert idle_report.truncation_rate == 1.0
    assert idle_report.crash_rate == 0.0
    assert idle_report.completion_rate == 0.0
    assert idle_report.mean_episode_length == 60.0
    assert idle_report.mean_reward == pytest.approx(0.6, abs=1e-3)  # 60 * on_track_reward
    assert idle_report.details[0].truncated and not idle_report.details[0].completed
    assert idle_report.details[0].termination_reason is None


def test_validate_model_for_env_rejects_mismatched_spaces():
    env = make_headless_env("green_valley")
    try:
        good = SimpleNamespace(
            action_space=SimpleNamespace(n=7), observation_space=SimpleNamespace(shape=(13,))
        )
        validate_model_for_env(good, env)
        bad_action = SimpleNamespace(
            action_space=SimpleNamespace(n=3), observation_space=SimpleNamespace(shape=(13,))
        )
        with pytest.raises(ValueError):
            validate_model_for_env(bad_action, env)
        bad_obs = SimpleNamespace(
            action_space=SimpleNamespace(n=7), observation_space=SimpleNamespace(shape=(5,))
        )
        with pytest.raises(ValueError):
            validate_model_for_env(bad_obs, env)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# Training run (CLI path executed by the module fixture)
# ---------------------------------------------------------------------------
def test_training_run_saves_models_checkpoints_summary_and_tensorboard(trained_run):
    run = trained_run
    summary = run.summary
    model_dir = run.model_dir
    log_dir = run.log_dir

    # --- Artifacts ----------------------------------------------------
    assert cfg_matches_expected_defaults(summary)
    assert (model_dir / "best_model.zip").is_file()
    assert (model_dir / "latest_model.zip").is_file()
    assert (model_dir / "latest_replay_buffer.pkl").is_file()
    assert (model_dir / "final_model.zip").is_file()
    assert (model_dir / "training.log").is_file()
    assert (model_dir / "training_summary.json").is_file()
    # Only the latest checkpoint owns a replay buffer.
    assert not (model_dir / "best_replay_buffer.pkl").exists()
    assert not list((model_dir / "checkpoints").glob("*replay_buffer*"))
    checkpoints = sorted(p.name for p in (model_dir / "checkpoints").glob("*.zip"))
    assert checkpoints == [
        "dqn_green_valley_256_steps.zip",
        "dqn_green_valley_512_steps.zip",
    ]
    assert summary["artifacts"]["checkpoints"] == checkpoints
    log_text = (model_dir / "training.log").read_text(encoding="utf-8")
    for expected in ("[stage] Loading data", "[stage] Training", "[batch] epoch", "[epoch 1/2]", "[epoch 2/2]", "[save] epoch 2", "[APEX RL] Training complete"):
        assert expected in log_text

    # TensorBoard logs live in their own directory, separate from models/checkpoints.
    event_file = _event_file(log_dir)
    assert log_dir in event_file.parents
    assert model_dir not in event_file.parents
    assert not list(model_dir.rglob("events.out.tfevents*"))
    assert not list(log_dir.rglob("*.zip"))

    # --- Summary content ----------------------------------------------
    assert summary["framework"] == "stable-baselines3"
    assert summary["algorithm"] == "DQN"
    assert summary["track"] == "green_valley"
    assert summary["timesteps"] == 512
    assert summary["requested_timesteps"] == 512
    assert summary["effective_timesteps"] == 512
    assert summary["start_timesteps"] == 0
    assert summary["trained_timesteps"] == 512
    assert summary["dry_run"] is False
    assert summary["seed"] == 3
    assert summary["device"] == "cpu"
    assert summary["device_info"]["used"] == "cpu"
    assert summary["libraries"]["torch"] == train_dqn.torch.__version__
    assert summary["model_parameters"]["online_q_network"] > 0
    assert summary["model_parameters"]["target_q_network"] == summary["model_parameters"]["online_q_network"]
    assert summary["action_mode"] == "discrete"
    assert summary["num_actions"] == 7
    assert summary["action_table"] == [list(a) for a in DISCRETE_ACTIONS]
    assert summary["observation_size"] == 13
    assert summary["hyperparameters"]["batch_size"] == 16
    assert summary["hyperparameters"]["hidden_sizes"] == [32, 32]
    assert summary["duration_seconds"] > 0
    assert summary["training"]["episodes"] >= 1
    assert summary["training"]["crashed_episodes"] + summary["training"]["completed_episodes"] <= (
        summary["training"]["episodes"]
    )

    evaluation = summary["evaluation"]
    assert evaluation["episodes"] == 2
    assert evaluation["seed"] == 3
    assert evaluation["deterministic"] is True
    assert evaluation["epoch_steps"] == 256
    assert evaluation["epochs"] == 2
    assert [entry["epoch"] for entry in evaluation["history"]] == [1, 2]
    assert [entry["timesteps"] for entry in evaluation["history"]] == [256, 512]
    assert evaluation["history"][0]["improved"] is True
    for entry in evaluation["history"]:
        assert np.isfinite(entry["train_loss"]) and entry["train_loss"] >= 0.0
        assert np.isfinite(entry["validation_loss"]) and entry["validation_loss"] >= 0.0
    assert summary["validation"]["transitions"] == 32
    assert "never added to the replay buffer" in summary["validation"]["source"]
    required_metrics = {
        "completion_rate", "crash_rate", "truncation_rate", "mean_reward", "std_reward",
        "mean_episode_length", "mean_checkpoints", "checkpoint_completion_rate",
        "lap_times", "mean_lap_time", "median_lap_time", "best_lap_time",
    }
    for entry in evaluation["history"]:
        assert required_metrics.issubset(entry["metrics"].keys())
        metrics = entry["metrics"]
        assert 0.0 <= metrics["completion_rate"] <= 1.0
        assert 0.0 <= metrics["crash_rate"] <= 1.0
        assert 0.0 <= metrics["checkpoint_completion_rate"] <= 1.0
    best_metrics = evaluation["best_metrics"]
    assert required_metrics.issubset(best_metrics.keys())
    assert evaluation["best_timesteps"] in (256, 512)
    best_entry = next(e for e in evaluation["history"] if e["timesteps"] == evaluation["best_timesteps"])
    assert best_metrics == best_entry["metrics"]
    assert evaluation["best_epoch"] == best_entry["epoch"]
    assert evaluation["best_validation_loss"] == pytest.approx(best_entry["validation_loss"])

    # --- Saved models are loadable DQN agents matching the env spaces --
    best = load_agent(model_dir / "best_model.zip", device="cpu")
    latest = load_agent(model_dir / "latest_model.zip", device="cpu")
    latest.load_replay_buffer(str(model_dir / "latest_replay_buffer.pkl"))
    final = load_agent(model_dir / "final_model.zip", device="cpu")
    checkpoint = load_agent(model_dir / "checkpoints" / checkpoints[0], device="cpu")
    for model in (best, latest, final, checkpoint):
        assert model.observation_space.shape == (13,)
        assert model.action_space.n == 7
    assert int(best.num_timesteps) == evaluation["best_timesteps"]
    assert int(best.num_timesteps) in (256, 512)
    assert int(latest.num_timesteps) == 512
    assert latest.replay_buffer.size() == 512
    assert int(final.num_timesteps) == 512
    assert int(checkpoint.num_timesteps) == 256

    env = make_headless_env(
        "green_valley", max_episode_steps=60, max_episode_seconds=5.0
    )
    try:
        validate_model_for_env(best, env)
        report = evaluate_agent(best, env, episodes=1, seed=1)
        assert report.episodes == 1
        assert report.track == "green_valley"
    finally:
        env.close()

    # --- TensorBoard scalars: rewards/lengths, loss and eval metrics ----
    scalars = _scalar_tags_and_values(event_file.parent)
    expected_tags = {
        "rollout/ep_rew_mean",
        "rollout/ep_len_mean",
        "train/loss",
        "train/batch_loss",
        "train/batch_time_ms",
        "train/learning_rate",
        "train/gpu_memory_mb",
        "train/epoch",
        "train/epoch_loss",
        "train/episode_reward",
        "train/episode_length",
        "train/rolling_completion_rate",
        "train/rolling_crash_rate",
        "time/fps",
        "val/loss",
        "val/completion_rate",
        "val/mean_reward",
        "val/improved",
        "eval/completion_rate",
        "eval/crash_rate",
        "eval/truncation_rate",
        "eval/mean_reward",
        "eval/mean_checkpoints",
        "eval/checkpoint_completion_rate",
        "eval/mean_episode_length",
        "eval/improved",
    }
    missing = expected_tags.difference(scalars.keys())
    assert not missing, f"missing TensorBoard tags: {sorted(missing)}"
    for tag in expected_tags:
        assert len(scalars[tag]) >= 1, tag
    assert len(scalars["eval/completion_rate"]) >= 2  # periodic + final eval
    assert {e.step for e in scalars["eval/completion_rate"]} >= {256, 512}
    assert len(scalars["val/loss"]) == 2
    assert len(scalars["train/epoch_loss"]) == 2
    assert len(scalars["train/batch_loss"]) >= 2
    assert len(scalars["train/batch_time_ms"]) >= 2
    assert all(np.isfinite(e.value) for e in scalars["train/loss"])
    assert all(np.isfinite(e.value) and e.value >= 0.0 for e in scalars["train/batch_loss"])
    assert all(e.value == 0.0 for e in scalars["train/gpu_memory_mb"])  # CPU run
    assert {e.value for e in scalars["train/epoch"]} >= {1.0, 2.0}
    assert len(scalars["train/loss"]) >= 2
    assert all(e.value >= 0.0 for e in scalars["train/episode_length"])
    # Final eval completion/crash values match the summary's last history entry.
    last_metrics = evaluation["history"][-1]["metrics"]
    eval_completion = sorted(scalars["eval/completion_rate"], key=lambda e: e.step)[-1]
    assert eval_completion.value == pytest.approx(last_metrics["completion_rate"])
    val_completion = sorted(scalars["val/completion_rate"], key=lambda e: e.step)[-1]
    assert val_completion.value == pytest.approx(last_metrics["completion_rate"])
    eval_reward = sorted(scalars["eval/mean_reward"], key=lambda e: e.step)[-1]
    assert eval_reward.value == pytest.approx(last_metrics["mean_reward"])


def cfg_matches_expected_defaults(summary: Dict[str, Any]) -> bool:
    """Small sanity helper: summary records the requested seed and split paths."""
    artifacts = summary["artifacts"]
    return (
        artifacts["best_model"].endswith("best_model.zip")
        and artifacts["checkpoint_dir"].endswith("checkpoints")
        and summary["seed"] == 3
    )


def test_training_is_reproducible_with_the_same_seed(tmp_path):
    def make_config(name: str) -> TrainingConfig:
        return TrainingConfig(
            track="green_valley",
            timesteps=128,
            seed=7,
            model_dir=tmp_path / f"{name}_models",
            log_dir=tmp_path / f"{name}_logs",
            device="cpu",
            hidden_sizes=(32,),
            learning_starts=32,
            batch_size=8,
            buffer_size=500,
            target_update_interval=32,
            train_freq=4,
            epoch_steps=128,
            eval_episodes=1,
            eval_max_steps=60,
            eval_max_seconds=10.0,
            validation_transitions=32,
            checkpoint_freq=64,
            log_every=128,
            exploration_fraction=0.5,
        )

    summary_a = train_dqn.run_training(make_config("a"))
    summary_b = train_dqn.run_training(make_config("b"))

    assert summary_a["evaluation"]["history"] == summary_b["evaluation"]["history"]
    assert summary_a["evaluation"]["best_metrics"] == summary_b["evaluation"]["best_metrics"]
    assert summary_a["training"] == summary_b["training"]

    model_a = load_agent(tmp_path / "a_models" / "final_model.zip", device="cpu")
    model_b = load_agent(tmp_path / "b_models" / "final_model.zip", device="cpu")
    weights_a = list(model_a.q_net.parameters())
    weights_b = list(model_b.q_net.parameters())
    assert len(weights_a) == len(weights_b) > 0
    for wa, wb in zip(weights_a, weights_b):
        assert np.array_equal(wa.detach().cpu().numpy(), wb.detach().cpu().numpy())

    rng = np.random.RandomState(0)
    observations = rng.uniform(-1.0, 1.0, size=(24, 13)).astype(np.float32)
    preds_a = [model_a.predict(obs, deterministic=True)[0] for obs in observations]
    preds_b = [model_b.predict(obs, deterministic=True)[0] for obs in observations]
    assert all(np.array_equal(pa, pb) for pa, pb in zip(preds_a, preds_b))


def test_resume_continues_training_with_latest_model_and_replay_buffer(trained_run, tmp_path):
    resumed_model_dir = tmp_path / "resumed_models"
    resumed_log_dir = tmp_path / "resumed_logs"
    source_model = trained_run.model_dir / "latest_model.zip"
    source_buffer = trained_run.model_dir / "latest_replay_buffer.pkl"
    assert source_model.is_file() and source_buffer.is_file()
    argv = _tiny_train_argv(
        resumed_model_dir,
        resumed_log_dir,
        timesteps=128,
        seed=5,
        epoch_steps=128,
        checkpoint_freq=128,
        eval_episodes=1,
        eval_max_steps=60,
        validation_transitions=32,
        log_every=32,
        extra=["--resume", str(source_model)],
    )
    assert train_dqn.main(argv) == 0
    summary = json.loads(
        (resumed_model_dir / "training_summary.json").read_text(encoding="utf-8")
    )
    assert summary["resumed_from"] == str(source_model)
    assert summary["resume_replay_buffer"] == str(source_buffer)
    assert summary["timesteps"] == 640
    assert summary["requested_timesteps"] == 128
    assert summary["start_timesteps"] == 512
    assert summary["trained_timesteps"] == 128
    state = summary["resume_state"]
    assert state["num_timesteps"] == 512
    assert state["replay_buffer_size"] == 512
    assert state["optimizer_state_restored"] is True
    assert state["target_network_restored"] is True
    history = summary["evaluation"]["history"]
    assert [(entry["epoch"], entry["timesteps"]) for entry in history] == [(5, 640)]
    assert summary["evaluation"]["epochs"] == 5

    assert (resumed_model_dir / "best_model.zip").is_file()
    assert (resumed_model_dir / "latest_model.zip").is_file()
    assert (resumed_model_dir / "latest_replay_buffer.pkl").is_file()
    assert (resumed_model_dir / "final_model.zip").is_file()
    assert (resumed_model_dir / "checkpoints" / "dqn_green_valley_640_steps.zip").is_file()
    assert not (resumed_model_dir / "best_replay_buffer.pkl").exists()
    assert _event_file(resumed_log_dir).is_file()
    assert "[resume] loaded model=" in (resumed_model_dir / "training.log").read_text(encoding="utf-8")

    resumed = load_agent(resumed_model_dir / "latest_model.zip", device="cpu")
    resumed.load_replay_buffer(str(resumed_model_dir / "latest_replay_buffer.pkl"))
    assert int(resumed.num_timesteps) == 640
    assert resumed.replay_buffer.size() == 640
    validate_model_for_env(resumed, make_headless_env("green_valley"))


def test_resume_requires_paired_replay_buffer_and_best_has_none(trained_run, tmp_path):
    # best_model.zip never gets a replay buffer; it must not borrow latest's.
    best_model = trained_run.model_dir / "best_model.zip"
    target_models = tmp_path / "no_buffer_models"
    target_logs = tmp_path / "no_buffer_logs"
    assert replay_buffer_path_for_model(best_model).name == "best_replay_buffer.pkl"
    assert not replay_buffer_path_for_model(best_model).exists()
    assert (
        train_dqn.main(
            [
                "--resume", str(best_model),
                "--timesteps", "16",
                "--device", "cpu",
                "--model-dir", str(target_models),
                "--log-dir", str(target_logs),
            ]
        )
        == 2
    )
    assert not target_models.exists()
    assert not target_logs.exists()


def test_cli_parsers_defaults_and_model_selection(tmp_path):
    cfg = train_dqn.parse_training_config([])
    assert cfg.track == "green_valley"
    assert cfg.timesteps == 100_000
    assert cfg.seed == 42
    assert cfg.resume is None
    assert cfg.hidden_sizes == (128, 128)
    assert cfg.device == "cuda"
    assert cfg.epoch_steps == 5_000
    assert cfg.validation_transitions == 512
    assert cfg.log_every == 1
    assert cfg.dry_run is False

    dry_cfg = train_dqn.parse_training_config(["--dry-run"])
    assert dry_cfg.model_dir == Path("models/dry_run")
    assert dry_cfg.log_dir == Path("logs/dry_run")
    assert dry_cfg.dry_run is True
    assert dry_cfg.effective_learning_starts == 64

    cfg2 = train_dqn.parse_training_config(
        [
            "--track", "neon",
            "--timesteps", "1234",
            "--seed", "7",
            "--model-dir", "custom/models",
            "--log-dir", "custom/logs",
            "--resume", "custom/models/final_model.zip",
            "--hidden-sizes", "64", "32",
            "--learning-rate", "0.00025",
            "--eval-freq", "200",
            "--log-every", "4",
            "--random-spawn",
        ]
    )
    assert cfg2.track == "neon"
    assert cfg2.timesteps == 1234 and cfg2.seed == 7
    assert cfg2.model_dir == Path("custom/models")
    assert cfg2.log_dir == Path("custom/logs")
    assert cfg2.resume == Path("custom/models/final_model.zip")
    assert cfg2.hidden_sizes == (64, 32)
    assert cfg2.learning_rate == pytest.approx(0.00025)
    assert cfg2.epoch_steps == 200
    assert cfg2.log_every == 4
    assert cfg2.device == "cuda"
    assert cfg2.random_spawn is True

    with pytest.raises(SystemExit):
        train_dqn.parse_training_config(["--timesteps", "0"])
    with pytest.raises(SystemExit):
        train_dqn.parse_training_config(["--batch-size", "100", "--buffer-size", "10"])

    # evaluate: model is required; track / all-tracks are mutually exclusive.
    ep = evaluate_cli.build_parser()
    args = ep.parse_args(["--model", "m.zip", "--all-tracks"])
    assert args.model == "m.zip" and args.all_tracks and args.track is None
    assert args.episodes == 5 and args.seed == 42 and args.stochastic is False
    args = ep.parse_args(
        ["--model", "m.zip", "--track", "neon", "--episodes", "2", "--seed", "3", "--stochastic"]
    )
    assert args.track == "neon" and not args.all_tracks
    assert args.episodes == 2 and args.seed == 3 and args.stochastic is True
    with pytest.raises(SystemExit):
        ep.parse_args(["--track", "neon"])
    with pytest.raises(SystemExit):
        ep.parse_args(["--model", "m.zip", "--track", "neon", "--all-tracks"])

    # watch_agent: model is required; greedy by default, --stochastic samples.
    wp = watch_cli.build_parser()
    wargs = wp.parse_args(["--model", "m.zip"])
    assert wargs.model == "m.zip"
    assert wargs.track == "green_valley" and wargs.episodes == 3 and wargs.seed == 42
    assert wargs.stochastic is False and wargs.fps == 60.0
    wargs = wp.parse_args(
        ["--model", "m.zip", "--track", "silverstone", "--episodes", "2", "--seed", "1", "--stochastic"]
    )
    assert wargs.track == "silverstone" and wargs.episodes == 2 and wargs.seed == 1
    assert wargs.stochastic is True
    with pytest.raises(SystemExit):
        wp.parse_args([])

    # Missing resume model is a clean CLI error (and creates no artifact dirs).
    assert (
        train_dqn.main(
            [
                "--resume", "does/not/exist.zip",
                "--timesteps", "16",
                "--model-dir", str(tmp_path / "dangling_models"),
                "--log-dir", str(tmp_path / "dangling_logs"),
            ]
        )
        == 2
    )
    assert not (tmp_path / "dangling_models").exists()
    assert not (tmp_path / "dangling_logs").exists()


def test_dry_run_uses_requested_batches_and_writes_logs(tmp_path):
    model_dir = tmp_path / "dry_models"
    log_dir = tmp_path / "dry_logs"
    argv = [
        "--dry-run",
        "--dry-run-batches", "2",
        "--timesteps", "10000",
        "--device", "cpu",
        "--model-dir", str(model_dir),
        "--log-dir", str(log_dir),
        "--hidden-sizes", "16",
        "--learning-starts", "64",
        "--batch-size", "8",
        "--buffer-size", "200",
        "--target-update-interval", "16",
        "--epoch-steps", "128",
        "--eval-episodes", "1",
        "--eval-max-steps", "60",
        "--eval-max-seconds", "10",
        "--validation-transitions", "24",
        "--checkpoint-freq", "64",
        "--log-every", "1",
    ]
    assert train_dqn.main(argv) == 0
    summary = json.loads((model_dir / "training_summary.json").read_text(encoding="utf-8"))
    assert summary["dry_run"] is True
    assert summary["requested_timesteps"] == 10_000
    assert summary["effective_timesteps"] == 72
    assert summary["timesteps"] == 72
    assert summary["effective_learning_starts"] == 64
    assert summary["trained_timesteps"] == 72
    assert summary["evaluation"]["epochs"] == 1
    assert [entry["timesteps"] for entry in summary["evaluation"]["history"]] == [72]
    assert (model_dir / "latest_model.zip").is_file()
    assert (model_dir / "latest_replay_buffer.pkl").is_file()
    assert (model_dir / "checkpoints" / "dqn_green_valley_64_steps.zip").is_file()
    log_text = (model_dir / "training.log").read_text(encoding="utf-8")
    assert "[dry-run] enabled" in log_text
    assert "[dry-run] effective_timesteps=72" in log_text
    assert "[batch] epoch 1/1 | step 68/72 | update 1 (+1)" in log_text
    assert "[batch] epoch 1/1 | step 72/72 | update 2 (+1)" in log_text
    assert _event_file(log_dir).is_file()


def test_training_modules_import_without_pygame():
    code = (
        "import sys; import training.train_dqn, training.evaluate, training.metrics, "
        "training.callbacks, training.env_factory, training.watch_agent; "
        "print('pygame' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "False"


# ---------------------------------------------------------------------------
# Evaluation CLI
# ---------------------------------------------------------------------------
def test_evaluate_cli_all_tracks_records_completion_crash_reward_checkpoints_laps(trained_run, tmp_path, capsys):
    model_path = trained_run.model_dir / "best_model.zip"
    output = tmp_path / "reports" / "eval_all.json"
    rc = evaluate_cli.main(
        [
            "--model", str(model_path),
            "--all-tracks",
            "--episodes", "1",
            "--seed", "11",
            "--max-steps", "80",
            "--max-seconds", "10",
            "--device", "cpu",
            "--output", str(output),
        ]
    )
    assert rc == 0
    assert output.is_file()
    stdout = capsys.readouterr().out
    assert "Green Valley" in stdout and "Silverstone Technical" in stdout and "Neon Challenge" in stdout
    assert "OVERALL" in stdout and "Complete" in stdout and "Checkpoints" in stdout

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["model"] == str(model_path)
    assert payload["algorithm"] == "DQN"
    assert payload["scope"] == "all-tracks"
    assert payload["tracks_evaluated"] == list(TRACK_ORDER)
    assert payload["episodes_per_track"] == 1
    assert payload["seed"] == 11
    assert payload["deterministic"] is True
    assert payload["random_spawn"] is False
    assert payload["duration_seconds"] >= 0.0

    assert list(payload["tracks"].keys()) == list(TRACK_ORDER)
    required = {
        "completion_rate", "crash_rate", "truncation_rate", "mean_reward", "std_reward",
        "mean_episode_length", "mean_episode_seconds", "mean_laps_completed",
        "mean_checkpoints", "checkpoint_completion_rate", "lap_times",
        "mean_lap_time", "median_lap_time", "best_lap_time",
    }
    for key in TRACK_ORDER:
        data = payload["tracks"][key]
        assert data["track"] == key
        assert data["episodes"] == 1
        assert required.issubset(data.keys())
        assert 0.0 <= data["completion_rate"] <= 1.0
        assert 0.0 <= data["crash_rate"] <= 1.0
        assert len(data["episodes_detail"]) == 1
        detail = data["episodes_detail"][0]
        assert detail["track"] == key
        assert 1 <= detail["steps"] <= 80
        assert detail["checkpoints_total"] == get_track(key).checkpoint_count
        assert detail["crashed"] or detail["completed"] or detail["truncated"]
        assert detail["steps"] < 80 or detail["truncated"]
    overall = payload["overall"]
    assert overall["tracks"] == 3
    assert overall["episodes"] == 3
    assert (required - {"std_reward"}).issubset(overall.keys())
    assert overall["completion_rate"] == pytest.approx(
        np.mean([payload["tracks"][k]["completion_rate"] for k in TRACK_ORDER])
    )
    assert overall["crash_rate"] == pytest.approx(
        np.mean([payload["tracks"][k]["crash_rate"] for k in TRACK_ORDER])
    )


def test_evaluate_cli_single_track_default_output_and_errors(trained_run, tmp_path, capsys):
    model_path = trained_run.model_dir / "best_model.zip"
    log_dir = tmp_path / "logs_default"
    rc = evaluate_cli.main(
        [
            "--model", str(model_path),
            "--track", "neon",
            "--episodes", "1",
            "--max-steps", "40",
            "--max-seconds", "10",
            "--seed", "2",
            "--device", "cpu",
            "--log-dir", str(log_dir),
        ]
    )
    assert rc == 0
    reports = list((log_dir / "evaluation").glob("best_model_neon_challenge_*.json"))
    assert len(reports) == 1
    payload = json.loads(reports[0].read_text(encoding="utf-8"))
    assert payload["scope"] == "neon_challenge"
    assert list(payload["tracks"].keys()) == ["neon_challenge"]
    assert payload["tracks"]["neon_challenge"]["episodes"] == 1
    detail = payload["tracks"]["neon_challenge"]["episodes_detail"][0]
    assert 1 <= detail["steps"] <= 40
    assert payload["overall"]["tracks"] == 1
    stdout = capsys.readouterr().out
    assert "Neon Challenge (neon_challenge)" in stdout
    assert "OVERALL" not in stdout

    # Missing model and invalid numeric options return exit code 2 cleanly.
    assert evaluate_cli.main(
        ["--model", str(tmp_path / "missing.zip"), "--track", "green_valley", "--episodes", "1"]
    ) == 2
    assert evaluate_cli.main(
        ["--model", str(model_path), "--track", "green_valley", "--episodes", "0"]
    ) == 2
    assert evaluate_cli.main(
        ["--model", str(model_path), "--track", "green_valley", "--max-steps", "0"]
    ) == 2
    assert evaluate_cli.main(
        ["--model", str(model_path), "--track", "no_such_track", "--episodes", "1"]
    ) == 2


def test_evaluate_on_tracks_is_deterministic_and_formats_table(trained_run):
    model = load_agent(trained_run.model_dir / "best_model.zip", device="cpu")
    kwargs = dict(
        episodes=1, seed=5, deterministic=True, max_episode_steps=80, max_episode_seconds=10.0
    )
    reports_a = evaluate_on_tracks(model, TRACK_ORDER, **kwargs)
    reports_b = evaluate_on_tracks(model, TRACK_ORDER, **kwargs)
    assert list(reports_a.keys()) == list(TRACK_ORDER)
    for key in TRACK_ORDER:
        a, b = reports_a[key], reports_b[key]
        assert a.track == key
        assert a.episodes == 1
        assert a.details[0].checkpoints_total == get_track(key).checkpoint_count
        assert a.summary_dict() == b.summary_dict()
        assert a.details[0].total_reward == pytest.approx(b.details[0].total_reward)

    table = format_report_table(reports_a)
    assert "Green Valley (green_valley)" in table
    assert "Silverstone Technical (silverstone_technical)" in table
    assert "Neon Challenge (neon_challenge)" in table
    assert "OVERALL" in table
    assert "Complete" in table and "Crash" in table and "Checkpoints" in table
    # Single-track table can omit the redundant overall row.
    single = format_report_table({"green_valley": reports_a["green_valley"]})
    assert "OVERALL" not in single


# ---------------------------------------------------------------------------
# Visual watcher
# ---------------------------------------------------------------------------
def test_watch_agent_uses_renderer_and_records_episode_stats(trained_run):
    pytest.importorskip("pygame")
    model = load_agent(trained_run.model_dir / "best_model.zip", device="cpu")
    result = watch_cli.watch_agent(
        model,
        track="green_valley",
        episodes=2,
        seed=1,
        deterministic=True,
        fps=0.0,
        window_size=(640, 480),
        max_steps=5,
        show_rays=True,
        model_label="tiny-agent",
    )
    assert result["track"] == "green_valley"
    assert result["model"] == "tiny-agent"
    assert result["total_steps"] == 5  # global --max-steps cap honoured
    assert result["episodes_watched"] == 1
    assert result["quit_requested"] is False
    assert result["best_lap"] is None
    detail = result["episodes_detail"][0]
    assert detail["status"] == "PARTIAL"
    assert detail["steps"] == 5
    assert detail["track"] == "green_valley"
    assert detail["checkpoints_total"] == get_track("green_valley").checkpoint_count
    assert result["total_reward"] == pytest.approx(detail["total_reward"])


def test_watch_agent_cli_and_error_handling(trained_run, tmp_path, capsys):
    pytest.importorskip("pygame")
    model_path = trained_run.model_dir / "best_model.zip"
    rc = watch_cli.main(
        [
            "--model", str(model_path),
            "--track", "neon",
            "--episodes", "1",
            "--max-steps", "5",
            "--fps", "0",
            "--device", "cpu",
            "--width", "640",
            "--height", "480",
            "--rays",
            "--debug",
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "[watch]" in stdout
    assert "track=neon_challenge" in stdout
    assert "episode 1/1" in stdout
    assert "watched 1 episode(s)" in stdout

    assert watch_cli.main(["--model", str(tmp_path / "missing.zip"), "--episodes", "1"]) == 2
    assert watch_cli.main(["--model", str(model_path), "--track", "no_such_track"]) == 2
    assert watch_cli.main(["--model", str(model_path), "--episodes", "0", "--fps", "0"]) == 2
    assert watch_cli.main(
        ["--model", str(model_path), "--episodes", "1", "--width", "100", "--fps", "0"]
    ) == 2
