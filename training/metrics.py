"""Evaluation metrics for racing RL agents.

The evaluator drives a fresh, headless ``RacingEnv`` (separate from any
training environment), starting each episode from the start line with a
recorded seed so results are reproducible.  It records everything needed to
judge a racing agent:

* completion rate (episodes ending with a completed lap)
* crash rate (episodes in which the car hit a boundary)
* truncation rate (episodes hitting the step / time limit)
* mean / std episode reward and length
* ordered checkpoints passed (mean and fraction of the lap)
* completed lap times (mean / median / best / all)
* per-episode details for debugging and for reports

The same recorder is reused by the periodic training callback so TensorBoard,
the JSON training summary and ``training.evaluate`` all agree on definitions.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from rl_racing.tracks.registry import get_track, resolve_track_key
from training.env_factory import make_headless_env


# ---------------------------------------------------------------------------
# Single-episode recording
# ---------------------------------------------------------------------------
@dataclass
class EpisodeMetrics:
    """Metrics for one evaluated episode."""

    track: str
    episode: int
    seed: int
    steps: int
    episode_seconds: float
    total_reward: float
    completed: bool
    laps_completed: int
    lap_times: List[float]
    crashed: bool
    crash_events: int
    truncated: bool
    termination_reason: Optional[str]
    truncation_reason: Optional[str]
    checkpoints_passed: int
    checkpoints_total: int
    checkpoint_fraction: float
    mean_speed: float
    max_speed: float
    distance_traveled: float
    exploits: int

    @property
    def lap_time(self) -> Optional[float]:
        """Most recent completed lap time in this episode (if any)."""
        return self.lap_times[-1] if self.lap_times else None

    def as_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["lap_time"] = self.lap_time
        return data


class EpisodeRecorder:
    """Accumulates one episode from ``RacingEnv`` step information.

    Works both for ``collect_episode`` (headless evaluation) and for the
    visual watcher, which is why it accepts the info dicts step by step
    instead of owning the environment loop itself.
    """

    def __init__(self, track: str, episode: int, seed: int) -> None:
        self.track = str(track)
        self.episode = int(episode)
        self.seed = int(seed)
        self.total_reward = 0.0
        self.steps = 0
        self.crash_events = 0
        self.lap_times: List[float] = []
        self.checkpoints_passed = 0
        self.checkpoints_total = 0
        self.speed_sum = 0.0
        self.max_speed = 0.0
        self.last_info: Dict[str, Any] = {}

    def observe_reset(self, info: Mapping[str, Any]) -> None:
        self.last_info = dict(info)
        self.checkpoints_passed = int(info.get("checkpoints_passed", 0))
        self.checkpoints_total = int(info.get("checkpoints_total", 0))

    def update(self, info: Mapping[str, Any], reward: float) -> None:
        self.last_info = info  # type: ignore[assignment]
        self.total_reward += float(reward)
        self.steps += 1
        if info.get("crash_event"):
            self.crash_events += 1
        passed = int(info.get("checkpoints_passed", 0))
        if passed > self.checkpoints_passed:
            self.checkpoints_passed = passed
        total = int(info.get("checkpoints_total", 0))
        if total > 0:
            self.checkpoints_total = total
        speed = float(info.get("speed", 0.0))
        self.speed_sum += speed
        if speed > self.max_speed:
            self.max_speed = speed
        if info.get("lap_completed"):
            lap_time = info.get("last_lap_time", info.get("lap_time"))
            if lap_time is not None:
                self.lap_times.append(float(lap_time))
            if self.checkpoints_passed < self.checkpoints_total:
                self.checkpoints_passed = self.checkpoints_total

    def finalize(self, info: Optional[Mapping[str, Any]] = None) -> EpisodeMetrics:
        last = dict(info) if info is not None else dict(self.last_info)
        laps_completed = int(last.get("laps_completed", 0))
        lap_completed_now = bool(last.get("lap_completed", False))
        if lap_completed_now and laps_completed == 0:
            laps_completed = 1

        completed = bool(self.lap_times) or lap_completed_now or laps_completed > 0
        crashed = self.crash_events > 0 or bool(last.get("crashed", False))

        checkpoints = max(self.checkpoints_passed, int(last.get("checkpoints_passed", 0)))
        total = self.checkpoints_total or int(last.get("checkpoints_total", 0))
        if lap_completed_now and total > 0:
            checkpoints = max(checkpoints, total)
        checkpoints = min(checkpoints, total) if total > 0 else checkpoints
        fraction = (checkpoints / total) if total > 0 else 0.0

        return EpisodeMetrics(
            track=self.track,
            episode=self.episode,
            seed=self.seed,
            steps=self.steps,
            episode_seconds=float(last.get("episode_time", 0.0)),
            total_reward=float(self.total_reward),
            completed=bool(completed),
            laps_completed=int(laps_completed),
            lap_times=list(self.lap_times),
            crashed=bool(crashed),
            crash_events=int(self.crash_events),
            truncated=bool(last.get("truncated", False)),
            termination_reason=last.get("termination_reason"),
            truncation_reason=last.get("truncation_reason"),
            checkpoints_passed=int(checkpoints),
            checkpoints_total=int(total),
            checkpoint_fraction=float(fraction),
            mean_speed=float(self.speed_sum / self.steps) if self.steps > 0 else 0.0,
            max_speed=float(self.max_speed),
            distance_traveled=float(last.get("distance_traveled", 0.0)),
            exploits=int(last.get("exploit_events", 0)),
        )


def validate_model_for_env(model: Any, env: Any) -> None:
    """Check that a saved agent matches the environment's spaces.

    Guards evaluation/watch against accidentally loading a model with a
    different action space or observation layout.  Simple policy stubs
    without ``action_space`` / ``observation_space`` attributes are skipped.
    """
    env_action = getattr(env, "action_space", None)
    model_action = getattr(model, "action_space", None)
    model_n = getattr(model_action, "n", None)
    env_n = getattr(env_action, "n", None)
    if model_n is not None and env_n is not None and int(model_n) != int(env_n):
        raise ValueError(
            f"model action space Discrete({model_n}) does not match environment "
            f"action space Discrete({env_n})"
        )
    env_obs = getattr(getattr(env, "observation_space", None), "shape", None)
    model_obs = getattr(getattr(model, "observation_space", None), "shape", None)
    if env_obs is not None and model_obs is not None and tuple(env_obs) != tuple(model_obs):
        raise ValueError(
            f"model observation shape {tuple(model_obs)} does not match environment "
            f"observation shape {tuple(env_obs)}"
        )


def _predict_action(model: Any, obs: np.ndarray, deterministic: bool) -> Any:
    """Call ``model.predict`` like SB3 models do, tolerating simple stubs."""
    result = model.predict(obs, deterministic=deterministic)
    if isinstance(result, tuple):
        return result[0]
    return result


def collect_episode(
    model: Any,
    env: Any,
    *,
    seed: int,
    episode_index: int = 0,
    deterministic: bool = True,
) -> EpisodeMetrics:
    """Run one episode of ``env`` with ``model`` and return its metrics."""
    obs, info = env.reset(seed=int(seed))
    recorder = EpisodeRecorder(getattr(env, "track_key", "unknown"), episode_index, seed)
    recorder.observe_reset(info)
    while True:
        action = _predict_action(model, obs, deterministic)
        obs, reward, terminated, truncated, info = env.step(action)
        recorder.update(info, reward)
        if terminated or truncated:
            break
    return recorder.finalize(info)


# ---------------------------------------------------------------------------
# Evaluation report
# ---------------------------------------------------------------------------
@dataclass
class EvaluationReport:
    """Aggregated metrics for one track evaluation."""

    track: str
    episodes: int
    seed: int
    deterministic: bool

    mean_reward: float
    std_reward: float
    mean_episode_length: float
    mean_episode_seconds: float

    completion_rate: float
    crash_rate: float
    truncation_rate: float

    mean_laps_completed: float
    mean_checkpoints: float
    checkpoint_completion_rate: float

    mean_speed: float
    max_speed: float
    lap_times: List[float]
    mean_lap_time: Optional[float]
    median_lap_time: Optional[float]
    best_lap_time: Optional[float]
    std_lap_time: Optional[float]

    details: List[EpisodeMetrics] = field(default_factory=list)

    # ------------------------------------------------------------------
    @classmethod
    def from_episodes(
        cls,
        track: str,
        episodes: Sequence[EpisodeMetrics],
        *,
        seed: int = 0,
        deterministic: bool = True,
    ) -> "EvaluationReport":
        if not episodes:
            raise ValueError("at least one episode is required to build a report")
        rewards = [float(e.total_reward) for e in episodes]
        lengths = [float(e.steps) for e in episodes]
        seconds = [float(e.episode_seconds) for e in episodes]
        completed = [1.0 if e.completed else 0.0 for e in episodes]
        crashed = [1.0 if e.crashed else 0.0 for e in episodes]
        truncated = [1.0 if e.truncated else 0.0 for e in episodes]
        laps = [float(e.laps_completed) for e in episodes]
        checkpoints = [float(e.checkpoints_passed) for e in episodes]
        fractions = [float(e.checkpoint_fraction) for e in episodes]
        speeds = [float(e.mean_speed) for e in episodes]

        lap_times = [float(t) for e in episodes for t in e.lap_times]
        if lap_times:
            mean_lap: Optional[float] = float(np.mean(lap_times))
            median_lap: Optional[float] = float(np.median(lap_times))
            best_lap: Optional[float] = float(min(lap_times))
            std_lap: Optional[float] = float(np.std(lap_times)) if len(lap_times) > 1 else None
        else:
            mean_lap = median_lap = best_lap = std_lap = None

        return cls(
            track=str(track),
            episodes=len(episodes),
            seed=int(seed),
            deterministic=bool(deterministic),
            mean_reward=float(np.mean(rewards)),
            std_reward=float(np.std(rewards)),
            mean_episode_length=float(np.mean(lengths)),
            mean_episode_seconds=float(np.mean(seconds)),
            completion_rate=float(np.mean(completed)),
            crash_rate=float(np.mean(crashed)),
            truncation_rate=float(np.mean(truncated)),
            mean_laps_completed=float(np.mean(laps)),
            mean_checkpoints=float(np.mean(checkpoints)),
            checkpoint_completion_rate=float(np.mean(fractions)),
            mean_speed=float(np.mean(speeds)),
            max_speed=float(max(e.max_speed for e in episodes)),
            lap_times=lap_times,
            mean_lap_time=mean_lap,
            median_lap_time=median_lap,
            best_lap_time=best_lap,
            std_lap_time=std_lap,
            details=list(episodes),
        )

    # ------------------------------------------------------------------
    def score(self) -> Tuple[float, float, float, float, float]:
        """Lexicographic model-selection key (higher is better).

        Primary: completion rate.  Ties break on mean reward, lower crash
        rate, checkpoint completion, then faster completed laps.
        """
        if self.mean_lap_time is not None:
            lap_component = -float(self.mean_lap_time)
        else:
            lap_component = float("-inf")
        return (
            float(self.completion_rate),
            float(self.mean_reward),
            float(-self.crash_rate),
            float(self.checkpoint_completion_rate),
            lap_component,
        )

    def summary_dict(self) -> Dict[str, Any]:
        """JSON-serialisable aggregate metrics (without per-episode details)."""
        return {
            "track": self.track,
            "episodes": self.episodes,
            "seed": self.seed,
            "deterministic": self.deterministic,
            "completion_rate": self.completion_rate,
            "crash_rate": self.crash_rate,
            "truncation_rate": self.truncation_rate,
            "mean_reward": self.mean_reward,
            "std_reward": self.std_reward,
            "mean_episode_length": self.mean_episode_length,
            "mean_episode_seconds": self.mean_episode_seconds,
            "mean_laps_completed": self.mean_laps_completed,
            "mean_checkpoints": self.mean_checkpoints,
            "checkpoint_completion_rate": self.checkpoint_completion_rate,
            "mean_speed": self.mean_speed,
            "max_speed": self.max_speed,
            "lap_count": len(self.lap_times),
            "lap_times": list(self.lap_times),
            "mean_lap_time": self.mean_lap_time,
            "median_lap_time": self.median_lap_time,
            "best_lap_time": self.best_lap_time,
            "std_lap_time": self.std_lap_time,
        }

    def to_dict(self, include_details: bool = True) -> Dict[str, Any]:
        data = self.summary_dict()
        if include_details:
            data["episodes_detail"] = [e.as_dict() for e in self.details]
        return data


# ---------------------------------------------------------------------------
# Evaluation drivers
# ---------------------------------------------------------------------------
def evaluate_agent(
    model: Any,
    env: Any,
    *,
    episodes: int = 5,
    seed: int = 42,
    deterministic: bool = True,
    track: Optional[str] = None,
) -> EvaluationReport:
    """Evaluate ``model`` on an already-created environment ``env``."""
    episodes = int(episodes)
    if episodes < 1:
        raise ValueError("episodes must be >= 1")
    if int(seed) < 0:
        raise ValueError("seed must be a non-negative integer")
    track_name = track or getattr(env, "track_key", None) or "unknown"
    results: List[EpisodeMetrics] = []
    for i in range(episodes):
        results.append(
            collect_episode(
                model,
                env,
                seed=int(seed) + i,
                episode_index=i,
                deterministic=deterministic,
            )
        )
    return EvaluationReport.from_episodes(
        str(track_name), results, seed=int(seed), deterministic=deterministic
    )


def evaluate_on_tracks(
    model: Any,
    tracks: Iterable[str],
    *,
    episodes: int = 5,
    seed: int = 42,
    deterministic: bool = True,
    max_episode_steps: int = 1800,
    max_episode_seconds: float = 30.0,
    randomize_spawn: bool = False,
) -> Dict[str, EvaluationReport]:
    """Evaluate ``model`` on each track using a fresh headless environment."""
    reports: Dict[str, EvaluationReport] = {}
    for name in tracks:
        key = resolve_track_key(name) if isinstance(name, str) else name.key
        env = make_headless_env(
            key,
            randomize_spawn=randomize_spawn,
            max_episode_steps=max_episode_steps,
            max_episode_seconds=max_episode_seconds,
        )
        try:
            validate_model_for_env(model, env)
            reports[key] = evaluate_agent(
                model,
                env,
                episodes=episodes,
                seed=seed,
                deterministic=deterministic,
                track=key,
            )
        finally:
            env.close()
    return reports


def summarize_track_reports(reports: Mapping[str, EvaluationReport]) -> Dict[str, Any]:
    """Equal-weight aggregate across track reports (used for ``--all-tracks``)."""
    if not reports:
        raise ValueError("no reports to summarise")
    values = list(reports.values())
    pooled_laps = [float(t) for r in values for t in r.lap_times]
    if pooled_laps:
        mean_lap: Optional[float] = float(np.mean(pooled_laps))
        median_lap: Optional[float] = float(np.median(pooled_laps))
        best_lap: Optional[float] = float(min(pooled_laps))
        std_lap: Optional[float] = float(np.std(pooled_laps)) if len(pooled_laps) > 1 else None
    else:
        mean_lap = median_lap = best_lap = std_lap = None
    return {
        "tracks": len(values),
        "episodes": int(sum(r.episodes for r in values)),
        "completion_rate": float(np.mean([r.completion_rate for r in values])),
        "crash_rate": float(np.mean([r.crash_rate for r in values])),
        "truncation_rate": float(np.mean([r.truncation_rate for r in values])),
        "mean_reward": float(np.mean([r.mean_reward for r in values])),
        "mean_episode_length": float(np.mean([r.mean_episode_length for r in values])),
        "mean_episode_seconds": float(np.mean([r.mean_episode_seconds for r in values])),
        "mean_laps_completed": float(np.mean([r.mean_laps_completed for r in values])),
        "mean_checkpoints": float(np.mean([r.mean_checkpoints for r in values])),
        "checkpoint_completion_rate": float(
            np.mean([r.checkpoint_completion_rate for r in values])
        ),
        "mean_speed": float(np.mean([r.mean_speed for r in values])),
        "lap_count": len(pooled_laps),
        "lap_times": pooled_laps,
        "mean_lap_time": mean_lap,
        "median_lap_time": median_lap,
        "best_lap_time": best_lap,
        "std_lap_time": std_lap,
    }


# ---------------------------------------------------------------------------
# Formatting / persistence helpers
# ---------------------------------------------------------------------------
def _fmt_pct(value: float) -> str:
    return f"{100.0 * value:5.1f}%"


def _fmt_lap(value: Optional[float]) -> str:
    return f"{value:7.3f}s" if value is not None else "      -"


def format_report_table(
    reports: Mapping[str, EvaluationReport],
    *,
    title: Optional[str] = None,
    include_overall: Optional[bool] = None,
) -> str:
    """Human-readable fixed-width table for console output and logs."""
    if include_overall is None:
        include_overall = len(reports) > 1
    rows: List[Tuple[str, ...]] = []
    headers = (
        "Track",
        "Eps",
        "Complete",
        "Crash",
        "Trunc",
        "MeanReward",
        "Checkpoints",
        "LapFrac",
        "MeanLap",
        "BestLap",
    )
    for key, report in reports.items():
        display = get_track(key).display_name
        total = max((e.checkpoints_total for e in report.details), default=0)
        cp = f"{report.mean_checkpoints:5.2f}/{total:<2d}" if total else f"{report.mean_checkpoints:5.2f}"
        rows.append(
            (
                f"{display} ({key})",
                str(report.episodes),
                _fmt_pct(report.completion_rate),
                _fmt_pct(report.crash_rate),
                _fmt_pct(report.truncation_rate),
                f"{report.mean_reward:+9.2f}",
                cp,
                _fmt_pct(report.checkpoint_completion_rate),
                _fmt_lap(report.mean_lap_time),
                _fmt_lap(report.best_lap_time),
            )
        )
    overall = summarize_track_reports(reports)
    overall_cp = f"{overall['mean_checkpoints']:5.2f}" if overall["tracks"] else ""
    overall_row = (
        "OVERALL",
        str(overall["episodes"]),
        _fmt_pct(overall["completion_rate"]),
        _fmt_pct(overall["crash_rate"]),
        _fmt_pct(overall["truncation_rate"]),
        f"{overall['mean_reward']:+9.2f}",
        overall_cp,
        _fmt_pct(overall["checkpoint_completion_rate"]),
        _fmt_lap(overall["mean_lap_time"]),
        _fmt_lap(overall["best_lap_time"]),
    )

    widths = [len(h) for h in headers]
    body = list(rows)
    if include_overall:
        body.append(overall_row)
    for row in body:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt_row(row: Sequence[str]) -> str:
        cells = []
        for i, cell in enumerate(row):
            if i == 0:
                cells.append(cell.ljust(widths[i]))
            else:
                cells.append(cell.rjust(widths[i]))
        return "  ".join(cells)

    sep = "  ".join("-" * w for w in widths)
    lines: List[str] = []
    if title:
        lines.append(title)
    lines.append(fmt_row(headers))
    lines.append(sep)
    for row in rows:
        lines.append(fmt_row(row))
    if include_overall:
        lines.append(sep)
        lines.append(fmt_row(overall_row))
    return "\n".join(lines)


def write_json(path: Path | str, payload: Any) -> Path:
    """Write ``payload`` as pretty-printed JSON, creating parent folders."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
    return target
