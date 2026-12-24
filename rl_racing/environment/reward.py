"""Configurable reward shaping for the racing environment.

The primary signal is progress along the track centerline.  Checkpoint and lap
bonuses are only granted for *ordered* gate crossings (each gate once per lap),
so oscillating in front of a gate or reversing over an old gate cannot farm
reward.  Every component is returned separately in the ``info`` dictionary.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Dict, Optional

from rl_racing.config.reward_config import RewardConfig

REWARD_COMPONENTS = (
    "progress_reward",
    "checkpoint_reward",
    "lap_reward",
    "crash_penalty",
    "off_track_penalty",
    "on_track_reward",
    "wrong_way_penalty",
    "idle_penalty",
    "exploit_penalty",
)


@dataclass
class StepEvents:
    """Facts about one environment step used for reward computation."""

    delta_progress: float = 0.0  # signed progress along the centerline (world units)
    gate_passed: Optional[str] = None  # "checkpoint" | "lap" | None
    crashed: bool = False  # crash / left drivable area during this step
    excursion: float = 0.0  # how far past the drivable limit the car went
    on_track: bool = True  # car is still on the drivable track
    speed: float = 0.0  # speed magnitude (world units / s)
    wrong_way_along: float = 0.0  # velocity projected on the track tangent
    idle_time: float = 0.0  # seconds spent (almost) stationary
    exploit: bool = False  # re-crossed a previously rewarded gate forwards


@dataclass
class RewardBreakdown:
    progress_reward: float = 0.0
    checkpoint_reward: float = 0.0
    lap_reward: float = 0.0
    crash_penalty: float = 0.0
    off_track_penalty: float = 0.0
    on_track_reward: float = 0.0
    wrong_way_penalty: float = 0.0
    idle_penalty: float = 0.0
    exploit_penalty: float = 0.0

    @property
    def total(self) -> float:
        return float(
            self.progress_reward
            + self.checkpoint_reward
            + self.lap_reward
            + self.crash_penalty
            + self.off_track_penalty
            + self.on_track_reward
            + self.wrong_way_penalty
            + self.idle_penalty
            + self.exploit_penalty
        )

    def as_dict(self) -> Dict[str, float]:
        out = {name: float(getattr(self, name)) for name in REWARD_COMPONENTS}
        out["reward_total"] = self.total
        return out

    @classmethod
    def zero(cls) -> "RewardBreakdown":
        return cls()


class RewardCalculator:
    """Stateless per-step reward calculator backed by a RewardConfig."""

    def __init__(self, config: Optional[RewardConfig] = None) -> None:
        self.config = config or RewardConfig()

    def compute(self, events: StepEvents, half_width: float = 1.0) -> RewardBreakdown:
        cfg = self.config
        b = RewardBreakdown()

        # Progress is the primary reward and works for both directions.
        b.progress_reward = cfg.progress_scale * events.delta_progress

        # Milestones: only when the simulator reports an ordered crossing.
        if events.gate_passed == "checkpoint":
            b.checkpoint_reward = cfg.checkpoint_reward
        elif events.gate_passed == "lap":
            b.lap_reward = cfg.lap_reward

        # Crash + leaving the drivable surface.
        if events.crashed:
            b.crash_penalty = cfg.crash_penalty
            b.off_track_penalty = cfg.off_track_penalty
        elif events.on_track:
            # Intentionally tiny: staying on track must not dominate the signal.
            b.on_track_reward = cfg.on_track_reward

        # Wrong-way driving (velocity opposed to the track direction).
        if not events.crashed and events.wrong_way_along < -abs(cfg.wrong_way_min_speed):
            b.wrong_way_penalty = cfg.wrong_way_penalty

        # Standing still for too long.
        if (
            not events.crashed
            and events.speed < cfg.idle_speed_threshold
            and events.idle_time > cfg.idle_grace_seconds
        ):
            b.idle_penalty = cfg.idle_penalty

        # Re-crossing an already rewarded gate in the forward direction.
        if events.exploit:
            b.exploit_penalty = cfg.exploit_penalty

        return b
