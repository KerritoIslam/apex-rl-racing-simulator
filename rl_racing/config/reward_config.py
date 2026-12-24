"""Reward configuration.

Every reward component is computed by :class:`RewardCalculator` and exposed
individually in the environment's ``info`` dictionary so that experiments can
tune or reshape the signal without touching simulation code.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RewardConfig:
    # Progress along the centerline (per world unit of forward progress).
    progress_scale: float = 0.06

    # Milestones.
    checkpoint_reward: float = 6.0
    lap_reward: float = 40.0

    # Penalties.
    crash_penalty: float = -20.0
    off_track_penalty: float = -10.0
    on_track_reward: float = 0.01

    wrong_way_penalty: float = -0.25
    wrong_way_min_speed: float = 30.0

    idle_penalty: float = -0.15
    idle_speed_threshold: float = 8.0
    idle_grace_seconds: float = 1.5

    exploit_penalty: float = -1.5
