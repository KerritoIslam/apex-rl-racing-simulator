"""Episode management: spawning, step/time accounting and truncation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from rl_racing.config.game_config import EnvConfig
from rl_racing.utils.geometry import clamp


@dataclass(frozen=True)
class SpawnSpec:
    arc: float = 0.0  # centerline arc position (world units)
    lateral: float = 0.0  # signed lateral offset from centerline
    speed: float = 0.0  # initial forward speed


class EpisodeManager:
    """Tracks episode limits independently from simulation physics."""

    def __init__(self, config: EnvConfig, physics_dt: float) -> None:
        self.config = config
        self.physics_dt = float(physics_dt)
        self.actions = 0
        self.physics_steps = 0
        self.elapsed = 0.0

    def reset(self) -> None:
        self.actions = 0
        self.physics_steps = 0
        self.elapsed = 0.0

    def register_action(self, physics_steps: int) -> None:
        self.actions += 1
        self.physics_steps += int(physics_steps)
        self.elapsed = self.physics_steps * self.physics_dt

    def truncation_reason(self) -> Optional[str]:
        if self.actions >= self.config.max_episode_steps:
            return "steps"
        if self.elapsed >= self.config.max_episode_seconds - 1e-9:
            return "time"
        return None

    def choose_spawn(self, track, rng, options: Optional[dict] = None,
                     lateral_limit: Optional[float] = None) -> SpawnSpec:
        """Choose a deterministic spawn using a numpy Generator.

        ``options`` can override: ``randomize_spawn``, ``arc``, ``lateral``,
        ``speed``, ``randomize_initial_speed``.
        """
        cfg = self.config
        opts = options or {}
        randomize = bool(opts.get("randomize_spawn", cfg.randomize_spawn))
        length = track.length
        if lateral_limit is None:
            lateral_limit = max(0.0, track.half_width - 12.0)
        if randomize:
            arc = float(rng.uniform(0.0, length))
            lateral = float(rng.uniform(-1.0, 1.0)) * lateral_limit * cfg.random_spawn_lateral_fraction
        else:
            arc = float(opts.get("arc", 0.0))
            lateral = float(opts.get("lateral", 0.0))
        lateral = clamp(lateral, -lateral_limit, lateral_limit)
        randomize_speed = bool(opts.get("randomize_initial_speed", cfg.randomize_initial_speed))
        if randomize_speed:
            speed = float(rng.uniform(0.0, cfg.max_initial_speed))
        else:
            speed = float(opts.get("speed", cfg.initial_speed))
        speed = max(0.0, speed)
        return SpawnSpec(arc=arc % length, lateral=lateral, speed=speed)
