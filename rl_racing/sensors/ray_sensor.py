"""Ray-casting distance sensors (geometry only, no rendering dependency)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np

from rl_racing.config.sensor_config import SensorConfig


@dataclass(frozen=True)
class SensorSpec:
    name: str
    angle_deg: float
    angle_rad: float


def sensor_specs(config: SensorConfig) -> Tuple[SensorSpec, ...]:
    return tuple(
        SensorSpec(name=name, angle_deg=float(deg), angle_rad=math.radians(float(deg)))
        for name, deg in zip(config.names, config.angles_deg)
    )


def sensor_relative_directions(config: SensorConfig) -> np.ndarray:
    """Unit directions of all rays in the car's local frame, shape (R, 2)."""
    angles = np.radians(np.asarray(config.angles_deg, dtype=float))
    return np.column_stack([np.cos(angles), np.sin(angles)])


def ray_directions(heading: float, relative_angles: Sequence[float] | np.ndarray) -> np.ndarray:
    """World-space unit ray directions for a heading and relative angles."""
    angles = heading + np.asarray(relative_angles, dtype=float)
    return np.column_stack([np.cos(angles), np.sin(angles)])
