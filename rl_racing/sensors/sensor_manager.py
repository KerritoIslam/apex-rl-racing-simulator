"""Sensor manager: casts all configured rays against the track boundaries."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from rl_racing.config.sensor_config import SensorConfig
from rl_racing.sensors.ray_sensor import SensorSpec, ray_directions, sensor_specs
from rl_racing.utils.collision import SegmentSet, raycast_rays


@dataclass
class SensorReading:
    """Result of one sensor sweep. All distances are in world units."""

    values: np.ndarray  # normalised [0, 1], shape (R,)
    distances: np.ndarray  # measured distance clamped to max_range, shape (R,)
    hit_mask: np.ndarray  # bool, shape (R,)
    hit_points: np.ndarray  # world hit points, ``nan`` where no hit, (R, 2)
    angles_rad: np.ndarray  # relative ray angles, (R,)
    directions: np.ndarray  # world unit ray directions, (R, 2)
    max_range: float
    origin: Tuple[float, float]

    @property
    def count(self) -> int:
        return len(self.values)

    def as_dict(self) -> dict:
        return {f"sensor_{i}": float(v) for i, v in enumerate(self.values)}


class SensorManager:
    """Casts the configured rays against a segment set.

    The manager is rendering independent and works on any :class:`SegmentSet`,
    which makes it easy to test with synthetic geometry.
    """

    def __init__(self, segments: SegmentSet, config: Optional[SensorConfig] = None) -> None:
        self.segments = segments
        self.config = config or SensorConfig()
        self.specs: Tuple[SensorSpec, ...] = sensor_specs(self.config)
        self.relative_angles_rad: np.ndarray = np.radians(
            np.asarray(self.config.angles_deg, dtype=float)
        )
        self.max_range: float = float(self.config.max_range)

    @classmethod
    def from_track(cls, track, config: Optional[SensorConfig] = None) -> "SensorManager":
        return cls(track.boundary, config)

    def cast(self, x: float, y: float, heading: float) -> SensorReading:
        """Cast all sensor rays from ``(x, y)`` pointing along ``heading``."""
        n = len(self.config.angles_deg)
        if n == 0:
            empty = np.zeros(0, dtype=float)
            return SensorReading(empty, empty.copy(), np.zeros(0, dtype=bool),
                                 np.zeros((0, 2)), np.zeros(0), np.zeros((0, 2)),
                                 self.max_range, (float(x), float(y)))
        offsets = np.array([math.cos(heading), math.sin(heading)]) * self.config.origin_offset
        origin = np.array([float(x) + offsets[0], float(y) + offsets[1]])
        origins = np.broadcast_to(origin, (n, 2)).copy()
        directions = ray_directions(heading, self.relative_angles_rad)

        distances, hit_mask, hit_points, _ = raycast_rays(
            origins, directions, self.segments, self.max_range
        )
        values = np.where(hit_mask, distances / self.max_range, 1.0)
        values = np.clip(np.nan_to_num(values, nan=1.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        clamped_distances = np.where(hit_mask, np.minimum(distances, self.max_range), self.max_range)
        return SensorReading(
            values=values.astype(np.float64),
            distances=clamped_distances.astype(np.float64),
            hit_mask=hit_mask.astype(bool),
            hit_points=hit_points.astype(np.float64),
            angles_rad=self.relative_angles_rad.copy(),
            directions=directions.astype(np.float64),
            max_range=self.max_range,
            origin=(float(origin[0]), float(origin[1])),
        )
