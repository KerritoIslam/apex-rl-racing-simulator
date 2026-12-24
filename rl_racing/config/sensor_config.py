"""Sensor configuration.

Seven ray-casting distance sensors are used by default.  Angles are expressed
in degrees relative to the car's heading.  Negative angles point to the car's
left, positive angles to its right; 0 is straight ahead.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class SensorConfig:
    angles_deg: Tuple[float, ...] = (-150.0, -90.0, -42.0, 0.0, 42.0, 90.0, 150.0)
    names: Tuple[str, ...] = (
        "far_left",
        "left",
        "front_left",
        "front",
        "front_right",
        "right",
        "far_right",
    )
    max_range: float = 240.0
    # Forward offset of the ray origin from the car center (world units).
    origin_offset: float = 0.0

    def __post_init__(self) -> None:
        if len(self.names) != len(self.angles_deg):
            self.names = tuple(f"sensor_{i}" for i in range(len(self.angles_deg)))
        if self.max_range <= 0:
            raise ValueError("SensorConfig.max_range must be positive")
