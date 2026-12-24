"""Physics configuration for the top-down racing car.

All units are world units (1 world unit == 1 pixel at zoom 1.0) and seconds.
The same configuration is used by manual play, programmatic simulation and
Reinforcement Learning stepping, which keeps the simulation deterministic.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass
class PhysicsConfig:
    # Fixed simulation timestep (seconds).  Physics never depends on render FPS.
    dt: float = 1.0 / 60.0

    # Speed limits.
    max_speed: float = 420.0
    max_reverse_speed: float = 120.0

    # Longitudinal dynamics.
    engine_acceleration: float = 290.0
    brake_deceleration: float = 520.0
    reverse_acceleration: float = 170.0
    drag_coefficient: float = 0.35
    rolling_resistance: float = 22.0
    stop_speed_threshold: float = 0.6

    # Steering / yaw dynamics (kinematic bicycle model with grip limit).
    wheelbase: float = 34.0
    max_steer_angle: float = 0.55
    steer_rate: float = 2.6
    steer_return_rate: float = 4.2
    lateral_grip: float = 7.0
    max_lateral_acceleration: float = 640.0

    # Collision / car footprint.
    collision_margin: float = 10.0

    def to_dict(self) -> dict:
        return asdict(self)
