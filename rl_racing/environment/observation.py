"""Observation vector construction for the RL environment.

Default observation (13 features, all normalised to [-1, 1]):

    [0..6]  seven ray sensor distances    (0 = boundary touching, 1 = clear/range)
    [7]     forward speed / max_speed
    [8]     steering angle / max_steer_angle
    [9]     signed angle to the next gate (radians / pi)
    [10]    straight-line distance to the next gate / GATE_DISTANCE_SCALE
    [11]    lateral offset from the centerline / half road width
    [12]    curvature ahead / KAPPA_REFERENCE  (+ = right-hand bend)

The layout depends only on the number of configured sensors, so the same
observation shape is produced on every track.  Pixel observations can be
appended later by wrapping the environment without changing this module.
"""
from __future__ import annotations

import math
from typing import List, Sequence

import numpy as np

from rl_racing.tracks.base_track import KAPPA_REFERENCE

OBSERVATION_SCHEMA_VERSION = 1
GATE_DISTANCE_SCALE = 900.0
ANGLE_SCALE = math.pi

GLOBAL_FEATURE_NAMES = (
    "speed",
    "steering",
    "gate_angle",
    "gate_distance",
    "lateral_position",
    "curvature_ahead",
)


def observation_feature_names(n_sensors: int) -> List[str]:
    return [f"sensor_{i}" for i in range(n_sensors)] + list(GLOBAL_FEATURE_NAMES)


def observation_size(n_sensors: int) -> int:
    return int(n_sensors) + len(GLOBAL_FEATURE_NAMES)


def build_observation(
    sensor_values: Sequence[float] | np.ndarray,
    forward_speed: float,
    max_speed: float,
    steering_angle: float,
    max_steer_angle: float,
    gate_relative_angle: float,
    gate_distance: float,
    lateral_offset: float,
    half_width: float,
    curvature_ahead: float,
) -> np.ndarray:
    """Assemble the normalised observation vector (dtype float32)."""
    sensors = np.clip(
        np.nan_to_num(np.asarray(sensor_values, dtype=np.float64), nan=1.0, posinf=1.0, neginf=0.0),
        0.0,
        1.0,
    )
    all_features = np.concatenate(
        [
            sensors,
            np.array(
                [
                    np.clip(forward_speed / max_speed, -1.0, 1.0),
                    np.clip(steering_angle / max_steer_angle, -1.0, 1.0),
                    np.clip(gate_relative_angle / ANGLE_SCALE, -1.0, 1.0),
                    np.clip(gate_distance / GATE_DISTANCE_SCALE, 0.0, 1.0),
                    np.clip(lateral_offset / half_width, -1.0, 1.0),
                    np.clip(curvature_ahead / KAPPA_REFERENCE, -1.0, 1.0),
                ],
                dtype=np.float64,
            ),
        ]
    )
    all_features = np.nan_to_num(all_features, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(all_features, -1.0, 1.0).astype(np.float32)
