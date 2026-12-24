"""Deterministic pure-pursuit demonstration driver.

The driver only reads the racing line (centerline) and the car state; it is
used by the Simulation Mode / demo mode of the game to show an autonomous lap.
It produces continuous ``(steer, throttle)`` commands identical in format to a
human or RL agent, driving through :class:`RaceSimulation` like any other
controller (so sensors, physics, checkpoints and rewards are fully exercised).
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from rl_racing.config.physics_config import PhysicsConfig
from rl_racing.tracks.base_track import BaseTrack
from rl_racing.utils.geometry import clamp, wrap_angle


class DemoDriver:
    """Follows the centerline with a pure-pursuit steering law and a
    curvature-based speed profile."""

    def __init__(
        self,
        track: BaseTrack,
        physics_config: Optional[PhysicsConfig] = None,
        *,
        cruise_fraction: float = 0.86,
        lateral_accel_fraction: float = 0.74,
        brake_fraction: float = 0.86,
        lookahead_min: float = 52.0,
        lookahead_gain: float = 0.34,
        lookahead_max: float = 165.0,
        horizon: float = 300.0,
        horizon_step: float = 15.0,
    ) -> None:
        self.track = track
        self.physics_config = physics_config or PhysicsConfig()
        self.cruise_fraction = float(cruise_fraction)
        self.lateral_accel_fraction = float(lateral_accel_fraction)
        self.brake_fraction = float(brake_fraction)
        self.lookahead_min = float(lookahead_min)
        self.lookahead_gain = float(lookahead_gain)
        self.lookahead_max = float(lookahead_max)
        self.horizon = float(horizon)
        self.horizon_step = float(horizon_step)
        self._curvature = np.abs(np.asarray(track.curvature_smooth, dtype=float))
        self._length = float(track.length)
        self._n = int(track.n_points)

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Stateless driver; provided for symmetry with stateful controllers."""
        return None

    def _speed_limit(self, arc_now: float) -> float:
        cfg = self.physics_config
        v_allow = self.cruise_fraction * cfg.max_speed
        a_lat = self.lateral_accel_fraction * cfg.max_lateral_acceleration
        brake = self.brake_fraction * cfg.brake_deceleration
        ds = 0.0
        while ds <= self.horizon + 1e-9:
            idx = int(((arc_now + ds) % self._length) / self._length * self._n) % self._n
            kappa = float(self._curvature[idx])
            if kappa > 1e-5:
                v_corner = math.sqrt(a_lat / kappa)
                v_now = math.sqrt(v_corner * v_corner + 2.0 * brake * ds)
                if v_now < v_allow:
                    v_allow = v_now
            ds += self.horizon_step
        return max(20.0, v_allow)

    def target_speed(self, sim) -> float:
        return self._speed_limit(float(sim.progress.arc))

    def act(self, sim) -> Tuple[float, float]:
        cfg = self.physics_config
        car = sim.car
        track = self.track
        v = max(0.0, float(car.forward_speed()))

        # ---- Steering: pure pursuit on the centerline ---------------------
        # The physics lets the chassis slip a little relative to its velocity
        # vector (drifty arcade grip), so the pursuit error is measured from the
        # direction of travel (course) rather than the chassis heading.  At low
        # speed both coincide and the heading is used directly.
        look = clamp(
            self.lookahead_min + self.lookahead_gain * v,
            self.lookahead_min,
            self.lookahead_max,
        )
        tx, ty, _ = track.drift_at_arc(sim.progress.arc + look, 0.0)
        if v > 25.0:
            reference = math.atan2(car.vy, car.vx)
        else:
            reference = car.heading
        alpha = wrap_angle(math.atan2(ty - car.y, tx - car.x) - reference)
        delta = math.atan2(2.0 * cfg.wheelbase * math.sin(alpha), look)
        steer = clamp(delta / cfg.max_steer_angle, -1.0, 1.0)

        # ---- Throttle: track the curvature-limited speed profile ----------
        target = self.target_speed(sim)
        err = target - v
        if err > 0.0:
            if v < 1.0:
                throttle = 1.0
            else:
                throttle = clamp(0.32 + err / 24.0, 0.0, 1.0)
        else:
            throttle = clamp(err / 18.0, -1.0, 0.0)
        return float(steer), float(throttle)
