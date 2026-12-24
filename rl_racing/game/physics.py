"""Deterministic top-down vehicle physics (kinematic bicycle + lateral grip)."""
from __future__ import annotations

import math

from rl_racing.config.physics_config import PhysicsConfig
from rl_racing.game.car import CarState
from rl_racing.utils.geometry import clamp, move_toward, wrap_angle


class PhysicsEngine:
    """Fixed-timestep deterministic vehicle dynamics.

    * longitudinal: throttle acceleration, braking, reverse, linear drag and
      smooth rolling resistance, hard top speed and separate reverse speed;
    * steering: the steering angle eases toward the target (inertia), yaw rate
      comes from the bicycle model ``omega = v / wheelbase * tan(steer)`` so the
      car cannot rotate while stationary, and yaw is limited by a maximum
      lateral acceleration (grip limit);
    * velocity: world velocity keeps its inertia; lateral slip decays with
      ``lateral_grip`` giving a controllable, slightly drifty feel.

    No rendering, wall-clock time or randomness is involved: identical inputs
    always produce identical outputs.
    """

    def __init__(self, config: PhysicsConfig | None = None) -> None:
        self.config = config or PhysicsConfig()

    @property
    def dt(self) -> float:
        return self.config.dt

    def initial_state(self, x: float, y: float, heading: float, speed: float = 0.0) -> CarState:
        cfg = self.config
        speed = clamp(float(speed), -cfg.max_reverse_speed, cfg.max_speed)
        heading = wrap_angle(float(heading))
        return CarState(
            x=float(x),
            y=float(y),
            heading=heading,
            vx=math.cos(heading) * speed,
            vy=math.sin(heading) * speed,
            steer=0.0,
            crashed=False,
        )

    def step(self, car: CarState, steer_input: float, throttle_input: float) -> CarState:
        """Advance ``car`` by one fixed timestep. Mutates and returns ``car``.

        Args:
            steer_input: -1 (full left) .. 0 (straight) .. +1 (full right).
            throttle_input: -1 (brake / reverse) .. 0 (coast) .. +1 (full throttle).
        """
        cfg = self.config
        dt = cfg.dt
        steer_input = clamp(float(steer_input), -1.0, 1.0)
        throttle_input = clamp(float(throttle_input), -1.0, 1.0)
        if car.crashed:
            return car

        # -- Steering angle easing (no instant direction changes) ----------
        target_steer = steer_input * cfg.max_steer_angle
        increasing = abs(target_steer) > abs(car.steer) and target_steer * car.steer >= 0.0
        rate = cfg.steer_rate if increasing else cfg.steer_return_rate
        car.steer = move_toward(car.steer, target_steer, rate * dt)

        # -- Body-frame velocity at the start of the step -------------------
        cos_h = math.cos(car.heading)
        sin_h = math.sin(car.heading)
        v_long = car.vx * cos_h + car.vy * sin_h
        v_lat = -car.vx * sin_h + car.vy * cos_h

        # -- Longitudinal forces --------------------------------------------
        if throttle_input > 0.0:
            v_long += cfg.engine_acceleration * throttle_input * dt
        elif throttle_input < 0.0:
            if v_long > 0.0:
                # Braking while moving forward; never reverses in same step.
                v_long = max(0.0, v_long + cfg.brake_deceleration * throttle_input * dt)
            else:
                # Reverse drive (after coming to a stop).
                v_long += cfg.reverse_acceleration * throttle_input * dt

        # Aerodynamic drag (linear) and rolling resistance (smooth Coulomb).
        v_long -= cfg.drag_coefficient * v_long * dt
        if abs(v_long) > 1e-9:
            roll_dv = cfg.rolling_resistance * math.tanh(v_long / 6.0) * dt
            new_long = v_long - roll_dv
            if throttle_input == 0.0 and abs(new_long) < cfg.stop_speed_threshold:
                new_long = 0.0
            v_long = new_long
        v_long = clamp(v_long, -cfg.max_reverse_speed, cfg.max_speed)

        # -- Yaw rate from the kinematic bicycle model ----------------------
        omega = 0.0
        if abs(v_long) > 1e-6 and abs(car.steer) > 1e-9:
            omega = (v_long / cfg.wheelbase) * math.tan(car.steer)
            lat_acc = abs(omega * v_long)
            if lat_acc > cfg.max_lateral_acceleration:
                omega *= cfg.max_lateral_acceleration / lat_acc
        if omega != 0.0:
            car.heading = wrap_angle(car.heading + omega * dt)

        # -- Lateral grip: slip velocity decays exponentially ----------------
        v_lat *= math.exp(-cfg.lateral_grip * dt)

        # -- Recompose world velocity in the old body frame -----------------
        # Velocity keeps its world inertia; the new heading only affects the
        # next step's projection, producing a small realistic slip.
        car.vx = v_long * cos_h - v_lat * sin_h
        car.vy = v_long * sin_h + v_lat * cos_h

        # -- Integrate position ---------------------------------------------
        car.x += car.vx * dt
        car.y += car.vy * dt
        return car
