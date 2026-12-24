"""Core, rendering-free racing simulation shared by manual play and RL.

:class:`RaceSimulation` owns the car state, physics engine, sensors, track
progress, ordered checkpoint logic, reward calculation and episode limits.
It never imports Pygame: both the playable game and :class:`RacingEnv` drive
this single class, guaranteeing identical physics, collision handling, sensors
and reward for manual and programmatic modes.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from rl_racing.config.game_config import EnvConfig
from rl_racing.config.physics_config import PhysicsConfig
from rl_racing.config.reward_config import RewardConfig
from rl_racing.config.sensor_config import SensorConfig
from rl_racing.environment.episode_manager import EpisodeManager
from rl_racing.environment.observation import build_observation
from rl_racing.environment.reward import (
    RewardBreakdown,
    RewardCalculator,
    StepEvents,
)
from rl_racing.game.car import CarState
from rl_racing.game.physics import PhysicsEngine
from rl_racing.sensors.sensor_manager import SensorManager, SensorReading
from rl_racing.tracks.base_track import BaseTrack
from rl_racing.tracks.registry import get_track
from rl_racing.utils.geometry import clamp, wrap_angle

# A spawn only counts gates that are at least this far ahead, so a random
# spawn just behind a gate does not immediately hand out its reward.
GATE_SPAWN_MARGIN = 20.0
# Moving this far backwards behind the last rewarded gate arms exploit
# detection: crossing that gate forwards again incurs the exploit penalty.
REGRESS_MARGIN = 20.0


def _wrapped_delta(new_arc: float, old_arc: float, length: float) -> float:
    """Shortest signed difference between two wrapped arc positions."""
    return (new_arc - old_arc + length * 0.5) % length - length * 0.5


class RaceSimulation:
    def __init__(
        self,
        track: BaseTrack | str = "green_valley",
        physics_config: Optional[PhysicsConfig] = None,
        sensor_config: Optional[SensorConfig] = None,
        reward_config: Optional[RewardConfig] = None,
        env_config: Optional[EnvConfig] = None,
    ) -> None:
        self.track: BaseTrack = get_track(track) if isinstance(track, str) else track
        self.physics_config = physics_config or PhysicsConfig()
        self.sensor_config = sensor_config or SensorConfig()
        self.reward_config = reward_config or RewardConfig()
        self.env_config = env_config or EnvConfig()

        self.physics = PhysicsEngine(self.physics_config)
        self.sensors = SensorManager.from_track(self.track, self.sensor_config)
        self.reward_calculator = RewardCalculator(self.reward_config)
        self.episode = EpisodeManager(self.env_config, self.physics.dt)

        # Runtime state (initialised by reset()).
        self.car: CarState = CarState()
        self.progress = None
        self.sensor_reading: Optional[SensorReading] = None
        self.observation: np.ndarray = np.zeros(0, dtype=np.float32)
        self.segment_idx: int = 0
        self.last_arc: float = 0.0
        self.s_unwrapped: float = 0.0
        self.lap_base: float = 0.0
        self.gate_pointer: int = 0
        self.checkpoints_this_lap: int = 0
        self.lap_count: int = 0
        self.lap_times: List[float] = []
        self.lap_time: float = 0.0
        self.episode_time: float = 0.0
        self.idle_time: float = 0.0
        self.distance_traveled: float = 0.0
        self.exploit_count: int = 0
        self._last_passed_target: Optional[float] = None
        self._regressed: bool = False
        self.last_action: Tuple[float, float] = (0.0, 0.0)
        self.last_reward: RewardBreakdown = RewardBreakdown.zero()
        self.last_info: Dict = {}
        self.done: bool = False

        self.reset(arc=0.0, lateral=0.0, speed=0.0)

    # ------------------------------------------------------------------
    # Properties / helpers
    # ------------------------------------------------------------------
    @property
    def checkpoint_total(self) -> int:
        return len(self.track.checkpoint_arcs)

    @property
    def observation_size(self) -> int:
        return int(len(self.sensor_config.angles_deg)) + 6

    @property
    def crashed(self) -> bool:
        return self.car.crashed

    def _safe_lateral_limit(self) -> float:
        return max(
            0.0,
            self.track.half_width - self.physics_config.collision_margin - 2.0,
        )

    def next_gate_index(self) -> int:
        """Index into ``track.gates`` of the next gate (M == finish)."""
        return int(self.gate_pointer)

    def _next_gate_target(self) -> float:
        m = self.checkpoint_total
        if self.gate_pointer < m:
            return self.lap_base + float(self.track.checkpoint_arcs[self.gate_pointer])
        return self.lap_base + self.track.length

    def _cast_sensors(self) -> SensorReading:
        self.sensor_reading = self.sensors.cast(self.car.x, self.car.y, self.car.heading)
        return self.sensor_reading

    def _build_observation(self) -> np.ndarray:
        car = self.car
        track = self.track
        gate = track.gates[self.gate_pointer]
        dx = float(gate.position[0]) - car.x
        dy = float(gate.position[1]) - car.y
        gate_distance = math.hypot(dx, dy)
        gate_angle = wrap_angle(math.atan2(dy, dx) - car.heading)
        curvature_ahead = track.curvature_ahead_at_arc(self.progress.arc)
        sensor_values = (
            self.sensor_reading.values
            if self.sensor_reading is not None
            else np.ones(len(self.sensor_config.angles_deg))
        )
        return build_observation(
            sensor_values=sensor_values,
            forward_speed=car.forward_speed(),
            max_speed=self.physics_config.max_speed,
            steering_angle=car.steer,
            max_steer_angle=self.physics_config.max_steer_angle,
            gate_relative_angle=gate_angle,
            gate_distance=gate_distance,
            lateral_offset=self.progress.lateral,
            half_width=track.half_width,
            curvature_ahead=curvature_ahead,
        )

    # ------------------------------------------------------------------
    # Episode lifecycle
    # ------------------------------------------------------------------
    def reset(
        self,
        arc: float = 0.0,
        lateral: float = 0.0,
        speed: float = 0.0,
    ) -> Tuple[np.ndarray, Dict]:
        """Reset the whole episode. Returns ``(observation, info)``."""
        track = self.track
        arc = float(arc) % track.length
        lateral = clamp(float(lateral), -self._safe_lateral_limit(), self._safe_lateral_limit())
        speed = clamp(
            float(speed), -self.physics_config.max_reverse_speed, self.physics_config.max_speed
        )

        x, y, heading = track.drift_at_arc(arc, lateral)
        self.car = self.physics.initial_state(x, y, heading, speed)

        self.progress = track.progress(x, y)
        self.segment_idx = self.progress.segment_index
        self.last_arc = self.progress.arc
        self.s_unwrapped = self.progress.arc
        self.lap_base = 0.0
        self.gate_pointer = track.first_gate_after(self.progress.arc + GATE_SPAWN_MARGIN)
        self.checkpoints_this_lap = 0
        self.lap_count = 0
        self.lap_times = []
        self.lap_time = 0.0
        self.episode_time = 0.0
        self.idle_time = 0.0
        self.distance_traveled = 0.0
        self.exploit_count = 0
        self._last_passed_target = None
        self._regressed = False
        self.last_action = (0.0, 0.0)
        self.last_reward = RewardBreakdown.zero()
        self.done = False

        self.episode.reset()
        self._cast_sensors()
        self.observation = self._build_observation()
        self.last_info = self._assemble_info(
            self.last_reward,
            delta_progress=0.0,
            gate_passed=None,
            lap_completed=False,
            crash_now=False,
            exploit=False,
            terminated=False,
            truncated=False,
            termination_reason=None,
            truncation_reason=None,
            reset=True,
        )
        return self.observation.copy(), self.last_info

    def respawn_at_last_gate(self) -> np.ndarray:
        """Manual-mode helper: put the car back on the last passed gate.

        Lap counters, checkpoints and timers are preserved; the car is placed
        stationary on the centerline facing forward.
        """
        track = self.track
        if self._last_passed_target is not None:
            target = self._last_passed_target
        else:
            target = self.lap_base
        arc = target % track.length
        # Never respawn on top of the next gate.
        next_target = self._next_gate_target()
        if next_target - (self.lap_base + arc) < 5.0:
            arc = max(0.0, next_target - self.lap_base - GATE_SPAWN_MARGIN) % track.length

        x, y, heading = track.drift_at_arc(arc, 0.0)
        self.car = self.physics.initial_state(x, y, heading, 0.0)
        self.progress = track.progress(x, y)
        self.segment_idx = self.progress.segment_index
        self.last_arc = self.progress.arc
        self.s_unwrapped = self.lap_base + self.progress.arc
        self._regressed = False
        self.idle_time = 0.0
        self.last_action = (0.0, 0.0)
        self._cast_sensors()
        self.observation = self._build_observation()
        return self.observation.copy()

    # ------------------------------------------------------------------
    # Stepping
    # ------------------------------------------------------------------
    def step(self, steer: float, throttle: float) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Advance the simulation by one action (``physics_steps_per_action`` physics steps).

        Args:
            steer: continuous steering in [-1, 1] (-1 left, +1 right).
            throttle: continuous throttle in [-1, 1] (+1 accelerate, -1 brake/reverse).
        """
        steer = clamp(float(steer), -1.0, 1.0)
        throttle = clamp(float(throttle), -1.0, 1.0)
        self.last_action = (steer, throttle)

        track = self.track
        cfg = self.env_config
        phys = self.physics_config
        dt = self.physics.dt
        n_sub = max(1, int(cfg.physics_steps_per_action))
        m = self.checkpoint_total

        prev_s = self.s_unwrapped
        crash_now = False
        excursion = 0.0
        executed = 0

        for _ in range(n_sub):
            self.episode_time += dt
            self.lap_time += dt
            executed += 1
            if self.car.crashed:
                break

            saved = self.car.copy()
            self.physics.step(self.car, steer, throttle)
            progress = track.progress(
                self.car.x, self.car.y, hint_index=self.segment_idx, window=32
            )
            limit = track.half_width - phys.collision_margin

            if progress.distance > limit:
                # Boundary collision: reject the movement so the car never
                # drives through the track edge, and stop it dead.
                self.car.x = saved.x
                self.car.y = saved.y
                self.car.heading = saved.heading
                self.car.steer = saved.steer
                self.car.vx = 0.0
                self.car.vy = 0.0
                self.car.crashed = True
                crash_now = True
                excursion = max(0.0, progress.distance - limit)
                break

            # Accept the movement and update progress tracking.
            moved = math.hypot(self.car.x - saved.x, self.car.y - saved.y)
            self.distance_traveled += moved
            ds = _wrapped_delta(progress.arc, self.last_arc, track.length)
            self.s_unwrapped += ds
            self.last_arc = progress.arc
            self.segment_idx = progress.segment_index
            self.progress = progress

            if self.car.speed() < self.reward_config.idle_speed_threshold:
                self.idle_time += dt
            else:
                self.idle_time = 0.0

        delta_progress = self.s_unwrapped - prev_s

        # ---- Gate logic --------------------------------------------------
        gate_passed: Optional[str] = None
        lap_completed = False
        exploit = False

        if not self.car.crashed:
            # 1) Exploit detection against the previously rewarded gate.
            if self._last_passed_target is not None:
                if self.s_unwrapped < self._last_passed_target - REGRESS_MARGIN:
                    self._regressed = True
                if (
                    self._regressed
                    and prev_s < self._last_passed_target <= self.s_unwrapped
                ):
                    exploit = True
                    self.exploit_count += 1
                    self._regressed = False

            # 2) Ordered gate crossing for the next expected gate only.
            target = self._next_gate_target()
            if prev_s < target <= self.s_unwrapped:
                self._regressed = False
                self._last_passed_target = target
                if self.gate_pointer < m:
                    self.gate_pointer += 1
                    self.checkpoints_this_lap += 1
                    gate_passed = "checkpoint"
                else:
                    # Finish line crossed. A lap only counts when every
                    # checkpoint was passed in order (partial out-laps from
                    # randomised spawns are not rewarded).
                    self.lap_base += track.length
                    if self.checkpoints_this_lap >= m:
                        gate_passed = "lap"
                        lap_completed = True
                        self.lap_times.append(self.lap_time)
                        self.lap_count += 1
                    self.lap_time = 0.0
                    self.gate_pointer = 0
                    self.checkpoints_this_lap = 0

        # ---- Sensors / observation --------------------------------------
        self._cast_sensors()
        self.observation = self._build_observation()

        tangent_angle = self.progress.tangent_angle
        along = (
            self.car.vx * math.cos(tangent_angle)
            + self.car.vy * math.sin(tangent_angle)
        )

        events = StepEvents(
            delta_progress=delta_progress,
            gate_passed=gate_passed,
            crashed=crash_now,
            excursion=excursion,
            on_track=not self.car.crashed,
            speed=self.car.speed(),
            wrong_way_along=along,
            idle_time=self.idle_time,
            exploit=exploit,
        )
        breakdown = self.reward_calculator.compute(events, half_width=track.half_width)
        reward = float(breakdown.total)
        self.last_reward = breakdown

        # ---- Termination / truncation -----------------------------------
        terminated = False
        termination_reason: Optional[str] = None
        if crash_now and cfg.terminate_on_crash:
            terminated = True
            termination_reason = "crash"
        elif lap_completed and cfg.terminate_on_lap:
            terminated = True
            termination_reason = "lap"

        self.episode.register_action(max(1, executed))
        truncation_reason = None
        truncated = False
        if not terminated:
            truncation_reason = self.episode.truncation_reason()
            truncated = truncation_reason is not None
        self.done = bool(terminated or truncated)

        info = self._assemble_info(
            breakdown,
            delta_progress=delta_progress,
            gate_passed=gate_passed,
            lap_completed=lap_completed,
            crash_now=crash_now,
            exploit=exploit,
            terminated=terminated,
            truncated=truncated,
            termination_reason=termination_reason,
            truncation_reason=truncation_reason,
            reset=False,
            along_track_speed=along,
            excursion=excursion,
        )
        return self.observation.copy(), reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Info assembly
    # ------------------------------------------------------------------
    def _assemble_info(
        self,
        breakdown: RewardBreakdown,
        *,
        delta_progress: float,
        gate_passed: Optional[str],
        lap_completed: bool,
        crash_now: bool,
        exploit: bool,
        terminated: bool,
        truncated: bool,
        termination_reason: Optional[str],
        truncation_reason: Optional[str],
        reset: bool = False,
        along_track_speed: Optional[float] = None,
        excursion: float = 0.0,
    ) -> Dict:
        car = self.car
        track = self.track
        if along_track_speed is None:
            ta = self.progress.tangent_angle
            along_track_speed = car.vx * math.cos(ta) + car.vy * math.sin(ta)
        current_speed = float(car.forward_speed())
        speed = float(car.speed())
        reported_checkpoints = (
            int(self.checkpoint_total) if lap_completed else int(self.checkpoints_this_lap)
        )
        info: Dict = dict(breakdown.as_dict())
        info.update(
            {
                "progress_reward": float(breakdown.progress_reward),
                "checkpoint_reward": float(breakdown.checkpoint_reward),
                "lap_reward": float(breakdown.lap_reward),
                "crash_penalty": float(breakdown.crash_penalty),
                "off_track_penalty": float(breakdown.off_track_penalty),
                "on_track_reward": float(breakdown.on_track_reward),
                "wrong_way_penalty": float(breakdown.wrong_way_penalty),
                "idle_penalty": float(breakdown.idle_penalty),
                "exploit_penalty": float(breakdown.exploit_penalty),
                "reward": float(breakdown.total),
                "current_speed": current_speed,
                "speed": speed,
                "velocity": (float(car.vx), float(car.vy)),
                "position": (float(car.x), float(car.y)),
                "heading": float(car.heading),
                "steer_angle": float(car.steer),
                "steering": float(car.steer / self.physics_config.max_steer_angle),
                "action": (float(self.last_action[0]), float(self.last_action[1])),
                "delta_progress": float(delta_progress),
                "cumulative_progress": float(self.s_unwrapped),
                "along_track_speed": float(along_track_speed),
                "distance_traveled": float(self.distance_traveled),
                "checkpoints_passed": reported_checkpoints,
                "checkpoints_total": int(self.checkpoint_total),
                "next_checkpoint_index": int(self.gate_pointer),
                "lateral_position": float(self.progress.lateral),
                "lateral_fraction": float(
                    clamp(self.progress.lateral / track.half_width, -1.0, 1.0)
                ),
                "lap": int(self.lap_count + 1),
                "laps_completed": int(self.lap_count),
                "lap_completed": bool(lap_completed),
                "lap_time": float(self.lap_time),
                "last_lap_time": float(self.lap_times[-1]) if self.lap_times else None,
                "best_lap_time": float(min(self.lap_times)) if self.lap_times else None,
                "episode_time": float(self.episode_time),
                "steps": int(self.episode.actions),
                "gate_passed": gate_passed,
                "on_track": bool(not self.car.crashed),
                "crashed": bool(self.car.crashed),
                "crash_event": bool(crash_now),
                "crash_excursion": float(excursion),
                "exploit_event": bool(exploit),
                "exploit_events": int(self.exploit_count),
                "wrong_way": bool(along_track_speed < -abs(self.reward_config.wrong_way_min_speed)),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "termination_reason": termination_reason,
                "truncation_reason": truncation_reason,
                "sensor_readings": np.asarray(
                    self.sensor_reading.values if self.sensor_reading is not None else [],
                    dtype=np.float64,
                ).copy(),
                "reset": bool(reset),
            }
        )
        return info

