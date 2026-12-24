"""Gymnasium environment for the autonomous racing simulator.

The environment wraps :class:`RaceSimulation` and never imports Pygame unless
rendering is explicitly requested.  With ``render_mode=None`` it is fully
headless: no window, no display initialisation, no keyboard dependency.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rl_racing.config.game_config import (
    DISCRETE_ACTIONS,
    CameraConfig,
    EnvConfig,
    RenderConfig,
)
from rl_racing.config.physics_config import PhysicsConfig
from rl_racing.config.reward_config import RewardConfig
from rl_racing.config.sensor_config import SensorConfig
from rl_racing.environment.observation import observation_feature_names, observation_size
from rl_racing.environment.simulation import RaceSimulation
from rl_racing.tracks.base_track import BaseTrack
from rl_racing.tracks.registry import get_track, resolve_track_key


class RacingEnv(gym.Env):
    """Top-down racing environment compatible with Gymnasium / Stable-Baselines3.

    Args:
        track: track key or alias (``green_valley``, ``silverstone_technical``,
            ``neon_challenge``) or a :class:`BaseTrack` instance.
        action_mode: ``"discrete"`` (``Discrete(6)``-style 7 actions) or
            ``"continuous"`` (``Box(-1, 1, (2,))``, steering and throttle).
        render_mode: ``None`` (headless), ``"human"`` or ``"rgb_array"``.
        physics_config / sensor_config / reward_config / env_config: optional
            configuration objects; defaults are used when omitted.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        track: str | BaseTrack = "green_valley",
        action_mode: str = "discrete",
        render_mode: Optional[str] = None,
        *,
        physics_config: Optional[PhysicsConfig] = None,
        sensor_config: Optional[SensorConfig] = None,
        reward_config: Optional[RewardConfig] = None,
        env_config: Optional[EnvConfig] = None,
        render_config: Optional[RenderConfig] = None,
        camera_config: Optional[CameraConfig] = None,
        window_size: Tuple[int, int] = (1280, 720),
    ) -> None:
        super().__init__()
        if action_mode not in ("discrete", "continuous"):
            raise ValueError("action_mode must be 'discrete' or 'continuous'")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"render_mode must be None or one of {self.metadata['render_modes']}"
            )

        self.track: BaseTrack = get_track(track) if isinstance(track, str) else track
        self.track_key: str = self.track.key
        self.action_mode: str = action_mode
        self.render_mode = render_mode
        self.window_size = (int(window_size[0]), int(window_size[1]))

        self.physics_config = physics_config or PhysicsConfig()
        self.sensor_config = sensor_config or SensorConfig()
        self.reward_config = reward_config or RewardConfig()
        self.env_config = env_config or EnvConfig()
        self.render_config = render_config or RenderConfig()
        self.camera_config = camera_config or CameraConfig()

        self.sim = RaceSimulation(
            track=self.track,
            physics_config=self.physics_config,
            sensor_config=self.sensor_config,
            reward_config=self.reward_config,
            env_config=self.env_config,
        )

        n_sensors = len(self.sensor_config.angles_deg)
        self._feature_names: List[str] = observation_feature_names(n_sensors)
        self.observation_space: spaces.Box = spaces.Box(
            low=-1.0, high=1.0, shape=(observation_size(n_sensors),), dtype=np.float32
        )
        if action_mode == "discrete":
            self.action_space: spaces.Space = spaces.Discrete(len(DISCRETE_ACTIONS))
        else:
            self.action_space = spaces.Box(
                low=-1.0, high=1.0, shape=(2,), dtype=np.float32
            )

        self._view: Any = None

    # ------------------------------------------------------------------
    # Introspection helpers
    # ------------------------------------------------------------------
    @property
    def feature_names(self) -> List[str]:
        return list(self._feature_names)

    @property
    def discrete_action_table(self) -> Tuple[Tuple[float, float], ...]:
        return DISCRETE_ACTIONS

    def translate_action(self, action: Any) -> Tuple[float, float]:
        """Map an action from the configured action space to (steer, throttle)."""
        if self.action_mode == "discrete":
            idx = int(np.asarray(action).reshape(-1)[0])
            if idx < 0 or idx >= len(DISCRETE_ACTIONS):
                raise ValueError(f"Discrete action must be in 0..{len(DISCRETE_ACTIONS) - 1}")
            return DISCRETE_ACTIONS[idx]
        arr = np.asarray(action, dtype=np.float32).reshape(-1)
        if arr.size != 2:
            raise ValueError("Continuous action must contain exactly (steering, throttle)")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Continuous action contains non-finite values")
        steer = float(np.clip(arr[0], -1.0, 1.0))
        throttle = float(np.clip(arr[1], -1.0, 1.0))
        return steer, throttle

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        spawn = self.sim.episode.choose_spawn(
            self.track,
            self.np_random,
            options=options,
            lateral_limit=self.sim._safe_lateral_limit(),
        )
        obs, info = self.sim.reset(arc=spawn.arc, lateral=spawn.lateral, speed=spawn.speed)
        info["track"] = self.track_key
        info["action_mode"] = self.action_mode
        info["spawn"] = {
            "arc": float(spawn.arc),
            "lateral": float(spawn.lateral),
            "speed": float(spawn.speed),
        }
        if self._view is not None:
            self._view.on_reset(self.sim)
            if self.render_mode == "human":
                self.render()
        return obs, info

    def step(
        self, action: Any
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        steer, throttle = self.translate_action(action)
        obs, reward, terminated, truncated, info = self.sim.step(steer, throttle)
        info["track"] = self.track_key
        info["action_mode"] = self.action_mode
        if self.render_mode == "human":
            self.render()
        return obs, float(reward), bool(terminated), bool(truncated), info

    # ------------------------------------------------------------------
    # Rendering (lazy: pygame is never imported for headless use)
    # ------------------------------------------------------------------
    def _ensure_view(self):
        if self._view is None:
            from rl_racing.game.renderer import RacingView

            self._view = RacingView(
                self.track,
                window_size=self.window_size,
                camera_config=self.camera_config,
                render_config=self.render_config,
                human=(self.render_mode == "human"),
            )
            self._view.on_reset(self.sim)
        return self._view

    def render(self):
        if self.render_mode is None:
            return None
        view = self._ensure_view()
        surface = view.render_frame(
            self.sim, dt=self.sim.physics.dt, draw_hud=True, snap_camera=False
        )
        if self.render_mode == "human":
            import pygame

            pygame.display.flip()
            return None
        import pygame

        rgb = pygame.surfarray.array3d(surface)
        return np.transpose(rgb, (1, 0, 2)).astype(np.uint8)

    def close(self) -> None:
        if self._view is not None:
            self._view.close()
            self._view = None
        super().close()
