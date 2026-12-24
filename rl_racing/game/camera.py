"""Smooth camera with follow / overview / fixed modes, zoom and screen mapping."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from rl_racing.config.game_config import CameraConfig
from rl_racing.utils.geometry import clamp


class Camera:
    """World <-> screen transform.

    * ``follow``   : smooth follow with configurable smoothing, look-ahead and zoom
    * ``overview`` : fits the whole circuit into the viewport
    * ``fixed``    : camera frozen at its current position / zoom

    Zoom is scaled by ``viewport_height / 720`` so visual scaling stays
    consistent when the window is resized.
    """

    BASE_HEIGHT = 720.0

    def __init__(self, config: Optional[CameraConfig] = None) -> None:
        self.config = config or CameraConfig()
        self.track = None
        self.center = np.zeros(2, dtype=float)
        self.zoom = float(self.config.default_zoom)
        self.base_zoom = float(self.config.default_zoom)
        self.viewport: Tuple[int, int] = (1280, 720)
        self.mode: str = "follow"
        self._mode_before_overview: str = "follow"
        self.fixed_center = np.zeros(2, dtype=float)
        self.fixed_zoom_base = float(self.config.default_zoom)
        self.user_zoom = 1.0
        self._track_zoom_ratio = 1.0

    # ------------------------------------------------------------------
    def configure(self, track) -> None:
        """Bind a track. ``CameraConfig.default_zoom`` (0.9) maps to the
        track's own ``default_zoom``; other values scale all tracks."""
        self.track = track
        self._track_zoom_ratio = float(getattr(track, "default_zoom", 0.9)) / 0.9
        self.base_zoom = float(self.config.default_zoom) * self._track_zoom_ratio

    def set_config(self, config: CameraConfig) -> None:
        self.config = config
        self.base_zoom = float(config.default_zoom) * self._track_zoom_ratio

    def set_viewport(self, width: int, height: int) -> None:
        self.viewport = (max(1, int(width)), max(1, int(height)))

    def _resolution_scale(self) -> float:
        return self.viewport[1] / self.BASE_HEIGHT

    # ------------------------------------------------------------------
    def _overview_zoom(self) -> float:
        if self.track is None:
            return self.base_zoom
        pad = float(self.config.overview_padding) * self._resolution_scale()
        w, h = self.viewport
        zoom = min((w - 2.0 * pad) / max(1.0, self.track.width),
                   (h - 2.0 * pad) / max(1.0, self.track.height))
        return max(0.05, float(zoom))

    def _targets(self, car_pos: np.ndarray, velocity: np.ndarray) -> Tuple[np.ndarray, float]:
        rs = self._resolution_scale()
        if self.track is None:
            return np.asarray(car_pos, dtype=float), self.base_zoom * rs
        if self.mode == "overview":
            return np.asarray(self.track.center, dtype=float).copy(), self._overview_zoom()
        if self.mode == "fixed":
            return self.fixed_center.copy(), max(0.05, self.fixed_zoom_base * rs)
        # follow
        vel = np.asarray(velocity, dtype=float)
        offset = vel * float(self.config.lookahead)
        mag = float(np.hypot(offset[0], offset[1]))
        max_la = float(self.config.max_lookahead)
        if mag > max_la and mag > 1e-9:
            offset *= max_la / mag
        bias = np.asarray(getattr(self.track, "camera_bias", (0.0, 0.0)), dtype=float)
        center = np.asarray(car_pos, dtype=float) + offset + bias
        zoom = self.base_zoom * rs * self.user_zoom
        return center, max(0.05, zoom)

    def snap(self, car_pos, velocity=(0.0, 0.0)) -> None:
        center, zoom = self._targets(np.asarray(car_pos, dtype=float), np.asarray(velocity, dtype=float))
        self.center = np.asarray(center, dtype=float).copy()
        self.zoom = float(zoom)

    def update(self, car_pos, velocity, dt: float) -> None:
        center_t, zoom_t = self._targets(np.asarray(car_pos, dtype=float), np.asarray(velocity, dtype=float))
        dt = max(0.0, min(float(dt), 0.25))
        cfg = self.config
        smooth = float(cfg.follow_smoothing)
        zoom_smooth = float(cfg.zoom_smoothing)
        a_c = 1.0 - math.exp(-smooth * dt) if smooth > 0 else 1.0
        a_z = 1.0 - math.exp(-zoom_smooth * dt) if zoom_smooth > 0 else 1.0
        self.center += (center_t - self.center) * a_c
        self.zoom += (zoom_t - self.zoom) * a_z

    # ------------------------------------------------------------------
    # Modes
    # ------------------------------------------------------------------
    def set_mode(self, mode: str) -> None:
        if mode not in ("follow", "overview", "fixed"):
            raise ValueError(f"Unknown camera mode {mode!r}")
        if mode == "fixed":
            self.fixed_center = self.center.copy()
            rs = self._resolution_scale()
            self.fixed_zoom_base = self.zoom / max(1e-6, rs)
        if self.mode == "overview" and mode != "overview":
            self._mode_before_overview = mode
        self.mode = mode

    def cycle_mode(self) -> str:
        order = ("follow", "overview", "fixed")
        nxt = order[(order.index(self.mode) + 1) % len(order)]
        self.set_mode(nxt)
        return nxt

    def toggle_overview(self) -> str:
        if self.mode == "overview":
            self.mode = self._mode_before_overview
        else:
            self._mode_before_overview = self.mode
            self.mode = "overview"
        return self.mode

    def add_user_zoom(self, delta: float) -> None:
        self.user_zoom = clamp(self.user_zoom + float(delta), 0.7, 1.45)

    # ------------------------------------------------------------------
    # Coordinate transforms
    # ------------------------------------------------------------------
    def world_to_screen(self, x: float, y: float) -> Tuple[float, float]:
        w, h = self.viewport
        return ((float(x) - self.center[0]) * self.zoom + w * 0.5,
                (float(y) - self.center[1]) * self.zoom + h * 0.5)

    def world_to_screen_array(self, pts: np.ndarray) -> np.ndarray:
        w, h = self.viewport
        arr = np.asarray(pts, dtype=float)
        out = np.empty_like(arr)
        out[:, 0] = (arr[:, 0] - self.center[0]) * self.zoom + w * 0.5
        out[:, 1] = (arr[:, 1] - self.center[1]) * self.zoom + h * 0.5
        return out

    def screen_to_world(self, sx: float, sy: float) -> Tuple[float, float]:
        w, h = self.viewport
        return ((float(sx) - w * 0.5) / self.zoom + self.center[0],
                (float(sy) - h * 0.5) / self.zoom + self.center[1])

    def view_rect_world(self) -> Tuple[float, float, float, float]:
        w, h = self.viewport
        half_w = w * 0.5 / self.zoom
        half_h = h * 0.5 / self.zoom
        return (self.center[0] - half_w, self.center[1] - half_h,
                self.center[0] + half_w, self.center[1] + half_h)
