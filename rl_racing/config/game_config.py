"""Environment, rendering and camera configuration."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class EnvConfig:
    # Episode management.
    max_episode_steps: int = 3600
    max_episode_seconds: float = 90.0
    terminate_on_lap: bool = True
    terminate_on_crash: bool = True

    # Spawning.
    randomize_spawn: bool = True
    random_spawn_lateral_fraction: float = 0.35
    initial_speed: float = 0.0
    randomize_initial_speed: bool = False
    max_initial_speed: float = 120.0

    # Physics sub-stepping per environment action.
    physics_steps_per_action: int = 1


@dataclass
class CameraConfig:
    follow_smoothing: float = 5.5
    zoom_smoothing: float = 3.5
    lookahead: float = 0.18
    max_lookahead: float = 120.0
    default_zoom: float = 0.9
    overview_padding: float = 40.0


@dataclass
class WindowConfig:
    width: int = 1280
    height: int = 720
    min_width: int = 960
    min_height: int = 600
    title: str = "APEX RL - Autonomous Racing Simulator"
    fps: int = 60
    resizable: bool = True


@dataclass
class RenderConfig:
    # Supersampling factor for the pre-rendered static track layer.
    world_texture_scale: int = 2
    car_length: float = 46.0
    car_width: float = 24.0
    max_frame_dt: float = 0.05
    # Visual car scale multiplier (keeps the car readable at any zoom).
    car_visual_scale: float = 1.0
    rays_default: bool = False
    debug_default: bool = False


@dataclass
class GameConfig:
    env: EnvConfig = None  # type: ignore[assignment]
    camera: CameraConfig = None  # type: ignore[assignment]
    window: WindowConfig = None  # type: ignore[assignment]
    render: RenderConfig = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.env = self.env or EnvConfig()
        self.camera = self.camera or CameraConfig()
        self.window = self.window or WindowConfig()
        self.render = self.render or RenderConfig()


@dataclass
class GameSettings:
    """User-adjustable options edited from the settings screen."""

    camera_mode: str = "follow"
    camera_zoom: float = 1.0  # user zoom multiplier (0.7 .. 1.45)
    debug_panel: bool = False
    sensors: bool = False
    checkpoints: bool = True
    centerline: bool = False
    boundaries: bool = False
    minimap: bool = True
    hints: bool = True

    def debug_toggles(self) -> "DebugToggles":
        return DebugToggles(
            sensors=self.sensors,
            checkpoints=self.checkpoints,
            centerline=self.centerline,
            boundaries=self.boundaries,
            debug_panel=self.debug_panel,
            minimap=self.minimap,
        )


CAMERA_MODES: Tuple[str, ...] = ("follow", "overview", "fixed")


@dataclass(frozen=True)
class DebugToggles:
    sensors: bool = False
    checkpoints: bool = True
    centerline: bool = False
    boundaries: bool = False
    debug_panel: bool = False
    minimap: bool = True


DISCRETE_ACTIONS: Tuple[Tuple[float, float], ...] = (
    (0.0, 0.0),    # 0: no operation
    (0.0, 1.0),    # 1: accelerate
    (0.0, -1.0),   # 2: brake
    (-1.0, 0.0),   # 3: turn left
    (1.0, 0.0),    # 4: turn right
    (-1.0, 1.0),   # 5: accelerate + turn left
    (1.0, 1.0),    # 6: accelerate + turn right
)
