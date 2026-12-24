# APEX RL - 2D Top-Down Racing Simulator & Gymnasium Environment

A modular, polished top-down racing simulator written in Python with Pygame, built
for both **manual play** and **reinforcement learning**.  The playable game and the
RL environment drive the exact same deterministic `RaceSimulation` core, so physics,
sensors, checkpoints and rewards never diverge between modes.

## Features

- **Three handcrafted circuits** with validated geometry, classic/neon visual themes
  and pre-rendered, supersampled world textures.
- **Playable game**: animated main menu, track selection with map previews, settings
  screen, pause menu, HUD (lap timer, best lap, speed, minimap, progress pips, toasts),
  three camera modes with zoom, crash penalty + respawn.
- **Autonomous simulation mode**: a deterministic pure-pursuit demo driver that laps
  every track cleanly (no crashes).
- **Debug overlays** (hotkeys or settings): sensor rays, checkpoints, racing line,
  boundaries, minimap, live debug panel with the observation vector and reward terms.
- **Gymnasium environment** (`RacingEnv`): discrete (7 actions) or continuous
  (steer, throttle) control, 13-feature normalised observation vector, configurable
  reward shaping, ordered checkpoint/lap logic with anti-exploit detection, seeded
  reproducible spawns, optional `human` / `rgb_array` rendering.
- **Deterministic, rendering-free core**: fixed-timestep physics, sensors and track
  geometry use only NumPy; headless stepping runs at several thousand steps/second.

## Installation

Python 3.10+ is recommended (developed and tested on Python 3.14, Windows).

```powershell
python -m pip install -r requirements.txt
python -m pip install pytest        # only needed to run the test-suite
```

## Quick Start

Run everything from the project root.

```powershell
python main.py                              # open the main menu
python main.py --track neon --mode manual   # drive directly (ESC = pause)
python main.py --mode simulation            # watch the autonomous demo driver
python main.py --list-tracks                # print the track catalogue
python main.py --headless-demo --track green_valley --laps 2
python main.py --benchmark --steps 20000
python main.py --screenshot shot.png --track neon --rays --debug
python main.py --help
```

`main.py` is a thin launcher for `rl_racing.main.main()`.

## Controls

| Key | Action |
| --- | --- |
| `W` / `Up` | Accelerate |
| `S` / `Down` | Brake, then reverse when stopped |
| `A` / `Left`, `D` / `Right` | Steer |
| `R` | Restart the current lap from the start line |
| `P` / `Esc` | Pause (settings, restart, main menu, quit) |
| `Tab` | Cycle camera: follow -> overview -> fixed |
| `+` / `-` or mouse wheel | Camera zoom (0.7x - 1.45x) |
| `F1` | Debug panel (raw observation, reward terms, FPS) |
| `F2` | Sensor rays |
| `F3` | Checkpoint gates |
| `F4` | Racing line (centerline) |
| `F5` | Track boundaries |
| `F6` | Minimap |
| `H` | Control hints |

In manual and simulation sessions a crash adds **+2.0 s** to the lap timer and
respawns the car at the last passed checkpoint after a short delay.  A lap counts
only when every checkpoint is crossed in order; re-crossing an old checkpoint is
flagged and penalised.

Menus support both keyboard (`Up/Down/Left/Right`, `Enter`, `Esc`) and mouse.

## Tracks

| Key | Name | Difficulty | Length | Width | Checkpoints | Character |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `green_valley` | Green Valley | Easy | 3472 | 160 | 8 | Wide parkland circuit, long straights, large forgiving corners |
| `silverstone_technical` | Silverstone Technical | Medium | 3442 | 108 | 10 | Flowing technical circuit with alternating left/right esses |
| `neon_challenge` | Neon Challenge | Hard | 4731 | 80 | 12 | Narrow night circuit: fast sweepers, hairpin, chicane |

Aliases such as `easy`, `medium`, `hard`, `neon`, `silverstone` and `green valley`
are accepted anywhere a track key is expected.

## Reinforcement Learning API

```python
import numpy as np
from rl_racing.environment import RacingEnv

env = RacingEnv("green_valley", action_mode="continuous", render_mode=None)
obs, info = env.reset(seed=42)
for _ in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()
env.close()
```

### Constructor

```python
RacingEnv(
    track="green_valley",          # key/alias or BaseTrack instance
    action_mode="discrete",        # "discrete" | "continuous"
    render_mode=None,              # None | "human" | "rgb_array"
    *,
    physics_config=None,           # PhysicsConfig
    sensor_config=None,            # SensorConfig
    reward_config=None,            # RewardConfig
    env_config=None,               # EnvConfig
    render_config=None,            # RenderConfig
    camera_config=None,            # CameraConfig
    window_size=(1280, 720),
)
```

`reset(seed=..., options=...)` accepts spawn overrides:
`{"randomize_spawn": False, "arc": 100.0, "lateral": 5.0, "speed": 50.0}` or
`{"randomize_initial_speed": True}`.  Random spawns use Gymnasium's seeded
`np_random` generator, so identical seeds reproduce identical trajectories.

### Action spaces

- **Discrete (7)**: `0` no-op, `1` accelerate, `2` brake, `3` left, `4` right,
  `5` accelerate + left, `6` accelerate + right.
- **Continuous**: `Box(-1, 1, shape=(2,))` = `(steering, throttle)`;
  `-1` = full left / full brake, `+1` = full right / full throttle.

### Observation (13 floats in `[-1, 1]`, `float32`)

| Index | Feature | Description |
| --- | --- | --- |
| 0-6 | `sensor_0..sensor_6` | Ray distances at -150, -90, -42, 0, 42, 90, 150 degrees (0 = wall touching, 1 = clear / beyond range) |
| 7 | `speed` | Forward speed / max speed |
| 8 | `steering` | Current steering angle / max steering angle |
| 9 | `gate_angle` | Signed angle to the next gate / pi |
| 10 | `gate_distance` | Straight-line distance to the next gate / 900 |
| 11 | `lateral_position` | Lateral offset from the centerline / half road width (+ = right) |
| 12 | `curvature_ahead` | Mean signed curvature ahead / reference curvature (+ = right-hand bend) |

`env.feature_names` lists these names and adapts automatically if a custom
`SensorConfig` changes the number of rays.

### Reward

The total reward is the sum of independently reported components (also available
individually in `info`):

| Component | Default | Meaning |
| --- | ---: | --- |
| `progress_reward` | `0.06 * ds` | Signed progress along the centerline per world unit |
| `checkpoint_reward` | `+6.0` | Ordered checkpoint crossing (once per lap) |
| `lap_reward` | `+40.0` | Lap completed with all checkpoints in order |
| `crash_penalty` | `-20.0` | Boundary collision |
| `off_track_penalty` | `-10.0` | Leaving the drivable road |
| `on_track_reward` | `+0.01` | Tiny survival bonus while on track |
| `wrong_way_penalty` | `-0.25` | Driving against the track direction above 30 units/s |
| `idle_penalty` | `-0.15` | Almost stationary for more than 1.5 s |
| `exploit_penalty` | `-1.5` | Re-crossing an already rewarded checkpoint forwards after reversing behind it |

All values live in `RewardConfig`.  Partial out-laps after a randomly spawned
start are not rewarded as laps until the finish line has been crossed once.

### Episode termination

`EnvConfig` controls everything:

```python
EnvConfig(
    max_episode_steps=3600,       # truncation -> truncation_reason "steps"
    max_episode_seconds=90.0,     # truncation -> truncation_reason "time"
    terminate_on_lap=True,        # termination -> termination_reason "lap"
    terminate_on_crash=True,      # termination -> termination_reason "crash"
    randomize_spawn=True,
    random_spawn_lateral_fraction=0.35,
    initial_speed=0.0,
    randomize_initial_speed=False,
    max_initial_speed=120.0,
    physics_steps_per_action=1,
)
```

### Info dictionary

`info` includes every reward component plus `reward`, `position`, `velocity`,
`heading`, `speed` / `current_speed`, `steer_angle`, `action`, `delta_progress`,
`cumulative_progress`, `along_track_speed`, `lateral_position`, `lateral_fraction`,
`checkpoints_passed`, `checkpoints_total`, `next_checkpoint_index`, `lap`,
`laps_completed`, `lap_completed`, `lap_time`, `last_lap_time`, `best_lap_time`,
`episode_time`, `steps`, `gate_passed` (`"checkpoint" | "lap" | None`), `on_track`,
`crashed`, `crash_event`, `exploit_event`, `wrong_way`, `terminated`, `truncated`,
`termination_reason`, `truncation_reason`, `sensor_readings`, `track`,
`action_mode`, and on reset `spawn`.

## Project Structure

```
main.py                          launcher -> rl_racing.main.main()
pytest.ini                       test configuration (tests/)
rl_racing/
  main.py                        CLI (menu/manual/sim, headless demo, benchmark, screenshot)
  config/                        PhysicsConfig, SensorConfig, RewardConfig, EnvConfig,
                                 CameraConfig, RenderConfig, WindowConfig, GameSettings
  utils/                         geometry (splines, resampling, curves) + collision/raycasts
  tracks/                        BaseTrack, validation, 3 circuits, registry with aliases
  sensors/                       SensorSpec helpers, SensorManager (7 normalised rays)
  environment/                   RaceSimulation, RacingEnv, observation, reward,
                                 EpisodeManager (rendering-free core)
  game/                          car state, physics engine, camera, theme helpers,
                                 renderer, HUD, autopilot (DemoDriver), input handler,
                                 menus, RacingApp (Pygame layer)
tests/                           pytest suite (physics, sensors, tracks, rewards,
                                 environment, determinism, game/UI, app, CLI)
```

Dependency direction: `config` / `utils` -> `tracks` / `sensors` -> `environment` ->
`game` (Pygame) .  The core never imports Pygame; `RacingEnv` only imports the
renderer lazily when `render_mode` is set.

## Tests

```powershell
python -m pytest                 # 191 tests, fully headless (SDL dummy driver)
python -m pytest tests/test_environment.py -v
```

The suite covers physics dynamics, ray sensors on synthetic geometry, track
validation/projection/gates, reward shaping including checkpoint-farming exploits
and out-lap handling, the Gymnasium API (`check_env` on every track and action
mode), determinism, renderer/camera/input/menu/app behaviour and every CLI mode.
