"""Environment factories for training, evaluation and visual watching.

Training and evaluation are always headless (``render_mode=None``): Pygame is
not imported, no window is opened and the actual ``RacingEnv`` from
``rl_racing`` is used unmodified.  ``watch_agent`` uses the same headless
environment and renders it afterwards with the existing game renderer
(``RacingView``).

Every factory pins the action mode to ``"discrete"`` so the DQN agent sees the
simulator's existing 7-action table and its actual 13-feature observation.
"""
from __future__ import annotations

from typing import Optional

from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecMonitor

from rl_racing.config.game_config import DISCRETE_ACTIONS, EnvConfig
from rl_racing.environment.racing_env import RacingEnv
from rl_racing.tracks.registry import resolve_track_key

ACTION_MODE = "discrete"
NUM_ACTIONS = len(DISCRETE_ACTIONS)


def _track_key(track) -> str:
    return resolve_track_key(track) if isinstance(track, str) else track.key


def make_env_config(
    *,
    randomize_spawn: bool = False,
    max_episode_steps: Optional[int] = None,
    max_episode_seconds: Optional[float] = None,
) -> EnvConfig:
    """Build an ``EnvConfig`` overriding only the options requested.

    Everything else (termination on lap/crash, physics steps per action,
    truncation defaults) is the simulator's own default configuration.
    """
    overrides = {"randomize_spawn": bool(randomize_spawn)}
    if max_episode_steps is not None:
        overrides["max_episode_steps"] = int(max_episode_steps)
    if max_episode_seconds is not None:
        overrides["max_episode_seconds"] = float(max_episode_seconds)
    return EnvConfig(**overrides)


def make_headless_env(
    track: str,
    *,
    randomize_spawn: bool = False,
    max_episode_steps: Optional[int] = None,
    max_episode_seconds: Optional[float] = None,
) -> RacingEnv:
    """A single headless ``RacingEnv`` using the discrete action space."""
    key = _track_key(track)
    return RacingEnv(
        track=key,
        action_mode=ACTION_MODE,
        render_mode=None,
        env_config=make_env_config(
            randomize_spawn=randomize_spawn,
            max_episode_steps=max_episode_steps,
            max_episode_seconds=max_episode_seconds,
        ),
    )


def make_training_env(
    track: str = "green_valley",
    *,
    seed: Optional[int] = None,
    randomize_spawn: bool = False,
) -> VecEnv:
    """Vectorised, monitored, fully headless environment for DQN training.

    ``VecMonitor`` supplies the episode statistics Stable-Baselines3 logs as
    ``rollout/ep_rew_mean`` / ``rollout/ep_len_mean``.  The seed is handed to
    the vector env so the first reset is reproducible.
    """
    key = _track_key(track)
    vec_env = VecMonitor(
        DummyVecEnv(
            [
                lambda: RacingEnv(
                    track=key,
                    action_mode=ACTION_MODE,
                    render_mode=None,
                    env_config=make_env_config(randomize_spawn=randomize_spawn),
                )
            ]
        )
    )
    if seed is not None:
        vec_env.seed(int(seed))
    return vec_env


def make_watch_env(track: str, *, randomize_spawn: bool = False) -> RacingEnv:
    """Headless environment for ``watch_agent`` (rendered by ``RacingView``).

    Uses the full default episode limits (3600 steps / 90 s) and fixed start
    line so watching shows the same task the evaluation measures.
    """
    return make_headless_env(track, randomize_spawn=randomize_spawn)
