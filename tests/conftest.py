"""Shared pytest fixtures: force headless SDL so rendering tests never open a window."""
from __future__ import annotations

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest

from rl_racing.config.game_config import EnvConfig
from rl_racing.tracks import get_track

TRACK_KEYS = ("green_valley", "silverstone_technical", "neon_challenge")


@pytest.fixture(scope="session")
def tracks():
    return {key: get_track(key) for key in TRACK_KEYS}


@pytest.fixture()
def endless_config():
    """Env config for an interactive session (no episode limits)."""
    return EnvConfig(
        max_episode_steps=10**9,
        max_episode_seconds=1e9,
        terminate_on_crash=False,
        terminate_on_lap=False,
        randomize_spawn=False,
        randomize_initial_speed=False,
        initial_speed=0.0,
    )
