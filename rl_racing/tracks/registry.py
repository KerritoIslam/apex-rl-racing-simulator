"""Track registry factory with caching.

Track geometry is immutable, so built tracks are cached and can safely be shared
between independent environment instances (fast env resets / vectorised envs).
"""
from __future__ import annotations

from typing import Dict, List, Type

from .base_track import BaseTrack
from .green_valley import GreenValleyTrack
from .silverstone_technical import SilverstoneTechnicalTrack
from .neon_challenge import NeonChallengeTrack

TRACK_CLASSES: Dict[str, Type[BaseTrack]] = {
    GreenValleyTrack.key: GreenValleyTrack,
    SilverstoneTechnicalTrack.key: SilverstoneTechnicalTrack,
    NeonChallengeTrack.key: NeonChallengeTrack,
}

TRACK_ORDER: List[str] = [
    GreenValleyTrack.key,
    SilverstoneTechnicalTrack.key,
    NeonChallengeTrack.key,
]

_CACHE: Dict[str, BaseTrack] = {}

_ALIASES = {
    "green_valley": "green_valley",
    "green valley": "green_valley",
    "green-valley": "green_valley",
    "greenvalley": "green_valley",
    "easy": "green_valley",
    "map1": "green_valley",
    "map_1": "green_valley",
    "silverstone_technical": "silverstone_technical",
    "silverstone": "silverstone_technical",
    "silverstone technical": "silverstone_technical",
    "silverstone_tech": "silverstone_technical",
    "technical": "silverstone_technical",
    "medium": "silverstone_technical",
    "map2": "silverstone_technical",
    "map_2": "silverstone_technical",
    "neon_challenge": "neon_challenge",
    "neon": "neon_challenge",
    "neon challenge": "neon_challenge",
    "hard": "neon_challenge",
    "map3": "neon_challenge",
    "map_3": "neon_challenge",
}


def resolve_track_key(name: str) -> str:
    if not isinstance(name, str):
        raise ValueError(f"Track name must be a string, got {type(name).__name__}")
    key = _ALIASES.get(name.strip().lower())
    if key is None:
        raise ValueError(
            f"Unknown track '{name}'. Available tracks: {', '.join(TRACK_ORDER)}"
        )
    return key


def get_track(name: str = "green_valley", *, rebuild: bool = False) -> BaseTrack:
    """Return a (cached) track instance for the given name or alias."""
    key = resolve_track_key(name)
    if rebuild or key not in _CACHE:
        _CACHE[key] = TRACK_CLASSES[key]()
    return _CACHE[key]


def list_tracks() -> List[BaseTrack]:
    return [get_track(key) for key in TRACK_ORDER]


def track_aspect_ratio(name: str) -> float:
    tr = get_track(name)
    return tr.width / tr.height
