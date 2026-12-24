"""MAP 1 - Green Valley (Easy).

Wide, flowing oval circuit with long straights and large smooth corners.
Designed to teach acceleration, braking and basic steering.
"""
from __future__ import annotations

from .base_track import BaseTrack


class GreenValleyTrack(BaseTrack):
    key = "green_valley"
    display_name = "Green Valley"
    difficulty = "Easy"
    description = (
        "A wide, flowing parkland circuit with long straights and large, forgiving "
        "corners. The ideal place to learn throttle control and smooth steering."
    )
    features = (
        "Wide road - 160 units",
        "Long straights",
        "Large smooth corners",
        "8 clearly marked checkpoints",
    )
    control_points = (
        (240, 330),
        (340, 190),
        (660, 135),
        (1060, 140),
        (1380, 220),
        (1530, 430),
        (1470, 690),
        (1240, 830),
        (860, 855),
        (460, 820),
        (230, 650),
        (170, 480),
    )
    half_width = 80.0
    checkpoint_count = 8
    sample_spacing = 6.0
    decor_style = "park"
    default_zoom = 0.82

    colors = {
        "terrain": "#123322",
        "terrain_alt": "#0f2b1d",
        "terrain_detail": "#1d4b36",
        "terrain_detail_alt": "#0c2418",
        "road": "#30363f",
        "road_dark": "#282d35",
        "road_light": "#3a414c",
        "road_edge": "#1a1f26",
        "marking": "#e9eef3",
        "center_line": "#f0d264",
        "accent": "#2fd6b5",
        "boundary": "#f0f4f6",
        "boundary_alt": "#2fd6b5",
        "curb_a": "#f2f5f6",
        "curb_b": "#d6495a",
        "arrow": "#9db3a7",
        "finish_a": "#f5f7f8",
        "finish_b": "#161b1d",
        "gate": "#2fd6b5",
        "gate_done": "#5b6f6e",
        "gate_next": "#ffe066",
        "ui_accent": "#2fd6b5",
        "ui_accent_2": "#7fe0ff",
        "minimap_bg": "#0a1410",
        "minimap_road": "#5d7a70",
        "minimap_accent": "#2fd6b5",
        "glow": "#2fd6b5",
    }
