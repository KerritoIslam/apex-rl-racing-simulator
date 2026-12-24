"""MAP 2 - Silverstone Technical (Medium).

Medium-width circuit with consecutive turns, alternating left/right esses,
sweeping corners of different radii and short straights.
"""
from __future__ import annotations

from .base_track import BaseTrack


class SilverstoneTechnicalTrack(BaseTrack):
    key = "silverstone_technical"
    display_name = "Silverstone Technical"
    difficulty = "Medium"
    description = (
        "A flowing technical circuit where fast sweepers link a sequence of "
        "left/right esses. Rewards anticipation, smooth steering and careful braking."
    )
    features = (
        "Medium road - 108 units",
        "Alternating left/right esses",
        "Multiple corner radii",
        "Short and medium straights",
        "10 checkpoints",
    )
    control_points = (
        (180, 250),
        (460, 185),
        (800, 180),
        (1090, 215),
        (1310, 320),
        (1400, 500),
        (1320, 680),
        (1120, 740),
        (960, 690),
        (820, 730),
        (740, 880),
        (560, 950),
        (330, 900),
        (230, 760),
        (250, 590),
        (170, 450),
        (140, 320),
    )
    half_width = 54.0
    checkpoint_count = 10
    sample_spacing = 6.0
    decor_style = "circuit"
    default_zoom = 0.88

    colors = {
        "terrain": "#0f1a29",
        "terrain_alt": "#0d1622",
        "terrain_detail": "#1a2b42",
        "terrain_detail_alt": "#0a121c",
        "road": "#2b323e",
        "road_dark": "#232933",
        "road_light": "#36404e",
        "road_edge": "#151a22",
        "marking": "#eef2f7",
        "center_line": "#dfe8f2",
        "accent": "#4aa8ff",
        "boundary": "#eef2f7",
        "boundary_alt": "#3b93f5",
        "curb_a": "#f0f4f8",
        "curb_b": "#2f7fe0",
        "arrow": "#8fa6c4",
        "finish_a": "#f5f8fb",
        "finish_b": "#12161d",
        "gate": "#4aa8ff",
        "gate_done": "#50617a",
        "gate_next": "#ffe066",
        "ui_accent": "#4aa8ff",
        "ui_accent_2": "#35d0ff",
        "minimap_bg": "#080d16",
        "minimap_road": "#4f6482",
        "minimap_accent": "#4aa8ff",
        "glow": "#4aa8ff",
    }
