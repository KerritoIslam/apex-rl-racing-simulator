"""MAP 3 - Neon Challenge (Hard).

Narrow, demanding night circuit: a long start straight leads into fast sweepers,
an infield hairpin, chicanes and consecutive curves.
"""
from __future__ import annotations

from .base_track import BaseTrack


class NeonChallengeTrack(BaseTrack):
    key = "neon_challenge"
    display_name = "Neon Challenge"
    difficulty = "Hard"
    description = (
        "A narrow night circuit that punishes hesitation. Fast sweepers flow into an "
        "infield hairpin, a tight chicane and consecutive curves under neon lights."
    )
    features = (
        "Narrow road - 80 units",
        "Long straight into fast sweepers",
        "Infield hairpin + chicane",
        "Consecutive demanding curves",
        "12 checkpoints",
    )
    control_points = (
        (140, 640),
        (145, 420),
        (250, 250),
        (470, 170),
        (780, 155),
        (1020, 180),
        (1200, 280),
        (1280, 430),
        (1200, 545),
        (1050, 555),
        (930, 520),
        (870, 400),
        (760, 335),
        (640, 385),
        (630, 525),
        (730, 610),
        (890, 635),
        (1050, 685),
        (1190, 755),
        (1260, 850),
        (1220, 950),
        (1060, 1010),
        (860, 1000),
        (660, 960),
        (520, 1000),
        (380, 985),
        (250, 900),
        (170, 790),
    )
    half_width = 40.0
    checkpoint_count = 12
    sample_spacing = 6.0
    decor_style = "neon"
    default_zoom = 0.9

    colors = {
        "terrain": "#120f24",
        "terrain_alt": "#0f0c1e",
        "terrain_detail": "#1e1840",
        "terrain_detail_alt": "#0a0816",
        "road": "#272532",
        "road_dark": "#201e2a",
        "road_light": "#322f40",
        "road_edge": "#100e18",
        "marking": "#e9e6ff",
        "center_line": "#2fe0ff",
        "accent": "#b06bff",
        "boundary": "#e9e6ff",
        "boundary_alt": "#b06bff",
        "curb_a": "#b06bff",
        "curb_b": "#22e0ff",
        "arrow": "#8d82c9",
        "finish_a": "#f4f2ff",
        "finish_b": "#0e0c18",
        "gate": "#b06bff",
        "gate_done": "#5a527a",
        "gate_next": "#ffe066",
        "ui_accent": "#b06bff",
        "ui_accent_2": "#22e0ff",
        "minimap_bg": "#0a0814",
        "minimap_road": "#5a4f85",
        "minimap_accent": "#b06bff",
        "glow": "#b06bff",
    }
