"""Procedural 2D renderer: static track texture, camera blit, dynamic overlays
(checkpoints, centerline, boundaries, sensor rays) and the rotated car sprite.

The renderer is the only place that uses Pygame drawing; it reads the simulation
state but never modifies it.
"""
from __future__ import annotations

import math
import random
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pygame
import pygame.gfxdraw

from rl_racing.config.game_config import CameraConfig, DebugToggles, RenderConfig
from rl_racing.game import theme
from rl_racing.game.camera import Camera
from rl_racing.game.hud import HUD
from rl_racing.game.theme import hex_to_rgb, mix, rgba
from rl_racing.tracks.base_track import BaseTrack
from rl_racing.utils.collision import point_in_polygon

SPRITE_PPU = 3.0  # pixels per world unit in the car sprite source
CAR_VISUAL_LENGTH = 62.0
CAR_VISUAL_WIDTH = 34.0


# ===========================================================================
# Static world texture
# ===========================================================================
def _tp(points: np.ndarray, x0: float, y0: float, scale: float) -> List[Tuple[int, int]]:
    pts = np.asarray(points, dtype=float)
    return [
        (int(round((p[0] - x0) * scale)), int(round((p[1] - y0) * scale)))
        for p in pts
    ]


def _scatter(track: BaseTrack, rng: random.Random, count: int, margin: float,
             want: Optional[str] = None):
    out = []
    tries = 0
    max_tries = count * 16
    while len(out) < count and tries < max_tries:
        tries += 1
        x = rng.uniform(track.xmin, track.xmax)
        y = rng.uniform(track.ymin, track.ymax)
        if track.progress(x, y).distance <= track.half_width + margin:
            continue
        kind = "infield" if point_in_polygon(x, y, track.inner_boundary) else "outside"
        if want is not None and kind != want:
            continue
        out.append((x, y, kind))
    return out


def build_world_texture(track: BaseTrack, scale: float) -> pygame.Surface:
    """Render the complete static circuit (terrain, road, markings, kerbs)
    into a supersampled surface for smooth scaling and fast per-frame blits."""
    colors = track.colors
    S = float(scale)
    x0, y0 = track.xmin, track.ymin
    w_px = int(math.ceil(track.width * S))
    h_px = int(math.ceil(track.height * S))
    surf = pygame.Surface((w_px, h_px))

    terrain = hex_to_rgb(colors["terrain"])
    terrain_alt = hex_to_rgb(colors["terrain_alt"])
    detail = hex_to_rgb(colors["terrain_detail"])
    road = hex_to_rgb(colors["road"])
    road_light = hex_to_rgb(colors["road_light"])
    road_edge = hex_to_rgb(colors["road_edge"])
    boundary = hex_to_rgb(colors["boundary"])
    accent = hex_to_rgb(colors["accent"])
    accent2 = hex_to_rgb(colors["ui_accent_2"])
    glow = hex_to_rgb(colors["glow"])
    hw = track.half_width
    style = getattr(track, "decor_style", "park")
    rng = random.Random(9173 + sum(ord(c) for c in track.key))
    surf.fill(terrain)

    def P(x: float, y: float) -> Tuple[int, int]:
        return (int(round((x - x0) * S)), int(round((y - y0) * S)))

    def ellipse_w(x: float, y: float, rx: float, ry: float, color) -> None:
        cx, cy = P(x, y)
        theme.fill_ellipse(surf, cx, cy, rx * S, ry * S, color)

    def circle_w(x: float, y: float, r: float, color) -> None:
        cx, cy = P(x, y)
        theme.fill_circle(surf, cx, cy, r * S, color)

    # -- 1. Large soft ground patches across the terrain --------------------
    for x, y, kind in _scatter(track, rng, 26, 26):
        ellipse_w(x, y, rng.uniform(32, 95), rng.uniform(18, 55), terrain_alt)

    # -- 2. Outside scenery -------------------------------------------------
    if style == "park":
        for x, y, kind in _scatter(track, rng, 240, 6):
            c = mix(detail, terrain, rng.uniform(0.15, 0.55))
            ellipse_w(x, y, rng.uniform(1.6, 4.2), rng.uniform(1.0, 2.2), c)
        for x, y, kind in _scatter(track, rng, 62, 36):
            r = rng.uniform(9.0, 16.0)
            shadow = mix(terrain, (0, 0, 0), 0.42)
            ellipse_w(x + r * 0.32, y + r * 0.38, r, r * 0.82, shadow)
            canopy = mix(detail, terrain_alt, rng.uniform(0.1, 0.55))
            circle_w(x, y, r, canopy)
            circle_w(x - r * 0.26, y - r * 0.28, r * 0.64, mix(canopy, (110, 185, 130), 0.22))
            circle_w(x - r * 0.34, y - r * 0.36, r * 0.30, mix(canopy, (170, 225, 170), 0.32))
    elif style == "circuit":
        for x, y, kind in _scatter(track, rng, 130, 6):
            c = mix(detail, terrain, rng.uniform(0.2, 0.6))
            ellipse_w(x, y, rng.uniform(1.5, 3.8), rng.uniform(1.0, 2.0), c)
        for x, y, kind in _scatter(track, rng, 18, 40):
            r = rng.uniform(8.5, 13.0)
            shadow = mix(terrain, (0, 0, 0), 0.4)
            ellipse_w(x + r * 0.3, y + r * 0.36, r, r * 0.8, shadow)
            canopy = mix(detail, terrain_alt, 0.25)
            circle_w(x, y, r, canopy)
            circle_w(x - r * 0.26, y - r * 0.28, r * 0.6, mix(canopy, (90, 140, 190), 0.25))
        # Tyre barrier markers along the outside of the circuit.
        outer = track.outer_boundary
        n = len(outer)
        for i in range(0, n, 16):
            p = outer[i]
            t = outer[(i + 1) % n] - outer[(i - 1) % n]
            ln = float(np.hypot(t[0], t[1]))
            if ln < 1e-9:
                continue
            nx, ny = -t[1] / ln, t[0] / ln
            chosen = None
            for sign in (1.0, -1.0):
                cx, cy = p[0] + sign * nx * 31.0, p[1] + sign * ny * 31.0
                if track.progress(cx, cy).distance > hw + 14.0:
                    chosen = (cx, cy)
                    break
            if chosen is None or not (track.xmin < chosen[0] < track.xmax and track.ymin < chosen[1] < track.ymax):
                continue
            col = accent if (i // 16) % 2 == 0 else boundary
            circle_w(chosen[0], chosen[1], 5.2, (12, 16, 23))
            circle_w(chosen[0], chosen[1], 3.6, col)
            circle_w(chosen[0], chosen[1], 1.3, road_edge)
    else:  # neon
        for x, y, kind in _scatter(track, rng, 90, 6):
            c = mix(detail, terrain, rng.uniform(0.2, 0.6))
            ellipse_w(x, y, rng.uniform(1.4, 3.2), rng.uniform(1.2, 2.6), c)
        # Faint tech grid across the whole world (road painted over it later).
        grid = mix(terrain, detail, 0.42)
        gx = math.ceil(track.xmin / 84.0) * 84.0
        while gx < track.xmax:
            theme.draw_thick_line_aa(surf, P(gx, track.ymin), P(gx, track.ymax), grid, 1.3 * S, round_caps=False)
            gx += 84.0
        gy = math.ceil(track.ymin / 84.0) * 84.0
        while gy < track.ymax:
            theme.draw_thick_line_aa(surf, P(track.xmin, gy), P(track.xmax, gy), grid, 1.3 * S, round_caps=False)
            gy += 84.0
        # Neon light strips along the outside of the circuit.
        outer = track.outer_boundary
        n = len(outer)
        for i in range(0, n, 7):
            p = outer[i]
            t = outer[(i + 1) % n] - outer[(i - 1) % n]
            ln = float(np.hypot(t[0], t[1]))
            if ln < 1e-9:
                continue
            nx, ny = -t[1] / ln, t[0] / ln
            chosen = None
            for sign in (1.0, -1.0):
                cx, cy = p[0] + sign * nx * 27.0, p[1] + sign * ny * 27.0
                if track.progress(cx, cy).distance > hw + 10.0:
                    chosen = (cx, cy)
                    break
            if chosen is None or not (track.xmin + 8 < chosen[0] < track.xmax - 8 and track.ymin + 8 < chosen[1] < track.ymax - 8):
                continue
            col = glow if (i // 7) % 2 == 0 else accent2
            circle_w(chosen[0], chosen[1], 11.0, mix(terrain, col, 0.22))
            circle_w(chosen[0], chosen[1], 7.0, mix(terrain, col, 0.48))
            circle_w(chosen[0], chosen[1], 3.2, col)
            circle_w(chosen[0], chosen[1], 1.2, mix(col, (255, 255, 255), 0.75))

    # -- 3. Road band: outer polygon filled, infield restored ----------------
    outer_px = _tp(track.outer_boundary, x0, y0, S)
    inner_px = _tp(track.inner_boundary, x0, y0, S)
    theme.gfxdraw_filled_polygon(surf, outer_px, road)
    gfxdraw_fill = pygame.gfxdraw.filled_polygon
    gfxdraw_aa = pygame.gfxdraw.aapolygon
    gfxdraw_fill(surf, inner_px, terrain)
    gfxdraw_aa(surf, inner_px, terrain)

    # -- 4. Infield scenery ---------------------------------------------------
    if style == "neon":
        dot_col = mix(terrain, detail, 1.0)
        gx = math.ceil(track.xmin / 84.0) * 84.0
        while gx < track.xmax:
            gy = math.ceil(track.ymin / 84.0) * 84.0
            while gy < track.ymax:
                if point_in_polygon(gx, gy, track.inner_boundary):
                    cx, cy = P(gx, gy)
                    theme.fill_circle(surf, cx, cy, 2.1 * S, dot_col)
                    theme.fill_circle(surf, cx, cy, 0.9 * S, mix(detail, glow, 0.35))
                gy += 84.0
            gx += 84.0
    else:
        for x, y, kind in _scatter(track, rng, 26 if style == "park" else 8, 34, want="infield"):
            r = rng.uniform(9.0, 15.0)
            shadow = mix(terrain, (0, 0, 0), 0.42)
            ellipse_w(x + r * 0.32, y + r * 0.38, r, r * 0.82, shadow)
            canopy = mix(detail, terrain_alt, rng.uniform(0.1, 0.5))
            circle_w(x, y, r, canopy)
            circle_w(x - r * 0.26, y - r * 0.28, r * 0.62,
                     mix(canopy, (110, 185, 130) if style == "park" else (90, 140, 190), 0.24))
            circle_w(x - r * 0.34, y - r * 0.36, r * 0.28, mix(canopy, (180, 225, 200), 0.3))

    # -- 5. Subtle asphalt groove along the racing line -----------------------
    groove_col = mix(road, road_light, 0.55)
    center_px = _tp(track.centerline, x0, y0, S)
    groove_w = hw * 0.72 * S
    for i in range(track.n_points):
        j = (i + 1) % track.n_points
        theme.draw_thick_line_aa(surf, center_px[i], center_px[j], groove_col, groove_w, round_caps=True)

    # -- 6. Lane markings ------------------------------------------------------
    line_col = hex_to_rgb(colors["center_line"])
    arrow_col = mix(hex_to_rgb(colors["arrow"]), groove_col, 0.25)
    arc = 4.0
    dash, gap = 26.0, 30.0
    while arc + dash < track.length - 4.0:
        p0, _ = track.point_at_arc(arc)
        p1, _ = track.point_at_arc(arc + dash)
        theme.draw_thick_line_aa(surf, P(*p0), P(*p1), line_col, 2.3 * S, round_caps=True)
        arc += dash + gap

    step = 240.0
    arc = 132.0
    while arc < track.length - 40.0:
        pos, tan = track.point_at_arc(arc)
        normal = np.array([-tan[1], tan[0]])
        tip = pos + tan * 12.0
        for side in (-1.0, 1.0):
            wing = pos - tan * 2.0 + normal * (7.5 * side)
            theme.draw_thick_line_aa(surf, P(*tip), P(*wing), arrow_col, 2.8 * S, round_caps=True)
        arc += step

    # -- 7. Start / finish checker strip ---------------------------------------
    finish_gate = track.gates[-1]
    n_cols = max(10, int(round((2.0 * hw) / 8.0)))
    cell_w = (2.0 * hw) / n_cols
    cell_l = cell_w
    fa = hex_to_rgb(colors["finish_a"])
    fb = hex_to_rgb(colors["finish_b"])
    for row in range(2):
        for col in range(n_cols):
            c0 = -hw + col * cell_w
            l0 = (row - 1.0) * cell_l
            corners = []
            for dc, dl in ((0, 0), (cell_w, 0), (cell_w, cell_l), (0, cell_l)):
                p = finish_gate.position + finish_gate.normal * (c0 + dc) + finish_gate.tangent * (l0 + dl)
                corners.append(P(float(p[0]), float(p[1])))
            color = fa if (row + col) % 2 == 0 else fb
            gfxdraw_fill(surf, corners, color)
            gfxdraw_aa(surf, corners, color)

    # -- 8. Boundaries: glow (neon), dark casing, kerbs, crisp line -----------
    outer_pts = _tp(track.outer_boundary, x0, y0, S)
    inner_pts = _tp(track.inner_boundary, x0, y0, S)
    outer_pts_c = outer_pts + [outer_pts[0]]
    inner_pts_c = inner_pts + [inner_pts[0]]

    def stroke(points, color, width_world: float, round_caps: bool = True):
        width_px = width_world * S
        for k in range(len(points) - 1):
            theme.draw_thick_line_aa(surf, points[k], points[k + 1], color, width_px, round_caps=round_caps)

    if style == "neon":
        haloC = mix(terrain, glow, 0.30)
        for pts in (outer_pts_c, inner_pts_c):
            stroke(pts, haloC, 17.0)
    for pts in (outer_pts_c, inner_pts_c):
        stroke(pts, road_edge, 9.0)
    # Kerbs on the outside of corners.
    outer_sign = 1.0 if getattr(track, "_outer_is_right", True) else -1.0
    kerb_pts = track.centerline + track.normals * (outer_sign * (hw + 5.9))
    kerb_px = _tp(kerb_pts, x0, y0, S)
    curb_a = hex_to_rgb(colors["curb_a"])
    curb_b = hex_to_rgb(colors["curb_b"])
    kappa = track.curvature
    threshold = 1.0 / (3.1 * hw)
    n = track.n_points
    for i in range(n):
        if abs(kappa[i]) > threshold or abs(kappa[(i + 1) % n]) > threshold:
            col = curb_a if (i // 3) % 2 == 0 else curb_b
            theme.draw_thick_line_aa(surf, kerb_px[i], kerb_px[(i + 1) % n], col, 6.0 * S, round_caps=True)
    for pts in (outer_pts_c, inner_pts_c):
        stroke(pts, boundary, 3.3)
    if style == "neon":
        # Thin neon highlight just outside the crisp boundary line.
        for pts in (outer_pts_c, inner_pts_c):
            stroke(pts, mix(boundary, glow, 0.45), 1.2)

    return surf


# ===========================================================================
# Car sprites
# ===========================================================================
def build_car_sprite(track: Optional[BaseTrack] = None) -> pygame.Surface:
    ppu = SPRITE_PPU
    W = int(round((CAR_VISUAL_LENGTH + 18.0) * ppu))
    H = int(round((CAR_VISUAL_WIDTH + 16.0) * ppu))
    surf = pygame.Surface((W, H), pygame.SRCALPHA)
    cx, cy = W * 0.5, H * 0.5

    def P(x: float, y: float) -> Tuple[int, int]:
        return (int(round(cx + x * ppu)), int(round(cy + y * ppu)))

    def poly(points, color, outline=None) -> None:
        pts = [P(x, y) for x, y in points]
        pygame.gfxdraw.filled_polygon(surf, pts, color)
        pygame.gfxdraw.aapolygon(surf, pts, outline if outline is not None else color)

    def ell(x: float, y: float, rx: float, ry: float, color) -> None:
        theme.fill_ellipse(surf, cx + x * ppu, cy + y * ppu, rx * ppu, ry * ppu, color)

    accent = hex_to_rgb(track.colors["ui_accent"]) if track is not None else (53, 208, 255)
    accent = (min(255, accent[0] + 20), min(255, accent[1] + 20), min(255, accent[2] + 20))

    # Wheels (rear and front).
    wheel_col = (9, 12, 18, 255)
    rim_col = (64, 74, 94, 255)
    for wx in (18.6, -17.4):
        for wy in (-11.5, 11.5):
            r = pygame.Rect(0, 0, int(11.6 * ppu), int(5.6 * ppu))
            r.center = P(wx, wy)
            pygame.draw.rect(surf, wheel_col, r, border_radius=int(2.3 * ppu))
            r2 = pygame.Rect(0, 0, int(6.2 * ppu), int(1.3 * ppu))
            r2.center = P(wx, wy)
            pygame.draw.rect(surf, rim_col, r2, border_radius=int(0.6 * ppu))

    # Rear wing.
    theme.draw_thick_line_aa(surf, P(-30.6, -11.6), P(-30.6, 11.6), (14, 22, 36, 255), 3.8 * ppu)
    for wy in (-12.8, 12.8):
        r = pygame.Rect(0, 0, int(5.8 * ppu), int(3.4 * ppu))
        r.center = P(-30.4, wy)
        pygame.draw.rect(surf, (*accent, 255), r, border_radius=int(1.2 * ppu))

    # Front wing blade under the nose.
    theme.draw_thick_line_aa(surf, P(28.0, -8.6), P(28.0, 8.6), (16, 28, 44, 255), 2.6 * ppu)

    main = (52, 192, 255, 255)
    light = (138, 230, 255, 255)
    deep = (12, 70, 124, 255)
    body = [
        (31.6, 0.0), (28.6, -3.0), (23.0, -5.6), (14.0, -7.4), (2.0, -8.2),
        (-12.0, -8.4), (-23.0, -9.0), (-28.5, -7.8), (-31.0, -4.5), (-31.0, 4.5),
        (-28.5, 7.8), (-23.0, 9.0), (-12.0, 8.4), (2.0, 8.2), (14.0, 7.4),
        (23.0, 5.6), (28.6, 3.0),
    ]
    poly(body, main, deep)
    deck = [
        (27.6, 0.0), (25.2, -2.1), (20.2, -4.2), (12.0, -5.6), (0.0, -6.2),
        (-14.0, -6.2), (-24.0, -6.6), (-28.6, -5.6), (-29.6, -3.4), (-29.6, 3.4),
        (-28.6, 5.6), (-24.0, 6.6), (-14.0, 6.2), (0.0, 6.2), (12.0, 5.6),
        (20.2, 4.2), (25.2, 2.1),
    ]
    poly(deck, light)
    # White racing stripe.
    stripe = [
        (26.0, 0.0), (22.0, -1.0), (12.0, -1.5), (-18.0, -1.7), (-26.0, -1.1),
        (-26.0, 1.1), (-18.0, 1.7), (12.0, 1.5), (22.0, 1.0),
    ]
    poly(stripe, (244, 252, 255, 240))
    # Engine cover.
    ell(-13.0, 0.0, 7.6, 3.5, (30, 140, 212, 255))
    # Cockpit canopy.
    ell(3.0, 0.0, 8.4, 4.1, (9, 20, 36, 255))
    ell(5.4, -1.1, 3.4, 1.25, (72, 128, 176, 235))
    # Highlight glints on the deck.
    theme.draw_thick_line_aa(surf, P(6.0, -5.0), P(17.0, -4.0), (236, 250, 255, 215), 0.9 * ppu)
    # Headlights.
    for wy in (-3.6, 3.6):
        ell(25.6, wy, 1.7, 1.05, (255, 252, 228, 255))
    # Rear light strip.
    theme.draw_thick_line_aa(surf, P(-30.9, -4.2), P(-30.9, 4.2), (255, 82, 98, 255), 1.5 * ppu)
    # Crisp outline.
    pygame.gfxdraw.aapolygon(surf, [P(x, y) for x, y in body], deep)
    return surf


def build_car_shadow() -> pygame.Surface:
    ppu = SPRITE_PPU
    W = int(round((CAR_VISUAL_LENGTH + 18.0) * ppu))
    H = int(round((CAR_VISUAL_WIDTH + 16.0) * ppu))
    surf = pygame.Surface((W, H), pygame.SRCALPHA)
    theme.fill_ellipse(surf, W * 0.5, H * 0.5, 31.0 * ppu, 15.5 * ppu, (0, 0, 0, 92))
    return surf


# ===========================================================================
# Racing view (world + overlays + car + HUD)
# ===========================================================================
class RacingView:
    """Draws one frame of the racing simulation onto a surface.

    ``human=True`` creates and owns a resizable Pygame window.  With
    ``human=False`` everything is rendered into an offscreen surface (used for
    ``render_mode="rgb_array"`` and screenshots) without opening a window.
    """

    def __init__(
        self,
        track: BaseTrack,
        window_size: Tuple[int, int] = (1280, 720),
        camera_config: Optional[CameraConfig] = None,
        render_config: Optional[RenderConfig] = None,
        human: bool = False,
        draw_hud: bool = True,
    ) -> None:
        self.track = track
        self.render_config = render_config or RenderConfig()
        self.human = bool(human)
        self.show_hud = bool(draw_hud)
        self.size = (int(window_size[0]), int(window_size[1]))

        pygame.font.init()
        theme.clear_font_cache()
        if self.human:
            if not pygame.display.get_init():
                pygame.display.init()
            self.surface = pygame.display.set_mode(self.size, pygame.RESIZABLE)
            pygame.display.set_caption("APEX RL - Autonomous Racing Simulator")
        else:
            self.surface = pygame.Surface(self.size)

        self.camera = Camera(camera_config or CameraConfig())
        self.camera.configure(track)
        self.camera.set_viewport(*self.size)

        self.texture_scale = max(1, int(self.render_config.world_texture_scale))
        self.tex_x0 = float(track.xmin)
        self.tex_y0 = float(track.ymin)
        self.tex_world_w = float(track.width)
        self.tex_world_h = float(track.height)
        self.world_surface = build_world_texture(track, self.texture_scale)
        self.car_sprite = build_car_sprite(track)
        self.car_shadow = build_car_shadow()
        self.hud = HUD(track)

        # Precompute centerline dashes in world coordinates for the overlay.
        self._centerline_dashes: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        i = 0
        n = track.n_points
        while i < n:
            j = (i + 1) % n
            self._centerline_dashes.append(
                ((float(track.centerline[i, 0]), float(track.centerline[i, 1])),
                 (float(track.centerline[j, 0]), float(track.centerline[j, 1])))
            )
            i += 2
        self._overlay: Optional[pygame.Surface] = None
        self._view_time = 0.0
        self._bg_color = hex_to_rgb(track.colors["terrain"])

    # ------------------------------------------------------------------
    def on_reset(self, sim) -> None:
        """Snap the camera to the newly spawned car."""
        car = sim.car
        self.camera.snap((car.x, car.y), (car.vx, car.vy))
        self._view_time = 0.0

    def snap_camera(self, sim) -> None:
        self.camera.snap((sim.car.x, sim.car.y), (sim.car.vx, sim.car.vy))

    # ------------------------------------------------------------------
    def _get_overlay(self, size: Tuple[int, int]) -> pygame.Surface:
        if self._overlay is None or self._overlay.get_size() != size:
            self._overlay = pygame.Surface(size, pygame.SRCALPHA)
        self._overlay.fill((0, 0, 0, 0))
        return self._overlay

    def _draw_world(self, surf: pygame.Surface) -> None:
        cam = self.camera
        wx0, wy0, wx1, wy1 = cam.view_rect_world()
        ix0 = max(wx0, self.tex_x0)
        iy0 = max(wy0, self.tex_y0)
        ix1 = min(wx1, self.tex_x0 + self.tex_world_w)
        iy1 = min(wy1, self.tex_y0 + self.tex_world_h)
        if ix1 <= ix0 or iy1 <= iy0:
            return
        S = self.texture_scale
        tex_w, tex_h = self.world_surface.get_size()
        sx0 = int(round((ix0 - self.tex_x0) * S))
        sy0 = int(round((iy0 - self.tex_y0) * S))
        sx1 = int(round((ix1 - self.tex_x0) * S))
        sy1 = int(round((iy1 - self.tex_y0) * S))
        sx0 = max(0, min(tex_w - 1, sx0))
        sy0 = max(0, min(tex_h - 1, sy0))
        sx1 = max(sx0 + 1, min(tex_w, sx1))
        sy1 = max(sy0 + 1, min(tex_h, sy1))
        src = pygame.Rect(sx0, sy0, sx1 - sx0, sy1 - sy0)
        wx_a = self.tex_x0 + sx0 / S
        wy_a = self.tex_y0 + sy0 / S
        wx_b = self.tex_x0 + sx1 / S
        wy_b = self.tex_y0 + sy1 / S
        dx0, dy0 = cam.world_to_screen(wx_a, wy_a)
        dx1, dy1 = cam.world_to_screen(wx_b, wy_b)
        dw = max(1, int(round(dx1 - dx0)))
        dh = max(1, int(round(dy1 - dy0)))
        scaled = pygame.transform.smoothscale(self.world_surface.subsurface(src), (dw, dh))
        surf.blit(scaled, (int(round(dx0)), int(round(dy0))))

    # ------------------------------------------------------------------
    def _draw_track_overlays(self, overlay: pygame.Surface, sim, toggles: DebugToggles) -> None:
        cam = self.camera
        track = self.track
        colors = track.colors
        w, h = overlay.get_size()
        margin = 30.0
        zoom = cam.zoom

        if toggles.boundaries:
            col = rgba(colors["ui_accent"], 165)
            for poly in (track.outer_boundary, track.inner_boundary):
                sp = cam.world_to_screen_array(poly)
                n = len(sp)
                for i in range(n):
                    j = (i + 1) % n
                    x0, y0 = sp[i]
                    x1, y1 = sp[j]
                    if (max(x0, x1) < -margin or min(x0, x1) > w + margin
                            or max(y0, y1) < -margin or min(y0, y1) > h + margin):
                        continue
                    theme.draw_thick_line_aa(overlay, (x0, y0), (x1, y1), col, 2.6, round_caps=False)

        if toggles.centerline:
            col = rgba(colors["center_line"], 150)
            for (p0, p1) in self._centerline_dashes:
                x0, y0 = cam.world_to_screen(p0[0], p0[1])
                x1, y1 = cam.world_to_screen(p1[0], p1[1])
                if (max(x0, x1) < -margin or min(x0, x1) > w + margin
                        or max(y0, y1) < -margin or min(y0, y1) > h + margin):
                    continue
                theme.draw_thick_line_aa(overlay, (x0, y0), (x1, y1), col, max(1.6, 2.2 * zoom), round_caps=True)

        if toggles.checkpoints:
            m = len(track.checkpoint_arcs)
            pointer = int(sim.gate_pointer)
            pulse = 0.5 + 0.5 * math.sin(self._view_time * 4.5)
            gate_font = theme.get_font(max(10, int(round(11 * min(w / 1280.0, h / 720.0) + 1))), bold=True)
            for k, gate in enumerate(track.gates):
                is_finish = gate.is_finish
                nxt = pointer == k if not is_finish else pointer >= m
                passed = (not is_finish) and k < pointer
                if nxt:
                    col = rgba(colors["gate_next"], int(190 + 60 * pulse))
                    width = max(2.0, 2.8 * min(1.25, zoom))
                    fill_col = rgba(colors["gate_next"], 26)
                elif passed:
                    col = rgba(colors["gate_done"], 130)
                    width = 1.6
                    fill_col = None
                else:
                    col = rgba(colors["gate"], 130)
                    width = 1.6
                    fill_col = None
                half = track.half_width
                left = gate.position - gate.normal * half
                right = gate.position + gate.normal * half
                a = cam.world_to_screen(float(left[0]), float(left[1]))
                b = cam.world_to_screen(float(right[0]), float(right[1]))
                if (max(a[0], b[0]) < -margin or min(a[0], b[0]) > w + margin
                        or max(a[1], b[1]) < -margin or min(a[1], b[1]) > h + margin):
                    continue
                # Translucent gate band when it is the next target.
                if nxt and fill_col is not None:
                    band = max(4.0, 8.0 * min(1.3, zoom))
                    quad_col = rgba(colors["gate_next"], 22)
                    dx, dy = b[0] - a[0], b[1] - a[1]
                    ln = math.hypot(dx, dy)
                    if ln > 1e-6:
                        nx, ny = -dy / ln * band, dx / ln * band
                        quad = [(a[0] + nx, a[1] + ny), (b[0] + nx, b[1] + ny),
                                (b[0] - nx, b[1] - ny), (a[0] - nx, a[1] - ny)]
                        pygame.draw.polygon(overlay, quad_col, [(int(p[0]), int(p[1])) for p in quad])
                theme.draw_thick_line_aa(overlay, a, b, col, width, round_caps=False)
                # Move the direction arrows slightly for the active gate.
                if nxt:
                    mid = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
                    theme.fill_circle(overlay, mid[0], mid[1], max(3.0, 3.4 * zoom), rgba(colors["gate_next"], 235))
                # Badge number at the right end of the gate.
                label = "F" if is_finish else str(k + 1)
                bx = b[0] + float(gate.normal[0]) * 18.0 * max(0.75, min(1.4, zoom))
                by = b[1] + float(gate.normal[1]) * 18.0 * max(0.75, min(1.4, zoom))
                if -10 < bx < w + 10 and -10 < by < h + 10:
                    radius = 10.0
                    theme.fill_circle(overlay, bx, by, radius, rgba("#0d121c", 225))
                    bad_col = col if nxt else rgba(colors["gate"] if not passed else colors["gate_done"], 190)
                    theme.fill_circle(overlay, bx, by, radius - 1.0, bad_col)
                    theme.fill_circle(overlay, bx, by, radius - 2.2, rgba("#0d121c", 235))
                    txt = gate_font.render(label, True, (255, 255, 255) if nxt else (215, 225, 238))
                    overlay.blit(txt, txt.get_rect(center=(int(round(bx)), int(round(by)))))

    # ------------------------------------------------------------------
    def _draw_sensors(self, overlay: pygame.Surface, sim) -> None:
        reading = sim.sensor_reading
        if reading is None:
            return
        cam = self.camera
        colors = self.track.colors
        w, h = overlay.get_size()
        ox, oy = cam.world_to_screen(reading.origin[0], reading.origin[1])
        zoom = cam.zoom
        accent = hex_to_rgb(colors["ui_accent"])
        ui_scale = max(0.75, min(1.6, min(w / 1280.0, h / 720.0)))

        # Maximum range ring.
        r_px = reading.max_range * zoom
        if 12.0 < r_px < 2600.0:
            ring = rgba(colors["ui_accent"], 70)
            theme.fill_circle(overlay, ox, oy, r_px, (0, 0, 0, 0))
            try:
                pygame.gfxdraw.aacircle(overlay, int(round(ox)), int(round(oy)), int(round(r_px)), ring)
                pygame.gfxdraw.aacircle(overlay, int(round(ox)), int(round(oy)), int(round(r_px)) - 1, ring)
            except Exception:
                pass
            half_r = int(round(r_px * 0.5))
            if 10 < half_r < 2600:
                try:
                    pygame.gfxdraw.aacircle(overlay, int(round(ox)), int(round(oy)), half_r, rgba(colors["ui_accent"], 40))
                except Exception:
                    pass
            range_font = theme.get_font(10 * ui_scale, mono=True)
            rtxt = range_font.render(f"range {int(reading.max_range)}", True, rgba(colors["ui_accent"], 190))
            overlay.blit(rtxt, rtxt.get_rect(midbottom=(int(round(ox)), int(round(oy - r_px)) - 3)))

        label_font = theme.get_font(11 * ui_scale, bold=True, mono=True)
        for i in range(reading.count):
            val = float(reading.values[i])
            hit = bool(reading.hit_mask[i])
            dx, dy = float(reading.directions[i, 0]), float(reading.directions[i, 1])
            dist = float(reading.distances[i])
            origin = reading.origin
            ex_w = origin[0] + dx * dist
            ey_w = origin[1] + dy * dist
            ex, ey = cam.world_to_screen(ex_w, ey_w)
            if not hit or val >= 0.60:
                base = (84, 222, 140) if hit else accent
                alpha = 205 if hit else 130
                width = 1.8
            elif val >= 0.30:
                base = (255, 186, 82)
                alpha = 225
                width = 2.3
            else:
                base = (255, 84, 100)
                alpha = 240
                width = 2.8
            col = (base[0], base[1], base[2], alpha)
            theme.draw_thick_line_aa(overlay, (ox, oy), (ex, ey), col, width)
            if hit:
                theme.fill_circle(overlay, ex, ey, 5.0, (8, 12, 18, 235))
                theme.fill_circle(overlay, ex, ey, 3.3, col)
                theme.fill_circle(overlay, ex, ey, 1.2, (255, 255, 255, 235))
            else:
                theme.fill_circle(overlay, ex, ey, 2.4, (base[0], base[1], base[2], 130))
            # Numerical reading label near the end of the ray.
            label = f"{val:.2f}"
            img = label_font.render(label, True, (240, 246, 252))
            tw, th = img.get_size()
            bx = ex + dx * 22.0
            by = ey + dy * 22.0
            bx = max(tw * 0.5 + 26, min(w - tw * 0.5 - 8, bx))
            by = max(th * 0.5 + 8, min(h - th * 0.5 - 8, by))
            pill = pygame.Rect(0, 0, tw + 10, th + 4)
            pill.center = (int(round(bx)), int(round(by)))
            theme.draw_panel(overlay, pill, fill=(8, 12, 19, 190), radius=5,
                             border=(base[0], base[1], base[2], 170))
            overlay.blit(img, img.get_rect(center=pill.center))

        # Ray origin marker.
        theme.fill_circle(overlay, ox, oy, 4.2, (8, 12, 18, 230))
        theme.fill_circle(overlay, ox, oy, 2.4, rgba(colors["ui_accent"], 235))

    # ------------------------------------------------------------------
    def _draw_car(self, surf: pygame.Surface, sim) -> None:
        car = sim.car
        cam = self.camera
        sx, sy = cam.world_to_screen(car.x, car.y)
        zoom = cam.zoom
        scale = max(0.10, zoom / SPRITE_PPU * float(self.render_config.car_visual_scale))
        angle = -math.degrees(car.heading)

        sh = pygame.transform.rotozoom(self.car_shadow, angle, scale)
        surf.blit(sh, sh.get_rect(center=(int(round(sx + 5.0 * zoom)), int(round(sy + 6.0 * zoom)))))
        img = pygame.transform.rotozoom(self.car_sprite, angle, scale)
        surf.blit(img, img.get_rect(center=(int(round(sx)), int(round(sy)))))
        if car.crashed:
            pulse = 0.5 + 0.5 * math.sin(self._view_time * 10.0)
            r = int(round(26 * max(0.55, zoom)))
            col = mix((255, 84, 100), (255, 210, 120), pulse)
            try:
                for rr in (r, r - 2, r - 4):
                    pygame.gfxdraw.aacircle(surf, int(round(sx)), int(round(sy)), rr, col)
            except Exception:
                pass

    # ------------------------------------------------------------------
    def render_frame(
        self,
        sim,
        dt: float = 1.0 / 60.0,
        draw_hud: Optional[bool] = None,
        snap_camera: bool = False,
        toggles: Optional[DebugToggles] = None,
        *,
        mode_label: str = "MANUAL",
        best_lap: Optional[float] = None,
        show_hints: Optional[bool] = None,
        toast: Optional[Tuple[str, Optional[str], Tuple[int, int, int], float]] = None,
        fps: Optional[float] = None,
    ) -> pygame.Surface:
        if self.human:
            disp = pygame.display.get_surface()
            if disp is not None:
                self.surface = disp
        surf = self.surface
        w, h = surf.get_size()
        self.camera.set_viewport(w, h)
        car = sim.car
        if snap_camera:
            self.camera.snap((car.x, car.y), (car.vx, car.vy))
        self.camera.update((car.x, car.y), (car.vx, car.vy), dt)
        self._view_time += max(0.0, float(dt))
        toggles = toggles or DebugToggles()

        surf.fill(self._bg_color)
        self._draw_world(surf)

        need_overlay = (
            toggles.sensors or toggles.checkpoints or toggles.centerline or toggles.boundaries
        )
        if need_overlay:
            overlay = self._get_overlay((w, h))
            if toggles.boundaries or toggles.centerline or toggles.checkpoints:
                self._draw_track_overlays(overlay, sim, toggles)
            if toggles.sensors:
                self._draw_sensors(overlay, sim)
            surf.blit(overlay, (0, 0))

        self._draw_car(surf, sim)

        if (self.show_hud if draw_hud is None else draw_hud):
            self.hud.draw(
                surf,
                sim,
                toggles=toggles,
                mode_label=mode_label,
                best_lap=best_lap,
                show_hints=self.human if show_hints is None else show_hints,
                toast=toast,
                fps=fps,
            )
        return surf

    def close(self) -> None:
        if self.human:
            try:
                pygame.display.quit()
            except Exception:
                pass
        self._overlay = None
