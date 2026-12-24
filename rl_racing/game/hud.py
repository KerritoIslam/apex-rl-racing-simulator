"""In-game HUD: track card, lap timer, minimap, speedometer, control hints,
toasts and the optional debug panel.  Purely presentational: reads simulation
state and draws on the frame surface.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pygame

from rl_racing.config.game_config import DebugToggles
from rl_racing.game import theme
from rl_racing.game.theme import format_time, hex_to_rgb, mix, rgba

# Display-only conversion from world units/s to km/h and world units to km.
KMH_FACTOR = 0.7
KM_FACTOR = 0.0007
DISPLAY_MODE_COLORS = {
    "MANUAL": (53, 208, 255),
    "AUTONOMOUS": (176, 107, 255),
    "SIMULATION": (176, 107, 255),
    "DEMO": (255, 186, 82),
}


def _mode_color(label: str, accent) -> Tuple[int, int, int]:
    upper = label.upper()
    for key, col in DISPLAY_MODE_COLORS.items():
        if key in upper:
            return col
    return hex_to_rgb(accent)


# ===========================================================================
# Minimap
# ===========================================================================
class MiniMap:
    """Compact top-down map with car marker and checkpoint highlighting."""

    def __init__(self, track) -> None:
        self.track = track
        step = max(1, track.n_points // 140)
        self._center = track.centerline[::step].astype(float)
        self._outer = track.outer_boundary[::step].astype(float)
        self._inner = track.inner_boundary[::step].astype(float)
        self._xmin, self._xmax = float(track.xmin), float(track.xmax)
        self._ymin, self._ymax = float(track.ymin), float(track.ymax)

    def draw(self, surface: pygame.Surface, area, sim=None, colors=None, pulse: float = 0.0) -> None:
        """Draw the map.  With ``sim=None`` a static preview (no car, no
        checkpoint progress) is rendered for the menus."""
        if colors is None:
            colors = self.track.colors
        area = pygame.Rect(area)
        if area.w < 8 or area.h < 8:
            return
        ww = max(1.0, self._xmax - self._xmin)
        wh = max(1.0, self._ymax - self._ymin)
        pad = 5.0
        sc = min((area.w - 2.0 * pad) / ww, (area.h - 2.0 * pad) / wh)
        ox = area.x + (area.w - ww * sc) * 0.5
        oy = area.y + (area.h - wh * sc) * 0.5

        def T(pts: np.ndarray) -> List[Tuple[int, int]]:
            return [
                (int(round(ox + (float(p[0]) - self._xmin) * sc)),
                 int(round(oy + (float(p[1]) - self._ymin) * sc)))
                for p in pts
            ]

        road = hex_to_rgb(colors["minimap_road"])
        edge = mix(colors["minimap_road"], colors["boundary"], 0.55)
        accent = hex_to_rgb(colors["minimap_accent"])
        gate_col = hex_to_rgb(colors["gate_next"])
        track = self.track

        # Road body: thick closed polyline plus the centerline for a crisp core.
        center_px = T(self._center)
        road_w = max(3, int(round(2.0 * track.half_width * sc)))
        if len(center_px) >= 3:
            pygame.draw.lines(surface, road, True, center_px, road_w)
            pygame.draw.lines(surface, mix(road, edge, 0.35), True, center_px, max(1, road_w // 4))
        outer_px = T(self._outer)
        inner_px = T(self._inner)
        if len(outer_px) >= 3:
            pygame.draw.lines(surface, edge, True, outer_px, 1)
            pygame.draw.lines(surface, edge, True, inner_px, 1)

        # Finish line tick.
        finish = track.gates[-1]
        fa = finish.position - finish.normal * track.half_width
        fb = finish.position + finish.normal * track.half_width
        pa = (int(round(ox + (float(fa[0]) - self._xmin) * sc)), int(round(oy + (float(fa[1]) - self._ymin) * sc)))
        pb = (int(round(ox + (float(fb[0]) - self._xmin) * sc)), int(round(oy + (float(fb[1]) - self._ymin) * sc)))
        pygame.draw.line(surface, (244, 247, 250), pa, pb, 2)

        # Checkpoints: small dots, next gate highlighted and pulsing.
        pointer = int(sim.gate_pointer) if sim is not None else -1
        for k, gate in enumerate(track.gates):
            gpos = gate.position
            gp = (int(round(ox + (float(gpos[0]) - self._xmin) * sc)),
                  int(round(oy + (float(gpos[1]) - self._ymin) * sc)))
            if gate.is_finish:
                continue
            if k == pointer:
                r = int(round(3.0 + 1.6 * pulse))
                theme.fill_circle(surface, gp[0], gp[1], r + 2.5, mix(area_bg(colors), gate_col, 0.35))
                theme.fill_circle(surface, gp[0], gp[1], r, gate_col)
            elif sim is not None and k < pointer:
                theme.fill_circle(surface, gp[0], gp[1], 2.1, accent)
            else:
                theme.fill_circle(surface, gp[0], gp[1], 1.8, mix(edge, area_bg(colors), 0.25))
        if sim is None:
            return

        # Car marker (triangle pointing along the heading).
        car = sim.car
        cx = ox + (car.x - self._xmin) * sc
        cy = oy + (car.y - self._ymin) * sc
        size = 5.0
        h = car.heading
        tip = (int(round(cx + math.cos(h) * size * 1.7)), int(round(cy + math.sin(h) * size * 1.7)))
        left = (int(round(cx + math.cos(h + 2.45) * size)), int(round(cy + math.sin(h + 2.45) * size)))
        right = (int(round(cx + math.cos(h - 2.45) * size)), int(round(cy + math.sin(h - 2.45) * size)))
        theme.fill_circle(surface, cx, cy, size + 2.6, mix(area_bg(colors), accent, 0.35))
        pygame.draw.polygon(surface, (10, 14, 20), [(tip[0], tip[1]), (left[0], left[1]), (right[0], right[1])])
        tip = (int(round(cx + math.cos(h) * size * 1.25)), int(round(cy + math.sin(h) * size * 1.25)))
        left = (int(round(cx + math.cos(h + 2.35) * size * 0.72)), int(round(cy + math.sin(h + 2.35) * size * 0.72)))
        right = (int(round(cx + math.cos(h - 2.35) * size * 0.72)), int(round(cy + math.sin(h - 2.35) * size * 0.72)))
        pygame.draw.polygon(surface, (255, 255, 255), [tip, left, right])
        pygame.draw.polygon(surface, accent, [tip, left, right], 1)


def area_bg(colors) -> Tuple[int, int, int]:
    return hex_to_rgb(colors["minimap_bg"])


# ===========================================================================
# HUD
# ===========================================================================
class HUD:
    def __init__(self, track) -> None:
        self.track = track
        self.minimap = MiniMap(track)

    # ------------------------------------------------------------------
    def draw(
        self,
        surface: pygame.Surface,
        sim,
        *,
        toggles: Optional[DebugToggles] = None,
        mode_label: str = "MANUAL",
        best_lap: Optional[float] = None,
        show_hints: bool = True,
        toast: Optional[Tuple[str, Optional[str], Sequence[int], float]] = None,
        fps: Optional[float] = None,
    ) -> None:
        toggles = toggles or DebugToggles()
        track = self.track
        colors = track.colors
        accent = hex_to_rgb(colors["ui_accent"])
        accent_hex = colors["ui_accent"]
        w, h = surface.get_size()
        s = max(0.74, min(1.5, min(w / 1280.0, h / 720.0)))
        m = int(round(16 * s))
        pulse = 0.5 + 0.5 * math.sin(pygame.time.get_ticks() * 0.0045)

        top_left = self._draw_track_card(surface, sim, m, s, mode_label, accent)
        timer_rect = self._draw_timer(surface, sim, m, s, w, best_lap, accent)
        map_rect = None
        if toggles.minimap:
            map_rect = self._draw_minimap(surface, sim, m, s, w, accent, pulse)
        self._draw_speed(surface, sim, m, s, h, accent)

        if show_hints:
            self._draw_hints(surface, m, s, w, h, accent)

        if toggles.debug_panel:
            top = (map_rect.bottom + int(round(8 * s))) if map_rect is not None else m
            self._draw_debug(surface, sim, w, m, top, s, accent, fps)
        elif fps is not None and not show_hints:
            font = theme.get_font(10 * s, mono=True)
            theme.draw_text(surface, f"{fps:.0f} FPS", font, rgba("#93a4ba", 190),
                            (w - m, h - m), anchor="bottomright", shadow=True)

        # Status banners (crash / wrong way) below the timer.
        by = timer_rect.bottom + int(round(10 * s))
        if sim.car.crashed:
            col = mix((255, 84, 100), (255, 190, 120), 0.35 + 0.4 * pulse)
            font = theme.get_font(15 * s, bold=True)
            rect = theme.draw_pill(surface, "CRASHED", font, (w * 0.5, by),
                                   fg=(20, 8, 10), bg=rgba(col, 235), anchor="midtop",
                                   pad_x=int(round(14 * s)), pad_y=int(round(5 * s)),
                                   border=(255, 255, 255, 80))
            by = rect.bottom + int(round(6 * s))
        elif sim.last_info.get("wrong_way"):
            font = theme.get_font(13 * s, bold=True)
            theme.draw_pill(surface, "WRONG WAY", font, (w * 0.5, by),
                            fg=(24, 14, 4), bg=rgba((255, 186, 82), 230), anchor="midtop",
                            pad_x=int(round(12 * s)), pad_y=int(round(4 * s)))

        if toast is not None:
            self._draw_toast(surface, toast, w, by + int(round(8 * s)), s)

        _ = top_left

    # ------------------------------------------------------------------
    def _draw_track_card(self, surface, sim, m, s, mode_label, accent) -> pygame.Rect:
        track = self.track
        colors = track.colors
        font_title = theme.get_font(21 * s, bold=True)
        font_pill = theme.get_font(10.5 * s, bold=True)
        font_small = theme.get_font(11 * s)
        pad = int(round(14 * s))

        name = track.display_name.upper()
        title_w = font_title.size(name)[0]
        diff = track.difficulty
        diff_col = theme.DIFFICULTY_COLORS.get(diff, accent)
        diff_w = font_pill.size(diff.upper())[0] + int(round(16 * s))
        mode_txt = mode_label.upper()
        mode_col = _mode_color(mode_label, colors["ui_accent"])
        mode_w = font_pill.size(mode_txt)[0] + int(round(16 * s))
        width = max(int(round(250 * s)), title_w + pad * 2, diff_w + mode_w + pad * 2 + int(round(8 * s)))
        height = int(round(100 * s))
        rect = pygame.Rect(m, m, width, height)
        theme.draw_panel(surface, rect, fill=(11, 15, 24, 210), radius=int(round(12 * s)),
                         border=rgba(accent, 90), border_width=1)
        # Accent stripe.
        stripe = pygame.Rect(rect.x, rect.y + int(round(12 * s)), max(2, int(round(3 * s))), height - int(round(24 * s)))
        theme.draw_panel(surface, stripe, fill=rgba(accent, 255), radius=2)

        x = rect.x + pad + int(round(4 * s))
        theme.draw_text(surface, name, font_title, theme.TEXT, (x, rect.y + int(round(10 * s))), shadow=True)
        y = rect.y + int(round(44 * s))
        r1 = theme.draw_pill(surface, diff.upper(), font_pill, (x, y), fg=(12, 16, 22),
                             bg=rgba(diff_col, 225), pad_x=int(round(8 * s)), pad_y=int(round(3 * s)))
        theme.draw_pill(surface, mode_txt, font_pill, (r1.right + int(round(6 * s)), y), fg=rgba(mode_col, 255),
                        bg=rgba(mode_col, 34), pad_x=int(round(8 * s)), pad_y=int(round(3 * s)),
                        border=rgba(mode_col, 170))

        km = track.length * KM_FACTOR
        cp_count = len(track.checkpoint_arcs)
        info = f"{km:.2f} km  \u00b7  {cp_count} checkpoints  \u00b7  {cp_count + 1} gates"
        info = theme.ellipsize(font_small, info, width - pad * 2 - int(round(4 * s)))
        theme.draw_text(surface, info, font_small, rgba("#93a4ba", 235),
                        (x, rect.bottom - int(round(19 * s))))
        return rect

    # ------------------------------------------------------------------
    def _draw_timer(self, surface, sim, m, s, w, best_lap, accent) -> pygame.Rect:
        track = self.track
        colors = track.colors
        pw = int(round(330 * s))
        ph = int(round(88 * s))
        rect = pygame.Rect((w - pw) // 2, m, pw, ph)
        theme.draw_panel(surface, rect, fill=(11, 15, 24, 210), radius=int(round(12 * s)),
                         border=(54, 68, 90, 150), border_width=1)

        font_label = theme.get_font(9.5 * s, bold=True)
        font_big = theme.get_font(26 * s, bold=True, mono=True)
        font_small = theme.get_font(11.5 * s, mono=True)
        pad = int(round(14 * s))

        theme.draw_text(surface, "LAP TIME", font_label, rgba("#8fa1b8", 255),
                        (rect.x + pad, rect.y + int(round(8 * s))))
        lap_no = int(sim.lap_count) + 1
        theme.draw_text(surface, f"LAP {lap_no}", font_label, rgba(accent, 255),
                        (rect.right - pad, rect.y + int(round(8 * s))), anchor="topright")
        theme.draw_text(surface, format_time(sim.lap_time), font_big, theme.TEXT,
                        (rect.x + pad, rect.y + int(round(22 * s))), shadow=True)

        if best_lap is None:
            if sim.lap_times:
                best_lap = float(min(sim.lap_times))
        last_lap = float(sim.lap_times[-1]) if sim.lap_times else None
        rx = rect.right - pad
        theme.draw_text(surface, "BEST", font_label, rgba("#8fa1b8", 255), (rx, rect.y + int(round(24 * s))), anchor="topright")
        theme.draw_text(surface, format_time(best_lap), font_small,
                        rgba((255, 224, 102), 255) if best_lap is not None else rgba("#67788f", 255),
                        (rx, rect.y + int(round(36 * s))), anchor="topright")
        theme.draw_text(surface, "LAST", font_label, rgba("#8fa1b8", 255), (rx, rect.y + int(round(54 * s))), anchor="topright")
        theme.draw_text(surface, format_time(last_lap), font_small,
                        rgba("#c8d6e8", 240) if last_lap is not None else rgba("#67788f", 255),
                        (rx, rect.y + int(round(66 * s))), anchor="topright")

        # Checkpoint progress pips (checkpoints + finish marker).
        m_cp = len(track.checkpoint_arcs)
        pointer = int(sim.gate_pointer)
        spacing = min(18.0 * s, (pw - 2 * pad) / max(1, m_cp + 1))
        cx = rect.centerx
        py = rect.bottom - int(round(11 * s))
        gate_next = hex_to_rgb(colors["gate_next"])
        gate_done = hex_to_rgb(colors["gate_done"])
        gate_idle = hex_to_rgb(colors["gate"])
        radius = max(2.5, 3.3 * s)
        total_w = spacing * m_cp
        for k in range(m_cp + 1):
            x = cx - total_w * 0.5 + k * spacing
            is_finish = k == m_cp
            if is_finish:
                # Diamond marker for the finish line.
                r = radius + 1.2 * s
                pts = [(x, py - r), (x + r, py), (x, py + r), (x - r, py)]
                if pointer >= m_cp:
                    col = mix(gate_next, (255, 255, 255), 0.15 + 0.3 * (0.5 + 0.5 * math.sin(pygame.time.get_ticks() * 0.006)))
                elif sim.checkpoints_this_lap >= m_cp:
                    col = gate_next
                else:
                    col = mix(gate_done, gate_idle, 0.35)
                pygame.draw.polygon(surface, col, pts)
                pygame.draw.polygon(surface, (10, 14, 20), pts, 1)
                continue
            if k < pointer:
                theme.fill_circle(surface, x, py, radius, gate_done)
                theme.fill_circle(surface, x, py, radius * 0.55, accent)
            elif k == pointer:
                theme.fill_circle(surface, x, py, radius + 2.0, rgba(gate_next, int(60 + 90 * (0.5 + 0.5 * math.sin(pygame.time.get_ticks() * 0.006)))))
                theme.fill_circle(surface, x, py, radius + 0.4, gate_next)
            else:
                theme.fill_circle(surface, x, py, radius, (24, 33, 47))
                try:
                    pygame.gfxdraw.aacircle(surface, int(round(x)), int(round(py)), int(round(radius)), rgba(gate_idle, 180))
                    pygame.gfxdraw.aacircle(surface, int(round(x)), int(round(py)), int(round(radius)) - 1, rgba(gate_idle, 180))
                except Exception:
                    pass
        return rect

    # ------------------------------------------------------------------
    def _draw_minimap(self, surface, sim, m, s, w, accent, pulse) -> pygame.Rect:
        track = self.track
        colors = track.colors
        pw = int(round(212 * s))
        ph = int(round(158 * s))
        rect = pygame.Rect(w - m - pw, m, pw, ph)
        theme.draw_panel(surface, rect, fill=(11, 15, 24, 210), radius=int(round(12 * s)),
                         border=rgba(accent, 80), border_width=1)
        font_label = theme.get_font(9.5 * s, bold=True)
        font_val = theme.get_font(10.5 * s, bold=True, mono=True)
        pad = int(round(10 * s))
        theme.draw_text(surface, "TRACK MAP", font_label, rgba("#8fa1b8", 255),
                        (rect.x + pad, rect.y + int(round(8 * s))))
        total = len(track.checkpoint_arcs)
        cp_txt = f"CP {min(sim.checkpoints_this_lap, total)}/{total}"
        theme.draw_text(surface, cp_txt, font_val, rgba(accent, 255),
                        (rect.right - pad, rect.y + int(round(7 * s))), anchor="topright")
        area = pygame.Rect(rect.x + int(round(6 * s)), rect.y + int(round(26 * s)),
                           rect.w - int(round(12 * s)), rect.h - int(round(32 * s)))
        # Map background.
        theme.draw_panel(surface, area, fill=rgba(colors["minimap_bg"], 235), radius=int(round(7 * s)))
        self.minimap.draw(surface, area, sim, colors, pulse=pulse)
        return rect

    # ------------------------------------------------------------------
    def _draw_speed(self, surface, sim, m, s, h, accent) -> pygame.Rect:
        track = self.track
        colors = track.colors
        pw = int(round(214 * s))
        ph = int(round(88 * s))
        rect = pygame.Rect(m, h - m - ph, pw, ph)
        theme.draw_panel(surface, rect, fill=(11, 15, 24, 210), radius=int(round(12 * s)),
                         border=(54, 68, 90, 150), border_width=1)
        font_label = theme.get_font(9.5 * s, bold=True)
        font_big = theme.get_font(36 * s, bold=True, mono=True)
        font_unit = theme.get_font(11 * s, bold=True)
        pad = int(round(14 * s))

        car = sim.car
        forward = car.forward_speed()
        kmh = abs(forward) * KMH_FACTOR
        max_speed = sim.physics_config.max_speed
        theme.draw_text(surface, "SPEED", font_label, rgba("#8fa1b8", 255),
                        (rect.x + pad, rect.y + int(round(8 * s))))
        theme.draw_text(surface, f"{kmh:5.0f}", font_big, theme.TEXT,
                        (rect.x + pad, rect.y + int(round(20 * s))), shadow=True)
        theme.draw_text(surface, "KM/H", font_unit, rgba("#8fa1b8", 255),
                        (rect.right - pad, rect.y + int(round(36 * s))), anchor="topright")

        frac = min(1.0, abs(forward) / max_speed) if max_speed > 0 else 0.0
        if frac < 0.55:
            bar_col = mix(accent, (84, 222, 140), 0.35)
        elif frac < 0.82:
            bar_col = (255, 214, 102)
        else:
            bar_col = (255, 110, 100)
        bar = pygame.Rect(rect.x + pad, rect.bottom - int(round(18 * s)),
                          rect.w - 2 * pad, max(4, int(round(6 * s))))
        theme.draw_bar(surface, bar, frac, rgba(bar_col, 245), back_color=(26, 35, 50, 220))
        if forward < -1.0:
            font_rev = theme.get_font(10 * s, bold=True)
            theme.draw_pill(surface, "R", font_rev, (rect.right - pad, rect.y + int(round(10 * s))),
                            fg=(20, 8, 10), bg=rgba((255, 110, 120), 235), anchor="topright",
                            pad_x=int(round(6 * s)), pad_y=int(round(2 * s)))
        # Tiny steering indicator on the bar's right neighbourhood.
        _ = colors
        return rect

    # ------------------------------------------------------------------
    def _draw_hints(self, surface, m, s, w, h, accent) -> pygame.Rect:
        font_key = theme.get_font(10 * s, bold=True, mono=True)
        font_lbl = theme.get_font(11 * s)
        rows = [
            [("W / S", "throttle / brake"), ("A / D", "steer")],
            [("R", "restart"), ("P", "pause"), ("TAB", "camera"), ("WHEEL", "zoom")],
            [("F1", "debug"), ("F2", "rays"), ("F3", "gates"), ("F4", "line"), ("F5", "walls"), ("F6", "map")],
        ]
        pad = int(round(12 * s))
        gap_item = int(round(12 * s))
        gap_key = int(round(5 * s))
        pad_x = int(round(6 * s))
        pad_y = int(round(2 * s))
        row_h = int(round(20 * s))
        row_widths = []
        for row in rows:
            rw = 0
            for key, label in row:
                rw += font_key.size(key)[0] + 2 * pad_x + gap_key + font_lbl.size(label)[0] + gap_item
            row_widths.append(rw - gap_item)
        width = max(row_widths) + pad * 2
        height = row_h * len(rows) + pad * 2
        rect = pygame.Rect(w - m - width, h - m - height, width, height)
        theme.draw_panel(surface, rect, fill=(11, 15, 24, 198), radius=int(round(12 * s)),
                         border=(54, 68, 90, 130), border_width=1)
        y = rect.y + pad
        for row in rows:
            x = rect.x + pad
            for key, label in row:
                kw = font_key.size(key)[0] + 2 * pad_x
                kh = row_h - int(round(4 * s))
                key_rect = pygame.Rect(x, y + int(round(1 * s)), kw, kh)
                theme.draw_panel(surface, key_rect, fill=rgba(accent, 30), radius=int(round(5 * s)),
                                 border=rgba(accent, 110), border_width=1)
                theme.draw_text(surface, key, font_key, rgba(accent, 255),
                                (key_rect.centerx, key_rect.centery), anchor="center")
                x = key_rect.right + gap_key
                theme.draw_text(surface, label, font_lbl, rgba("#a9b9cd", 235),
                                (x, key_rect.centery), anchor="midleft")
                x += font_lbl.size(label)[0] + gap_item
            y += row_h
        return rect

    # ------------------------------------------------------------------
    def _draw_toast(self, surface, toast, w, y, s) -> None:
        title, subtitle, color, remaining = toast
        total_hint = 2.2
        alpha = 1.0
        if remaining < 0.35:
            alpha = max(0.0, remaining / 0.35)
        alpha = max(0.0, min(1.0, alpha))
        if alpha <= 0.01:
            return
        col = hex_to_rgb(color)
        font_title = theme.get_font(19 * s, bold=True)
        font_sub = theme.get_font(11.5 * s)
        pad_x = int(round(22 * s))
        pad_y = int(round(9 * s))
        sub = subtitle or ""
        tw = font_title.size(title)[0]
        sw = font_sub.size(sub)[0] if sub else 0
        width = max(tw, sw) + pad_x * 2
        height = font_title.get_height() + pad_y * 2 + (font_sub.get_height() + int(round(2 * s)) if sub else 0) + int(round(8 * s))
        rect = pygame.Rect((w - width) // 2, int(round(y)), width, height)
        a = int(235 * alpha)
        theme.draw_panel(surface, rect, fill=(10, 14, 22, a), radius=int(round(12 * s)),
                         border=rgba(col, int(170 * alpha)), border_width=1)
        bar = pygame.Rect(rect.x, rect.y + int(round(8 * s)), max(2, int(round(3 * s))), rect.h - int(round(16 * s)))
        theme.draw_panel(surface, bar, fill=rgba(col, int(255 * alpha)), radius=2)
        ty = rect.y + pad_y
        img = theme.render_text(font_title, title, rgba(col, int(255 * alpha)))
        surface.blit(img, img.get_rect(midtop=(rect.centerx, ty)))
        if sub:
            img2 = theme.render_text(font_sub, sub, rgba((214, 224, 238), int(235 * alpha)))
            surface.blit(img2, img2.get_rect(midtop=(rect.centerx, ty + font_title.get_height() + int(round(3 * s)))))
        _ = total_hint

    # ------------------------------------------------------------------
    def _draw_debug(self, surface, sim, w, m, top, s, accent, fps) -> pygame.Rect:
        track = self.track
        colors = track.colors
        pw = int(round(280 * s))
        pad = int(round(12 * s))
        font_head = theme.get_font(9.5 * s, bold=True)
        font_lbl = theme.get_font(10.5 * s, mono=True)
        font_val = theme.get_font(10.5 * s, bold=True, mono=True)
        row_h = int(round(16.5 * s))

        car = sim.car
        reading = sim.sensor_reading
        n_sensors = reading.count if reading is not None else len(sim.sensor_config.angles_deg)
        n_rows = 8
        n_obs = int(len(sim.observation))
        obs_lines = max(1, int(math.ceil(n_obs / 7.0)))
        height = (pad * 2 + int(round(16 * s)) + n_rows * row_h + int(round(10 * s))
                  + int(round(16 * s)) + n_sensors * row_h + int(round(10 * s))
                  + int(round(16 * s)) + obs_lines * row_h)
        rect = pygame.Rect(w - m - pw, top, pw, int(height))
        theme.draw_panel(surface, rect, fill=(9, 13, 20, 218), radius=int(round(12 * s)),
                         border=rgba(accent, 90), border_width=1)
        x0 = rect.x + pad
        x1 = rect.right - pad
        y = rect.y + int(round(8 * s))
        theme.draw_text(surface, "DEBUG", font_head, rgba("#8fa1b8", 255), (x0, y))
        if fps is not None:
            theme.draw_text(surface, f"{fps:.0f} FPS", font_head, rgba("#8fa1b8", 255), (x1, y), anchor="topright")
        y += int(round(16 * s))

        def row(label: str, value: str, col=theme.TEXT) -> None:
            nonlocal y
            theme.draw_text(surface, label, font_lbl, rgba("#8fa1b8", 230), (x0, y))
            theme.draw_text(surface, value, font_val, col, (x1, y), anchor="topright")
            y += row_h

        heading_deg = math.degrees(car.heading)
        fwd = car.forward_speed()
        row("position", f"({car.x:6.1f}, {car.y:6.1f})")
        row("heading", f"{heading_deg:+7.1f}\u00b0")
        row("speed", f"{car.speed():6.1f} u/s  ({fwd:+.1f} fwd)")
        row("slip", f"{car.lateral_speed():+6.1f} u/s   {car.speed() * KMH_FACTOR:5.1f} km/h")
        row("lateral", f"{sim.progress.lateral:+6.1f} / {track.half_width:.0f}")
        row("steering", f"{math.degrees(car.steer):+6.1f}\u00b0  (act {sim.last_action[0]:+.2f})")
        row("throttle", f"{sim.last_action[1]:+.2f}   reward {sim.last_reward.total:+.2f}")
        row("gate / lap", f"{sim.gate_pointer}/{sim.checkpoint_total}   lap {sim.lap_count + 1}   t {sim.episode_time:5.1f}s")

        y += int(round(8 * s))
        theme.draw_text(surface, "SENSOR RAYS  (0 = touching, 1 = clear)", font_head, rgba("#8fa1b8", 255), (x0, y))
        y += int(round(15 * s))
        if reading is not None:
            names = list(sim.sensor_config.names)
            for i in range(n_sensors):
                val = float(reading.values[i])
                if val < 0.30:
                    col = (255, 94, 110)
                elif val < 0.60:
                    col = (255, 190, 90)
                else:
                    col = (96, 226, 150)
                label = names[i] if i < len(names) else f"s{i}"
                theme.draw_text(surface, label[:10], font_lbl, rgba("#8fa1b8", 230), (x0, y))
                bar_rect = pygame.Rect(x0 + int(round(78 * s)), y + int(round(3 * s)),
                                       int(round(112 * s)), max(4, int(round(7 * s))))
                theme.draw_bar(surface, bar_rect, val, rgba(col, 245), back_color=(26, 35, 50, 220))
                hit_dist = float(reading.distances[i])
                hit_txt = f"{val:.2f} ({hit_dist:3.0f})" if reading.hit_mask[i] else f"{val:.2f} (--)"
                theme.draw_text(surface, hit_txt, font_val, rgba(col, 245), (x1, y), anchor="topright")
                y += row_h
        else:
            y += row_h * n_sensors

        y += int(round(8 * s))
        theme.draw_text(surface, "OBSERVATION VECTOR", font_head, rgba("#8fa1b8", 255), (x0, y))
        y += int(round(15 * s))
        obs = np.asarray(sim.observation, dtype=float)
        font_obs = theme.get_font(10 * s, bold=True, mono=True)
        for start in range(0, len(obs), 7):
            chunk = obs[start:start + 7]
            txt = " ".join(f"{v:+.2f}" for v in chunk)
            theme.draw_text(surface, txt, font_obs, rgba("#c8d6e8", 240), (x0, y))
            y += row_h
        _ = colors
        return rect
