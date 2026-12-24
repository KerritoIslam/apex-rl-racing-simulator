"""Menu screens: main menu, track selection, settings and the pause overlay.

The :class:`Menu` is a small self-contained immediate-mode UI: it keeps its
own indices, hit rectangles from the last drawn frame, and returns a
:class:`MenuResult` describing the action the application should take.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Dict, List, Optional, Sequence, Tuple

import pygame

from rl_racing.config.game_config import CAMERA_MODES, GameSettings
from rl_racing.game import theme
from rl_racing.game.hud import KM_FACTOR, MiniMap
from rl_racing.game.theme import draw_panel, draw_pill, draw_text, hex_to_rgb, mix, rgba
from rl_racing.tracks.base_track import BaseTrack
from rl_racing.utils.geometry import clamp

MAIN_ITEMS = (
    ("PLAY", "manual"),
    ("TRACK SELECTION", "tracks"),
    ("SIMULATION MODE", "sim"),
    ("SETTINGS", "settings"),
    ("QUIT", "quit"),
)

PAUSE_ITEMS = (
    ("RESUME", "resume"),
    ("RESTART", "restart"),
    ("SETTINGS", "settings"),
    ("MAIN MENU", "main_menu"),
    ("QUIT", "quit"),
)

SETTINGS_ROWS = (
    ("Camera Mode", "camera_mode", "choice"),
    ("Camera Zoom", "camera_zoom", "range"),
    ("Debug Panel  [F1]", "debug_panel", "bool"),
    ("Sensor Rays  [F2]", "sensors", "bool"),
    ("Checkpoints  [F3]", "checkpoints", "bool"),
    ("Centerline  [F4]", "centerline", "bool"),
    ("Boundaries  [F5]", "boundaries", "bool"),
    ("Minimap  [F6]", "minimap", "bool"),
    ("Control Hints  [H]", "hints", "bool"),
    ("Reset to Defaults", "reset", "action"),
)


@dataclass
class MenuResult:
    action: str  # start_manual | start_sim | resume | restart | main_menu | quit
    track_key: Optional[str] = None


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def wrap_text(font: pygame.font.Font, text: str, max_width: int) -> List[str]:
    words = str(text).split()
    lines: List[str] = []
    current = ""
    for word in words:
        trial = word if not current else current + " " + word
        if font.size(trial)[0] <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


class Menu:
    def __init__(
        self,
        tracks: Sequence[BaseTrack],
        settings: GameSettings,
        current_track_key: str,
    ) -> None:
        self.tracks: List[BaseTrack] = list(tracks)
        self.settings = settings
        self.track_index = self._index_of(current_track_key)
        self.screen = "main"
        self.main_index = 0
        self.pause_index = 0
        self.settings_index = 0
        self.settings_return = "main"

        self._time = 0.0
        self._bg_cache: Dict[Tuple[int, int, str], pygame.Surface] = {}
        self._glow_cache: Dict[Tuple[int, str, int], pygame.Surface] = {}
        self._minimaps = {t.key: MiniMap(t) for t in self.tracks}

        self._rects_main: List[pygame.Rect] = []
        self._rects_tracks: List[pygame.Rect] = []
        self._rects_pause: List[pygame.Rect] = []
        self._rects_settings: List[pygame.Rect] = []
        self._btn_drive: Optional[pygame.Rect] = None
        self._btn_back: Optional[pygame.Rect] = None
        self._mouse = (0, 0)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _index_of(self, key: str) -> int:
        for i, track in enumerate(self.tracks):
            if track.key == key:
                return i
        return 0

    @property
    def current_track(self) -> BaseTrack:
        return self.tracks[self.track_index]

    def select_track(self, key: str) -> None:
        self.track_index = self._index_of(key)

    def update(self, dt: float) -> None:
        self._time += max(0.0, float(dt))

    @staticmethod
    def _scale(surface: pygame.Surface) -> float:
        w, h = surface.get_size()
        return max(0.66, min(1.5, min(w / 1280.0, h / 720.0)))

    def _reset_settings(self) -> None:
        defaults = GameSettings()
        for f in fields(GameSettings):
            setattr(self.settings, f.name, getattr(defaults, f.name))

    # ------------------------------------------------------------------
    # Screen switching
    # ------------------------------------------------------------------
    def open_main(self) -> None:
        self.screen = "main"
        self.main_index = 0

    def open_tracks(self) -> None:
        self.screen = "tracks"

    def open_settings(self, return_to: str) -> None:
        self.screen = "settings"
        self.settings_return = return_to
        self.settings_index = 0

    def open_pause(self) -> None:
        self.screen = "pause"
        self.pause_index = 0

    def _back(self) -> Optional[MenuResult]:
        if self.screen == "main":
            return None
        if self.screen == "tracks":
            self.open_main()
        elif self.screen == "settings":
            if self.settings_return == "pause":
                self.open_pause()
            else:
                self.open_main()
        elif self.screen == "pause":
            return MenuResult("resume")
        return None

    # ------------------------------------------------------------------
    # Input events
    # ------------------------------------------------------------------
    def _activate_main(self, index: int) -> Optional[MenuResult]:
        self.main_index = int(clamp(index, 0, len(MAIN_ITEMS) - 1))
        action = MAIN_ITEMS[self.main_index][1]
        if action == "manual":
            return MenuResult("start_manual", self.current_track.key)
        if action == "sim":
            return MenuResult("start_sim", self.current_track.key)
        if action == "tracks":
            self.open_tracks()
            return None
        if action == "settings":
            self.open_settings("main")
            return None
        if action == "quit":
            return MenuResult("quit")
        return None

    def _activate_pause(self, index: int) -> Optional[MenuResult]:
        self.pause_index = int(clamp(index, 0, len(PAUSE_ITEMS) - 1))
        action = PAUSE_ITEMS[self.pause_index][1]
        if action == "settings":
            self.open_settings("pause")
            return None
        return MenuResult(action)

    def _adjust_setting(self, direction: int, activate: bool = False) -> None:
        _label, attr, kind = SETTINGS_ROWS[self.settings_index]
        st = self.settings
        if kind == "choice":
            modes = CAMERA_MODES
            idx = modes.index(st.camera_mode) if st.camera_mode in modes else 0
            step = direction if direction != 0 else 1
            st.camera_mode = modes[(idx + step) % len(modes)]
        elif kind == "range":
            step = direction if direction != 0 else 1
            st.camera_zoom = round(clamp(st.camera_zoom + 0.05 * step, 0.7, 1.45), 2)
        elif kind == "bool":
            setattr(st, attr, not bool(getattr(st, attr)))
        elif kind == "action":
            self._reset_settings()

    def handle_event(self, event) -> Optional[MenuResult]:
        etype = event.type

        if etype == pygame.QUIT:
            return MenuResult("quit")

        if etype == pygame.MOUSEMOTION:
            self._mouse = event.pos
            self._hover_at(event.pos)
            return None

        if etype == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self._mouse = event.pos
            return self._click_at(event.pos)

        if etype == pygame.KEYDOWN:
            key = event.key
            if self.screen == "main":
                if key in (pygame.K_UP, pygame.K_w):
                    self.main_index = (self.main_index - 1) % len(MAIN_ITEMS)
                elif key in (pygame.K_DOWN, pygame.K_s):
                    self.main_index = (self.main_index + 1) % len(MAIN_ITEMS)
                elif key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                    return self._activate_main(self.main_index)
                elif key == pygame.K_ESCAPE:
                    return None
                return None

            if self.screen == "tracks":
                if key in (pygame.K_LEFT, pygame.K_a):
                    self.track_index = (self.track_index - 1) % len(self.tracks)
                elif key in (pygame.K_RIGHT, pygame.K_d):
                    self.track_index = (self.track_index + 1) % len(self.tracks)
                elif key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                    return MenuResult("start_manual", self.current_track.key)
                elif key == pygame.K_ESCAPE:
                    self.open_main()
                return None

            if self.screen == "settings":
                if key in (pygame.K_UP, pygame.K_w):
                    self.settings_index = (self.settings_index - 1) % len(SETTINGS_ROWS)
                elif key in (pygame.K_DOWN, pygame.K_s):
                    self.settings_index = (self.settings_index + 1) % len(SETTINGS_ROWS)
                elif key in (pygame.K_LEFT, pygame.K_a):
                    self._adjust_setting(-1)
                elif key in (pygame.K_RIGHT, pygame.K_d):
                    self._adjust_setting(+1)
                elif key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                    self._adjust_setting(+1, activate=True)
                elif key == pygame.K_ESCAPE:
                    return self._back()
                return None

            if self.screen == "pause":
                if key in (pygame.K_UP, pygame.K_w):
                    self.pause_index = (self.pause_index - 1) % len(PAUSE_ITEMS)
                elif key in (pygame.K_DOWN, pygame.K_s):
                    self.pause_index = (self.pause_index + 1) % len(PAUSE_ITEMS)
                elif key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                    return self._activate_pause(self.pause_index)
                elif key in (pygame.K_ESCAPE, pygame.K_p):
                    return MenuResult("resume")
                return None
        return None

    def _hover_at(self, pos: Tuple[int, int]) -> None:
        if self.screen == "main":
            for i, rect in enumerate(self._rects_main):
                if rect.collidepoint(pos):
                    self.main_index = i
                    break
        elif self.screen == "tracks":
            for i, rect in enumerate(self._rects_tracks):
                if rect.collidepoint(pos):
                    self.track_index = i
                    break
        elif self.screen == "pause":
            for i, rect in enumerate(self._rects_pause):
                if rect.collidepoint(pos):
                    self.pause_index = i
                    break
        elif self.screen == "settings":
            for i, rect in enumerate(self._rects_settings):
                if rect.collidepoint(pos):
                    self.settings_index = i
                    break

    def _click_at(self, pos: Tuple[int, int]) -> Optional[MenuResult]:
        if self.screen == "main":
            for i, rect in enumerate(self._rects_main):
                if rect.collidepoint(pos):
                    return self._activate_main(i)
            return None
        if self.screen == "tracks":
            if self._btn_drive is not None and self._btn_drive.collidepoint(pos):
                return MenuResult("start_manual", self.current_track.key)
            if self._btn_back is not None and self._btn_back.collidepoint(pos):
                self.open_main()
                return None
            for i, rect in enumerate(self._rects_tracks):
                if rect.collidepoint(pos):
                    if self.track_index == i:
                        return MenuResult("start_manual", self.current_track.key)
                    self.track_index = i
                    break
            return None
        if self.screen == "pause":
            for i, rect in enumerate(self._rects_pause):
                if rect.collidepoint(pos):
                    return self._activate_pause(i)
            return None
        if self.screen == "settings":
            for i, rect in enumerate(self._rects_settings):
                if rect.collidepoint(pos):
                    self.settings_index = i
                    self._adjust_setting(+1, activate=True)
                    break
            return None
        return None

    # ------------------------------------------------------------------
    # Background
    # ------------------------------------------------------------------
    def _glow_surface(self, size: int, color_hex: str, max_alpha: int) -> pygame.Surface:
        key = (size, color_hex, max_alpha)
        surf = self._glow_cache.get(key)
        if surf is not None:
            return surf
        surf = pygame.Surface((size, size), pygame.SRCALPHA)
        rgb = hex_to_rgb(color_hex)
        center = (size // 2, size // 2)
        radius = size // 2
        r = radius
        while r > 0:
            alpha = int(max_alpha * (1.0 - r / radius) ** 2)
            if alpha > 0:
                try:
                    pygame.draw.circle(surf, (rgb[0], rgb[1], rgb[2], alpha), center, r)
                except Exception:
                    break
            r -= max(2, size // 96)
        self._glow_cache[key] = surf
        return surf

    def _background(self, surface: pygame.Surface, accent_hex: str) -> None:
        w, h = surface.get_size()
        key = (w, h, accent_hex)
        bg = self._bg_cache.get(key)
        if bg is None:
            bg = pygame.Surface((w, h))
            top = hex_to_rgb("#0c121c")
            bottom = hex_to_rgb("#04060a")
            for y in range(h):
                bg.fill(mix(top, bottom, y / max(1, h - 1)), pygame.Rect(0, y, w, 1))
            grid = pygame.Surface((w, h), pygame.SRCALPHA)
            step = max(40, int(round(64 * w / 1280.0)))
            for x in range(0, w, step):
                pygame.draw.line(grid, (255, 255, 255, 7), (x, 0), (x, h))
            for y in range(0, h, step):
                pygame.draw.line(grid, (255, 255, 255, 7), (0, y), (w, y))
            bg.blit(grid, (0, 0))
            glow_a = self._glow_surface(560, accent_hex, 62)
            bg.blit(glow_a, (int(-w * 0.14), int(-h * 0.30)))
            glow_b = self._glow_surface(640, "#b06bff", 40)
            bg.blit(glow_b, (int(w - glow_b.get_width() * 0.62), int(h - glow_b.get_height() * 0.55)))
            # Cache is bounded: keep only the current-size background.
            self._bg_cache = {key: bg}
        surface.blit(bg, (0, 0))

    # ------------------------------------------------------------------
    # Common widgets
    # ------------------------------------------------------------------
    def _draw_hint_line(
        self,
        surface: pygame.Surface,
        items: Sequence[Tuple[str, str]],
        x_right: int,
        cy: int,
        s: float,
        accent_hex: str,
    ) -> None:
        fk = theme.get_font(10 * s, bold=True, mono=True)
        fl = theme.get_font(11.5 * s)
        pad_x = int(round(6 * s))
        gap_k = int(round(6 * s))
        gap_item = int(round(16 * s))
        widths = []
        total = 0
        for key, label in items:
            wdt = fk.size(key)[0] + 2 * pad_x + gap_k + fl.size(label)[0]
            widths.append(wdt)
            total += wdt + gap_item
        total -= gap_item
        x = float(x_right - total)
        key_h = fk.get_height() + int(round(6 * s))
        for (key, label), wdt in zip(items, widths):
            key_w = fk.size(key)[0] + 2 * pad_x
            rect = pygame.Rect(int(round(x)), int(round(cy - key_h * 0.5)), key_w, key_h)
            draw_panel(surface, rect, fill=rgba(accent_hex, 30), radius=int(round(5 * s)),
                       border=rgba(accent_hex, 110), border_width=1)
            draw_text(surface, key, fk, rgba(accent_hex, 255), (rect.centerx, rect.centery), anchor="center")
            draw_text(surface, label, fl, rgba("#a9b9cd", 235), (rect.right + gap_k, cy), anchor="midleft")
            x += wdt + gap_item

    def _draw_title_block(
        self, surface: pygame.Surface, s: float, title: str, subtitle: str, accent_hex: str
    ) -> None:
        w, _h = surface.get_size()
        x = int(round(64 * s))
        y = int(round(40 * s))
        f_title = theme.get_font(40 * s, bold=True)
        f_sub = theme.get_font(12.5 * s)
        bar = pygame.Rect(x, y + int(round(6 * s)), max(3, int(round(5 * s))), int(round(40 * s)))
        draw_panel(surface, bar, fill=rgba(accent_hex, 255), radius=3)
        draw_text(surface, title, f_title, theme.TEXT, (x + int(round(20 * s)), y), shadow=True)
        draw_text(surface, subtitle, f_sub, rgba("#93a4ba", 240),
                  (x + int(round(22 * s)), y + int(round(52 * s))))
        _ = w

    def _draw_track_preview(
        self, surface: pygame.Surface, rect: pygame.Rect, track: BaseTrack, s: float, pulse: float
    ) -> None:
        colors = track.colors
        draw_panel(surface, rect, fill=rgba(colors["minimap_bg"], 255), radius=int(round(10 * s)),
                   border=(40, 52, 72, 160), border_width=1)
        # Faint tactical grid inside the preview window.
        grid = pygame.Surface(rect.size, pygame.SRCALPHA)
        step = max(18, int(round(34 * s)))
        for gx in range(0, rect.w, step):
            pygame.draw.line(grid, (255, 255, 255, 8), (gx, 0), (gx, rect.h))
        for gy in range(0, rect.h, step):
            pygame.draw.line(grid, (255, 255, 255, 8), (0, gy), (rect.w, gy))
        surface.blit(grid, rect.topleft)
        area = rect.inflate(-int(round(14 * s)), -int(round(14 * s)))
        self._minimaps[track.key].draw(surface, area, None, colors, pulse)

    # ------------------------------------------------------------------
    # Main menu
    # ------------------------------------------------------------------
    def _draw_main(self, surface: pygame.Surface) -> None:
        w, h = surface.get_size()
        s = self._scale(surface)
        track = self.current_track
        colors = track.colors
        accent_hex = colors["ui_accent"]
        accent = hex_to_rgb(accent_hex)
        self._background(surface, accent_hex)
        pulse = 0.5 + 0.5 * math.sin(self._time * 3.0)

        margin = int(round(68 * s))
        card_w = int(min(500 * s, w * 0.385))
        card_x = w - margin - card_w
        card_y = int(round(76 * s))
        card_h = h - card_y - int(round(86 * s))
        col_w = max(int(round(300 * s)), card_x - margin - int(round(44 * s)))

        # ---- Brand -------------------------------------------------------
        y = int(round(54 * s))
        bar = pygame.Rect(margin, y + int(round(8 * s)), max(3, int(round(5 * s))), int(round(80 * s)))
        draw_panel(surface, bar, fill=rgba(accent_hex, 255), radius=3)
        fx = margin + int(round(22 * s))
        f_brand = theme.get_font(66 * s, bold=True)
        img_apex = theme.render_text(f_brand, "APEX", theme.TEXT, shadow=True)
        surface.blit(img_apex, (fx, y))
        img_rl = theme.render_text(f_brand, "RL", accent, shadow=True)
        surface.blit(img_rl, (fx + img_apex.get_width() + int(round(10 * s)), y))
        sub_y = y + img_apex.get_height() + int(round(1 * s))
        f_sub = theme.get_font(12.5 * s, bold=True)
        draw_text(surface, " ".join("AUTONOMOUS RACING SIMULATOR"), f_sub, rgba("#9db0c8", 255), (fx, sub_y))

        # Tag pills.
        f_pill = theme.get_font(9.5 * s, bold=True)
        py = sub_y + int(round(26 * s))
        px = fx
        for label, col in (("2D TOP-DOWN", accent_hex), ("GYMNASIUM ENV", "#b06bff"), ("3 CIRCUITS", "#ffb652")):
            r = draw_pill(surface, label, f_pill, (px, py), fg=rgba(col, 255), bg=rgba(col, 28),
                          pad_x=int(round(8 * s)), pad_y=int(round(3 * s)), border=rgba(col, 130))
            px = r.right + int(round(8 * s))

        # ---- Menu items --------------------------------------------------
        items_y = py + int(round(34 * s)) + int(round(12 * s))
        item_h = int(round(62 * s))
        item_gap = int(round(8 * s))
        f_idx = theme.get_font(11 * s, bold=True, mono=True)
        f_item = theme.get_font(20 * s, bold=True)
        f_desc = theme.get_font(11.5 * s)
        self._rects_main = []
        for i, (label, action) in enumerate(MAIN_ITEMS):
            rect = pygame.Rect(margin, items_y + i * (item_h + item_gap), col_w, item_h)
            self._rects_main.append(rect)
            selected = i == self.main_index
            if selected:
                draw_panel(surface, rect.inflate(int(round(12 * s)), int(round(8 * s))),
                           fill=rgba(accent_hex, 22), radius=int(round(15 * s)))
                draw_panel(surface, rect, fill=rgba(accent_hex, 40), radius=int(round(11 * s)),
                           border=rgba(accent_hex, int(200 + 40 * pulse)), border_width=max(1, int(round(1.5 * s))))
                side = pygame.Rect(rect.x, rect.y + int(round(10 * s)), max(3, int(round(4 * s))),
                                   rect.h - int(round(20 * s)))
                draw_panel(surface, side, fill=rgba(accent_hex, 255), radius=2)
            else:
                draw_panel(surface, rect, fill=(13, 18, 28, 175), radius=int(round(11 * s)),
                           border=(48, 60, 80, 140), border_width=1)
            idx_col = rgba(accent_hex, 255) if selected else rgba("#67788f", 255)
            draw_text(surface, f"{i + 1:02d}", f_idx, idx_col,
                      (rect.x + int(round(22 * s)), rect.centery), anchor="midleft")
            draw_text(surface, label, f_item, theme.TEXT if selected else rgba("#c8d5e6", 245),
                      (rect.x + int(round(62 * s)), rect.y + int(round(9 * s))))
            desc = self._main_description(action, track)
            desc = theme.ellipsize(f_desc, desc, rect.w - int(round(88 * s)))
            draw_text(surface, desc, f_desc, rgba("#9fb2c9", 235) if selected else rgba("#7f92aa", 220),
                      (rect.x + int(round(62 * s)), rect.y + int(round(36 * s))))
            if selected:
                draw_text(surface, "\u203a", f_item, accent,
                          (rect.right - int(round(20 * s)), rect.centery), anchor="center")

        # ---- Track card --------------------------------------------------
        card = pygame.Rect(card_x, card_y, card_w, card_h)
        self._draw_track_card(surface, card, track, s, pulse, show_features=True)

        # ---- Footer ------------------------------------------------------
        fy = h - int(round(34 * s))
        self._draw_hint_line(surface, (("W/S", "Navigate"), ("ENTER", "Select"), ("MOUSE", "Click")),
                             w - margin, fy, s, accent_hex)
        f_ver = theme.get_font(10 * s, mono=True)
        draw_text(surface, "v1.0", f_ver, rgba("#67788f", 220), (margin, fy), anchor="midleft")

    @staticmethod
    def _main_description(action: str, track: BaseTrack) -> str:
        if action == "manual":
            return f"Drive manually on {track.display_name} - beat your best lap"
        if action == "tracks":
            return "Browse the 3 circuits, compare stats and pick your map"
        if action == "sim":
            return "Watch the autonomous driver lap the circuit"
        if action == "settings":
            return "Camera, overlays, HUD and debug options"
        return "Exit to desktop"

    def _draw_track_card(
        self, surface: pygame.Surface, card: pygame.Rect, track: BaseTrack, s: float, pulse: float,
        show_features: bool = False,
    ) -> None:
        colors = track.colors
        accent_hex = colors["ui_accent"]
        accent = hex_to_rgb(accent_hex)
        draw_panel(surface, card, fill=(12, 17, 27, 228), radius=int(round(16 * s)),
                   border=rgba(accent_hex, 120), border_width=1)
        pad = int(round(20 * s))
        x0 = card.x + pad
        x1 = card.right - pad
        y = card.y + int(round(16 * s))

        f_label = theme.get_font(9.5 * s, bold=True)
        draw_text(surface, "CURRENT TRACK", f_label, rgba("#8fa1b8", 255), (x0, y))
        diff = track.difficulty
        diff_col = theme.DIFFICULTY_COLORS.get(diff, accent)
        f_pill = theme.get_font(10 * s, bold=True)
        draw_pill(surface, diff.upper(), f_pill, (x1, y - int(round(2 * s))), fg=(12, 16, 22),
                  bg=rgba(diff_col, 228), anchor="topright", pad_x=int(round(9 * s)), pad_y=int(round(3 * s)))

        y += int(round(22 * s))
        f_name = theme.get_font(26 * s, bold=True)
        draw_text(surface, theme.ellipsize(f_name, track.display_name.upper(), card.w - 2 * pad), f_name,
                  theme.TEXT, (x0, y), shadow=True)
        y += int(round(40 * s))

        # Map preview.
        map_h = int(card.h * 0.39)
        map_rect = pygame.Rect(card.x + int(round(14 * s)), y, card.w - int(round(28 * s)), map_h)
        self._draw_track_preview(surface, map_rect, track, s, pulse)
        y = map_rect.bottom + int(round(16 * s))

        # Stats grid.
        summary = track.summary()
        cells = (
            ("LENGTH", f"{float(summary['length']) * KM_FACTOR:.2f} km"),
            ("ROAD WIDTH", f"{float(summary['road_width']):.0f} u"),
            ("CHECKPOINTS", f"{int(summary['checkpoints'])}"),
            ("TIGHTEST", f"R {float(summary['min_radius']):.0f}"),
        )
        cell_w = (card.w - 2 * pad) // len(cells)
        f_cell_l = theme.get_font(9 * s, bold=True)
        f_cell_v = theme.get_font(15 * s, bold=True, mono=True)
        for i, (label, value) in enumerate(cells):
            cx = x0 + i * cell_w
            draw_text(surface, label, f_cell_l, rgba("#8fa1b8", 235), (cx, y))
            draw_text(surface, value, f_cell_v, theme.TEXT, (cx, y + int(round(13 * s))))
        y += int(round(44 * s))

        # Description.
        f_desc = theme.get_font(12 * s)
        line_h = int(round(17 * s))
        desc_lines = wrap_text(f_desc, track.description, card.w - 2 * pad)
        max_lines = 3
        remaining = card.bottom - pad - y
        if show_features:
            feature_block = int(round(18 * s)) * min(4, len(track.features)) + int(round(12 * s))
            max_lines = max(1, (remaining - feature_block) // line_h)
        max_lines = min(max_lines, 4)
        if len(desc_lines) > max_lines:
            kept = desc_lines[:max_lines]
            kept[-1] = theme.ellipsize(f_desc, kept[-1] + " ...", card.w - 2 * pad)
            desc_lines = kept
        for line in desc_lines:
            draw_text(surface, line, f_desc, rgba("#a9b9cd", 235), (x0, y))
            y += line_h

        if show_features:
            y += int(round(6 * s))
            f_feat = theme.get_font(11.5 * s)
            footer_y = card.bottom - int(round(34 * s))
            for feat in track.features:
                if y + line_h > footer_y - int(round(6 * s)):
                    break
                theme.fill_circle(surface, x0 + int(round(4 * s)), y + int(round(line_h * 0.45)),
                                  max(1.6, 2.2 * s), rgba(accent_hex, 235))
                draw_text(surface, theme.ellipsize(f_feat, feat, card.w - 2 * pad - int(round(16 * s))),
                          f_feat, rgba("#c2d0e2", 235), (x0 + int(round(14 * s)), y))
                y += int(round(18 * s))
            # Card footer: track id and map index.
            pygame.draw.line(surface, (40, 52, 70), (x0, footer_y - int(round(7 * s))),
                             (x1, footer_y - int(round(7 * s))), 1)
            f_foot = theme.get_font(9.5 * s, bold=True, mono=True)
            draw_text(surface, f"ID  {track.key}", f_foot, rgba("#7f92aa", 230), (x0, footer_y))
            idx = self._index_of(track.key) + 1
            draw_text(surface, f"CIRCUIT {idx}/{len(self.tracks)}", f_foot, rgba(accent_hex, 225),
                      (x1, footer_y), anchor="topright")
        _ = accent

    # ------------------------------------------------------------------
    # Track selection
    # ------------------------------------------------------------------
    def _draw_tracks(self, surface: pygame.Surface) -> None:
        w, h = surface.get_size()
        s = self._scale(surface)
        track = self.current_track
        colors = track.colors
        accent_hex = colors["ui_accent"]
        self._background(surface, accent_hex)
        pulse = 0.5 + 0.5 * math.sin(self._time * 3.0)

        self._draw_title_block(surface, s, "TRACK SELECTION",
                               "Pick a circuit - each map has its own length, width, grip demands and scenery.",
                               accent_hex)

        margin = int(round(56 * s))
        gap = int(round(20 * s))
        n = len(self.tracks)
        card_w = int((w - 2 * margin - (n - 1) * gap) / n)
        card_y = int(round(132 * s))
        card_h = h - card_y - int(round(118 * s))

        f_label = theme.get_font(9.5 * s, bold=True)
        f_name = theme.get_font(23 * s, bold=True)
        f_pill = theme.get_font(10 * s, bold=True)
        f_desc = theme.get_font(11.5 * s)
        line_h = int(round(16 * s))
        self._rects_tracks = []
        for i, tr in enumerate(self.tracks):
            tr_colors = tr.colors
            tr_accent_hex = tr_colors["ui_accent"]
            tr_accent = hex_to_rgb(tr_accent_hex)
            rect = pygame.Rect(margin + i * (card_w + gap), card_y, card_w, card_h)
            self._rects_tracks.append(rect)
            selected = i == self.track_index
            hovered = rect.collidepoint(self._mouse)
            if selected:
                glow_pad = int(round(4 * s + 2 * s * pulse))
                draw_panel(surface, rect.inflate(glow_pad * 2, glow_pad * 2),
                           fill=(0, 0, 0, 0), radius=int(round(20 * s)),
                           border=rgba(tr_accent_hex, int(70 + 60 * pulse)), border_width=max(2, int(round(2 * s))))
                draw_panel(surface, rect, fill=(14, 20, 32, 238), radius=int(round(16 * s)),
                           border=rgba(tr_accent_hex, 235), border_width=max(1, int(round(2 * s))))
                top_bar = pygame.Rect(rect.x + int(round(24 * s)), rect.y, rect.w - int(round(48 * s)),
                                      max(3, int(round(3 * s))))
                draw_panel(surface, top_bar, fill=rgba(tr_accent_hex, 255), radius=2)
            else:
                draw_panel(surface, rect, fill=(12, 17, 27, 215), radius=int(round(16 * s)),
                           border=(rgba(tr_accent_hex, 110) if hovered else (48, 60, 80, 150)),
                           border_width=1)

            pad = int(round(16 * s))
            x0 = rect.x + pad
            x1 = rect.right - pad
            y = rect.y + int(round(14 * s))

            map_txt = f"MAP {i + 1:02d}"
            draw_text(surface, map_txt, f_label, rgba(tr_accent_hex, 255) if selected else rgba("#8fa1b8", 235), (x0, y))
            if selected:
                draw_pill(surface, "SELECTED", f_pill,
                          (x0 + f_label.size(map_txt)[0] + int(round(10 * s)), y - int(round(2 * s))),
                          fg=(10, 16, 22), bg=rgba(tr_accent_hex, 235),
                          pad_x=int(round(8 * s)), pad_y=int(round(2 * s)))
            diff = tr.difficulty
            diff_col = theme.DIFFICULTY_COLORS.get(diff, tr_accent)
            draw_pill(surface, diff.upper(), f_pill, (x1, y - int(round(2 * s))), fg=(12, 16, 22),
                      bg=rgba(diff_col, 228), anchor="topright", pad_x=int(round(9 * s)), pad_y=int(round(3 * s)))
            y += int(round(20 * s))

            name_font = f_name
            name = theme.ellipsize(name_font, tr.display_name.upper(), rect.w - 2 * pad)
            draw_text(surface, name, name_font, theme.TEXT, (x0, y), shadow=True)
            y += int(round(34 * s))

            map_h = int(card_h * 0.40)
            map_rect = pygame.Rect(rect.x + int(round(12 * s)), y, rect.w - int(round(24 * s)), map_h)
            self._draw_track_preview(surface, map_rect, tr, s, pulse)
            y = map_rect.bottom + int(round(12 * s))

            # Description (up to 3 lines).
            desc_lines = wrap_text(f_desc, tr.description, rect.w - 2 * pad)
            max_lines = 3
            if len(desc_lines) > max_lines:
                kept = desc_lines[:max_lines]
                kept[-1] = theme.ellipsize(f_desc, kept[-1] + " ...", rect.w - 2 * pad)
                desc_lines = kept
            for line in desc_lines:
                draw_text(surface, line, f_desc, rgba("#a9b9cd", 232), (x0, y))
                y += line_h

            # Stats row pinned to the card bottom.
            summary = tr.summary()
            cells = (
                ("LENGTH", f"{float(summary['length']) * KM_FACTOR:.2f} km"),
                ("WIDTH", f"{float(summary['road_width']):.0f} u"),
                ("CHECKPOINTS", f"{int(summary['checkpoints'])}"),
                ("TIGHTEST", f"R {float(summary['min_radius']):.0f}"),
            )
            stat_y = rect.bottom - int(round(52 * s))
            # Feature bullets fill the space between description and stats.
            f_feat = theme.get_font(11 * s)
            y += int(round(6 * s))
            for feat in tr.features:
                if y + line_h > stat_y - int(round(16 * s)):
                    break
                theme.fill_circle(surface, x0 + int(round(4 * s)), y + int(round(line_h * 0.45)),
                                  max(1.6, 2.1 * s), rgba(tr_accent_hex, 230))
                draw_text(surface, theme.ellipsize(f_feat, feat, rect.w - 2 * pad - int(round(14 * s))),
                          f_feat, rgba("#b9c8da", 232), (x0 + int(round(13 * s)), y))
                y += int(round(16 * s))
            sep = pygame.Rect(x0, stat_y - int(round(8 * s)), rect.w - 2 * pad, 1)
            pygame.draw.rect(surface, (50, 63, 84), sep)
            cell_w = (rect.w - 2 * pad) // len(cells)
            f_cell_l = theme.get_font(8.5 * s, bold=True)
            f_cell_v = theme.get_font(13 * s, bold=True, mono=True)
            for j, (label, value) in enumerate(cells):
                cx = x0 + j * cell_w
                draw_text(surface, label, f_cell_l, rgba("#8fa1b8", 230), (cx, stat_y))
                draw_text(surface, value, f_cell_v, theme.TEXT, (cx, stat_y + int(round(12 * s))))
            _ = tr_accent

        # ---- Buttons + hints --------------------------------------------
        btn_y = h - int(round(86 * s))
        btn_h = int(round(42 * s))
        f_btn = theme.get_font(14 * s, bold=True)
        drive_w = int(round(176 * s))
        back_w = int(round(118 * s))
        self._btn_drive = pygame.Rect(margin, btn_y, drive_w, btn_h)
        self._btn_back = pygame.Rect(margin + drive_w + int(round(10 * s)), btn_y, back_w, btn_h)
        drive_hover = self._btn_drive.collidepoint(self._mouse)
        draw_panel(surface, self._btn_drive,
                   fill=rgba(mix(accent_hex, "#ffffff", 0.14 if drive_hover else 0.0), 255),
                   radius=int(round(10 * s)), border=rgba("#ffffff", 60), border_width=1)
        draw_text(surface, "DRIVE", f_btn, (8, 12, 18), self._btn_drive.center, anchor="center")
        back_hover = self._btn_back.collidepoint(self._mouse)
        draw_panel(surface, self._btn_back, fill=(22, 30, 44, 235) if back_hover else (15, 21, 32, 220),
                   radius=int(round(10 * s)), border=(70, 86, 110, 190), border_width=1)
        draw_text(surface, "BACK", f_btn, rgba("#d6e2f0", 245), self._btn_back.center, anchor="center")

        self._draw_hint_line(surface, (("A/D", "Switch"), ("ENTER", "Drive"), ("ESC", "Back")),
                             w - margin, btn_y + btn_h // 2, s, accent_hex)

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------
    def _draw_settings(self, surface: pygame.Surface) -> None:
        w, h = surface.get_size()
        s = self._scale(surface)
        track = self.current_track
        colors = track.colors
        accent_hex = colors["ui_accent"]
        accent = hex_to_rgb(accent_hex)
        self._background(surface, accent_hex)

        self._draw_title_block(surface, s, "SETTINGS",
                               "Changes apply immediately and are kept while the game is running.",
                               accent_hex)

        margin = int(round(56 * s))
        panel_w = int(min(700 * s, w - 2 * margin))
        panel_x = (w - panel_w) // 2
        top = int(round(132 * s))
        row_h = int(round(44 * s))
        pad_y = int(round(14 * s))
        panel_h = pad_y * 2 + row_h * len(SETTINGS_ROWS)
        panel = pygame.Rect(panel_x, top, panel_w, panel_h)
        draw_panel(surface, panel, fill=(12, 17, 27, 228), radius=int(round(16 * s)),
                   border=rgba(accent_hex, 110), border_width=1)

        f_lbl = theme.get_font(14 * s, bold=True)
        f_val = theme.get_font(13 * s, bold=True, mono=True)
        f_val_small = theme.get_font(11 * s, bold=True)
        self._rects_settings = []
        for i, (label, attr, kind) in enumerate(SETTINGS_ROWS):
            rect = pygame.Rect(panel.x + int(round(10 * s)), panel.y + pad_y + i * row_h,
                               panel.w - int(round(20 * s)), row_h - int(round(4 * s)))
            self._rects_settings.append(rect)
            selected = i == self.settings_index
            if selected:
                draw_panel(surface, rect, fill=rgba(accent_hex, 30), radius=int(round(9 * s)),
                           border=rgba(accent_hex, 150), border_width=1)
                side = pygame.Rect(rect.x, rect.y + int(round(8 * s)), max(3, int(round(4 * s))),
                                   rect.h - int(round(16 * s)))
                draw_panel(surface, side, fill=rgba(accent_hex, 255), radius=2)
            elif i > 0:
                pygame.draw.line(surface, (34, 44, 60), (rect.x + int(round(8 * s)), rect.y - int(round(2 * s))),
                                 (rect.right - int(round(8 * s)), rect.y - int(round(2 * s))), 1)

            lx = rect.x + int(round(20 * s))
            cy = rect.centery
            draw_text(surface, label, f_lbl, theme.TEXT if selected else rgba("#c2d0e2", 240),
                      (lx, cy), anchor="midleft")

            rx = rect.right - int(round(18 * s))
            if kind == "choice":
                value = str(getattr(self.settings, attr))
                draw_text(surface, "\u2039", f_val, rgba(accent_hex, 220), (rx - int(round(124 * s)), cy), anchor="midleft")
                draw_text(surface, value.upper(), f_val, rgba(accent_hex, 255), (rx - int(round(14 * s)), cy), anchor="midright")
                draw_text(surface, "\u203a", f_val, rgba(accent_hex, 220), (rx, cy), anchor="midright")
            elif kind == "range":
                value = f"{int(round(float(getattr(self.settings, attr)) * 100))}%"
                draw_text(surface, "\u2039", f_val, rgba(accent_hex, 220), (rx - int(round(124 * s)), cy), anchor="midleft")
                draw_text(surface, value, f_val, rgba(accent_hex, 255), (rx - int(round(14 * s)), cy), anchor="midright")
                draw_text(surface, "\u203a", f_val, rgba(accent_hex, 220), (rx, cy), anchor="midright")
            elif kind == "bool":
                on = bool(getattr(self.settings, attr))
                sw_w = int(round(44 * s))
                sw_h = int(round(22 * s))
                sw = pygame.Rect(rx - sw_w, int(round(cy - sw_h * 0.5)), sw_w, sw_h)
                switch_col = accent if on else (36, 46, 62)
                draw_panel(surface, sw, fill=rgba(switch_col, 255), radius=sw_h // 2,
                           border=rgba(accent_hex, 150 if on else 80), border_width=1)
                knob_r = sw_h * 0.5 - max(2, int(round(3 * s)))
                kx = (sw.right - max(2, int(round(3 * s))) - knob_r) if on else (sw.x + max(2, int(round(3 * s))) + knob_r)
                theme.fill_circle(surface, kx, sw.centery, knob_r, (255, 255, 255) if on else (170, 184, 204))
                draw_text(surface, "ON" if on else "OFF", f_val_small,
                          rgba(accent_hex, 255) if on else rgba("#7f92aa", 235),
                          (sw.x - int(round(12 * s)), cy), anchor="midright")
            else:
                draw_text(surface, "PRESS ENTER", f_val_small, rgba(accent_hex, 235) if selected else rgba("#8fa1b8", 220),
                          (rx, cy), anchor="midright")

        # Footer hints.
        fy = min(h - int(round(34 * s)), panel.bottom + int(round(34 * s)))
        self._draw_hint_line(surface, (("W/S", "Move"), ("A/D", "Change"), ("ENTER", "Toggle"), ("ESC", "Back")),
                             w - margin, fy, s, accent_hex)
        draw_text(surface, "Camera: follow / overview / fixed - zoom 70%..145%", theme.get_font(10.5 * s, mono=True),
                  rgba("#7f92aa", 220), (margin, fy), anchor="midleft")
        _ = accent

    # ------------------------------------------------------------------
    # Pause overlay
    # ------------------------------------------------------------------
    def _draw_pause(self, surface: pygame.Surface) -> None:
        w, h = surface.get_size()
        s = self._scale(surface)
        track = self.current_track
        colors = track.colors
        accent_hex = colors["ui_accent"]
        accent = hex_to_rgb(accent_hex)
        pulse = 0.5 + 0.5 * math.sin(self._time * 3.0)

        overlay = pygame.Surface((w, h), pygame.SRCALPHA)
        overlay.fill((4, 6, 10, 176))
        surface.blit(overlay, (0, 0))

        panel_w = int(min(430 * s, w - 60 * s))
        item_h = int(round(50 * s))
        item_gap = int(round(7 * s))
        header_h = int(round(120 * s))
        footer_h = int(round(46 * s))
        panel_h = header_h + len(PAUSE_ITEMS) * (item_h + item_gap) - item_gap + footer_h + int(round(24 * s))
        panel = pygame.Rect((w - panel_w) // 2, (h - panel_h) // 2, panel_w, panel_h)
        draw_panel(surface, panel.inflate(int(round(10 * s)), int(round(10 * s))),
                   fill=(0, 0, 0, 0), radius=int(round(22 * s)),
                   border=rgba(accent_hex, int(90 + 70 * pulse)), border_width=max(1, int(round(2 * s))))
        draw_panel(surface, panel, fill=(11, 16, 26, 242), radius=int(round(18 * s)),
                   border=rgba(accent_hex, 150), border_width=1)

        f_title = theme.get_font(34 * s, bold=True)
        draw_text(surface, "PAUSED", f_title, theme.TEXT, (panel.centerx, panel.y + int(round(20 * s))),
                  anchor="midtop", shadow=True)
        diff = track.difficulty
        diff_col = theme.DIFFICULTY_COLORS.get(diff, accent)
        f_pill = theme.get_font(10 * s, bold=True)
        name_txt = track.display_name.upper()
        sub_w = f_pill.size(name_txt)[0] + f_pill.size(diff.upper())[0] + int(round(46 * s))
        sub_x = panel.centerx - sub_w // 2
        sub_y = panel.y + int(round(68 * s))
        r = draw_pill(surface, name_txt, f_pill, (sub_x, sub_y), fg=rgba(accent_hex, 255), bg=rgba(accent_hex, 30),
                      pad_x=int(round(9 * s)), pad_y=int(round(3 * s)), border=rgba(accent_hex, 150))
        draw_pill(surface, diff.upper(), f_pill, (r.right + int(round(6 * s)), sub_y), fg=(12, 16, 22),
                  bg=rgba(diff_col, 228), pad_x=int(round(9 * s)), pad_y=int(round(3 * s)))

        f_item = theme.get_font(17 * s, bold=True)
        f_idx = theme.get_font(10 * s, bold=True, mono=True)
        self._rects_pause = []
        y = panel.y + header_h
        for i, (label, action) in enumerate(PAUSE_ITEMS):
            rect = pygame.Rect(panel.x + int(round(22 * s)), y + i * (item_h + item_gap),
                               panel.w - int(round(44 * s)), item_h)
            self._rects_pause.append(rect)
            selected = i == self.pause_index
            if selected:
                draw_panel(surface, rect, fill=rgba(accent_hex, 42), radius=int(round(10 * s)),
                           border=rgba(accent_hex, 210), border_width=max(1, int(round(1.5 * s))))
                side = pygame.Rect(rect.x, rect.y + int(round(9 * s)), max(3, int(round(4 * s))),
                                   rect.h - int(round(18 * s)))
                draw_panel(surface, side, fill=rgba(accent_hex, 255), radius=2)
            else:
                draw_panel(surface, rect, fill=(16, 22, 34, 200), radius=int(round(10 * s)),
                           border=(46, 58, 78, 150), border_width=1)
            draw_text(surface, f"{i + 1:02d}", f_idx, rgba(accent_hex, 255) if selected else rgba("#67788f", 255),
                      (rect.x + int(round(20 * s)), rect.centery), anchor="midleft")
            draw_text(surface, label, f_item, theme.TEXT if selected else rgba("#c2d0e2", 240),
                      (rect.x + int(round(56 * s)), rect.centery), anchor="midleft")
            if selected:
                draw_text(surface, "\u203a", f_item, accent, (rect.right - int(round(18 * s)), rect.centery), anchor="center")

        fy = panel.bottom - int(round(26 * s))
        self._draw_hint_line(surface, (("W/S", "Move"), ("ENTER", "Select"), ("ESC", "Resume")),
                             panel.right - int(round(26 * s)), fy, s, accent_hex)
        _ = colors

    # ------------------------------------------------------------------
    # Public draw
    # ------------------------------------------------------------------
    def draw(self, surface: pygame.Surface) -> None:
        if self.screen == "main":
            self._draw_main(surface)
        elif self.screen == "tracks":
            self._draw_tracks(surface)
        elif self.screen == "settings":
            self._draw_settings(surface)
        elif self.screen == "pause":
            self._draw_pause(surface)
        else:
            self.open_main()
            self._draw_main(surface)
