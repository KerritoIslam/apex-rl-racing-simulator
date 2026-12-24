"""Shared UI theme: colors, font loading, text, panels and anti-aliased drawing helpers."""
from __future__ import annotations

import math
from typing import Dict, Iterable, Optional, Sequence, Tuple

import pygame
import pygame.gfxdraw

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
BG = (7, 10, 16)
BG_DEEP = (4, 6, 10)
PANEL = (13, 18, 28)
PANEL_LIGHT = (22, 30, 44)
PANEL_HOVER = (28, 38, 56)
BORDER = (54, 68, 90)
TEXT = (236, 242, 250)
TEXT_DIM = (150, 165, 186)
TEXT_FAINT = (98, 112, 134)
WHITE = (255, 255, 255)
RED = (255, 84, 100)
AMBER = (255, 186, 82)
GREEN = (84, 222, 140)
YELLOW = (255, 224, 102)
CYAN = (53, 208, 255)
VIOLET = (176, 107, 255)
BLUE = (74, 168, 255)

DIFFICULTY_COLORS = {
    "Easy": (84, 222, 140),
    "Medium": (255, 186, 82),
    "Hard": (255, 94, 164),
}

_FONT_PATHS: Dict[bool, Optional[str]] = {}
_FONT_CACHE: Dict[Tuple[int, bool, bool], pygame.font.Font] = {}


def hex_to_rgb(value: str | Sequence[int]) -> Tuple[int, int, int]:
    if not isinstance(value, str):
        return (int(value[0]), int(value[1]), int(value[2]))
    h = value.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def rgba(color: str | Sequence[int], alpha: int = 255) -> Tuple[int, int, int, int]:
    r, g, b = hex_to_rgb(color)
    return (r, g, b, int(alpha))


def mix(c1, c2, t: float) -> Tuple[int, int, int]:
    a = hex_to_rgb(c1)
    b = hex_to_rgb(c2)
    return (
        int(a[0] + (b[0] - a[0]) * t),
        int(a[1] + (b[1] - a[1]) * t),
        int(a[2] + (b[2] - a[2]) * t),
    )


def _font_path(mono: bool) -> Optional[str]:
    if mono in _FONT_PATHS:
        return _FONT_PATHS[mono]
    if mono:
        names = ["consolas", "cascadiamono", "cascadia mono", "couriernew",
                 "dejavusansmono", "liberationmono"]
    else:
        names = ["bahnschrift", "segoeui", "segoeuib", "verdana", "arial",
                 "dejavusans", "freesans", "freesansbold"]
    path = None
    for name in names:
        try:
            found = pygame.font.match_font(name)
        except Exception:
            found = None
        if found:
            path = found
            break
    _FONT_PATHS[mono] = path
    return path


def clear_font_cache() -> None:
    _FONT_PATHS.clear()
    _FONT_CACHE.clear()


def get_font(size: float, bold: bool = False, mono: bool = False) -> pygame.font.Font:
    px = max(8, int(round(size)))
    key = (px, bool(bold), bool(mono))
    font = _FONT_CACHE.get(key)
    if font is None:
        path = _font_path(mono)
        if path is not None:
            font = pygame.font.Font(path, px)
        else:
            font = pygame.font.Font(None, px + 4)
        if bold:
            font.set_bold(True)
        _FONT_CACHE[key] = font
    return font


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------
def render_text(font: pygame.font.Font, text: str, color, shadow: bool = False) -> pygame.Surface:
    img = font.render(str(text), True, color)
    if not shadow:
        return img
    sh = font.render(str(text), True, (0, 0, 0))
    out = pygame.Surface((img.get_width() + 2, img.get_height() + 2), pygame.SRCALPHA)
    sh.set_alpha(170)
    out.blit(sh, (1, 2))
    out.blit(img, (0, 0))
    return out


def draw_text(
    surface: pygame.Surface,
    text: str,
    font: pygame.font.Font,
    color,
    pos: Tuple[float, float],
    anchor: str = "topleft",
    shadow: bool = False,
) -> pygame.Rect:
    img = render_text(font, text, color, shadow)
    rect = img.get_rect()
    setattr(rect, anchor, (int(round(pos[0])), int(round(pos[1]))))
    surface.blit(img, rect.topleft)
    return rect


def ellipsize(font: pygame.font.Font, text: str, max_width: int) -> str:
    if font.size(text)[0] <= max_width:
        return text
    out = text
    while out and font.size(out + "...")[0] > max_width:
        out = out[:-1]
    return out.rstrip() + "..."


def format_time(seconds: Optional[float]) -> str:
    if seconds is None:
        return "--:--.---"
    if seconds < 0:
        seconds = 0.0
    minutes = int(seconds // 60)
    secs = seconds - minutes * 60
    return f"{minutes}:{secs:06.3f}"


# ---------------------------------------------------------------------------
# Panels / pills
# ---------------------------------------------------------------------------
def draw_panel(
    surface: pygame.Surface,
    rect,
    fill=(13, 18, 28, 205),
    radius: int = 12,
    border=None,
    border_width: int = 1,
) -> pygame.Rect:
    rect = pygame.Rect(rect)
    if rect.w <= 0 or rect.h <= 0:
        return rect
    layer = pygame.Surface(rect.size, pygame.SRCALPHA)
    pygame.draw.rect(layer, fill, layer.get_rect(), border_radius=radius)
    if border is not None:
        pygame.draw.rect(
            layer,
            border,
            layer.get_rect(),
            width=border_width,
            border_radius=radius,
        )
    surface.blit(layer, rect.topleft)
    return rect


def draw_pill(
    surface: pygame.Surface,
    text: str,
    font: pygame.font.Font,
    pos: Tuple[float, float],
    fg,
    bg,
    anchor: str = "topleft",
    pad_x: int = 8,
    pad_y: int = 3,
    border=None,
) -> pygame.Rect:
    tw, th = font.size(text)
    w = tw + pad_x * 2
    h = th + pad_y * 2
    rect = pygame.Rect(0, 0, w, h)
    setattr(rect, anchor, (int(round(pos[0])), int(round(pos[1]))))
    draw_panel(surface, rect, fill=bg, radius=h // 2, border=border)
    img = font.render(text, True, fg)
    surface.blit(img, (rect.x + pad_x, rect.y + (h - th) // 2))
    return rect


def draw_bar(
    surface: pygame.Surface,
    rect,
    fraction: float,
    fill_color,
    back_color=(30, 40, 56, 200),
    radius: Optional[int] = None,
) -> None:
    rect = pygame.Rect(rect)
    fraction = max(0.0, min(1.0, float(fraction)))
    radius = rect.h // 2 if radius is None else radius
    layer = pygame.Surface(rect.size, pygame.SRCALPHA)
    pygame.draw.rect(layer, back_color, layer.get_rect(), border_radius=radius)
    if fraction > 0.001:
        w = max(2, int(round(rect.w * fraction)))
        pygame.draw.rect(layer, fill_color, pygame.Rect(0, 0, w, rect.h), border_radius=radius)
    surface.blit(layer, rect.topleft)


# ---------------------------------------------------------------------------
# Anti-aliased geometry (works on opaque and SRCALPHA surfaces)
# ---------------------------------------------------------------------------
def _ipt(p) -> Tuple[int, int]:
    return (int(round(p[0])), int(round(p[1])))


def draw_thick_line_aa(
    surface: pygame.Surface,
    p0: Sequence[float],
    p1: Sequence[float],
    color,
    width: float,
    round_caps: bool = True,
) -> None:
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return
    half = max(0.5, width * 0.5)
    nx, ny = -dy / length * half, dx / length * half
    pts = [
        (int(round(x0 + nx)), int(round(y0 + ny))),
        (int(round(x1 + nx)), int(round(y1 + ny))),
        (int(round(x1 - nx)), int(round(y1 - ny))),
        (int(round(x0 - nx)), int(round(y0 - ny))),
    ]
    gfxdraw_filled_polygon(surface, pts, color)
    if round_caps and half >= 1.0:
        fill_circle(surface, x0, y0, half, color)
        fill_circle(surface, x1, y1, half, color)


def gfxdraw_filled_polygon(surface: pygame.Surface, pts, color) -> None:
    try:
        pygame.gfxdraw.aapolygon(surface, pts, color)
        pygame.gfxdraw.filled_polygon(surface, pts, color)
    except Exception:
        pygame.draw.polygon(surface, color, pts)


def fill_circle(surface: pygame.Surface, x: float, y: float, radius: float, color) -> None:
    r = int(round(radius))
    if r <= 0:
        return
    try:
        pygame.gfxdraw.filled_circle(surface, int(round(x)), int(round(y)), r, color)
        pygame.gfxdraw.aacircle(surface, int(round(x)), int(round(y)), r, color)
    except Exception:
        pygame.draw.circle(surface, color, (int(round(x)), int(round(y))), r)


def fill_ellipse(surface: pygame.Surface, cx: float, cy: float, rx: float, ry: float, color) -> None:
    rx_i, ry_i = int(round(rx)), int(round(ry))
    if rx_i <= 0 or ry_i <= 0:
        return
    try:
        pygame.gfxdraw.filled_ellipse(surface, int(round(cx)), int(round(cy)), rx_i, ry_i, color)
        pygame.gfxdraw.aaellipse(surface, int(round(cx)), int(round(cy)), rx_i, ry_i, color)
    except Exception:
        pygame.draw.ellipse(
            surface, color, pygame.Rect(int(cx - rx_i), int(cy - ry_i), 2 * rx_i, 2 * ry_i)
        )


def draw_polyline_aa(
    surface: pygame.Surface,
    points: Iterable[Sequence[float]],
    color,
    width: float = 1.5,
    closed: bool = False,
) -> None:
    pts = list(points)
    if len(pts) < 2:
        return
    for i in range(len(pts) - 1):
        draw_thick_line_aa(surface, pts[i], pts[i + 1], color, width)
    if closed:
        draw_thick_line_aa(surface, pts[-1], pts[0], color, width)
