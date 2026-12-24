"""Collision and ray-casting utilities (NumPy vectorised, rendering-free)."""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from .geometry import wrap_angle


# ---------------------------------------------------------------------------
# Geometry containers
# ---------------------------------------------------------------------------
class SegmentSet:
    """A set of boundary line segments stored as arrays for fast ray casts."""

    __slots__ = ("a", "vec", "b", "polygons")

    def __init__(self, segments_a: np.ndarray, segments_vec: np.ndarray):
        self.a = np.asarray(segments_a, dtype=float)
        self.vec = np.asarray(segments_vec, dtype=float)
        self.b = self.a + self.vec
        self.polygons: List[np.ndarray] = []

    @property
    def count(self) -> int:
        return len(self.a)

    @classmethod
    def empty(cls) -> "SegmentSet":
        return cls(np.zeros((0, 2)), np.zeros((0, 2)))

    @classmethod
    def from_polygons(cls, polygons: List[np.ndarray]) -> "SegmentSet":
        a_parts = []
        vec_parts = []
        for poly in polygons:
            poly = np.asarray(poly, dtype=float)
            nxt = np.roll(poly, -1, axis=0)
            a_parts.append(poly)
            vec_parts.append(nxt - poly)
        seg = cls(np.vstack(a_parts), np.vstack(vec_parts))
        seg.polygons = [np.asarray(p, dtype=float) for p in polygons]
        return seg


# ---------------------------------------------------------------------------
# Ray casting
# ---------------------------------------------------------------------------
def raycast_rays(
    origins: np.ndarray,
    directions: np.ndarray,
    segments: SegmentSet,
    max_range: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cast R rays against a set of segments.

    Args:
        origins: (R, 2) ray origins.
        directions: (R, 2) unit ray directions.
        segments: boundary segment set.
        max_range: maximum hit distance considered.

    Returns:
        distances: (R,) hit distance or ``inf`` when nothing was hit in range.
        hit_mask: (R,) bool array.
        points: (R, 2) hit points (``nan`` where no hit).
        seg_index: (R,) index of the hit segment (-1 where no hit).
    """
    origins = np.asarray(origins, dtype=float)
    directions = np.asarray(directions, dtype=float)
    n_rays = len(origins)
    distances = np.full(n_rays, np.inf, dtype=float)
    hit_mask = np.zeros(n_rays, dtype=bool)
    points = np.full((n_rays, 2), np.nan, dtype=float)
    seg_index = np.full(n_rays, -1, dtype=int)
    if segments.count == 0 or n_rays == 0:
        return distances, hit_mask, points, seg_index

    ax = segments.a[None, :, 0]
    ay = segments.a[None, :, 1]
    ex = segments.vec[None, :, 0]
    ey = segments.vec[None, :, 1]
    dx = directions[:, 0:1]
    dy = directions[:, 1:2]
    ox = origins[:, 0:1]
    oy = origins[:, 1:2]

    denom = dx * ey - dy * ex
    rel_x = ax - ox
    rel_y = ay - oy
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (rel_x * ey - rel_y * ex) / denom
        u = (rel_x * dy - rel_y * dx) / denom
    valid = (
        (np.abs(denom) > 1e-12)
        & np.isfinite(t)
        & np.isfinite(u)
        & (t >= 0.0)
        & (t <= max_range)
        & (u >= 0.0)
        & (u <= 1.0)
    )
    masked = np.where(valid, t, np.inf)
    best = np.argmin(masked, axis=1)
    best_t = masked[np.arange(n_rays), best]
    hit = np.isfinite(best_t)
    distances[hit] = best_t[hit]
    hit_mask[hit] = True
    seg_index[hit] = best[hit]
    points[hit] = origins[hit] + directions[hit] * best_t[hit, None]
    return distances, hit_mask, points, seg_index


# ---------------------------------------------------------------------------
# Point in polygon
# ---------------------------------------------------------------------------
def point_in_polygon(x: float, y: float, polygon: np.ndarray) -> bool:
    """Even-odd ray casting test for a single point."""
    poly = np.asarray(polygon, dtype=float)
    if len(poly) < 3:
        return False
    x1 = poly[:, 0]
    y1 = poly[:, 1]
    x2 = np.roll(x1, -1)
    y2 = np.roll(y1, -1)
    cond = (y1 > y) != (y2 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_int = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
    crossings = np.count_nonzero(cond & (x_int > x))
    return bool(crossings % 2 == 1)


def points_in_polygon(xs: np.ndarray, ys: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Vectorised point-in-polygon for many points."""
    poly = np.asarray(polygon, dtype=float)
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    if len(poly) < 3:
        return np.zeros(len(xs), dtype=bool)
    x1 = poly[:, 0][None, :]
    y1 = poly[:, 1][None, :]
    x2 = np.roll(poly[:, 0], -1)[None, :]
    y2 = np.roll(poly[:, 1], -1)[None, :]
    px = xs[:, None]
    py = ys[:, None]
    cond = (y1 > py) != (y2 > py)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_int = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
    hits = cond & (x_int > px)
    return (np.count_nonzero(hits, axis=1) % 2) == 1


# ---------------------------------------------------------------------------
# Segment intersection helpers (used by track validation)
# ---------------------------------------------------------------------------
def _orient(ax, ay, bx, by, cx, cy):
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def segments_proper_intersection(
    ax: float, ay: float, bx: float, by: float,
    cx: float, cy: float, dx: float, dy: float,
    eps: float = 1e-9,
) -> bool:
    """True when two segments cross properly (including endpoint touching)."""
    o1 = _orient(ax, ay, bx, by, cx, cy)
    o2 = _orient(ax, ay, bx, by, dx, dy)
    o3 = _orient(cx, cy, dx, dy, ax, ay)
    o4 = _orient(cx, cy, dx, dy, bx, by)
    if ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and (
        (o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)
    ):
        return True

    def on_segment(px, py, qx, qy, rx, ry):
        return (
            min(px, qx) - eps <= rx <= max(px, qx) + eps
            and min(py, qy) - eps <= ry <= max(py, qy) + eps
        )

    if abs(o1) <= eps and on_segment(ax, ay, bx, by, cx, cy):
        return True
    if abs(o2) <= eps and on_segment(ax, ay, bx, by, dx, dy):
        return True
    if abs(o3) <= eps and on_segment(cx, cy, dx, dy, ax, ay):
        return True
    if abs(o4) <= eps and on_segment(cx, cy, dx, dy, bx, by):
        return True
    return False


def polyline_self_intersections(
    points: np.ndarray, closed: bool = True, ignore_neighbors: int = 2, limit: int = 8
) -> List[Tuple[int, int]]:
    """Find proper crossings between non-adjacent segments of a polyline."""
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    m = n if closed else n - 1
    if m < 4:
        return []
    nxt = np.roll(pts, -1, axis=0)
    ax = pts[:m, 0]
    ay = pts[:m, 1]
    bx = nxt[:m, 0]
    by = nxt[:m, 1]
    b_vec_x = bx - ax
    b_vec_y = by - ay
    found: List[Tuple[int, int]] = []
    for i in range(m):
        j = np.arange(i + 1, m)
        if len(j) == 0:
            continue
        # Exclude adjacent segments (share a vertex) and wrap-around adjacency.
        diff = j - i
        mask = diff > ignore_neighbors
        if closed:
            wrap_gap = i + m - j
            mask &= wrap_gap > ignore_neighbors
        j = j[mask]
        if len(j) == 0:
            continue
        cx = ax[j]
        cy = ay[j]
        dx = bx[j]
        dy = by[j]
        o1 = (bx[i] - ax[i]) * (cy - ay[i]) - (by[i] - ay[i]) * (cx - ax[i])
        o2 = (bx[i] - ax[i]) * (dy - ay[i]) - (by[i] - ay[i]) * (dx - ax[i])
        o3 = (dx - cx) * (ay[i] - cy) - (dy - cy) * (ax[i] - cx)
        o4 = (dx - cx) * (by[i] - cy) - (dy - cy) * (bx[i] - cx)
        eps = 1e-7
        proper = ((o1 > eps) & (o2 < -eps) | (o1 < -eps) & (o2 > eps)) & (
            (o3 > eps) & (o4 < -eps) | (o3 < -eps) & (o4 > eps)
        )
        # Also treat nearly-collinear overlapping segments as invalid.
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = b_vec_x[i] * b_vec_y[j] - b_vec_y[i] * b_vec_x[j]
            rxs = (cx - ax[i])
            rys = (cy - ay[i])
            t = (rxs * b_vec_y[j] - rys * b_vec_x[j]) / denom
            u = (rxs * b_vec_y[i] - rys * b_vec_x[i]) / denom
            touch = (
                (np.abs(denom) > 1e-12)
                & (t >= -1e-9)
                & (t <= 1.0 + 1e-9)
                & (u >= -1e-9)
                & (u <= 1.0 + 1e-9)
            )
        hits = np.nonzero(proper | touch)[0]
        for h in hits:
            found.append((int(i), int(j[h])))
            if len(found) >= limit:
                return found
    return found


def min_nonlocal_distance(points: np.ndarray, window: int) -> float:
    """Minimum distance between points and non-neighbouring polyline segments."""
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    nxt = np.roll(pts, -1, axis=0)
    seg = nxt - pts
    seg_len2 = np.sum(seg * seg, axis=1)
    seg_len2[seg_len2 < 1e-12] = 1e-12
    best = float("inf")
    idx = np.arange(n)
    for i in range(n):
        diff = (idx - i) % n
        mask = (diff > window) & (n - diff > window)
        if not np.any(mask):
            continue
        a = pts[mask]
        e = seg[mask]
        l2 = seg_len2[mask]
        p = pts[i]
        t = np.clip(((p[0] - a[:, 0]) * e[:, 0] + (p[1] - a[:, 1]) * e[:, 1]) / l2, 0.0, 1.0)
        cx = a[:, 0] + t * e[:, 0]
        cy = a[:, 1] + t * e[:, 1]
        d = np.min(np.hypot(p[0] - cx, p[1] - cy))
        if d < best:
            best = float(d)
    return best


def angle_between_headings(a: float, b: float) -> float:
    return abs(wrap_angle(a - b))
