"""Pure-math geometry helpers shared by tracks, sensors and physics."""
from __future__ import annotations

import math
from typing import Iterable, Sequence, Tuple

import numpy as np

TAU = 2.0 * math.pi


# ---------------------------------------------------------------------------
# Scalar helpers
# ---------------------------------------------------------------------------
def clamp(value: float, low: float, high: float) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


def wrap_angle(angle: float) -> float:
    """Wrap an angle (radians) to the interval [-pi, pi)."""
    return (angle + math.pi) % TAU - math.pi


def angle_difference(target: float, source: float) -> float:
    """Shortest signed rotation from ``source`` to ``target``."""
    return wrap_angle(target - source)


def move_toward(current: float, target: float, max_delta: float) -> float:
    delta = target - current
    if abs(delta) <= max_delta:
        return target
    return current + math.copysign(max_delta, delta)


def heading_vector(heading: float) -> Tuple[float, float]:
    """Forward unit vector for a heading (radians, clockwise on screen)."""
    return math.cos(heading), math.sin(heading)


def right_vector(heading: float) -> Tuple[float, float]:
    """Right-hand unit vector (90 degrees clockwise from forward)."""
    return -math.sin(heading), math.cos(heading)


def right_normal(tangent: Sequence[float]) -> np.ndarray:
    """Right-hand normal of a 2D tangent vector."""
    return np.array([-tangent[1], tangent[0]], dtype=float)


# ---------------------------------------------------------------------------
# Polygons
# ---------------------------------------------------------------------------
def polygon_signed_area(points: np.ndarray) -> float:
    pts = np.asarray(points, dtype=float)
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def polygon_area(points: np.ndarray) -> float:
    return abs(polygon_signed_area(points))


# ---------------------------------------------------------------------------
# Splines and polylines
# ---------------------------------------------------------------------------
def catmull_rom_closed(
    control_points: Sequence[Sequence[float]],
    samples_per_segment: int = 24,
    alpha: float = 0.5,
) -> np.ndarray:
    """Sample a closed centripetal Catmull-Rom spline through control points."""
    points = np.asarray(control_points, dtype=float)
    n = len(points)
    out = []
    for i in range(n):
        p0 = points[(i - 1) % n]
        p1 = points[i]
        p2 = points[(i + 1) % n]
        p3 = points[(i + 2) % n]

        def knot(ti: float, pa: np.ndarray, pb: np.ndarray) -> float:
            return ti + max(float(np.linalg.norm(pb - pa)), 1e-6) ** alpha

        t0 = 0.0
        t1 = knot(t0, p0, p1)
        t2 = knot(t1, p1, p2)
        t3 = knot(t2, p2, p3)
        t = np.linspace(t1, t2, samples_per_segment, endpoint=False)[:, None]

        a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3

        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3

        c = (t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2
        out.append(c)
    return np.vstack(out)


def resample_closed_polyline(
    polyline: np.ndarray, spacing: float
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Resample a closed polyline at (approximately) uniform arc spacing.

    Returns ``(points, arc_positions, total_length)`` where ``arc_positions``
    is the cumulative arc length of each returned point.
    """
    pts = np.asarray(polyline, dtype=float)
    closed = np.vstack([pts, pts[:1]])
    deltas = np.diff(closed, axis=0)
    seg_lengths = np.hypot(deltas[:, 0], deltas[:, 1])
    keep = np.concatenate([[True], seg_lengths > 1e-9])
    closed = closed[keep]
    if len(closed) < 4:
        raise ValueError("Polyline is degenerate")
    deltas = np.diff(closed, axis=0)
    seg_lengths = np.hypot(deltas[:, 0], deltas[:, 1])
    cumulative = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    total = float(cumulative[-1])
    count = max(8, int(round(total / spacing)))
    step = total / count
    arcs = np.arange(count, dtype=float) * step
    x = np.interp(arcs, cumulative, closed[:, 0])
    y = np.interp(arcs, cumulative, closed[:, 1])
    points = np.column_stack([x, y])
    return points, arcs, total


def closed_tangents(points: np.ndarray) -> np.ndarray:
    """Unit tangent vectors (central difference) for a closed polyline."""
    pts = np.asarray(points, dtype=float)
    prev_pts = np.roll(pts, 1, axis=0)
    next_pts = np.roll(pts, -1, axis=0)
    d = next_pts - prev_pts
    lengths = np.hypot(d[:, 0], d[:, 1])
    lengths[lengths < 1e-9] = 1.0
    return d / lengths[:, None]


def closed_normals(tangents: np.ndarray) -> np.ndarray:
    return np.column_stack([-tangents[:, 1], tangents[:, 0]])


def point_at_arc(
    points: np.ndarray, arc_positions: np.ndarray, total: float, arc: float
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Interpolate a position and unit tangent at a given arc length."""
    arc = arc % total
    idx = int(np.searchsorted(arc_positions, arc, side="right") - 1)
    idx = idx % len(points)
    nxt = (idx + 1) % len(points)
    a = points[idx]
    b = points[nxt]
    seg_vec = b - a
    seg_len = float(np.hypot(seg_vec[0], seg_vec[1]))
    t = 0.0 if seg_len < 1e-9 else (arc - arc_positions[idx]) / seg_len
    t = clamp(t, 0.0, 1.0)
    pos = a + t * seg_vec
    tangent = seg_vec / seg_len if seg_len > 1e-9 else np.array([1.0, 0.0])
    return pos, tangent, idx


def closed_polyline_curvature(
    points: np.ndarray, tangents: np.ndarray, total: float
) -> np.ndarray:
    """Signed curvature per vertex. Positive means turning right on screen."""
    n = len(points)
    spacing = total / n
    angles = np.arctan2(tangents[:, 1], tangents[:, 0])
    diff = (np.roll(angles, -1) - np.roll(angles, 1) + np.pi) % TAU - np.pi
    return diff / (2.0 * spacing)


def smooth_closed(values: np.ndarray, window: int) -> np.ndarray:
    """Moving average on a closed 1D array."""
    values = np.asarray(values, dtype=float)
    window = max(1, int(window))
    if window == 1:
        return values.copy()
    kernel = np.ones(window) / window
    extended = np.concatenate([values[-window:], values, values[:window]])
    return np.convolve(extended, kernel, mode="same")[window:-window]


def closed_polyline_length(points: np.ndarray) -> float:
    pts = np.asarray(points, dtype=float)
    d = np.roll(pts, -1, axis=0) - pts
    return float(np.sum(np.hypot(d[:, 0], d[:, 1])))
