"""Track validation: geometry sanity checks used by tests and tools."""
from __future__ import annotations

import math
from typing import Dict, List

import numpy as np

from rl_racing.tracks.base_track import BaseTrack
from rl_racing.utils.collision import (
    min_nonlocal_distance,
    point_in_polygon,
    polyline_self_intersections,
)
from rl_racing.utils.geometry import angle_difference, point_at_arc, polygon_area


class TrackValidationError(ValueError):
    """Raised when a track fails validation."""


def _polylines_intersect(a: np.ndarray, b: np.ndarray, eps: float = 1e-9) -> bool:
    """True if any segment of closed polyline ``a`` intersects ``b``."""
    a2 = np.roll(a, -1, axis=0)
    b2 = np.roll(b, -1, axis=0)
    ax, ay = a[:, 0][:, None], a[:, 1][:, None]
    bx, by = a2[:, 0][:, None], a2[:, 1][:, None]
    cx, cy = b[:, 0][None, :], b[:, 1][None, :]
    dx, dy = b2[:, 0][None, :], b2[:, 1][None, :]
    o1 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    o2 = (bx - ax) * (dy - ay) - (by - ay) * (dx - ax)
    o3 = (dx - cx) * (ay - cy) - (dy - cy) * (ax - cx)
    o4 = (dx - cx) * (by - cy) - (dy - cy) * (bx - cx)
    proper = (
        ((o1 > eps) & (o2 < -eps) | (o1 < -eps) & (o2 > eps))
        & ((o3 > eps) & (o4 < -eps) | (o3 < -eps) & (o4 > eps))
    )
    if np.any(proper):
        return True
    # Collinear / endpoint touching.
    rxs = bx - ax
    rys = by - ay
    sx = dx - cx
    sy = dy - cy
    denom = rxs * sy - rys * sx
    qpx = cx - ax
    qpy = cy - ay
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (qpx * sy - qpy * sx) / denom
        u = (qpx * rys - qpy * rxs) / denom
        touch = (
            (np.abs(denom) > 1e-12)
            & (t >= -1e-7)
            & (t <= 1 + 1e-7)
            & (u >= -1e-7)
            & (u <= 1 + 1e-7)
        )
    return bool(np.any(touch))


def _clearance_window(track: BaseTrack, min_radius: float) -> int:
    """Arc window (in segments) that separates 'same bend' from 'other part'.

    Two points on a bend of radius R only start to be 'opposite legs' of a
    U-turn once they are about pi*R apart along the centerline.
    """
    return max(8, int(math.floor(math.pi * min_radius / max(track.spacing, 1e-6))) - 1)


def validation_metrics(track: BaseTrack) -> Dict[str, float]:
    curv = np.abs(track.curvature)
    min_radius = 1.0 / max(1e-9, float(curv.max()))
    window = _clearance_window(track, min_radius)
    clearance = min_nonlocal_distance(track.centerline, window)
    return {
        "length": track.length,
        "min_radius": min_radius,
        "clearance": clearance,
        "half_width": track.half_width,
        "inner_area": float(abs(polygon_area(track.inner_boundary))),
        "outer_area": float(abs(polygon_area(track.outer_boundary))),
        "points": float(track.n_points),
    }


def validate_track(
    track: BaseTrack,
    *,
    clearance_extra: float = None,  # type: ignore[assignment]
    radius_factor: float = 1.10,
) -> List[str]:
    """Validate a track. Returns a list of human readable errors (empty == ok)."""
    errors: List[str] = []
    pts = track.centerline
    n = len(pts)
    if n < 64:
        errors.append(f"centerline has too few points ({n})")
    if not np.all(np.isfinite(pts)):
        errors.append("centerline contains non-finite values")
    if not np.allclose(pts[0], np.roll(pts, -1, axis=0)[-1], atol=1e-6):
        # closed polylines are implicit; check positive length
        pass
    if track.length <= 0:
        errors.append("track length must be positive")
        return errors

    # Curvature / road width feasibility.
    curv = np.abs(track.curvature)
    min_radius = 1.0 / max(1e-9, float(curv.max()))
    if min_radius < track.half_width * radius_factor:
        errors.append(
            f"minimum curvature radius {min_radius:.1f} is too tight for half width "
            f"{track.half_width:.1f} (need >= {track.half_width * radius_factor:.1f})"
        )

    # Closed polygons must be simple.
    for name, poly in (("centerline", pts), ("outer boundary", track.outer_boundary),
                       ("inner boundary", track.inner_boundary)):
        hits = polyline_self_intersections(poly, closed=True, ignore_neighbors=2, limit=3)
        if hits:
            errors.append(f"{name} self-intersects at segment pairs {hits}")

    # Boundaries must be separate and ordered (inner inside outer).
    if _polylines_intersect(track.outer_boundary, track.inner_boundary):
        errors.append("inner and outer boundaries intersect")
    inner_inside = all(point_in_polygon(float(p[0]), float(p[1]), track.outer_boundary)
                       for p in track.inner_boundary[:: max(1, n // 24)])
    if not inner_inside:
        errors.append("inner boundary is not contained in outer boundary")
    inner_area = abs(polygon_area(track.inner_boundary))
    outer_area = abs(polygon_area(track.outer_boundary))
    if inner_area <= 0 or outer_area <= inner_area:
        errors.append("invalid road area (inner polygon must be enclosed by outer polygon)")
    if inner_area >= 0.95 * outer_area:
        errors.append("road band is degenerate (inner area nearly equals outer area)")

    # The road must not touch itself on different parts of the circuit.
    window = _clearance_window(track, min_radius)
    clearance = min_nonlocal_distance(pts, window)
    extra = 0.15 * track.half_width if clearance_extra is None else float(clearance_extra)
    required = 2.0 * track.half_width + extra
    if clearance < required:
        errors.append(
            f"non-adjacent track sections are too close: clearance {clearance:.1f} < {required:.1f}"
        )

    # Spawn validity.
    sx, sy, heading = track.spawn_pose(0.0, 0.0)
    prog = track.progress(sx, sy)
    if not track.on_track_polygon(sx, sy):
        errors.append("spawn position is not on the track")
    if prog.distance > 1e-3:
        errors.append(f"spawn is not on the centerline (distance {prog.distance:.3f})")
    if abs(angle_difference(heading, prog.tangent_angle)) > 1e-3:
        errors.append("spawn heading is not aligned with the track direction")
    if not track.is_drivable(sx, sy, margin=0.0):
        errors.append("spawn is not drivable")

    # Checkpoint ordering and placement.
    m = int(track.checkpoint_count)
    if len(track.checkpoint_arcs) != m:
        errors.append("checkpoint count mismatch")
    if m < 3:
        errors.append("at least 3 checkpoints are required")
    if len(track.gates) != m + 1:
        errors.append("gate list has wrong length")
    arcs = track.checkpoint_arcs
    if np.any(np.diff(arcs) <= 0):
        errors.append("checkpoint arcs are not strictly increasing")
    if np.any(arcs <= 0) or np.any(arcs >= track.length):
        errors.append("checkpoint arc outside track bounds")
    for k, gate in enumerate(track.gates):
        pos, tan, _ = point_at_arc(track.centerline, track.arc_lengths, track.length, gate.arc)
        if float(np.linalg.norm(pos - gate.position)) > 1e-6:
            errors.append(f"gate {k} center is not on the centerline")
        if not np.allclose(tan, gate.tangent, atol=1e-6):
            errors.append(f"gate {k} tangent does not match the centerline")
        if not np.isclose(float(np.dot(gate.normal, gate.normal)), 1.0, atol=1e-6):
            errors.append(f"gate {k} normal is not a unit vector")
        # Gate endpoints sit on the road boundaries.
        for side in (-1.0, 1.0):
            p = gate.position + side * gate.normal * track.half_width
            d = track.progress(float(p[0]), float(p[1])).distance
            if not (track.half_width * 0.85 <= d <= track.half_width * 1.15):
                errors.append(f"gate {k} endpoint is not on the road boundary")
    return errors


def assert_valid_track(track: BaseTrack) -> None:
    errors = validate_track(track)
    if errors:
        raise TrackValidationError(f"Track '{track.key}' failed validation:\n- " + "\n- ".join(errors))
