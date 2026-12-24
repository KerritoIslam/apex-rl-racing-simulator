"""Track framework: procedural closed-circuit geometry with boundaries,
checkpoints, progress projection and a validation routine.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from rl_racing.utils.collision import SegmentSet, point_in_polygon
from rl_racing.utils.geometry import (
    angle_difference,
    catmull_rom_closed,
    clamp,
    closed_normals,
    closed_polyline_curvature,
    closed_polyline_length,
    closed_tangents,
    point_at_arc,
    polygon_area,
    polygon_signed_area,
    resample_closed_polyline,
    smooth_closed,
)

# Reference curvature used when normalising the "curvature ahead" feature.
KAPPA_REFERENCE = 1.0 / 62.0

DEFAULT_COLORS: Dict[str, str] = {
    "terrain": "#0f2a1d",
    "terrain_alt": "#123222",
    "terrain_detail": "#1b4331",
    "terrain_detail_alt": "#0b2117",
    "road": "#2c3038",
    "road_dark": "#24272e",
    "road_light": "#353a44",
    "road_edge": "#181b20",
    "marking": "#d7dde5",
    "center_line": "#e6c84f",
    "accent": "#35d0ff",
    "boundary": "#e8edf2",
    "boundary_alt": "#35d0ff",
    "curb_a": "#eef2f6",
    "curb_b": "#d9435a",
    "arrow": "#b8c4d2",
    "finish_a": "#f4f6f9",
    "finish_b": "#14171c",
    "gate": "#35d0ff",
    "gate_done": "#5a6b7d",
    "gate_next": "#ffe066",
    "ui_accent": "#35d0ff",
    "ui_accent_2": "#b06bff",
    "minimap_bg": "#0b0e13",
    "minimap_road": "#445063",
    "minimap_accent": "#35d0ff",
    "glow": "#35d0ff",
}


@dataclass(frozen=True)
class Gate:
    """A checkpoint gate across the road."""

    index: int  # 0..checkpoint_count-1 are checkpoints, last one is the finish
    arc: float  # arc position of the gate center on the centerline (finish == 0)
    position: np.ndarray
    tangent: np.ndarray
    normal: np.ndarray  # right-hand normal of the tangent
    is_finish: bool = False


@dataclass(frozen=True)
class TrackProgress:
    """Projection of a world point onto the track centerline."""

    arc: float  # arc position on centerline [0, length)
    lateral: float  # signed offset from centerline (+ = right of travel dir)
    distance: float  # absolute distance to centerline
    tangent_angle: float
    curvature: float
    segment_index: int


class BaseTrack:
    """Base class for procedurally generated closed racing circuits.

    Subclasses define control points, road width, checkpoint count and a visual
    palette.  The centerline is a closed centripetal Catmull-Rom spline resampled
    at uniform arc spacing.  Left/right boundaries are offsets of the
    centerline; the larger polygon is the outer boundary, the smaller one is
    the inner boundary (the infield hole).
    """

    key: str = "base"
    display_name: str = "Base Track"
    difficulty: str = "Easy"
    description: str = ""
    features: Tuple[str, ...] = ()
    control_points: Sequence[Tuple[float, float]] = ()
    half_width: float = 60.0
    checkpoint_count: int = 8
    sample_spacing: float = 6.0
    spline_samples_per_segment: int = 36
    default_zoom: float = 0.9
    camera_bias: Tuple[float, float] = (0.0, 0.0)
    colors: Dict[str, str] = {}

    # Progress projection tuning.
    CURVATURE_LOOKAHEAD: float = 70.0
    CURVATURE_WINDOW: float = 60.0

    def __init__(self) -> None:
        self.colors = {**DEFAULT_COLORS, **dict(self.colors)}
        self._build()

    # ------------------------------------------------------------------
    # Geometry construction
    # ------------------------------------------------------------------
    def _build(self) -> None:
        if len(self.control_points) < 4:
            raise ValueError(f"{self.key}: at least 4 control points required")
        if self.half_width <= 1.0:
            raise ValueError(f"{self.key}: half_width must be positive")

        dense = catmull_rom_closed(
            self.control_points,
            samples_per_segment=self.spline_samples_per_segment,
        )
        centerline, arcs, total = resample_closed_polyline(dense, self.sample_spacing)
        self.centerline: np.ndarray = centerline
        self.arc_lengths: np.ndarray = arcs
        self.length: float = float(total)
        self.n_points: int = len(centerline)
        self.spacing: float = self.length / self.n_points

        self.tangents: np.ndarray = closed_tangents(centerline)
        self.normals: np.ndarray = closed_normals(self.tangents)
        self.tangent_angles: np.ndarray = np.arctan2(self.tangents[:, 1], self.tangents[:, 0])

        # Offset boundaries.
        offset = self.normals * self.half_width
        boundary_a = centerline + offset  # right side of travel
        boundary_b = centerline - offset  # left side of travel
        area_a = abs(polygon_signed_area(boundary_a))
        area_b = abs(polygon_signed_area(boundary_b))
        if area_a >= area_b:
            self.outer_boundary = boundary_a
            self.inner_boundary = boundary_b
        else:
            self.outer_boundary = boundary_b
            self.inner_boundary = boundary_a
        self._outer_is_right = area_a >= area_b

        self.boundary = SegmentSet.from_polygons([self.outer_boundary, self.inner_boundary])

        # Curvature (signed: positive == turning right on screen).
        self.curvature: np.ndarray = closed_polyline_curvature(
            centerline, self.tangents, self.length
        )
        self.curvature_smooth: np.ndarray = smooth_closed(self.curvature, 9)

        # Curvature ahead, used as an observation feature.
        look_steps = max(1, int(round(self.CURVATURE_LOOKAHEAD / self.spacing)))
        window_steps = max(1, int(round(self.CURVATURE_WINDOW / self.spacing)))
        extended = np.concatenate([self.curvature_smooth, self.curvature_smooth[: look_steps + window_steps + 2]])
        cumsum = np.concatenate([[0.0], np.cumsum(extended)])
        starts = np.arange(self.n_points) + look_steps
        ends = starts + window_steps
        self.curvature_ahead: np.ndarray = (cumsum[ends] - cumsum[starts]) / window_steps

        # Gates: checkpoints at k*L/(M+1) and a finish gate at arc 0 (sequence
        # position L).
        m = int(self.checkpoint_count)
        self.checkpoint_arcs: np.ndarray = np.array(
            [k * self.length / (m + 1) for k in range(1, m + 1)], dtype=float
        )
        gates: List[Gate] = []
        for k in range(m):
            arc = float(self.checkpoint_arcs[k])
            pos, tan, _ = point_at_arc(centerline, arcs, self.length, arc)
            normal = np.array([-tan[1], tan[0]])
            gates.append(Gate(index=k, arc=arc, position=pos, tangent=tan, normal=normal))
        finish_pos, finish_tan, _ = point_at_arc(centerline, arcs, self.length, 0.0)
        finish_normal = np.array([-finish_tan[1], finish_tan[0]])
        gates.append(
            Gate(
                index=m,
                arc=0.0,
                position=finish_pos,
                tangent=finish_tan,
                normal=finish_normal,
                is_finish=True,
            )
        )
        self.gates: List[Gate] = gates

        # World bounds.
        pad = 110.0
        all_pts = np.vstack([self.outer_boundary, self.inner_boundary])
        self.xmin = float(all_pts[:, 0].min() - pad)
        self.xmax = float(all_pts[:, 0].max() + pad)
        self.ymin = float(all_pts[:, 1].min() - pad)
        self.ymax = float(all_pts[:, 1].max() + pad)
        self.width = self.xmax - self.xmin
        self.height = self.ymax - self.ymin
        self.center = np.array([(self.xmin + self.xmax) * 0.5, (self.ymin + self.ymax) * 0.5])

        self.default_zoom = self.default_zoom
        self._build_done = True

    # ------------------------------------------------------------------
    # Projection / progress
    # ------------------------------------------------------------------
    def progress(
        self,
        x: float,
        y: float,
        hint_index: Optional[int] = None,
        window: int = 30,
    ) -> TrackProgress:
        """Project a world point onto the centerline.

        When ``hint_index`` is provided only a local window of segments around
        it is searched.  This keeps progress tracking stable where different
        parts of the circuit pass near each other.
        """
        n = self.n_points
        if hint_index is None:
            idx = np.arange(n)
        else:
            lo = int(hint_index) - window
            idx = np.arange(lo, int(hint_index) + window + 1) % n
        a = self.centerline[idx]
        b = self.centerline[(idx + 1) % n]
        e = b - a
        len2 = np.einsum("ij,ij->i", e, e)
        len2 = np.where(len2 < 1e-12, 1e-12, len2)
        relx = x - a[:, 0]
        rely = y - a[:, 1]
        t = np.clip((relx * e[:, 0] + rely * e[:, 1]) / len2, 0.0, 1.0)
        cx = a[:, 0] + t * e[:, 0]
        cy = a[:, 1] + t * e[:, 1]
        d2 = (x - cx) ** 2 + (y - cy) ** 2
        best = int(np.argmin(d2))
        seg = int(idx[best])
        seg_len = float(math.sqrt(len2[best]))
        t_best = float(t[best])
        arc = float(self.arc_lengths[seg] + t_best * seg_len)
        arc = arc % self.length
        ex = float(e[best, 0])
        ey = float(e[best, 1])
        tx = ex / seg_len
        ty = ey / seg_len
        rx = -ty
        ry = tx
        lateral = (x - cx[best]) * rx + (y - cy[best]) * ry
        distance = float(math.sqrt(d2[best]))
        return TrackProgress(
            arc=arc,
            lateral=float(lateral),
            distance=distance,
            tangent_angle=float(math.atan2(ty, tx)),
            curvature=float(self.curvature[seg]),
            segment_index=seg,
        )

    def point_at_arc(self, arc: float) -> Tuple[np.ndarray, np.ndarray]:
        pos, tan, _ = point_at_arc(self.centerline, self.arc_lengths, self.length, arc)
        return pos, tan

    def curvature_ahead_at_arc(self, arc: float) -> float:
        idx = int((arc % self.length) / self.length * self.n_points) % self.n_points
        return float(self.curvature_ahead[idx])

    def drift_at_arc(self, arc: float, lateral: float = 0.0) -> Tuple[float, float, float]:
        """Return ``(x, y, heading)`` for a point offset laterally from centerline."""
        pos, tan = self.point_at_arc(arc)
        normal = np.array([-tan[1], tan[0]])
        p = pos + normal * lateral
        return float(p[0]), float(p[1]), float(math.atan2(tan[1], tan[0]))

    def spawn_pose(self, arc: float = 0.0, lateral: float = 0.0) -> Tuple[float, float, float]:
        return self.drift_at_arc(arc, lateral)

    def on_track_polygon(self, x: float, y: float) -> bool:
        """Exact point-in-band test using the offset boundary polygons."""
        return point_in_polygon(x, y, self.outer_boundary) and not point_in_polygon(
            x, y, self.inner_boundary
        )

    def is_drivable(self, x: float, y: float, margin: float = 0.0) -> bool:
        """True when the point is within ``half_width - margin`` of centerline."""
        prog = self.progress(x, y)
        return prog.distance <= self.half_width - margin

    def gate_segment(self, gate_index: int, inset: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """Endpoints (left, right) of a gate across the road."""
        gate = self.gates[gate_index]
        half = max(0.0, self.half_width - inset)
        return gate.position - gate.normal * half, gate.position + gate.normal * half

    def gate_sequence_arc(self, seq_index: int) -> float:
        """Unwrapped arc target for sequence entry ``seq_index`` within a lap.

        Entries ``0..M-1`` are checkpoints, entry ``M`` is the finish line at L.
        """
        m = len(self.checkpoint_arcs)
        if seq_index < m:
            return float(self.checkpoint_arcs[seq_index])
        return self.length

    def first_gate_after(self, arc: float) -> int:
        """Sequence index of the first gate strictly ahead of ``arc``."""
        m = len(self.checkpoint_arcs)
        for k in range(m):
            if self.checkpoint_arcs[k] > arc + 1e-6:
                return k
        return m

    def summary(self) -> Dict[str, object]:
        return {
            "key": self.key,
            "name": self.display_name,
            "difficulty": self.difficulty,
            "length": self.length,
            "road_width": self.half_width * 2.0,
            "checkpoints": len(self.checkpoint_arcs),
            "min_radius": float(1.0 / max(1e-9, float(np.max(np.abs(self.curvature))))),
        }


def gate_point_at(track: BaseTrack, seq_index: int) -> Gate:
    """Gate info for a sequence index (checkpoint or finish)."""
    return track.gates[seq_index]


def check_heading_aligned(heading: float, tangent_angle: float, tol: float = 0.05) -> bool:
    return abs(angle_difference(heading, tangent_angle)) <= tol


__all__ = [
    "BaseTrack",
    "Gate",
    "TrackProgress",
    "KAPPA_REFERENCE",
    "DEFAULT_COLORS",
    "gate_point_at",
]
