"""Track geometry, gates, progress projection and registry."""
from __future__ import annotations

import math

import numpy as np
import pytest

from rl_racing.tracks import (
    KAPPA_REFERENCE,
    TRACK_CLASSES,
    TRACK_ORDER,
    TrackValidationError,
    assert_valid_track,
    get_track,
    list_tracks,
    resolve_track_key,
    validate_track,
    validation_metrics,
)
from rl_racing.utils.collision import SegmentSet
from rl_racing.utils.geometry import angle_difference, point_at_arc, polygon_area

ALL_KEYS = ("green_valley", "silverstone_technical", "neon_challenge")


def wrapped_distance(a: float, b: float, length: float) -> float:
    return abs((a - b + length * 0.5) % length - length * 0.5)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
def test_registry_order_and_listing():
    assert TRACK_ORDER == list(ALL_KEYS)
    assert set(TRACK_CLASSES) == set(ALL_KEYS)
    listed = list_tracks()
    assert [t.key for t in listed] == TRACK_ORDER
    for track in listed:
        assert get_track(track.key) is track


@pytest.mark.parametrize(
    "alias, expected",
    [
        ("green_valley", "green_valley"),
        ("Green Valley", "green_valley"),
        ("green-valley", "green_valley"),
        ("easy", "green_valley"),
        ("map1", "green_valley"),
        ("silverstone", "silverstone_technical"),
        ("SILVERSTONE TECHNICAL", "silverstone_technical"),
        ("medium", "silverstone_technical"),
        ("neon", "neon_challenge"),
        ("  neon_challenge ", "neon_challenge"),
        ("hard", "neon_challenge"),
    ],
)
def test_resolve_track_key_aliases(alias, expected):
    assert resolve_track_key(alias) == expected
    assert get_track(alias).key == expected


@pytest.mark.parametrize("bad", ["", "monaco", "track_9", None, 3])
def test_unknown_track_raises(bad):
    with pytest.raises(ValueError):
        resolve_track_key(bad)  # type: ignore[arg-type]


def test_get_track_caches_and_can_rebuild():
    first = get_track("green_valley")
    assert get_track("green_valley") is first
    rebuilt = get_track("green_valley", rebuild=True)
    assert rebuilt is not first
    assert rebuilt.key == first.key
    assert get_track("green_valley") is rebuilt


# ---------------------------------------------------------------------------
# Validity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("key", ALL_KEYS)
def test_track_passes_validation(tracks, key):
    track = tracks[key]
    assert validate_track(track) == []
    assert_valid_track(track)
    metrics = validation_metrics(track)
    assert metrics["length"] == pytest.approx(track.length)
    assert metrics["min_radius"] >= 1.1 * track.half_width - 1e-6
    assert metrics["clearance"] >= 2.0 * track.half_width
    assert metrics["points"] == track.n_points


def test_track_metadata_and_summary(tracks):
    assert tracks["green_valley"].difficulty == "Easy"
    assert tracks["silverstone_technical"].difficulty == "Medium"
    assert tracks["neon_challenge"].difficulty == "Hard"
    for key, track in tracks.items():
        assert track.key == key
        assert track.display_name
        assert track.description
        assert track.features
        assert 3000.0 < track.length < 5500.0
        summary = track.summary()
        assert summary["key"] == key
        assert summary["checkpoints"] == track.checkpoint_count
        assert summary["road_width"] == pytest.approx(2.0 * track.half_width)
        assert summary["length"] == pytest.approx(track.length)
        assert summary["min_radius"] > 0.0


def test_track_geometry_shapes(tracks):
    for key, track in tracks.items():
        n = track.n_points
        assert n >= 64
        assert track.centerline.shape == (n, 2)
        assert track.arc_lengths.shape == (n,)
        assert track.tangents.shape == (n, 2)
        assert track.normals.shape == (n, 2)
        assert track.curvature.shape == (n,)
        assert track.curvature_smooth.shape == (n,)
        assert np.all(np.isfinite(track.centerline))
        assert np.allclose(np.linalg.norm(track.tangents, axis=1), 1.0, atol=1e-6)
        assert np.allclose(np.linalg.norm(track.normals, axis=1), 1.0, atol=1e-6)
        # Tangents are orthogonal to normals with the right-hand convention.
        dots = np.einsum("ij,ij->i", track.tangents, track.normals)
        assert np.allclose(dots, 0.0, atol=1e-6)
        assert np.allclose(track.normals[:, 0], -track.tangents[:, 1], atol=1e-6)
        assert np.allclose(track.normals[:, 1], track.tangents[:, 0], atol=1e-6)
        assert track.length == pytest.approx(float(track.arc_lengths[-1]) + float(
            np.linalg.norm(track.centerline[0] - track.centerline[-1])
        ), rel=1e-6)
        # Uniform resampling: spacing is the achieved spacing, close to the target.
        assert track.spacing == pytest.approx(track.length / track.n_points, rel=1e-9)
        assert abs(track.spacing - track.sample_spacing) < 0.05


def test_centerline_spacing_is_uniform(tracks):
    for key, track in tracks.items():
        pts = track.centerline
        seg = np.roll(pts, -1, axis=0) - pts
        lengths = np.linalg.norm(seg, axis=1)
        assert lengths.min() > 0.0
        assert lengths.max() / lengths.min() < 1.02, key
        assert lengths.mean() == pytest.approx(track.spacing, rel=0.01)


def test_boundaries_are_offset_from_centerline(tracks):
    for key, track in tracks.items():
        right = track.centerline + track.normals * track.half_width
        left = track.centerline - track.normals * track.half_width
        # Outer/inner are the two offsets, chosen so the outer polygon has more area.
        matches_direct = np.allclose(track.outer_boundary, right) and np.allclose(
            track.inner_boundary, left
        )
        matches_swapped = np.allclose(track.outer_boundary, left) and np.allclose(
            track.inner_boundary, right
        )
        assert matches_direct or matches_swapped, key
        outer_area = abs(polygon_area(track.outer_boundary))
        inner_area = abs(polygon_area(track.inner_boundary))
        assert outer_area > inner_area > 0.0
        # Every boundary point is exactly half_width away from the centerline.
        for boundary in (track.outer_boundary, track.inner_boundary):
            dist = np.linalg.norm(boundary - track.centerline, axis=1)
            assert np.allclose(dist, track.half_width, atol=1e-6)


def test_boundary_segment_set_contains_both_edges(tracks):
    for key, track in tracks.items():
        assert isinstance(track.boundary, SegmentSet)
        assert track.boundary.count == 2 * track.n_points


# ---------------------------------------------------------------------------
# Gates / checkpoints
# ---------------------------------------------------------------------------
def test_gate_layout(tracks):
    for key, track in tracks.items():
        m = track.checkpoint_count
        assert len(track.checkpoint_arcs) == m
        assert len(track.gates) == m + 1
        arcs = track.checkpoint_arcs
        assert np.all(np.diff(arcs) > 0.0)
        assert arcs[0] > 0.0 and arcs[-1] < track.length
        finish = track.gates[-1]
        assert finish.is_finish
        assert finish.index == m
        assert finish.arc == pytest.approx(0.0)
        assert all(not g.is_finish for g in track.gates[:-1])
        for seq, gate in enumerate(track.gates):
            assert gate.index == seq
            assert not gate.is_finish or seq == m
            # Gate centers sit on the centerline and cover the full road width.
            pos, tan = track.point_at_arc(gate.arc)
            assert np.allclose(gate.position, pos, atol=1e-6)
            assert np.allclose(gate.tangent, tan, atol=1e-6)
            assert np.allclose(gate.normal, [-tan[1], tan[0]], atol=1e-6)
            left, right = track.gate_segment(seq)
            assert np.linalg.norm(right - left) == pytest.approx(2.0 * track.half_width)
            assert track.gate_sequence_arc(seq) == pytest.approx(
                track.length if seq == m else float(arcs[seq])
            )


def test_checkpoint_counts_and_widths(tracks):
    assert tracks["green_valley"].checkpoint_count == 8
    assert tracks["silverstone_technical"].checkpoint_count == 10
    assert tracks["neon_challenge"].checkpoint_count == 12
    assert tracks["green_valley"].half_width == 80.0
    assert tracks["silverstone_technical"].half_width == 54.0
    assert tracks["neon_challenge"].half_width == 40.0
    assert tracks["green_valley"].half_width > tracks["silverstone_technical"].half_width
    assert tracks["silverstone_technical"].half_width > tracks["neon_challenge"].half_width
    assert KAPPA_REFERENCE == pytest.approx(1.0 / 62.0)


def test_first_gate_after(tracks):
    for key, track in tracks.items():
        m = track.checkpoint_count
        arcs = list(track.checkpoint_arcs)
        assert track.first_gate_after(-1.0) == 0
        assert track.first_gate_after(0.0) == 0
        for k, arc in enumerate(arcs):
            assert track.first_gate_after(arc - 0.5) == k
            assert track.first_gate_after(arc) == min(k + 1, m)
        assert track.first_gate_after(arcs[-1] + 0.5) == m
        assert track.first_gate_after(track.length - 1.0) == m


# ---------------------------------------------------------------------------
# Projection / progress
# ---------------------------------------------------------------------------
def test_progress_round_trip_on_centerline(tracks):
    for key, track in tracks.items():
        for frac in (0.0, 0.13, 0.37, 0.5, 0.61, 0.89):
            arc = frac * track.length
            x, y, heading = track.drift_at_arc(arc, 0.0)
            prog = track.progress(x, y)
            assert wrapped_distance(prog.arc, arc, track.length) < 0.5, (key, frac)
            assert abs(prog.lateral) < 1e-6, (key, frac)
            assert prog.distance < 1e-6, (key, frac)
            # The projected tangent is the discrete chord tangent; allow the
            # small difference to the smoothly interpolated heading.
            assert abs(angle_difference(prog.tangent_angle, heading)) < 0.06, (key, frac)
            assert 0 <= prog.segment_index < track.n_points


def test_progress_lateral_sign_and_magnitude(tracks):
    for key, track in tracks.items():
        for frac in (0.05, 0.31, 0.72):
            arc = frac * track.length
            for lateral in (-track.half_width, -0.3 * track.half_width, 0.0, 0.25 * track.half_width,
                            track.half_width):
                x, y, _ = track.drift_at_arc(arc, lateral)
                prog = track.progress(x, y)
                assert prog.lateral == pytest.approx(lateral, abs=0.5), (key, frac, lateral)
                assert prog.distance == pytest.approx(abs(lateral), abs=0.5)
                # Offsetting sideways on a curve moves the nearest centerline
                # point slightly along the arc (normal projection).
                assert wrapped_distance(prog.arc, arc, track.length) < 8.0, (key, frac, lateral)


def test_progress_hint_window_is_consistent_with_global_search(tracks):
    track = tracks["green_valley"]
    for idx in range(0, track.n_points, 41):
        arc = float(track.arc_lengths[idx])
        x, y, _ = track.drift_at_arc(arc, 8.0)
        global_prog = track.progress(x, y)
        local_prog = track.progress(x, y, hint_index=idx, window=32)
        assert wrapped_distance(local_prog.arc, global_prog.arc, track.length) < 0.5
        assert local_prog.lateral == pytest.approx(global_prog.lateral, abs=0.5)
        # Segment indices may differ only by the wrap-around across the finish line.
        delta = (local_prog.segment_index - global_prog.segment_index) % track.n_points
        assert min(delta, track.n_points - delta) <= 1


def test_progress_wraps_at_finish(tracks):
    track = tracks["green_valley"]
    x, y, _ = track.drift_at_arc(track.length - 0.5, 0.0)
    prog = track.progress(x, y)
    assert 0.0 <= prog.arc < track.length
    assert prog.arc > track.length - 2.0 or prog.arc < 2.0


def test_point_at_arc_wraps(tracks):
    track = tracks["green_valley"]
    pos, tan = track.point_at_arc(0.25 * track.length)
    pos2, tan2 = track.point_at_arc(0.25 * track.length + track.length)
    pos3, tan3 = track.point_at_arc(0.25 * track.length - 2.0 * track.length)
    assert np.allclose(pos, pos2) and np.allclose(tan, tan2)
    assert np.allclose(pos, pos3) and np.allclose(tan, tan3)
    # Generic helper agrees with the track method.
    p, t, _ = point_at_arc(track.centerline, track.arc_lengths, track.length, 0.25 * track.length)
    assert np.allclose(p, pos) and np.allclose(t, tan)


def test_spawn_pose_and_on_track(tracks):
    for key, track in tracks.items():
        x, y, heading = track.spawn_pose(0.0, 0.0)
        assert track.on_track_polygon(x, y)
        assert track.is_drivable(x, y, margin=0.0)
        prog = track.progress(x, y)
        assert prog.distance < 1e-6
        assert angle_difference(heading, prog.tangent_angle) == pytest.approx(0.0, abs=1e-6)
        # Points beyond the road edge are neither on the polygon nor drivable.
        ox, oy, _ = track.drift_at_arc(0.0, track.half_width + 25.0)
        assert not track.on_track_polygon(ox, oy)
        assert not track.is_drivable(ox, oy, margin=0.0)
        # The collision margin shrinks the drivable band.
        edge_x, edge_y, _ = track.drift_at_arc(0.0, track.half_width - 2.0)
        assert track.on_track_polygon(edge_x, edge_y)
        assert not track.is_drivable(edge_x, edge_y, margin=10.0)


def test_curvature_ahead_is_normalised(tracks):
    for key, track in tracks.items():
        values = np.array([
            track.curvature_ahead_at_arc(f * track.length) for f in np.linspace(0.0, 1.0, 200)
        ])
        normalised = values / KAPPA_REFERENCE
        assert np.all(np.isfinite(values)), key
        # Within the observation range; sharp tracks also bend both ways.
        assert normalised.max() > 0.2, key
        assert normalised.max() <= 1.0 and normalised.min() >= -1.0, key
        if key != "green_valley":
            assert normalised.min() < -0.2, key
        # Wraps cleanly.
        assert track.curvature_ahead_at_arc(0.1 * track.length) == pytest.approx(
            track.curvature_ahead_at_arc(0.1 * track.length + track.length)
        )


def test_validation_rejects_broken_track(tracks):
    track = tracks["green_valley"]
    original_width = track.half_width
    try:
        track.half_width = 120.0  # too wide for the curvature and clearance
        errors = validate_track(track)
        assert errors
        with pytest.raises(TrackValidationError):
            assert_valid_track(track)
    finally:
        track.half_width = original_width
    assert validate_track(track) == []
