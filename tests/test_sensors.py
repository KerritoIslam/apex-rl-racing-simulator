"""Ray-cast sensors: synthetic geometry and integration with real tracks."""
from __future__ import annotations

import math

import numpy as np
import pytest

from rl_racing.config.sensor_config import SensorConfig
from rl_racing.environment.simulation import RaceSimulation
from rl_racing.sensors.ray_sensor import (
    SensorSpec,
    ray_directions,
    sensor_relative_directions,
    sensor_specs,
)
from rl_racing.sensors.sensor_manager import SensorManager
from rl_racing.utils.collision import SegmentSet


def two_walls():
    """Vertical walls at x = -100 and x = +100 spanning y in [-500, 500]."""
    return SegmentSet(
        np.array([[100.0, -500.0], [-100.0, -500.0]]),
        np.array([[0.0, 1000.0], [0.0, 1000.0]]),
    )


def test_sensor_specs_match_config():
    cfg = SensorConfig()
    specs = sensor_specs(cfg)
    assert all(isinstance(s, SensorSpec) for s in specs)
    assert [s.name for s in specs] == list(cfg.names)
    assert [s.angle_deg for s in specs] == list(cfg.angles_deg)
    assert specs[3].angle_rad == 0.0


def test_sensor_relative_directions_are_unit_vectors():
    cfg = SensorConfig()
    dirs = sensor_relative_directions(cfg)
    assert dirs.shape == (7, 2)
    assert np.allclose(np.linalg.norm(dirs, axis=1), 1.0)
    assert dirs[3] == pytest.approx([1.0, 0.0], abs=1e-12)
    assert dirs[5] == pytest.approx([0.0, 1.0], abs=1e-12)


def test_ray_directions_rotate_with_heading():
    dirs = ray_directions(math.pi / 2, [0.0, -math.pi / 2])
    assert dirs[0] == pytest.approx([0.0, 1.0], abs=1e-12)
    assert dirs[1] == pytest.approx([1.0, 0.0], abs=1e-12)


def test_cast_against_synthetic_walls():
    cfg = SensorConfig()
    manager = SensorManager(two_walls(), cfg)
    reading = manager.cast(0.0, 0.0, 0.0)

    assert reading.count == 7
    assert reading.values.shape == (7,)
    assert reading.distances.shape == (7,)
    assert reading.hit_mask.shape == (7,)
    assert reading.hit_points.shape == (7, 2)
    assert reading.directions.shape == (7, 2)
    assert reading.max_range == cfg.max_range
    assert reading.origin == (0.0, 0.0)
    assert np.allclose(reading.angles_rad, np.radians(cfg.angles_deg))

    # Front ray hits the right wall at x = 100.
    front = 3
    assert reading.hit_mask[front]
    assert reading.distances[front] == pytest.approx(100.0, abs=1e-9)
    assert reading.values[front] == pytest.approx(100.0 / cfg.max_range, rel=1e-9)
    assert reading.hit_points[front] == pytest.approx([100.0, 0.0], abs=1e-9)

    # Sideways rays run parallel to the walls and report the maximum range.
    for idx in (1, 5):
        assert not reading.hit_mask[idx]
        assert reading.distances[idx] == pytest.approx(cfg.max_range)
        assert reading.values[idx] == 1.0
        assert np.all(np.isnan(reading.hit_points[idx]))

    # 42 degree rays: right one hits x=100 at 100/cos(42), left at 100/cos(42).
    diag = 100.0 / math.cos(math.radians(42.0))
    for idx in (2, 4):
        assert reading.hit_mask[idx]
        assert reading.distances[idx] == pytest.approx(diag, rel=1e-9)
        assert reading.values[idx] == pytest.approx(diag / cfg.max_range, rel=1e-9)

    # 150 degree rays: x distance = 100 / cos(30).
    back = 100.0 / math.cos(math.radians(30.0))
    for idx in (0, 6):
        assert reading.hit_mask[idx]
        assert reading.distances[idx] == pytest.approx(back, rel=1e-9)

    assert np.all((reading.values >= 0.0) & (reading.values <= 1.0))
    assert reading.as_dict()["sensor_3"] == pytest.approx(reading.values[3])


def test_cast_uses_heading_for_world_directions():
    cfg = SensorConfig()
    manager = SensorManager(two_walls(), cfg)
    reading = manager.cast(0.0, 0.0, math.pi / 2)
    # Heading +90 deg: the front ray points along +y (parallel to the walls).
    assert not reading.hit_mask[3]
    assert reading.values[3] == 1.0
    assert reading.directions[3] == pytest.approx([0.0, 1.0], abs=1e-12)
    # The "left" ray (-90 deg relative) now points along +x and hits at 100.
    assert reading.distances[1] == pytest.approx(100.0, abs=1e-9)
    # The "right" ray (+90 deg relative) points along -x and hits at 100.
    assert reading.distances[5] == pytest.approx(100.0, abs=1e-9)


def test_closest_segment_wins_and_segment_bounds_matter():
    walls = SegmentSet(
        np.array([[100.0, -500.0], [-100.0, -500.0], [60.0, -50.0]]),
        np.array([[0.0, 1000.0], [0.0, 1000.0], [0.0, 100.0]]),
    )
    manager = SensorManager(walls, SensorConfig())
    reading = manager.cast(0.0, 0.0, 0.0)
    assert reading.distances[3] == pytest.approx(60.0, abs=1e-9)
    # The 42 deg ray passes above the short wall (y = 54 > 50) and hits the far wall.
    assert reading.distances[4] == pytest.approx(100.0 / math.cos(math.radians(42.0)), rel=1e-9)


def test_no_hit_beyond_max_range():
    far_wall = SegmentSet(np.array([[300.0, -500.0]]), np.array([[0.0, 1000.0]]))
    manager = SensorManager(far_wall, SensorConfig(max_range=240.0))
    reading = manager.cast(0.0, 0.0, 0.0)
    assert np.all(reading.values == 1.0)
    assert not np.any(reading.hit_mask)
    assert np.all(reading.distances == 240.0)


def test_origin_offset_shifts_ray_origin_forward():
    cfg = SensorConfig(origin_offset=20.0)
    manager = SensorManager(two_walls(), cfg)
    reading = manager.cast(0.0, 0.0, 0.0)
    assert reading.origin == pytest.approx((20.0, 0.0))
    assert reading.distances[3] == pytest.approx(80.0, abs=1e-9)


def test_empty_segments_and_zero_sensors():
    manager = SensorManager(SegmentSet.empty(), SensorConfig())
    reading = manager.cast(0.0, 0.0, 0.0)
    assert reading.count == 7
    assert np.all(reading.values == 1.0)
    assert not np.any(reading.hit_mask)

    empty_cfg = SensorConfig(angles_deg=(), names=())
    empty_manager = SensorManager(two_walls(), empty_cfg)
    empty_reading = empty_manager.cast(0.0, 0.0, 0.0)
    assert empty_reading.count == 0
    assert empty_reading.values.shape == (0,)
    assert empty_reading.directions.shape == (0, 2)


def test_track_sensors_from_centerline(tracks):
    for key, track in tracks.items():
        manager = SensorManager.from_track(track)
        assert manager.max_range == SensorConfig().max_range
        x, y, heading = track.spawn_pose(0.0, 0.0)
        reading = manager.cast(x, y, heading)
        assert np.all((reading.values > 0.0) & (reading.values <= 1.0)), key
        assert reading.values[3] > 0.0, key
        for i in (1, 5):  # side rays hit the road edge on both sides
            assert 0.5 * track.half_width < reading.distances[i] < 1.5 * track.half_width, key
            assert reading.values[i] < 1.0, key


def test_side_sensor_distances_follow_lateral_offset(tracks):
    for key, track in tracks.items():
        manager = SensorManager.from_track(track)
        # Pick the straightest point of the track to keep geometry simple.
        idx = int(np.argmin(np.abs(track.curvature)))
        arc = float(track.arc_lengths[idx])
        assert abs(track.curvature[idx]) < 0.005, key
        for lateral in (-0.4 * track.half_width, 0.0, 0.4 * track.half_width):
            x, y, heading = track.drift_at_arc(arc, lateral)
            reading = manager.cast(x, y, heading)
            left = reading.distances[1]
            right = reading.distances[5]
            assert left == pytest.approx(track.half_width + lateral, abs=3.0), (key, lateral)
            assert right == pytest.approx(track.half_width - lateral, abs=3.0), (key, lateral)
            assert left + right == pytest.approx(2.0 * track.half_width, abs=3.0)


def test_simulation_sensor_reading_matches_manager(tracks):
    track = tracks["green_valley"]
    sim = RaceSimulation(track)
    sim.reset(arc=0.0, lateral=10.0, speed=0.0)
    expected = sim.sensors.cast(sim.car.x, sim.car.y, sim.car.heading)
    assert sim.sensor_reading is not None
    assert np.allclose(sim.sensor_reading.values, expected.values)
    # Moving toward the right wall shortens the right ray.
    sim.reset(arc=0.0, lateral=-0.4 * track.half_width, speed=0.0)
    far_right = sim.sensor_reading.distances[5]
    sim.reset(arc=0.0, lateral=0.4 * track.half_width, speed=0.0)
    near_right = sim.sensor_reading.distances[5]
    assert near_right < far_right
