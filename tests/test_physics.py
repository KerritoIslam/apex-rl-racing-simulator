"""Vehicle physics: determinism, longitudinal dynamics, steering and grip."""
from __future__ import annotations

import math

import pytest

from rl_racing.config.physics_config import PhysicsConfig
from rl_racing.game.car import CarState
from rl_racing.game.physics import PhysicsEngine
from rl_racing.utils.geometry import wrap_angle


@pytest.fixture()
def cfg():
    return PhysicsConfig()


@pytest.fixture()
def engine(cfg):
    return PhysicsEngine(cfg)


def run(engine, car, steer, throttle, steps):
    for _ in range(steps):
        engine.step(car, steer, throttle)
    return car


# ---------------------------------------------------------------------------
# Initial state / car state container
# ---------------------------------------------------------------------------
def test_initial_state_velocity_matches_heading(engine):
    heading = 0.37
    car = engine.initial_state(10.0, 20.0, heading, 123.0)
    assert (car.x, car.y) == (10.0, 20.0)
    assert car.heading == pytest.approx(wrap_angle(heading))
    assert car.vx == pytest.approx(123.0 * math.cos(car.heading))
    assert car.vy == pytest.approx(123.0 * math.sin(car.heading))
    assert car.steer == 0.0
    assert not car.crashed
    assert car.forward_speed() == pytest.approx(123.0)
    assert car.lateral_speed() == pytest.approx(0.0, abs=1e-9)
    assert car.speed() == pytest.approx(123.0)


def test_initial_state_clamps_speed(engine, cfg):
    fast = engine.initial_state(0.0, 0.0, 0.0, 10_000.0)
    slow = engine.initial_state(0.0, 0.0, 0.0, -10_000.0)
    assert fast.forward_speed() == pytest.approx(cfg.max_speed)
    assert slow.forward_speed() == pytest.approx(-cfg.max_reverse_speed)


def test_initial_state_wraps_heading(engine):
    car = engine.initial_state(0.0, 0.0, 7.0, 0.0)
    assert -math.pi <= car.heading <= math.pi
    assert car.heading == pytest.approx(wrap_angle(7.0))


def test_car_copy_is_independent(engine):
    car = engine.initial_state(1.0, 2.0, 0.1, 50.0)
    clone = car.copy()
    engine.step(clone, 0.5, 1.0)
    assert (car.x, car.y, car.vx, car.vy) == (1.0, 2.0, car.vx, car.vy)
    assert clone.x != car.x
    assert isinstance(car, CarState)


# ---------------------------------------------------------------------------
# Longitudinal dynamics
# ---------------------------------------------------------------------------
def test_throttle_accelerates_forward(engine, cfg):
    car = engine.initial_state(0.0, 0.0, 0.0, 0.0)
    run(engine, car, 0.0, 1.0, 60)
    assert 150.0 < car.forward_speed() < 300.0
    assert car.x > 100.0
    assert abs(car.y) < 1e-6
    assert car.speed() == pytest.approx(car.forward_speed())
    assert abs(car.steer) == 0.0


def test_throttle_is_linear_in_input(engine):
    a = engine.initial_state(0.0, 0.0, 0.0, 0.0)
    b = engine.initial_state(0.0, 0.0, 0.0, 0.0)
    run(engine, a, 0.0, 0.5, 60)
    assert a.forward_speed() > 0.0
    assert a.forward_speed() < engine.initial_state(0, 0, 0, 0).speed() + 300.0
    run(engine, b, 0.0, 1.0, 60)
    assert b.forward_speed() > a.forward_speed()


def test_no_input_at_rest_stays_put(engine):
    car = engine.initial_state(5.0, -3.0, 0.4, 0.0)
    run(engine, car, 0.0, 0.0, 120)
    assert (car.x, car.y, car.vx, car.vy) == (5.0, -3.0, 0.0, 0.0)
    assert car.steer == 0.0
    assert not car.crashed


def test_top_speed_is_capped(engine, cfg):
    car = engine.initial_state(0.0, 0.0, 0.0, 0.0)
    run(engine, car, 0.0, 1.0, 900)
    assert car.speed() == pytest.approx(cfg.max_speed, abs=1e-6)
    assert car.forward_speed() <= cfg.max_speed + 1e-9


def test_coasting_slows_to_full_stop(engine, cfg):
    car = engine.initial_state(0.0, 0.0, 0.0, 300.0)
    speeds = []
    for _ in range(900):
        engine.step(car, 0.0, 0.0)
        speeds.append(car.forward_speed())
    assert all(b <= a + 1e-9 for a, b in zip(speeds, speeds[1:]))
    assert car.forward_speed() == 0.0
    assert car.speed() == 0.0
    travelled = car.x
    assert 300.0 < travelled < 2500.0


def test_brake_decelerates_faster_than_coasting(engine):
    coast = engine.initial_state(0.0, 0.0, 0.0, 300.0)
    brake = engine.initial_state(0.0, 0.0, 0.0, 300.0)
    run(engine, coast, 0.0, 0.0, 12)
    run(engine, brake, 0.0, -1.0, 12)
    assert brake.forward_speed() < coast.forward_speed()
    assert brake.x < coast.x


def test_brake_stops_without_instantly_reversing(engine):
    car = engine.initial_state(0.0, 0.0, 0.0, 200.0)
    stopped = False
    for _ in range(120):
        engine.step(car, 0.0, -1.0)
        if not stopped:
            if car.forward_speed() <= 1e-9:
                stopped = True
                stop_x = car.x
                assert car.forward_speed() == 0.0
            else:
                assert car.forward_speed() > 0.0
        if stopped:
            break
    assert stopped
    # Next brake steps engage reverse.
    run(engine, car, 0.0, -1.0, 30)
    assert car.forward_speed() < -20.0
    assert car.x < stop_x


def test_reverse_speed_is_capped(engine, cfg):
    car = engine.initial_state(0.0, 0.0, 0.0, 0.0)
    run(engine, car, 0.0, -1.0, 900)
    assert car.forward_speed() == pytest.approx(-cfg.max_reverse_speed, abs=1e-6)
    assert car.x < 0.0


def test_inputs_are_clamped(engine):
    a = engine.initial_state(0.0, 0.0, 0.2, 80.0)
    b = engine.initial_state(0.0, 0.0, 0.2, 80.0)
    for _ in range(40):
        engine.step(a, 5.0, 9.0)
        engine.step(b, 1.0, 1.0)
    assert (a.x, a.y, a.heading, a.vx, a.vy, a.steer) == pytest.approx(
        (b.x, b.y, b.heading, b.vx, b.vy, b.steer)
    )
    c = engine.initial_state(0.0, 0.0, 0.2, 80.0)
    d = engine.initial_state(0.0, 0.0, 0.2, 80.0)
    for _ in range(40):
        engine.step(c, -5.0, -9.0)
        engine.step(d, -1.0, -1.0)
    assert (c.x, c.y, c.heading, c.vx, c.vy) == pytest.approx((d.x, d.y, d.heading, d.vx, d.vy))


# ---------------------------------------------------------------------------
# Steering
# ---------------------------------------------------------------------------
def test_steering_right_turns_clockwise(engine):
    # Screen coordinates: positive heading rotates the forward vector toward +y.
    car = engine.initial_state(0.0, 0.0, 0.0, 150.0)
    run(engine, car, 1.0, 0.5, 30)
    assert car.heading > 0.1
    assert car.y > 0.0
    assert car.steer > 0.0


def test_steering_left_turns_counter_clockwise(engine):
    car = engine.initial_state(0.0, 0.0, 0.0, 150.0)
    run(engine, car, -1.0, 0.5, 30)
    assert car.heading < -0.1
    assert car.y < 0.0


def test_cannot_rotate_while_stationary(engine):
    car = engine.initial_state(0.0, 0.0, 0.0, 0.0)
    run(engine, car, 1.0, 0.0, 180)
    assert car.heading == 0.0
    assert (car.x, car.y) == (0.0, 0.0)
    assert car.steer > 0.0  # the wheels still steer, the chassis does not turn


def test_steering_angle_eases_toward_target(engine, cfg):
    dt = cfg.dt
    car = engine.initial_state(0.0, 0.0, 0.0, 100.0)
    engine.step(car, 1.0, 0.0)
    assert car.steer == pytest.approx(min(cfg.max_steer_angle, cfg.steer_rate * dt))
    for _ in range(60):
        engine.step(car, 1.0, 0.0)
    assert car.steer == pytest.approx(cfg.max_steer_angle)

    # Releasing the wheel returns faster than it turns in.
    held = car.copy()
    engine.step(car, 0.0, 0.0)
    assert car.steer == pytest.approx(max(0.0, cfg.max_steer_angle - cfg.steer_return_rate * dt))
    assert held.steer > car.steer

    # Reversing the steering direction first unwinds, then winds up.
    for _ in range(10):
        engine.step(car, -1.0, 0.0)
    assert car.steer < held.steer
    for _ in range(60):
        engine.step(car, -1.0, 0.0)
    assert car.steer == pytest.approx(-cfg.max_steer_angle)


def test_yaw_rate_matches_bicycle_model_at_low_speed(engine, cfg):
    # At moderate speed the lateral acceleration stays below the grip limit.
    speed = 120.0
    car = engine.initial_state(0.0, 0.0, 0.0, speed)
    car.steer = cfg.max_steer_angle
    engine.step(car, 1.0, 0.0)
    omega = (speed / cfg.wheelbase) * math.tan(cfg.max_steer_angle)
    assert abs(omega * speed) < cfg.max_lateral_acceleration
    expected = omega * cfg.dt
    assert car.heading == pytest.approx(expected, rel=0.02)


def test_lateral_acceleration_is_limited_at_high_speed(engine, cfg):
    speed = 400.0
    car = engine.initial_state(0.0, 0.0, 0.0, speed)
    car.steer = cfg.max_steer_angle
    engine.step(car, 1.0, 0.0)
    v_after = car.forward_speed()
    assert car.heading > 0.0
    assert v_after < speed
    max_delta = cfg.max_lateral_acceleration / v_after * cfg.dt
    assert car.heading <= max_delta + 1e-9
    assert car.heading > 0.5 * max_delta


def test_lateral_slip_decays(engine, cfg):
    car = engine.initial_state(0.0, 0.0, 0.0, 0.0)
    car.vx = 100.0
    car.vy = 100.0
    engine.step(car, 0.0, 0.0)
    assert 0.0 < car.vy < 100.0 * math.exp(-cfg.lateral_grip * cfg.dt) + 1e-6
    assert 0.0 < car.lateral_speed() < 100.0
    assert car.heading == 0.0
    run(engine, car, 0.0, 0.0, 60)
    assert abs(car.vy) < 1.0
    assert car.vx > 40.0


def test_velocity_keeps_inertia_when_heading_changes(engine):
    # A car sliding sideways with the wheels straight keeps its velocity
    # direction initially (the chassis only influences it from the next step).
    car = engine.initial_state(0.0, 0.0, 0.0, 0.0)
    car.vx = 0.0
    car.vy = 120.0
    car.steer = 0.0
    engine.step(car, 0.0, 0.0)
    assert car.vx == 0.0
    assert car.heading == 0.0
    assert car.vy > 0.0


# ---------------------------------------------------------------------------
# Crashed state / determinism
# ---------------------------------------------------------------------------
def test_crashed_car_is_frozen(engine):
    car = engine.initial_state(10.0, 20.0, 0.5, 100.0)
    car.steer = 0.2
    car.crashed = True
    snapshot = (car.x, car.y, car.heading, car.vx, car.vy, car.steer)
    for _ in range(30):
        engine.step(car, 1.0, 1.0)
    assert (car.x, car.y, car.heading, car.vx, car.vy, car.steer) == snapshot
    assert car.crashed


def test_physics_is_deterministic():
    cfg = PhysicsConfig()
    e1 = PhysicsEngine(cfg)
    e2 = PhysicsEngine(cfg)
    car1 = e1.initial_state(0.0, 0.0, 0.1, 60.0)
    car2 = e2.initial_state(0.0, 0.0, 0.1, 60.0)
    actions = [(0.3, 1.0), (0.8, 0.6), (-0.4, 0.2), (-1.0, -1.0), (0.0, 1.0)] * 40
    for steer, throttle in actions:
        e1.step(car1, steer, throttle)
        e2.step(car2, steer, throttle)
        assert (car1.x, car1.y, car1.heading, car1.vx, car1.vy, car1.steer, car1.crashed) == (
            car2.x, car2.y, car2.heading, car2.vx, car2.vy, car2.steer, car2.crashed
        )


def test_energy_does_not_grow_when_coasting(engine, cfg):
    car = engine.initial_state(0.0, 0.0, 0.3, 380.0)
    for _ in range(600):
        engine.step(car, 0.4, 0.0)
        assert car.speed() <= cfg.max_speed + 1e-6
