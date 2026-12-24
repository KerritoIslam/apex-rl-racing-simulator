"""Command line interface tests."""
from __future__ import annotations

import os

import pytest
import pygame

from rl_racing.main import main

ALL_KEYS = ("green_valley", "silverstone_technical", "neon_challenge")


def test_list_tracks(capsys):
    assert main(["--list-tracks"]) == 0
    out = capsys.readouterr().out
    assert "KEY" in out and "FEATURES" in out
    for key in ALL_KEYS:
        assert key in out
    assert "Green Valley" in out
    assert "Silverstone" in out
    assert "Neon" in out


@pytest.mark.parametrize("key", ALL_KEYS)
def test_headless_demo_completes_clean_lap(capsys, key):
    rc = main(["--headless-demo", "--track", key, "--laps", "1"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert f"Track: " in out
    assert "Summary: laps 1/1" in out
    assert "crashes 0" in out
    assert "lap 1:" in out
    assert "checkpoints " in out and "/" in out


def test_headless_demo_multiple_laps_and_alias(capsys):
    rc = main(["--headless-demo", "-t", "neon", "--laps", "2"])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "Summary: laps 2/2" in out
    assert "crashes 0" in out
    assert "lap 1:" in out and "lap 2:" in out


def test_headless_demo_step_budget(capsys):
    rc = main(["--headless-demo", "--steps", "20"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "Summary: laps 0/1" in out
    assert "steps 20" in out


def test_unknown_track_returns_error(capsys):
    assert main(["--headless-demo", "--track", "monaco"]) == 2
    captured = capsys.readouterr()
    assert "Unknown track" in captured.err
    assert "green_valley" in captured.err


def test_benchmark(capsys):
    assert main(["--benchmark", "--steps", "400", "--track", "silverstone"]) == 0
    out = capsys.readouterr().out
    assert "Benchmark" in out
    assert "400 env steps" in out
    assert "steps/s" in out
    assert "laps driven" in out


def test_screenshot(tmp_path, capsys):
    out_path = tmp_path / "shots" / "neon_debug.png"
    rc = main([
        "--screenshot", str(out_path), "--track", "neon", "--rays", "--debug",
        "--frames", "25", "--width", "960", "--height", "600",
    ])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "Saved 960x600 screenshot" in out
    assert out_path.exists() and out_path.stat().st_size > 10_000
    image = pygame.image.load(str(out_path))
    assert image.get_size() == (960, 600)


def test_screenshot_without_overlays(tmp_path, capsys):
    out_path = tmp_path / "plain.png"
    rc = main(["--screenshot", str(out_path), "--track", "green valley", "--frames", "5",
               "--width", "640", "--height", "360"])
    assert rc == 0, capsys.readouterr().out
    assert out_path.exists()
    image = pygame.image.load(str(out_path))
    assert image.get_size() == (640, 360)
    assert os.path.getsize(out_path) > 5000


def test_screenshot_default_size(tmp_path, capsys):
    out_path = tmp_path / "default.png"
    rc = main(["--screenshot", str(out_path), "--frames", "1"])
    assert rc == 0, capsys.readouterr().out
    assert pygame.image.load(str(out_path)).get_size() == (1280, 720)
