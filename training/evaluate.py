"""Evaluate a saved DQN model across the APEX RL tracks (headless).

A fresh headless ``RacingEnv`` (discrete actions, fixed start line) is created
for every track; nothing is rendered during evaluation.  The agent is greedy
by default.  For every track the report records:

* completion rate, crash rate and truncation rate
* mean episode reward / standard deviation and episode length
* ordered checkpoints passed (mean and lap fraction)
* completed lap times (all, mean, median, best)

A JSON report with per-episode details is written to ``logs/evaluation/`` by
default.  The same numbers are printed as a table.

Examples
--------
    python -m training.evaluate --model models/dqn/best_model.zip --all-tracks
    python -m training.evaluate --model models/dqn/best_model.zip --track green_valley --episodes 10
    python -m training.evaluate --model models/dqn/best_model.zip --all-tracks --output reports/eval.json
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from rl_racing.tracks.registry import TRACK_ORDER, resolve_track_key
from training.agents import load_agent
from training.config import (
    DEFAULT_EVAL_EPISODES,
    DEFAULT_EVAL_MAX_SECONDS,
    DEFAULT_EVAL_MAX_STEPS,
    DEFAULT_LOG_DIR,
    DEFAULT_SEED,
    DEFAULT_TRACK,
)
from training.metrics import (
    EvaluationReport,
    evaluate_on_tracks,
    format_report_table,
    summarize_track_reports,
    write_json,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m training.evaluate",
        description="Evaluate a saved DQN agent on one track or all three tracks (headless).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        "-m",
        required=True,
        help="Path to a saved DQN model (.zip), e.g. models/dqn/best_model.zip.",
    )
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--track",
        "-t",
        default=None,
        help="Evaluate one track key or alias (default when neither flag is given: green_valley).",
    )
    scope.add_argument(
        "--all-tracks",
        action="store_true",
        help="Evaluate on green_valley, silverstone_technical and neon_challenge.",
    )
    parser.add_argument(
        "--episodes",
        "-n",
        type=int,
        default=DEFAULT_EVAL_EPISODES,
        help="Episodes per track.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Seed of the evaluation episodes.")
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample actions from the Q-network instead of taking the greedy argmax.",
    )
    parser.add_argument(
        "--random-spawn",
        action="store_true",
        help="Start episodes from random positions (default: fixed start line).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_EVAL_MAX_STEPS,
        help="Per-episode environment step limit.",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=DEFAULT_EVAL_MAX_SECONDS,
        help="Per-episode simulated-time limit in seconds.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="PyTorch device used for inference.",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        metavar="PATH",
        help="JSON report path (default: <log-dir>/evaluation/<model>_<scope>_<timestamp>.json).",
    )
    parser.add_argument(
        "--log-dir",
        default=DEFAULT_LOG_DIR,
        help="Root logs directory used when --output is omitted.",
    )
    parser.add_argument(
        "--no-details",
        action="store_true",
        help="Omit per-episode details from the JSON report.",
    )
    return parser


def run_evaluation(args: argparse.Namespace) -> Dict[str, Any]:
    """Evaluate the requested tracks and write the JSON report."""
    episodes = int(args.episodes)
    seed = int(args.seed)
    max_steps = int(args.max_steps)
    max_seconds = float(args.max_seconds)
    if episodes < 1:
        raise ValueError("episodes must be >= 1")
    if seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if max_steps < 1:
        raise ValueError("max-steps must be >= 1")
    if max_seconds <= 0.0:
        raise ValueError("max-seconds must be > 0")

    if args.all_tracks:
        keys = list(TRACK_ORDER)
        scope = "all-tracks"
    else:
        keys = [resolve_track_key(args.track or DEFAULT_TRACK)]
        scope = keys[0]

    deterministic = not bool(args.stochastic)
    model = load_agent(args.model, device=args.device)

    started = time.perf_counter()
    reports: Dict[str, EvaluationReport] = evaluate_on_tracks(
        model,
        keys,
        episodes=episodes,
        seed=seed,
        deterministic=deterministic,
        max_episode_steps=max_steps,
        max_episode_seconds=max_seconds,
        randomize_spawn=bool(args.random_spawn),
    )
    duration = time.perf_counter() - started
    overall = summarize_track_reports(reports)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    if args.output is not None:
        output_path = Path(args.output)
    else:
        model_stem = Path(args.model).stem
        output_path = (
            Path(args.log_dir) / "evaluation" / f"{model_stem}_{scope}_{timestamp}.json"
        )

    payload: Dict[str, Any] = {
        "model": str(args.model),
        "algorithm": "DQN",
        "scope": scope,
        "tracks_evaluated": list(reports.keys()),
        "episodes_per_track": episodes,
        "seed": seed,
        "deterministic": deterministic,
        "random_spawn": bool(args.random_spawn),
        "max_episode_steps": max_steps,
        "max_episode_seconds": max_seconds,
        "duration_seconds": round(duration, 4),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tracks": {
            key: report.to_dict(include_details=not bool(args.no_details))
            for key, report in reports.items()
        },
        "overall": overall,
    }
    write_json(output_path, payload)

    print(
        f"[evaluate] model={args.model} | tracks={', '.join(reports.keys())} | "
        f"episodes/track={episodes} | seed={seed} | "
        f"policy={'greedy' if deterministic else 'sampled'} | "
        f"episode limit={max_steps} steps / {max_seconds:g}s | "
        f"start={'random' if args.random_spawn else 'start line'}"
    )
    print(format_report_table(reports))
    print(f"[evaluate] report saved to {output_path}")

    return {**payload, "report_path": str(output_path)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run_evaluation(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
