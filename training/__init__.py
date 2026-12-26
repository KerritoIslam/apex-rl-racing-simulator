"""Reinforcement-learning training framework for APEX RL.

This package is intentionally separate from ``rl_racing``: the simulator and
its game renderer are consumed unmodified.  It provides Stable-Baselines3 DQN
training on the existing discrete ``RacingEnv``, periodic evaluation on a
separate environment, TensorBoard logging, checkpointing, evaluation reports
and a visual watcher.

Command-line entry points::

    python -m training.train_dqn --track green_valley --timesteps 100000
    python -m training.evaluate --model models/dqn/best_model.zip --all-tracks
    python -m training.watch_agent --model models/dqn/best_model.zip --track green_valley

See ``training/README.md`` for the full guide.
"""
from __future__ import annotations

__all__ = ["config", "env_factory", "metrics", "callbacks", "agents"]
__version__ = "1.0.0"
