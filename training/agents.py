"""Helpers for loading saved agents."""
from __future__ import annotations

from pathlib import Path

from stable_baselines3 import DQN


def load_agent(model_path: str | Path, device: str = "auto") -> DQN:
    """Load a saved Stable-Baselines3 DQN ``.zip`` model."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"model not found: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"model path is not a file: {path}")
    return DQN.load(str(path), device=device)
