"""Training-side configuration for APEX RL Stable-Baselines3 experiments.

Nothing in this package changes the simulator: track geometry, physics,
sensors, checkpoints and rewards come from ``rl_racing`` unchanged.  This
module only holds training/evaluation defaults, artifact paths and validation
for the command-line tools in ``training/``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

# ---------------------------------------------------------------------------
# Defaults (kept in one place so CLI help, docs and tests stay in sync)
# ---------------------------------------------------------------------------
DEFAULT_TRACK = "green_valley"
DEFAULT_TIMESTEPS = 100_000
DEFAULT_SEED = 42

DEFAULT_MODEL_DIR = "models/dqn"
DEFAULT_LOG_DIR = "logs"
DEFAULT_DRY_RUN_MODEL_DIR = "models/dry_run"
DEFAULT_DRY_RUN_LOG_DIR = "logs/dry_run"

DEFAULT_EPOCH_STEPS = 5_000
DEFAULT_EVAL_EPISODES = 5
DEFAULT_EVAL_MAX_STEPS = 1_800
DEFAULT_EVAL_MAX_SECONDS = 30.0
DEFAULT_VALIDATION_TRANSITIONS = 512

DEFAULT_CHECKPOINT_FREQ = 20_000
DEFAULT_LOG_EVERY = 1
DEFAULT_DRY_RUN_BATCHES = 5
DEFAULT_DRY_RUN_LEARNING_STARTS = 64

DEFAULT_HIDDEN_SIZES: Tuple[int, ...] = (128, 128)
DEFAULT_LEARNING_RATE = 5e-4
DEFAULT_BUFFER_SIZE = 100_000
DEFAULT_LEARNING_STARTS = 2_000
DEFAULT_BATCH_SIZE = 64
DEFAULT_GAMMA = 0.99
DEFAULT_TRAIN_FREQ = 4
DEFAULT_GRADIENT_STEPS = 1
DEFAULT_TARGET_UPDATE_INTERVAL = 1_000
DEFAULT_EXPLORATION_FRACTION = 0.30
DEFAULT_EXPLORATION_FINAL_EPS = 0.05
DEFAULT_DEVICE = "cuda"

# Backwards-compatible names for callers that still import the old constants.
DEFAULT_EVAL_FREQ = DEFAULT_EPOCH_STEPS


def replay_buffer_path_for_model(model_path: Path | str) -> Path:
    """Return the replay-buffer path paired with a model checkpoint by name.

    Only full-resume checkpoints have a paired buffer (``latest_model.zip`` ->
    ``latest_replay_buffer.pkl``).  Best/final/periodic checkpoints therefore
    resolve to a non-existent buffer path instead of accidentally borrowing the
    latest checkpoint's buffer from the same directory.
    """
    path = Path(model_path)
    stem = path.stem
    if stem.endswith("_model"):
        stem = stem[: -len("_model")]
    return path.with_name(f"{stem}_replay_buffer.pkl")


@dataclass
class TrainingConfig:
    """All inputs of one DQN training run.

    The defaults are tuned for a first 100k-step experiment on Green Valley:
    the agent starts on the start line (``random_spawn=False``), the seven
    discrete actions of :class:`RacingEnv` are used and episodes terminate on
    lap completion or crash (the simulator's own ``EnvConfig`` defaults).
    CUDA is the default device; CPU training must be requested explicitly.
    """

    track: str = DEFAULT_TRACK
    timesteps: int = DEFAULT_TIMESTEPS
    seed: int = DEFAULT_SEED

    model_dir: Path = Path(DEFAULT_MODEL_DIR)
    log_dir: Path = Path(DEFAULT_LOG_DIR)
    run_name: Optional[str] = None
    resume: Optional[Path] = None
    device: str = DEFAULT_DEVICE
    random_spawn: bool = False

    hidden_sizes: Tuple[int, ...] = DEFAULT_HIDDEN_SIZES
    learning_rate: float = DEFAULT_LEARNING_RATE
    buffer_size: int = DEFAULT_BUFFER_SIZE
    learning_starts: int = DEFAULT_LEARNING_STARTS
    batch_size: int = DEFAULT_BATCH_SIZE
    gamma: float = DEFAULT_GAMMA
    train_freq: int = DEFAULT_TRAIN_FREQ
    gradient_steps: int = DEFAULT_GRADIENT_STEPS
    target_update_interval: int = DEFAULT_TARGET_UPDATE_INTERVAL
    exploration_fraction: float = DEFAULT_EXPLORATION_FRACTION
    exploration_final_eps: float = DEFAULT_EXPLORATION_FINAL_EPS

    epoch_steps: int = DEFAULT_EPOCH_STEPS
    eval_episodes: int = DEFAULT_EVAL_EPISODES
    eval_max_steps: int = DEFAULT_EVAL_MAX_STEPS
    eval_max_seconds: float = DEFAULT_EVAL_MAX_SECONDS
    validation_transitions: int = DEFAULT_VALIDATION_TRANSITIONS

    checkpoint_freq: int = DEFAULT_CHECKPOINT_FREQ
    log_every: int = DEFAULT_LOG_EVERY

    dry_run: bool = False
    dry_run_batches: int = DEFAULT_DRY_RUN_BATCHES

    def __post_init__(self) -> None:
        self.model_dir = Path(self.model_dir)
        self.log_dir = Path(self.log_dir)
        if self.resume is not None:
            self.resume = Path(self.resume)
        if self.track is None or not str(self.track).strip():
            raise ValueError("track must be a non-empty track key or alias")
        self.track = str(self.track)
        self.hidden_sizes = tuple(int(h) for h in self.hidden_sizes)
        self.dry_run = bool(self.dry_run)
        self.random_spawn = bool(self.random_spawn)

        if self.dry_run:
            if self.model_dir == Path(DEFAULT_MODEL_DIR):
                self.model_dir = Path(DEFAULT_DRY_RUN_MODEL_DIR)
            if self.log_dir == Path(DEFAULT_LOG_DIR):
                self.log_dir = Path(DEFAULT_DRY_RUN_LOG_DIR)

        if int(self.timesteps) < 1:
            raise ValueError("timesteps must be >= 1")
        if int(self.seed) < 0:
            raise ValueError("seed must be a non-negative integer")
        if self.run_name is not None:
            self.run_name = str(self.run_name).strip()
            if not self.run_name or any(ch in self.run_name for ch in "/\\.."):
                raise ValueError("run-name may only contain letters, digits, '_' or '-'")
        if self.device not in ("cuda", "cpu"):
            raise ValueError(
                "device must be 'cuda' or 'cpu' (CUDA is the default; pass 'cpu' explicitly)"
            )
        if not self.hidden_sizes or any(h < 1 for h in self.hidden_sizes):
            raise ValueError("hidden-sizes must be one or more positive integers")

        if float(self.learning_rate) <= 0.0:
            raise ValueError("learning-rate must be > 0")
        if int(self.buffer_size) < 1:
            raise ValueError("buffer-size must be >= 1")
        if int(self.batch_size) < 1:
            raise ValueError("batch-size must be >= 1")
        if int(self.batch_size) > int(self.buffer_size):
            raise ValueError("batch-size must be <= buffer-size")
        if int(self.learning_starts) < 0:
            raise ValueError("learning-starts must be >= 0")
        if not (0.0 < float(self.gamma) <= 1.0):
            raise ValueError("gamma must be in (0, 1]")
        if int(self.train_freq) < 1:
            raise ValueError("train-freq must be >= 1")
        if int(self.gradient_steps) == 0 or int(self.gradient_steps) < -1:
            raise ValueError("gradient-steps must be >= 1 (or -1 for one step per env step)")
        if int(self.target_update_interval) < 1:
            raise ValueError("target-update-interval must be >= 1")
        if not (0.0 <= float(self.exploration_fraction) <= 1.0):
            raise ValueError("exploration-fraction must be in [0, 1]")
        if not (0.0 <= float(self.exploration_final_eps) <= 1.0):
            raise ValueError("exploration-final-eps must be in [0, 1]")

        if int(self.epoch_steps) < 1:
            raise ValueError("epoch-steps must be >= 1")
        if int(self.eval_episodes) < 1:
            raise ValueError("eval-episodes must be >= 1")
        if int(self.eval_max_steps) < 1:
            raise ValueError("eval-max-steps must be >= 1")
        if float(self.eval_max_seconds) <= 0.0:
            raise ValueError("eval-max-seconds must be > 0")
        if int(self.validation_transitions) < 1:
            raise ValueError("validation-transitions must be >= 1")
        if int(self.checkpoint_freq) < 1:
            raise ValueError("checkpoint-freq must be >= 1")
        if int(self.log_every) < 1:
            raise ValueError("log-every must be >= 1")
        if int(self.dry_run_batches) < 1:
            raise ValueError("dry-run-batches must be >= 1")

    @property
    def effective_learning_starts(self) -> int:
        """Warm-up steps actually used (reduced for ``--dry-run``)."""
        if self.dry_run:
            return min(int(self.learning_starts), DEFAULT_DRY_RUN_LEARNING_STARTS)
        return int(self.learning_starts)

    # ------------------------------------------------------------------
    # Artifact locations
    # ------------------------------------------------------------------
    @property
    def checkpoint_dir(self) -> Path:
        """Periodic checkpoints (separate from TensorBoard logs)."""
        return self.model_dir / "checkpoints"

    @property
    def best_model_path(self) -> Path:
        return self.model_dir / "best_model.zip"

    @property
    def latest_model_path(self) -> Path:
        return self.model_dir / "latest_model.zip"

    @property
    def latest_replay_buffer_path(self) -> Path:
        return self.model_dir / "latest_replay_buffer.pkl"

    @property
    def final_model_path(self) -> Path:
        return self.model_dir / "final_model.zip"

    @property
    def training_log_path(self) -> Path:
        return self.model_dir / "training.log"

    @property
    def summary_path(self) -> Path:
        return self.model_dir / "training_summary.json"

    @property
    def tb_log_name(self) -> str:
        """Prefix of the TensorBoard run directory under ``log_dir``."""
        base = f"dqn_{self.track}"
        if self.run_name:
            base = f"{base}_{self.run_name}"
        return base

    def artifact_paths(self) -> dict:
        return {
            "model_dir": str(self.model_dir),
            "checkpoint_dir": str(self.checkpoint_dir),
            "best_model": str(self.best_model_path),
            "latest_model": str(self.latest_model_path),
            "latest_replay_buffer": str(self.latest_replay_buffer_path),
            "final_model": str(self.final_model_path),
            "training_log": str(self.training_log_path),
            "summary": str(self.summary_path),
            "tensorboard_log_dir": str(self.log_dir),
        }
