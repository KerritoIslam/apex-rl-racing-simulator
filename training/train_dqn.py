"""Train a DQN agent on the existing ``RacingEnv`` with Stable-Baselines3.

The environment is the simulator's own Gymnasium wrapper, unmodified:

* action space: the existing 7-action ``Discrete(7)`` table (``DISCRETE_ACTIONS``)
* observation: the actual 13-feature normalised vector from ``RacingEnv``
* training is fully headless (``render_mode=None``) for performance

CUDA is the default device.  The training run refuses to silently fall back
to CPU: if CUDA is requested and unavailable, it raises a clear error telling
the user to install a CUDA PyTorch build or pass ``--device cpu`` explicitly.

Artifacts
---------
``--model-dir`` (default ``models/dqn``; ``models/dry_run`` with ``--dry-run``):
    ``latest_model.zip``            latest model (full-resume weights/state)
    ``latest_replay_buffer.pkl``    replay buffer paired only with latest
    ``best_model.zip``              best greedy-evaluation checkpoint
    ``final_model.zip``             model after the last timestep
    ``checkpoints/``                periodic ``dqn_<track>_<steps>_steps.zip`` snapshots
    ``training.log``                complete console output of the run
    ``training_summary.json``       config, stats, epochs, evaluation history

``--log-dir`` (default ``logs``; ``logs/dry_run`` with ``--dry-run``):
    TensorBoard event files under ``logs/dqn_<track>[_<run-name>]_<n>/``.

Examples
--------
    .venv\\Scripts\\python.exe -m training.train_dqn
    .venv\\Scripts\\python.exe -m training.train_dqn --track neon_challenge --timesteps 50000 --seed 7
    .venv\\Scripts\\python.exe -m training.train_dqn --dry-run
    .venv\\Scripts\\python.exe -m training.train_dqn --resume models/dqn/latest_model.zip --timesteps 50000
"""
from __future__ import annotations

import argparse
import math
import platform
import random
import sys
import time
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Sequence, TextIO

import numpy as np
import torch
import stable_baselines3
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback

from rl_racing.config.game_config import DISCRETE_ACTIONS
from rl_racing.tracks.registry import get_track, resolve_track_key
from training.callbacks import TrainingMonitor, TrainingProgressCallback
from training.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_BUFFER_SIZE,
    DEFAULT_CHECKPOINT_FREQ,
    DEFAULT_DEVICE,
    DEFAULT_DRY_RUN_BATCHES,
    DEFAULT_EPOCH_STEPS,
    DEFAULT_EVAL_EPISODES,
    DEFAULT_EVAL_MAX_SECONDS,
    DEFAULT_EVAL_MAX_STEPS,
    DEFAULT_EXPLORATION_FINAL_EPS,
    DEFAULT_EXPLORATION_FRACTION,
    DEFAULT_GAMMA,
    DEFAULT_GRADIENT_STEPS,
    DEFAULT_HIDDEN_SIZES,
    DEFAULT_LEARNING_RATE,
    DEFAULT_LEARNING_STARTS,
    DEFAULT_LOG_DIR,
    DEFAULT_LOG_EVERY,
    DEFAULT_MODEL_DIR,
    DEFAULT_SEED,
    DEFAULT_TARGET_UPDATE_INTERVAL,
    DEFAULT_TIMESTEPS,
    DEFAULT_TRACK,
    DEFAULT_TRAIN_FREQ,
    DEFAULT_VALIDATION_TRANSITIONS,
    TrainingConfig,
    replay_buffer_path_for_model,
)
from training.env_factory import make_headless_env, make_training_env
from training.metrics import write_json
from training.validation import collect_validation_transitions


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and CUDA) random generators."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Device / environment diagnostics
# ---------------------------------------------------------------------------
def resolve_device(device: str) -> torch.device:
    """Resolve ``cuda``/``cpu`` and fail clearly when CUDA is unavailable."""
    device = str(device)
    if device == "cpu":
        return torch.device("cpu")
    if device != "cuda":
        raise ValueError("device must be 'cuda' or 'cpu'")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError(
            "CUDA device requested (the training default) but no usable CUDA GPU was found: "
            f"torch={torch.__version__}, torch.version.cuda={torch.version.cuda}, "
            f"torch.cuda.is_available()={torch.cuda.is_available()}. "
            "Install a CUDA-enabled PyTorch wheel (cu126, see requirements-train.txt) "
            "inside .venv, or pass --device cpu explicitly. Refusing to fall back to CPU."
        )
    return torch.device("cuda")


def _validate_model_device(model: DQN, device: torch.device) -> None:
    if device.type != "cuda":
        return
    if torch.device(model.device).type != "cuda":
        raise RuntimeError(
            f"CUDA was requested but the DQN model is on device {model.device}; refusing to continue"
        )
    for name in ("q_net", "q_net_target"):
        module = getattr(model, name)
        if any(param.device.type != "cuda" for param in module.parameters()):
            raise RuntimeError(
                f"CUDA was requested but {name} has parameters outside CUDA; refusing to continue"
            )


def describe_device(device: torch.device) -> Dict[str, Any]:
    """Print and return hardware information for the resolved device."""
    if device.type != "cuda":
        print("[device] CPU explicitly selected (--device cpu)")
        return {"requested": "cpu", "used": "cpu", "name": "CPU", "type": "cpu"}

    index = int(device.index) if device.index is not None else int(torch.cuda.current_device())
    props = torch.cuda.get_device_properties(index)
    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info(index)
        used_bytes = total_bytes - free_bytes
    except Exception:  # pragma: no cover - depends on CUDA driver version
        total_bytes = int(props.total_memory)
        used_bytes = None
        free_bytes = None

    info: Dict[str, Any] = {
        "requested": "cuda",
        "used": str(torch.device(f"cuda:{index}")),
        "name": str(torch.cuda.get_device_name(index)),
        "type": "cuda",
        "index": index,
        "capability": f"{props.major}.{props.minor}",
        "total_memory_mib": round(total_bytes / (1024.0**2), 1),
        "used_memory_mib": (
            round(used_bytes / (1024.0**2), 1) if used_bytes is not None else None
        ),
        "free_memory_mib": (
            round(free_bytes / (1024.0**2), 1) if free_bytes is not None else None
        ),
    }
    used_txt = f"{info['used_memory_mib']:.0f} MiB" if info["used_memory_mib"] is not None else "n/a"
    free_txt = f"{info['free_memory_mib']:.0f} MiB" if info["free_memory_mib"] is not None else "n/a"
    print(
        f"[GPU] {info['name']} (index {index}) | capability {info['capability']} | "
        f"total {info['total_memory_mib']:.0f} MiB | used {used_txt} | free {free_txt}"
    )
    return info


def _package_version(name: str) -> str:
    try:
        return package_version(name)
    except PackageNotFoundError:
        return "not installed"


def library_versions() -> Dict[str, Any]:
    """Return versions relevant to reproducibility and diagnostics."""
    cudnn_version = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": str(cudnn_version) if cudnn_version is not None else None,
        "stable_baselines3": stable_baselines3.__version__,
        "gymnasium": _package_version("gymnasium"),
        "numpy": np.__version__,
        "tensorboard": _package_version("tensorboard"),
    }


def model_parameter_counts(model: DQN) -> Dict[str, int]:
    """Online/target Q-network parameter counts (architecture is unchanged)."""
    online = int(sum(p.numel() for p in model.q_net.parameters()))
    target = int(sum(p.numel() for p in model.q_net_target.parameters()))
    total_policy = int(sum(p.numel() for p in model.policy.parameters()))
    return {
        "online_q_network": online,
        "target_q_network": target,
        "policy_total": total_policy,
    }


# ---------------------------------------------------------------------------
# Tee console output to the training log file
# ---------------------------------------------------------------------------
class _TeeStream:
    def __init__(self, primary: TextIO, log_file: TextIO) -> None:
        self.primary = primary
        self.log_file = log_file

    def write(self, data: str) -> int:
        self.primary.write(data)
        self.log_file.write(data)
        return len(data)

    def flush(self) -> None:
        self.primary.flush()
        self.log_file.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.primary, name)


@contextmanager
def tee_stdout(path: Path, mode: str = "w") -> Iterator[Path]:
    """Mirror everything printed to ``sys.stdout`` into ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    original = sys.stdout
    with path.open(mode, encoding="utf-8") as log_file:
        sys.stdout = _TeeStream(original, log_file)
        try:
            yield path
        finally:
            sys.stdout = original


# ---------------------------------------------------------------------------
# Model construction and logging subclass
# ---------------------------------------------------------------------------
class LoggingDQN(DQN):
    """SB3 DQN with a thin post-``super().train`` hook for per-batch logs.

    The algorithm itself is untouched: it calls ``DQN.train`` unchanged and
    only reports the loss, wall time and gradient-update count afterwards.
    The attached monitor is excluded from saved model archives.
    """

    def _excluded_save_params(self) -> list[str]:
        return [*super()._excluded_save_params(), "_training_monitor"]

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        started = time.perf_counter()
        updates_before = int(self._n_updates)
        super().train(gradient_steps=gradient_steps, batch_size=batch_size)
        elapsed = time.perf_counter() - started
        updates = int(self._n_updates) - updates_before

        monitor = getattr(self, "_training_monitor", None)
        if monitor is not None:
            loss: Optional[float] = None
            logger = getattr(self, "logger", None)
            if logger is not None:
                value = logger.name_to_value.get("train/loss")
                if value is not None:
                    loss = float(value)
            monitor.after_train_batch(
                self,
                loss=loss,
                elapsed_seconds=elapsed,
                updates=updates,
            )


def build_dqn_model(
    vec_env: Any,
    config: TrainingConfig,
    *,
    device: Optional[torch.device | str] = None,
) -> LoggingDQN:
    """Create the SB3 DQN model around the existing discrete ``RacingEnv``."""
    resolved = resolve_device(str(device)) if device is not None else resolve_device(config.device)
    model = LoggingDQN(
        "MlpPolicy",
        vec_env,
        learning_rate=config.learning_rate,
        buffer_size=config.buffer_size,
        learning_starts=config.effective_learning_starts,
        batch_size=config.batch_size,
        gamma=config.gamma,
        train_freq=config.train_freq,
        gradient_steps=config.gradient_steps,
        target_update_interval=config.target_update_interval,
        exploration_fraction=config.exploration_fraction,
        exploration_final_eps=config.exploration_final_eps,
        policy_kwargs={"net_arch": list(config.hidden_sizes)},
        tensorboard_log=str(config.log_dir),
        verbose=0,
        seed=config.seed,
        device=str(resolved),
    )
    _validate_model_device(model, resolved)
    return model


def _hyperparameters(
    config: TrainingConfig,
    *,
    effective_learning_starts: Optional[int] = None,
    effective_timesteps: Optional[int] = None,
) -> Dict[str, Any]:
    return {
        "timesteps": int(config.timesteps),
        "effective_timesteps": int(
            effective_timesteps if effective_timesteps is not None else config.timesteps
        ),
        "seed": int(config.seed),
        "device": config.device,
        "random_spawn": bool(config.random_spawn),
        "policy": "MlpPolicy",
        "hidden_sizes": list(config.hidden_sizes),
        "learning_rate": float(config.learning_rate),
        "buffer_size": int(config.buffer_size),
        "learning_starts": int(config.learning_starts),
        "effective_learning_starts": int(
            effective_learning_starts
            if effective_learning_starts is not None
            else config.effective_learning_starts
        ),
        "batch_size": int(config.batch_size),
        "gamma": float(config.gamma),
        "train_freq": int(config.train_freq),
        "gradient_steps": int(config.gradient_steps),
        "target_update_interval": int(config.target_update_interval),
        "exploration_fraction": float(config.exploration_fraction),
        "exploration_final_eps": float(config.exploration_final_eps),
        "epoch_steps": int(config.epoch_steps),
        "eval_episodes": int(config.eval_episodes),
        "eval_max_steps": int(config.eval_max_steps),
        "eval_max_seconds": float(config.eval_max_seconds),
        "validation_transitions": int(config.validation_transitions),
        "checkpoint_freq": int(config.checkpoint_freq),
        "log_every": int(config.log_every),
        "dry_run": bool(config.dry_run),
        "dry_run_batches": int(config.dry_run_batches),
    }


def effective_timesteps_for_config(config: TrainingConfig, start_step: int = 0) -> int:
    """Number of new environment steps to run (shortened for ``--dry-run``)."""
    if not config.dry_run:
        return int(config.timesteps)
    start_step = int(start_step)
    learning_starts = int(config.effective_learning_starts)
    train_freq = int(config.train_freq)
    gradient_steps = int(config.gradient_steps)
    updates_per_call = train_freq if gradient_steps < 0 else max(1, gradient_steps)
    calls_needed = max(1, math.ceil(int(config.dry_run_batches) / updates_per_call))

    if start_step > learning_starts:
        first_train_end = start_step + train_freq
    else:
        calls_until_first = (learning_starts - start_step) // train_freq + 1
        first_train_end = start_step + max(1, calls_until_first) * train_freq
    last_train_end = first_train_end + (calls_needed - 1) * train_freq
    needed = max(1, last_train_end - start_step)
    return min(int(config.timesteps), needed)


# ---------------------------------------------------------------------------
# Training run
# ---------------------------------------------------------------------------
def run_training(config: TrainingConfig) -> Dict[str, Any]:
    """Run one complete DQN training session and return its summary dict."""
    track_key = resolve_track_key(config.track)
    config.track = track_key
    track = get_track(track_key)

    resume_buffer_path: Optional[Path] = None
    if config.resume is not None:
        if not config.resume.exists():
            raise FileNotFoundError(f"resume model not found: {config.resume}")
        if not config.resume.is_file():
            raise FileNotFoundError(f"resume model path is not a file: {config.resume}")
        resume_buffer_path = replay_buffer_path_for_model(config.resume)
        if not resume_buffer_path.exists():
            raise FileNotFoundError(
                f"resume replay buffer not found: {resume_buffer_path}. "
                "Full resume requires the latest checkpoint "
                "(latest_model.zip paired with latest_replay_buffer.pkl in the same folder)."
            )

    device = resolve_device(config.device)
    seed_everything(config.seed)

    config.model_dir.mkdir(parents=True, exist_ok=True)
    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    config.log_dir.mkdir(parents=True, exist_ok=True)

    log_mode = "a" if (config.resume is not None and config.training_log_path.exists()) else "w"
    summary: Dict[str, Any] = {}

    with tee_stdout(config.training_log_path, mode=log_mode):
        vec_env = None
        eval_env = None
        try:
            print("[stage] Loading data ...")
            print(
                f"[APEX RL] DQN training | track={track_key} ({track.display_name}) | "
                f"requested_timesteps={config.timesteps:,} | seed={config.seed} | "
                f"device={config.device} | dry_run={config.dry_run}"
            )

            versions = library_versions()
            print(
                "[versions] "
                + " | ".join(f"{key}={value}" for key, value in versions.items())
            )
            gpu_info = describe_device(device)

            vec_env = make_training_env(
                track_key, seed=config.seed, randomize_spawn=config.random_spawn
            )
            eval_env = make_headless_env(
                track_key,
                randomize_spawn=False,
                max_episode_steps=config.eval_max_steps,
                max_episode_seconds=config.eval_max_seconds,
            )
            obs_shape = tuple(int(v) for v in vec_env.observation_space.shape)
            num_actions = int(vec_env.action_space.n)

            print(
                f"[data] training env: 1 x RacingEnv(track={track_key}) | "
                f"observation_shape={obs_shape} | actions=Discrete({num_actions}) "
                f"{list(DISCRETE_ACTIONS)} | offline_dataset=none (online RL) | "
                f"replay_buffer_capacity={config.buffer_size:,} | "
                f"epoch_steps={config.epoch_steps:,} | "
                f"validation_transitions={config.validation_transitions:,}"
            )
            print(
                f"[stage] Collecting fixed validation transitions "
                f"({config.validation_transitions:,}) from a separate headless environment ..."
            )
            validation_set = collect_validation_transitions(
                track_key,
                transitions=config.validation_transitions,
                seed=config.seed,
            )
            print(
                f"[data] validation set ready: {validation_set.size:,} transitions | "
                f"source=separate seeded random-policy RacingEnv | never added to replay buffer"
            )

            effective_learning_starts = config.effective_learning_starts
            if config.dry_run:
                print(
                    f"[dry-run] enabled | effective_learning_starts={effective_learning_starts} "
                    f"(requested {config.learning_starts}) | "
                    f"dry_run_batches={config.dry_run_batches} | "
                    f"model_dir={config.model_dir} | log_dir={config.log_dir}"
                )

            print("[stage] Building DQN model ...")
            resume_state: Optional[Dict[str, Any]] = None
            start_step = 0
            if config.resume is not None and resume_buffer_path is not None:
                model = LoggingDQN.load(
                    str(config.resume),
                    env=vec_env,
                    device=str(device),
                    tensorboard_log=str(config.log_dir),
                )
                model.load_replay_buffer(str(resume_buffer_path))
                model.set_random_seed(config.seed)
                _validate_model_device(model, device)
                start_step = int(model.num_timesteps)
                optimizer_state = model.policy.optimizer.state_dict().get("state", {})
                resume_state = {
                    "model_path": str(config.resume),
                    "replay_buffer_path": str(resume_buffer_path),
                    "num_timesteps": start_step,
                    "n_updates": int(model._n_updates),
                    "exploration_rate": float(model.exploration_rate),
                    "replay_buffer_size": int(model.replay_buffer.size()),
                    "optimizer_state_restored": bool(optimizer_state),
                    "target_network_restored": True,
                }
            else:
                model = build_dqn_model(vec_env, config, device=device)

            effective_timesteps = effective_timesteps_for_config(config, start_step)
            target_total = start_step + effective_timesteps
            params = model_parameter_counts(model)
            hyperparams = _hyperparameters(
                config,
                effective_learning_starts=effective_learning_starts,
                effective_timesteps=effective_timesteps,
            )

            print(
                f"[model] DQN MlpPolicy hidden={list(config.hidden_sizes)} | "
                f"online_q_network_params={params['online_q_network']:,} | "
                f"target_q_network_params={params['target_q_network']:,} | "
                f"policy_total_params={params['policy_total']:,} | device={model.device}"
            )
            print(
                f"[artifacts] model_dir={config.model_dir} | log_file={config.training_log_path} | "
                f"latest={config.latest_model_path} + {config.latest_replay_buffer_path.name} | "
                f"best={config.best_model_path} | final={config.final_model_path} | "
                f"checkpoints={config.checkpoint_dir} | tensorboard={config.log_dir}"
            )
            print(
                "[hyperparameters] "
                + " | ".join(f"{key}={value}" for key, value in hyperparams.items())
            )
            if config.dry_run:
                print(
                    f"[dry-run] effective_timesteps={effective_timesteps:,} "
                    f"(requested {config.timesteps:,}) | target_total_steps={target_total:,}"
                )
            if resume_state is not None:
                print(
                    f"[resume] loaded model={resume_state['model_path']} | "
                    f"replay_buffer={resume_state['replay_buffer_path']} | "
                    f"num_timesteps={resume_state['num_timesteps']:,} | "
                    f"n_updates={resume_state['n_updates']:,} | "
                    f"exploration_rate={resume_state['exploration_rate']:.6f} | "
                    f"replay_size={resume_state['replay_buffer_size']:,} | "
                    f"optimizer_restored={resume_state['optimizer_state_restored']} | "
                    f"target_network_restored={resume_state['target_network_restored']}"
                )

            progress_cb = TrainingProgressCallback(log_interval=0, verbose=0)
            checkpoint_cb = CheckpointCallback(
                save_freq=config.checkpoint_freq,
                save_path=str(config.checkpoint_dir),
                name_prefix=f"dqn_{track_key}",
                save_replay_buffer=False,
                save_vecnormalize=False,
                verbose=0,
            )
            monitor = TrainingMonitor(config, eval_env, validation_set, verbose=1)
            model._training_monitor = monitor

            print(
                f"[stage] Training (epoch_steps={config.epoch_steps:,} | "
                f"effective_timesteps={effective_timesteps:,} | target_total_steps={target_total:,} | "
                f"log_every={config.log_every} gradient update(s)) ..."
            )
            started = time.perf_counter()
            monitor.start(model, target_timesteps=target_total)
            model.learn(
                total_timesteps=effective_timesteps,
                callback=CallbackList([progress_cb, checkpoint_cb]),
                tb_log_name=config.tb_log_name,
                reset_num_timesteps=config.resume is None,
                progress_bar=False,
            )
            monitor.finish(model)
            elapsed = time.perf_counter() - started

            print("[stage] Saving final artifacts ...")
            model.save(str(config.final_model_path))

            trained_steps = int(model.num_timesteps) - start_step
            checkpoint_files = sorted(p.name for p in config.checkpoint_dir.glob("*.zip"))
            fps = trained_steps / elapsed if elapsed > 0 else 0.0
            best_metrics = monitor.best_report.summary_dict() if monitor.best_report else None
            summary = {
                "framework": "stable-baselines3",
                "sb3_version": stable_baselines3.__version__,
                "torch_version": torch.__version__,
                "algorithm": "DQN",
                "policy": "MlpPolicy",
                "track": track_key,
                "track_name": track.display_name,
                "timesteps": int(model.num_timesteps),
                "requested_timesteps": int(config.timesteps),
                "effective_timesteps": int(effective_timesteps),
                "effective_learning_starts": int(effective_learning_starts),
                "start_timesteps": int(start_step),
                "trained_timesteps": int(trained_steps),
                "dry_run": bool(config.dry_run),
                "seed": int(config.seed),
                "device": str(model.device),
                "device_info": gpu_info,
                "libraries": versions,
                "model_parameters": params,
                "duration_seconds": round(elapsed, 4),
                "fps": round(fps, 1),
                "action_mode": "discrete",
                "num_actions": num_actions,
                "action_table": [list(a) for a in DISCRETE_ACTIONS],
                "observation_size": int(obs_shape[0]),
                "observation_space": str(model.observation_space),
                "hyperparameters": hyperparams,
                "training": {
                    "episodes": progress_cb.total_episodes,
                    "completed_episodes": progress_cb.completed_episodes,
                    "crashed_episodes": progress_cb.crashed_episodes,
                    "lap_times": list(progress_cb.lap_times),
                },
                "validation": {
                    "transitions": int(validation_set.size),
                    "seed": int(config.seed),
                    "source": (
                        "fixed transitions from a separate headless RacingEnv with a seeded "
                        "random policy; never added to the replay buffer"
                    ),
                    "batch_size": int(config.batch_size),
                },
                "evaluation": {
                    "environment": "separate headless RacingEnv, discrete actions, fixed start line",
                    "epoch_steps": int(config.epoch_steps),
                    "epochs": int(monitor.total_epochs),
                    "episodes": int(config.eval_episodes),
                    "seed": int(config.seed),
                    "deterministic": True,
                    "max_episode_steps": int(config.eval_max_steps),
                    "max_episode_seconds": float(config.eval_max_seconds),
                    "best_timesteps": monitor.best_timesteps,
                    "best_epoch": monitor.best_epoch,
                    "best_metrics": best_metrics,
                    "best_validation_loss": monitor.best_validation_loss,
                    "selected_by": "greedy evaluation score (higher is better), not validation loss",
                    "history": monitor.history,
                },
                "artifacts": {
                    **config.artifact_paths(),
                    "checkpoints": checkpoint_files,
                    "tensorboard_run_name": config.tb_log_name,
                },
                "resumed_from": str(config.resume) if config.resume is not None else None,
                "resume_replay_buffer": (
                    str(resume_buffer_path) if resume_buffer_path is not None else None
                ),
                "resume_state": resume_state,
            }
            write_json(config.summary_path, summary)

            print("=" * 78)
            print(
                f"[APEX RL] Training complete | {track_key} | "
                f"{model.num_timesteps:,} total steps (+{trained_steps:,} this run) in "
                f"{elapsed:.1f}s ({fps:,.0f} steps/s)"
            )
            print(
                f"[APEX RL] Training episodes: {progress_cb.total_episodes} "
                f"(completed {progress_cb.completed_episodes}, crashed {progress_cb.crashed_episodes})"
            )
            if best_metrics is not None:
                total_cp = track.checkpoint_count
                lap_txt = (
                    f" | mean lap {best_metrics['mean_lap_time']:.3f}s"
                    if best_metrics.get("mean_lap_time") is not None
                    else ""
                )
                print(
                    f"[APEX RL] Best model @ step {monitor.best_timesteps:,} "
                    f"(epoch {monitor.best_epoch}): "
                    f"reward {best_metrics['mean_reward']:+.2f} | "
                    f"completion {100.0 * best_metrics['completion_rate']:.1f}% | "
                    f"crash {100.0 * best_metrics['crash_rate']:.1f}% | "
                    f"checkpoints {best_metrics['mean_checkpoints']:.2f}/{total_cp} | "
                    f"val_loss {monitor.best_validation_loss:.6f}{lap_txt}"
                )
            print(
                f"[APEX RL] Saved latest={config.latest_model_path} "
                f"(+{config.latest_replay_buffer_path.name}) | best={config.best_model_path} | "
                f"final={config.final_model_path} | checkpoints={len(checkpoint_files)} file(s) in "
                f"{config.checkpoint_dir}"
            )
            print(f"[APEX RL] Log file: {config.training_log_path}")
            print(f"[APEX RL] TensorBoard: tensorboard --logdir {config.log_dir}")
            print(f"[APEX RL] Summary: {config.summary_path}")
            print("=" * 78)
        finally:
            if vec_env is not None:
                try:
                    vec_env.close()
                finally:
                    if eval_env is not None:
                        eval_env.close()
            elif eval_env is not None:
                eval_env.close()
    return summary


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m training.train_dqn",
        description="Train a DQN agent on the existing APEX RL RacingEnv (discrete actions, headless).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--track",
        "-t",
        default=DEFAULT_TRACK,
        help="Track key or alias: green_valley (easy), silverstone_technical (medium), neon_challenge (hard).",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=DEFAULT_TIMESTEPS,
        help="Number of environment steps to train for (new steps when resuming).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed (non-negative).")
    parser.add_argument(
        "--model-dir",
        default=DEFAULT_MODEL_DIR,
        help="Directory for latest/best/final models, replay buffer, checkpoints and summary "
        "(defaults to models/dry_run with --dry-run).",
    )
    parser.add_argument(
        "--log-dir",
        default=DEFAULT_LOG_DIR,
        help="Root directory for TensorBoard event files (defaults to logs/dry_run with --dry-run).",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional suffix for the TensorBoard run name (e.g. lr5e-4).",
    )
    parser.add_argument(
        "--resume",
        default=None,
        metavar="PATH",
        help="Full resume from latest_model.zip; latest_replay_buffer.pkl must sit in the same folder. "
        "Adds --timesteps new steps while restoring networks, optimizer, counters and replay buffer.",
    )
    parser.add_argument(
        "--device",
        default=DEFAULT_DEVICE,
        choices=["cuda", "cpu"],
        help="Device for DQN model and batches. CUDA is the default and fails clearly if unavailable; "
        "pass cpu explicitly to train on CPU.",
    )
    parser.add_argument(
        "--random-spawn",
        action="store_true",
        help="Train from random positions around the lap instead of the start line.",
    )

    dqn = parser.add_argument_group("DQN hyperparameters")
    dqn.add_argument(
        "--hidden-sizes",
        nargs="+",
        type=int,
        default=list(DEFAULT_HIDDEN_SIZES),
        help="Hidden layer widths of the Q-network MLP.",
    )
    dqn.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    dqn.add_argument("--buffer-size", type=int, default=DEFAULT_BUFFER_SIZE)
    dqn.add_argument("--learning-starts", type=int, default=DEFAULT_LEARNING_STARTS)
    dqn.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Replay minibatch size (no AMP or gradient accumulation is used).",
    )
    dqn.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    dqn.add_argument("--train-freq", type=int, default=DEFAULT_TRAIN_FREQ)
    dqn.add_argument(
        "--gradient-steps",
        type=int,
        default=DEFAULT_GRADIENT_STEPS,
        help="Gradient updates per training step (-1 = one update per environment step).",
    )
    dqn.add_argument("--target-update-interval", type=int, default=DEFAULT_TARGET_UPDATE_INTERVAL)
    dqn.add_argument("--exploration-fraction", type=float, default=DEFAULT_EXPLORATION_FRACTION)
    dqn.add_argument("--exploration-final-eps", type=float, default=DEFAULT_EXPLORATION_FINAL_EPS)

    ev = parser.add_argument_group("epochs, validation and evaluation")
    ev.add_argument(
        "--epoch-steps",
        "--eval-freq",
        dest="epoch_steps",
        type=int,
        default=DEFAULT_EPOCH_STEPS,
        help="Environment steps per epoch; each epoch runs validation loss + greedy evaluation and saves checkpoints.",
    )
    ev.add_argument("--eval-episodes", type=int, default=DEFAULT_EVAL_EPISODES)
    ev.add_argument(
        "--eval-max-steps",
        type=int,
        default=DEFAULT_EVAL_MAX_STEPS,
        help="Per-episode step limit of the separate evaluation environment.",
    )
    ev.add_argument(
        "--eval-max-seconds",
        type=float,
        default=DEFAULT_EVAL_MAX_SECONDS,
        help="Per-episode simulated-time limit of the separate evaluation environment.",
    )
    ev.add_argument(
        "--validation-transitions",
        type=int,
        default=DEFAULT_VALIDATION_TRANSITIONS,
        help="Fixed validation transitions collected once from a separate environment and never added to replay.",
    )

    log = parser.add_argument_group("logging, checkpoints and dry run")
    log.add_argument(
        "--checkpoint-freq",
        type=int,
        default=DEFAULT_CHECKPOINT_FREQ,
        help="Save periodic checkpoint into <model-dir>/checkpoints/ every N environment steps.",
    )
    log.add_argument(
        "--log-every",
        type=int,
        default=DEFAULT_LOG_EVERY,
        help="Print/log one batch line every N gradient updates (default 1 = every update).",
    )
    log.add_argument(
        "--dry-run",
        action="store_true",
        help="Run only a few gradient batches in models/dry_run and logs/dry_run with reduced learning_starts.",
    )
    log.add_argument(
        "--dry-run-batches",
        type=int,
        default=DEFAULT_DRY_RUN_BATCHES,
        help="Number of gradient-update batches to run in --dry-run mode.",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> TrainingConfig:
    return TrainingConfig(
        track=args.track,
        timesteps=args.timesteps,
        seed=args.seed,
        model_dir=args.model_dir,
        log_dir=args.log_dir,
        run_name=args.run_name,
        resume=args.resume,
        device=args.device,
        random_spawn=args.random_spawn,
        hidden_sizes=tuple(args.hidden_sizes),
        learning_rate=args.learning_rate,
        buffer_size=args.buffer_size,
        learning_starts=args.learning_starts,
        batch_size=args.batch_size,
        gamma=args.gamma,
        train_freq=args.train_freq,
        gradient_steps=args.gradient_steps,
        target_update_interval=args.target_update_interval,
        exploration_fraction=args.exploration_fraction,
        exploration_final_eps=args.exploration_final_eps,
        epoch_steps=args.epoch_steps,
        eval_episodes=args.eval_episodes,
        eval_max_steps=args.eval_max_steps,
        eval_max_seconds=args.eval_max_seconds,
        validation_transitions=args.validation_transitions,
        checkpoint_freq=args.checkpoint_freq,
        log_every=args.log_every,
        dry_run=args.dry_run,
        dry_run_batches=args.dry_run_batches,
    )


def parse_training_config(argv: Optional[Sequence[str]] = None) -> TrainingConfig:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return config_from_args(args)
    except ValueError as exc:
        parser.error(str(exc))
        raise  # pragma: no cover - parser.error raises SystemExit


def main(argv: Optional[Sequence[str]] = None) -> int:
    config = parse_training_config(argv)
    try:
        run_training(config)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
