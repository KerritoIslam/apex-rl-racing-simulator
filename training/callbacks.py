"""Training callbacks, epoch monitor and periodic evaluation helpers.

* :class:`TrainingProgressCallback` records per-episode training reward/length
  and rolling completion/crash statistics in TensorBoard.
* :class:`RacingEvalCallback` remains available for standalone periodic greedy
  evaluation on a separate environment.
* :class:`TrainingMonitor` drives the GPU-ready training loop: per-batch
  console/TensorBoard logs, fixed-set validation loss, per-epoch greedy
  evaluation, best/latest checkpointing and full-resume latest replay buffers.
"""
from __future__ import annotations

import math
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from training.config import TrainingConfig
from training.metrics import EvaluationReport, evaluate_agent
from training.validation import ValidationTransitionSet, compute_validation_loss


class TrainingProgressCallback(BaseCallback):
    """Logs training episode rewards, lengths, losses and prints progress."""

    def __init__(self, log_interval: int = 5_000, window: int = 100, verbose: int = 1) -> None:
        super().__init__(verbose)
        self.log_interval = max(0, int(log_interval))
        self.window = max(1, int(window))
        self._recent_rewards: Deque[float] = deque(maxlen=self.window)
        self._recent_lengths: Deque[float] = deque(maxlen=self.window)
        self._recent_completed: Deque[float] = deque(maxlen=self.window)
        self._recent_crashed: Deque[float] = deque(maxlen=self.window)
        self._recent_checkpoints: Deque[float] = deque(maxlen=self.window)

        self._running_reward: Dict[int, float] = {}
        self._running_length: Dict[int, int] = {}

        self.total_episodes = 0
        self.completed_episodes = 0
        self.crashed_episodes = 0
        self.lap_times: List[float] = []
        self._total_reward = 0.0
        self._total_length = 0

        self._start_time = 0.0
        self._start_steps = 0
        self._next_print_step = 0

    # ------------------------------------------------------------------
    def _on_training_start(self) -> None:
        self._start_time = time.perf_counter()
        self._start_steps = int(self.model.num_timesteps)
        if self.log_interval > 0:
            self._next_print_step = self._start_steps + self.log_interval
        else:
            self._next_print_step = float("inf")

    def _record_episode(self, info: Dict[str, Any], reward: float, length: int) -> None:
        completed = bool(info.get("lap_completed", False)) or int(info.get("laps_completed", 0)) > 0
        crashed = bool(info.get("crash_event", False)) or bool(info.get("crashed", False))
        checkpoints = int(info.get("checkpoints_passed", 0))
        if info.get("lap_completed"):
            checkpoints = max(checkpoints, int(info.get("checkpoints_total", checkpoints)))

        self._recent_rewards.append(reward)
        self._recent_lengths.append(float(length))
        self._recent_completed.append(1.0 if completed else 0.0)
        self._recent_crashed.append(1.0 if crashed else 0.0)
        self._recent_checkpoints.append(float(checkpoints))

        self.total_episodes += 1
        self._total_reward += float(reward)
        self._total_length += int(length)
        if completed:
            self.completed_episodes += 1
        if crashed:
            self.crashed_episodes += 1
        if info.get("lap_completed") and info.get("last_lap_time") is not None:
            self.lap_times.append(float(info["last_lap_time"]))

        logger = self.model.logger
        if logger is None:
            return
        # Explicit episode-level series requested for training dashboards.
        logger.record("train/episode_reward", float(reward))
        logger.record("train/episode_length", float(length))
        logger.record("train/episode_completed", 1.0 if completed else 0.0)
        logger.record("train/episode_crashed", 1.0 if crashed else 0.0)
        logger.record("train/episode_checkpoints", float(checkpoints))
        logger.record("train/rolling_episode_reward", float(np.mean(self._recent_rewards)))
        logger.record("train/rolling_episode_length", float(np.mean(self._recent_lengths)))
        logger.record("train/rolling_completion_rate", float(np.mean(self._recent_completed)))
        logger.record("train/rolling_crash_rate", float(np.mean(self._recent_crashed)))
        logger.record("train/rolling_checkpoints", float(np.mean(self._recent_checkpoints)))

    def _on_step(self) -> bool:
        infos = self.locals.get("infos")
        dones = self.locals.get("dones")
        rewards = self.locals.get("rewards")
        if infos is not None and dones is not None:
            for idx, (info, done) in enumerate(zip(infos, dones)):
                step_reward = (
                    float(rewards[idx])
                    if rewards is not None and idx < len(rewards)
                    else float(info.get("reward", 0.0))
                )
                self._running_reward[idx] = self._running_reward.get(idx, 0.0) + step_reward
                self._running_length[idx] = self._running_length.get(idx, 0) + 1
                if not bool(done):
                    continue
                episode = info.get("episode")
                if episode is not None:
                    ep_reward = float(episode.get("r", self._running_reward[idx]))
                    ep_length = int(episode.get("l", self._running_length[idx]))
                else:
                    ep_reward = self._running_reward[idx]
                    ep_length = self._running_length[idx]
                self._running_reward[idx] = 0.0
                self._running_length[idx] = 0
                self._record_episode(info, ep_reward, ep_length)

        if self.log_interval > 0 and self.num_timesteps >= self._next_print_step:
            self._print_progress()
            while self._next_print_step <= self.num_timesteps:
                self._next_print_step += self.log_interval
        return True

    def _print_progress(self) -> None:
        if self.verbose < 1:
            return
        elapsed = max(1e-9, time.perf_counter() - self._start_time)
        steps_done = self.num_timesteps - self._start_steps
        fps = steps_done / elapsed
        logger = self.model.logger
        loss = None
        exploration = None
        if logger is not None:
            loss = logger.name_to_value.get("train/loss")
            exploration = logger.name_to_value.get("rollout/exploration_rate")
            if exploration is None:
                exploration = logger.name_to_value.get("train/exploration_rate")
        loss_txt = f"{float(loss):.4f}" if loss is not None else "n/a"
        eps_txt = f"{float(exploration):.3f}" if exploration is not None else "n/a"
        if self._recent_rewards:
            reward_txt = f"{float(np.mean(self._recent_rewards)):+.2f}"
            length_txt = f"{float(np.mean(self._recent_lengths)):.1f}"
            completion_txt = f"{100.0 * float(np.mean(self._recent_completed)):.1f}%"
            crash_txt = f"{100.0 * float(np.mean(self._recent_crashed)):.1f}%"
            cp_txt = f"{float(np.mean(self._recent_checkpoints)):.2f}"
        else:
            reward_txt = length_txt = cp_txt = "n/a"
            completion_txt = crash_txt = "n/a"
        total = getattr(self.model, "_total_timesteps", None)
        step_txt = (
            f"{self.num_timesteps:,}/{int(total):,}" if total is not None else f"{self.num_timesteps:,}"
        )
        print(
            f"[train] step {step_txt} | episodes {self.total_episodes} | "
            f"reward({len(self._recent_rewards)}) {reward_txt} | length {length_txt} | "
            f"checkpoints {cp_txt} | completion {completion_txt} | crash {crash_txt} | "
            f"loss {loss_txt} | eps {eps_txt} | {fps:,.0f} fps"
        )


class RacingEvalCallback(BaseCallback):
    """Periodic greedy evaluation on a separate environment + best-model saving.

    Improvement order is the lexicographic key
    ``(completion_rate, mean_reward, -crash_rate, checkpoint_completion_rate,
    -mean_lap_time)`` (see :meth:`EvaluationReport.score`).  An evaluation also
    runs once at the end of training if the final timestep was not already
    evaluated, so ``best_model.zip`` always exists when training completes.
    """

    def __init__(
        self,
        eval_env: Any,
        *,
        eval_freq: int = 5_000,
        n_eval_episodes: int = 5,
        seed: int = 42,
        best_model_path: Optional[str | Path] = None,
        deterministic: bool = True,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = int(eval_freq)
        self.n_eval_episodes = int(n_eval_episodes)
        self.seed = int(seed)
        self.best_model_path = Path(best_model_path) if best_model_path is not None else None
        self.deterministic = bool(deterministic)

        self.best_score: Optional[Tuple[float, ...]] = None
        self.best_report: Optional[EvaluationReport] = None
        self.best_timesteps: Optional[int] = None
        self.history: List[Dict[str, Any]] = []
        self._last_eval_step: Optional[int] = None

    # ------------------------------------------------------------------
    def _run_evaluation(self) -> EvaluationReport:
        policy = self.model.policy
        was_training = bool(policy.training)
        policy.set_training_mode(False)
        try:
            return evaluate_agent(
                self.model,
                self.eval_env,
                episodes=self.n_eval_episodes,
                seed=self.seed,
                deterministic=self.deterministic,
            )
        finally:
            policy.set_training_mode(was_training)

    def _evaluate(self, timesteps: int) -> None:
        timesteps = int(timesteps)
        if self._last_eval_step == timesteps:
            return
        self._last_eval_step = timesteps

        report = self._run_evaluation()
        score = report.score()
        improved = self.best_score is None or score > self.best_score
        if improved:
            self.best_score = score
            self.best_report = report
            self.best_timesteps = timesteps
            if self.best_model_path is not None:
                self.best_model_path.parent.mkdir(parents=True, exist_ok=True)
                self.model.save(str(self.best_model_path))

        self.history.append(
            {
                "timesteps": timesteps,
                "improved": bool(improved),
                "metrics": report.summary_dict(),
            }
        )

        logger = self.model.logger
        if logger is not None:
            logger.record("eval/completion_rate", float(report.completion_rate))
            logger.record("eval/crash_rate", float(report.crash_rate))
            logger.record("eval/truncation_rate", float(report.truncation_rate))
            logger.record("eval/mean_reward", float(report.mean_reward))
            logger.record("eval/std_reward", float(report.std_reward))
            logger.record("eval/mean_episode_length", float(report.mean_episode_length))
            logger.record("eval/mean_episode_seconds", float(report.mean_episode_seconds))
            logger.record("eval/mean_checkpoints", float(report.mean_checkpoints))
            logger.record(
                "eval/checkpoint_completion_rate", float(report.checkpoint_completion_rate)
            )
            logger.record("eval/mean_laps_completed", float(report.mean_laps_completed))
            logger.record("eval/laps_completed_total", float(len(report.lap_times)))
            logger.record("eval/mean_speed", float(report.mean_speed))
            logger.record("eval/improved", 1.0 if improved else 0.0)
            if report.mean_lap_time is not None:
                logger.record("eval/mean_lap_time", float(report.mean_lap_time))
            if report.best_lap_time is not None:
                logger.record("eval/best_lap_time", float(report.best_lap_time))
            logger.record("time/total_timesteps", timesteps, exclude="tensorboard")
            logger.dump(timesteps)

        if self.verbose >= 1:
            total_cp = max((e.checkpoints_total for e in report.details), default=0)
            cp_txt = (
                f"{report.mean_checkpoints:.2f}/{total_cp}"
                if total_cp
                else f"{report.mean_checkpoints:.2f}"
            )
            lap_txt = (
                f" | mean_lap {report.mean_lap_time:.3f}s"
                if report.mean_lap_time is not None
                else ""
            )
            print(
                f"[eval] step {timesteps:,} | episodes {report.episodes} | "
                f"reward {report.mean_reward:+.2f} | "
                f"completion {100.0 * report.completion_rate:.1f}% | "
                f"crash {100.0 * report.crash_rate:.1f}% | truncation {100.0 * report.truncation_rate:.1f}% | "
                f"checkpoints {cp_txt}{lap_txt} | best={'yes' if improved else 'no'}"
            )

    # ------------------------------------------------------------------
    def _on_step(self) -> bool:
        if self.eval_freq > 0 and self.num_timesteps >= self.eval_freq:
            last = self._last_eval_step if self._last_eval_step is not None else 0
            if self.num_timesteps - last >= self.eval_freq:
                self._evaluate(self.num_timesteps)
        return True

    def _on_training_end(self) -> None:
        final_step = int(self.model.num_timesteps)
        if self._last_eval_step != final_step:
            self._evaluate(final_step)


# ---------------------------------------------------------------------------
# GPU-ready per-batch logging / epoch validation monitor
# ---------------------------------------------------------------------------
def _format_duration(seconds: Optional[float]) -> str:
    if seconds is None or not math.isfinite(float(seconds)) or float(seconds) < 0.0:
        return "n/a"
    seconds = float(seconds)
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    total = int(round(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    return f"{minutes}m{secs:02d}s"


def _gpu_memory_mb(device: Any) -> Optional[float]:
    try:
        dev = torch.device(device)
        if dev.type != "cuda" or not torch.cuda.is_available():
            return None
        return float(torch.cuda.memory_allocated(dev) / (1024.0**2))
    except Exception:
        return None


def _record_report_metrics(
    logger: Any,
    prefix: str,
    report: EvaluationReport,
    *,
    improved: bool,
) -> None:
    logger.record(f"{prefix}/completion_rate", float(report.completion_rate))
    logger.record(f"{prefix}/crash_rate", float(report.crash_rate))
    logger.record(f"{prefix}/truncation_rate", float(report.truncation_rate))
    logger.record(f"{prefix}/mean_reward", float(report.mean_reward))
    logger.record(f"{prefix}/std_reward", float(report.std_reward))
    logger.record(f"{prefix}/mean_episode_length", float(report.mean_episode_length))
    logger.record(f"{prefix}/mean_episode_seconds", float(report.mean_episode_seconds))
    logger.record(f"{prefix}/mean_checkpoints", float(report.mean_checkpoints))
    logger.record(f"{prefix}/checkpoint_completion_rate", float(report.checkpoint_completion_rate))
    logger.record(f"{prefix}/mean_laps_completed", float(report.mean_laps_completed))
    logger.record(f"{prefix}/laps_completed_total", float(len(report.lap_times)))
    logger.record(f"{prefix}/mean_speed", float(report.mean_speed))
    logger.record(f"{prefix}/max_speed", float(report.max_speed))
    logger.record(f"{prefix}/improved", 1.0 if improved else 0.0)
    if report.mean_lap_time is not None:
        logger.record(f"{prefix}/mean_lap_time", float(report.mean_lap_time))
    if report.best_lap_time is not None:
        logger.record(f"{prefix}/best_lap_time", float(report.best_lap_time))


class TrainingMonitor:
    """Per-batch logs, epoch validation metrics and latest/best checkpoints.

    The monitor is attached to :class:`training.train_dqn.LoggingDQN` and called
    after each SB3 gradient-update batch.  Epoch boundaries are measured in
    absolute environment steps, so a resumed run continues the same epoch
    numbering and counters.  Validation loss uses the fixed transition set;
    best-model selection uses greedy evaluation performance on a separate env.
    """

    def __init__(
        self,
        config: TrainingConfig,
        eval_env: Any,
        validation_set: ValidationTransitionSet,
        *,
        verbose: int = 1,
    ) -> None:
        self.config = config
        self.eval_env = eval_env
        self.validation_set = validation_set
        self.verbose = int(verbose)

        self.epoch_steps = int(config.epoch_steps)
        self.log_every = max(1, int(config.log_every))
        self.validation_batch_size = max(1, int(config.batch_size))

        self.best_model_path = Path(config.best_model_path)
        self.latest_model_path = Path(config.latest_model_path)
        self.latest_replay_buffer_path = Path(config.latest_replay_buffer_path)

        self._start_time = 0.0
        self._start_step = 0
        self._target_timesteps = 0
        self.total_epochs = 0
        self._next_epoch_end = 0
        self._next_log_update = 0

        self._epoch_loss_sum = 0.0
        self._epoch_loss_weight = 0
        self._epoch_batch_count = 0

        self.best_score: Optional[Tuple[float, ...]] = None
        self.best_report: Optional[EvaluationReport] = None
        self.best_timesteps: Optional[int] = None
        self.best_epoch: Optional[int] = None
        self.best_validation_loss: Optional[float] = None
        self.history: List[Dict[str, Any]] = []
        self._last_evaluated_step: Optional[int] = None

    # ------------------------------------------------------------------
    def start(self, model: Any, *, target_timesteps: int) -> None:
        self._start_time = time.perf_counter()
        self._start_step = int(model.num_timesteps)
        self._target_timesteps = int(target_timesteps)
        self.total_epochs = max(1, math.ceil(self._target_timesteps / self.epoch_steps))
        self._next_epoch_end = (self._start_step // self.epoch_steps + 1) * self.epoch_steps
        self._next_log_update = int(getattr(model, "_n_updates", 0)) + self.log_every

    def _current_epoch(self, step: int) -> int:
        step = int(step)
        if step <= 0:
            return 1
        return max(1, (step - 1) // self.epoch_steps + 1)

    def _epoch_training_loss(self) -> Optional[float]:
        if self._epoch_loss_weight <= 0:
            return None
        return self._epoch_loss_sum / float(self._epoch_loss_weight)

    def _reset_epoch_loss(self) -> None:
        self._epoch_loss_sum = 0.0
        self._epoch_loss_weight = 0
        self._epoch_batch_count = 0

    # ------------------------------------------------------------------
    def after_train_batch(
        self,
        model: Any,
        *,
        loss: Optional[float],
        elapsed_seconds: float,
        updates: int,
    ) -> None:
        step = int(model.num_timesteps)
        epoch = self._current_epoch(step)
        if updates > 0 and loss is not None and math.isfinite(float(loss)):
            self._epoch_loss_sum += float(loss) * int(updates)
            self._epoch_loss_weight += int(updates)
            self._epoch_batch_count += 1

        updates_total = int(getattr(model, "_n_updates", 0))
        if self.log_every <= 1 or updates_total >= self._next_log_update:
            self._log_batch(
                model,
                epoch=epoch,
                step=step,
                loss=loss,
                elapsed_seconds=elapsed_seconds,
                updates=updates,
            )
            while self._next_log_update <= updates_total:
                self._next_log_update += self.log_every

        while step >= self._next_epoch_end:
            completed_epoch = self._next_epoch_end // self.epoch_steps
            self._next_epoch_end += self.epoch_steps
            self._finish_epoch(model, epoch=completed_epoch, timesteps=step)

    def _log_batch(
        self,
        model: Any,
        *,
        epoch: int,
        step: int,
        loss: Optional[float],
        elapsed_seconds: float,
        updates: int,
    ) -> None:
        loss_value = float(loss) if loss is not None else float("nan")
        loss_txt = f"{loss_value:.6f}" if math.isfinite(loss_value) else "n/a"
        lr = float(model.policy.optimizer.param_groups[0]["lr"])
        gpu_mem = _gpu_memory_mb(getattr(model, "device", "cpu"))
        gpu_txt = f"{gpu_mem:.1f}MB" if gpu_mem is not None else "n/a"

        now = time.perf_counter()
        elapsed_wall = max(1e-9, now - self._start_time)
        steps_done = max(0, step - self._start_step)
        fps = steps_done / elapsed_wall if steps_done > 0 else 0.0
        remaining = max(0, self._target_timesteps - step)
        eta = remaining / fps if fps > 0.0 else None
        updates_total = int(getattr(model, "_n_updates", 0))

        if self.verbose >= 1:
            print(
                f"[batch] epoch {epoch}/{self.total_epochs} | "
                f"step {step:,}/{self._target_timesteps:,} | update {updates_total:,} "
                f"(+{int(updates)}) | loss {loss_txt} | lr {lr:.6g} | "
                f"step_time {1000.0 * float(elapsed_seconds):.1f}ms | "
                f"gpu_mem {gpu_txt} | elapsed {_format_duration(elapsed_wall)} | "
                f"eta {_format_duration(eta)}"
            )

        logger = getattr(model, "logger", None)
        if logger is not None:
            logger.record("train/batch_loss", loss_value)
            logger.record("train/batch_time_ms", 1000.0 * float(elapsed_seconds))
            logger.record("train/learning_rate", lr)
            logger.record("train/gpu_memory_mb", float(gpu_mem) if gpu_mem is not None else 0.0)
            logger.record("train/epoch", float(epoch))
            logger.record("time/fps", float(fps))
            logger.dump(int(step))

    # ------------------------------------------------------------------
    def _run_evaluation(self, model: Any) -> EvaluationReport:
        policy = model.policy
        was_training = bool(policy.training)
        policy.set_training_mode(False)
        try:
            return evaluate_agent(
                model,
                self.eval_env,
                episodes=int(self.config.eval_episodes),
                seed=int(self.config.seed),
                deterministic=True,
            )
        finally:
            policy.set_training_mode(was_training)

    def _finish_epoch(self, model: Any, *, epoch: int, timesteps: int) -> None:
        timesteps = int(timesteps)
        train_loss = self._epoch_training_loss()
        self._reset_epoch_loss()

        if self.verbose >= 1:
            print(
                f"[stage] Validating epoch {epoch}/{self.total_epochs} "
                f"at step {timesteps:,} (fixed validation set + greedy eval) ..."
            )
        validation_loss = compute_validation_loss(
            model,
            self.validation_set,
            batch_size=self.validation_batch_size,
        )
        report = self._run_evaluation(model)
        self._last_evaluated_step = timesteps

        score = report.score()
        improved = self.best_score is None or score > self.best_score
        if improved:
            self.best_score = score
            self.best_report = report
            self.best_timesteps = timesteps
            self.best_epoch = epoch
            self.best_validation_loss = float(validation_loss)
            self.best_model_path.parent.mkdir(parents=True, exist_ok=True)
            # Best checkpoints never contain the replay buffer.
            model.save(str(self.best_model_path))

        self.history.append(
            {
                "epoch": int(epoch),
                "timesteps": timesteps,
                "improved": bool(improved),
                "train_loss": train_loss,
                "validation_loss": float(validation_loss),
                "metrics": report.summary_dict(),
            }
        )

        logger = getattr(model, "logger", None)
        if logger is not None:
            if train_loss is not None:
                logger.record("train/epoch_loss", float(train_loss))
            logger.record("val/loss", float(validation_loss))
            _record_report_metrics(logger, "val", report, improved=improved)
            _record_report_metrics(logger, "eval", report, improved=improved)
            logger.record("time/total_timesteps", timesteps, exclude="tensorboard")
            logger.dump(timesteps)

        if self.verbose >= 1:
            total_cp = max((e.checkpoints_total for e in report.details), default=0)
            cp_txt = (
                f"{report.mean_checkpoints:.2f}/{total_cp}"
                if total_cp
                else f"{report.mean_checkpoints:.2f}"
            )
            lap_txt = (
                f" | mean_lap {report.mean_lap_time:.3f}s"
                if report.mean_lap_time is not None
                else ""
            )
            train_txt = f"{train_loss:.6f}" if train_loss is not None else "n/a"
            print(
                f"[epoch {epoch}/{self.total_epochs}] step {timesteps:,}/{self._target_timesteps:,} | "
                f"train_loss {train_txt} | val_loss {validation_loss:.6f} | "
                f"reward {report.mean_reward:+.2f} | "
                f"completion {100.0 * report.completion_rate:.1f}% | "
                f"crash {100.0 * report.crash_rate:.1f}% | "
                f"truncation {100.0 * report.truncation_rate:.1f}% | "
                f"checkpoints {cp_txt} | episode_len {report.mean_episode_length:.1f}"
                f"{lap_txt} | best={'yes' if improved else 'no'}"
            )
            print(f"[stage] Saving epoch {epoch} checkpoints ...")
        self._save_latest(model)
        if self.verbose >= 1:
            replay_size = int(model.replay_buffer.size()) if model.replay_buffer is not None else 0
            print(
                f"[save] epoch {epoch}: latest={self.latest_model_path.name} + "
                f"{self.latest_replay_buffer_path.name} (replay_size={replay_size:,}) | "
                f"best={self.best_model_path.name if improved else 'unchanged'}"
            )

    def _save_latest(self, model: Any) -> None:
        if model.replay_buffer is None:
            raise RuntimeError("cannot save latest checkpoint without a replay buffer")
        self.latest_model_path.parent.mkdir(parents=True, exist_ok=True)
        self.latest_replay_buffer_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(self.latest_model_path))
        model.save_replay_buffer(str(self.latest_replay_buffer_path))

    def finish(self, model: Any) -> None:
        final_step = int(model.num_timesteps)
        if self._last_evaluated_step != final_step:
            self._finish_epoch(
                model,
                epoch=self._current_epoch(final_step),
                timesteps=final_step,
            )
        elif (
            not self.latest_model_path.exists()
            or not self.latest_replay_buffer_path.exists()
        ):
            self._save_latest(model)
