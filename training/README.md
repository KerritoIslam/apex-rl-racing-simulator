# APEX RL — DQN Training Framework

This directory is a separate reinforcement-learning layer built on top of the
simulator.  It trains, evaluates and visualises a Stable-Baselines3 **DQN**
agent on the existing `RacingEnv` **without modifying anything in `rl_racing/`**:

- **Same environment**: training and evaluation use `RacingEnv` exactly as
  defined by the simulator — its 7-action discrete space
  (`DISCRETE_ACTIONS`), its 13-feature normalised observation, its physics,
  sensors, checkpoints, lap logic and reward components.
- **Discrete actions**: `0` no-op, `1` accelerate, `2` brake, `3` turn left,
  `4` turn right, `5` accelerate + left, `6` accelerate + right.
- **Headless by default**: training and evaluation never initialise Pygame or
  open a window (`render_mode=None`).  Only `watch_agent` renders, using the
  game's own `RacingView` / HUD.
- **Reproducible**: seeds flow to Python, NumPy, PyTorch, Stable-Baselines3
  and the vectorised environment.
- **Full experiment tracking**: TensorBoard scalars, per-batch console logs,
  per-epoch validation loss and greedy evaluation, a best model selected by
  evaluation score, latest checkpoints with paired replay buffers for full
  resume, a final JSON summary and detailed JSON evaluation reports.

Run every command from the project root.

---

## Installation (Windows / `.venv`, CUDA default)

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-train.txt
```

`requirements-train.txt` pulls in the simulator requirements plus
`stable-baselines3`, `torch==2.14.1+cu126` (from the PyTorch `cu126` wheel
index) and `tensorboard`.  Training defaults to `--device cuda` and refuses to
silently fall back to CPU: if CUDA is unavailable it exits with a clear error.
Pass `--device cpu` explicitly to train on CPU.  To run the test suite as well:

```powershell
.venv\Scripts\python.exe -m pip install pytest
```

---

## Quick Start

```powershell
# 0) Fast GPU smoke run (a few gradient batches in models/dry_run + logs/dry_run)
.venv\Scripts\python.exe -m training.train_dqn --dry-run

# 1) Train the default 100k-step DQN run on Green Valley on CUDA
.venv\Scripts\python.exe -m training.train_dqn

# 2) (optional) Inspect training curves
tensorboard --logdir logs

# 3) Evaluate the best checkpoint on all three circuits
.venv\Scripts\python.exe -m training.evaluate --model models/dqn/best_model.zip --all-tracks

# 4) Watch the trained agent drive with the game renderer
.venv\Scripts\python.exe -m training.watch_agent --model models/dqn/best_model.zip --track green_valley
```

---

## Training — `python -m training.train_dqn`

```powershell
# Full training uses CUDA by default
.venv\Scripts\python.exe -m training.train_dqn --track green_valley --timesteps 100000
.venv\Scripts\python.exe -m training.train_dqn --track neon_challenge --timesteps 50000 --seed 7
.venv\Scripts\python.exe -m training.train_dqn --track silverstone --timesteps 200000 `
    --model-dir models/dqn_silverstone --log-dir logs --run-name lr5e-4 --learning-rate 0.0005

# Explicit CPU run, and a short dry run
.venv\Scripts\python.exe -m training.train_dqn --device cpu --timesteps 10000
.venv\Scripts\python.exe -m training.train_dqn --dry-run

# Full resume from the latest checkpoint (restores networks, optimizer,
# counters, exploration schedule and replay buffer)
.venv\Scripts\python.exe -m training.train_dqn `
    --resume models/dqn/latest_model.zip --timesteps 50000
```

### Defaults

| Option | Default | Notes |
| --- | --- | --- |
| `--track`, `-t` | `green_valley` | Track key or alias (`easy`, `medium`, `silverstone`, `neon`, ...) |
| `--timesteps` | `100000` | Environment steps to train for (new steps when resuming) |
| `--seed` | `42` | Non-negative integer; controls all random sources |
| `--model-dir` | `models/dqn` | Output directory for models, replay buffer, log, checkpoints and summary (`models/dry_run` with `--dry-run`) |
| `--log-dir` | `logs` | Root directory for TensorBoard event files (`logs/dry_run` with `--dry-run`) |
| `--run-name` | none | Optional suffix for the TensorBoard run name |
| `--resume PATH` | none | Full resume from `latest_model.zip`; `latest_replay_buffer.pkl` must be paired in the same folder |
| `--device` | `cuda` | `cuda` (fails clearly if unavailable) or explicit `cpu` |
| `--random-spawn` | off | Train from random lap positions instead of the start line |
| `--hidden-sizes` | `128 128` | Hidden widths of the Q-network MLP (`--hidden-sizes 64 64`) |
| `--learning-rate` | `0.0005` | Adam learning rate |
| `--buffer-size` | `100000` | Replay buffer capacity |
| `--learning-starts` | `2000` | Steps of random exploration before gradient updates (capped at `64` with `--dry-run`) |
| `--batch-size` | `64` | Replay minibatch size (no AMP or gradient accumulation) |
| `--gamma` | `0.99` | Discount factor, `(0, 1]` |
| `--train-freq` | `4` | Environment steps between gradient updates |
| `--gradient-steps` | `1` | Gradient updates per training step (`-1` = one per env step) |
| `--target-update-interval` | `1000` | Steps between target-network hard updates |
| `--exploration-fraction` | `0.30` | Fraction of training over which epsilon decays linearly |
| `--exploration-final-eps` | `0.05` | Final epsilon value |
| `--epoch-steps` (alias `--eval-freq`) | `5000` | Environment steps per epoch; each epoch runs validation loss + greedy evaluation and saves latest/best checkpoints |
| `--eval-episodes` | `5` | Greedy episodes per evaluation |
| `--eval-max-steps` | `1800` | Per-episode step limit on the evaluation environment |
| `--eval-max-seconds` | `30.0` | Per-episode simulated-time limit for evaluation |
| `--validation-transitions` | `512` | Fixed random-policy transitions collected once from a separate environment for validation loss; never added to replay |
| `--checkpoint-freq` | `20000` | Periodic model-only checkpoint every N environment steps |
| `--log-every` | `1` | Print a `[batch]` line every N gradient updates |
| `--dry-run` | off | Switch default artifact dirs to `models/dry_run` / `logs/dry_run`, cap `learning_starts` at 64 and run only `--dry-run-batches` gradient batches |
| `--dry-run-batches` | `5` | Number of gradient batches for `--dry-run` (default effective steps: `84`) |

### What gets saved

Under `--model-dir` (default `models/dqn/`):

| Path | Description |
| --- | --- |
| `latest_model.zip` | Latest full-resume model (networks, optimizer, counters, exploration state) |
| `latest_replay_buffer.pkl` | Replay buffer paired **only** with `latest_model.zip` |
| `best_model.zip` | Best policy found by greedy epoch evaluation (no replay buffer) |
| `final_model.zip` | Model after the last training step (no replay buffer) |
| `checkpoints/dqn_<track>_<steps>_steps.zip` | Periodic model-only snapshots (`CheckpointCallback`) |
| `training.log` | Complete console output of the run (also appended on resume in the same dir) |
| `training_summary.json` | Config, diagnostics, hyperparameters, validation/evaluation history, best metrics and artifacts |

Under `--log-dir` (default `logs/`):

- TensorBoard event files in `logs/dqn_<track>[_<run-name>]_<n>/`
  (`<n>` is Stable-Baselines3's run counter).
- `logs/evaluation/` for default evaluation reports written by
  `training.evaluate`.

Checkpoints and TensorBoard logs always live in separate directories.

### Training behaviour

- The training environment is `VecMonitor(DummyVecEnv([RacingEnv(...)]))`,
  fully headless.  Training starts from the start line unless `--random-spawn`
  is given.
- An epoch is a configurable number of absolute environment steps
  (`--epoch-steps`, default `5000`).  At each epoch boundary the run computes
  training loss, validation loss and greedy evaluation metrics, prints an
  `[epoch e/E]` line with reward/completion/crash/checkpoints, records
  TensorBoard scalars, and saves `latest_model.zip` + `latest_replay_buffer.pkl`
  and (when improved) `best_model.zip`.  A final partial epoch is handled at
  the end of training.
- Validation loss uses a fixed transition set collected once from a separate
  seeded random-policy `RacingEnv`; it is never inserted into the training
  replay buffer.  It is a Huber Bellman loss between the online and target
  networks on that fixed set.
- Greedy evaluation uses a **separate** headless `RacingEnv` with a fixed start
  line, `deterministic=True` and episode seeds `seed + i` for
  `i = 0 .. eval-episodes - 1`.  It is never the training environment.
- Best-model selection uses evaluation performance (not validation loss),
  lexicographic (higher is better):
  `(completion_rate, mean_reward, -crash_rate, checkpoint_completion_rate, -mean_lap_time)`.
  An evaluation always runs at the end of training if the final epoch boundary
  was not already evaluated.
- **Full resume**: `--resume models/dqn/latest_model.zip` requires the paired
  `latest_replay_buffer.pkl` in the same folder.  It restores online/target
  networks, optimizer state, `num_timesteps`, `_n_updates`, exploration rate
  and the replay buffer, then trains for `--timesteps` **new** steps with
  absolute step/epoch numbering.  `best_model.zip`, `final_model.zip` and
  periodic checkpoints intentionally have no replay buffer, so resuming from
  them fails with a clear error (and creates no artifact directories).
- `--dry-run` writes to the separate default `models/dry_run` and
  `logs/dry_run`, caps `learning_starts` at 64 and runs only a few gradient
  batches.  With default settings that means 5 batches / 84 steps; pass an
  explicit `--model-dir`/`--log-dir` to override the dry-run directories.
- **Console output** is stage-structured and mirrored to `training.log`:
  startup + library/GPU diagnostics (`[versions]`, `[device]`, `[GPU]`),
  `[data]`, `[stage]` announcements, `[batch]` lines
  (`epoch, step, update, loss, lr, step_time, gpu_mem, elapsed, eta`),
  `[epoch]` validation lines, `[save]` lines and final artifact paths.

### TensorBoard scalars

Main tags written to TensorBoard:

- Per-batch: `train/batch_loss`, `train/batch_time_ms`,
  `train/learning_rate`, `train/gpu_memory_mb`, `train/epoch`, `time/fps`
- Epochs: `train/epoch_loss`, `val/loss`
- Training episodes: `train/episode_reward`, `train/episode_length`,
  `train/episode_completed`, `train/episode_crashed`, `train/episode_checkpoints`,
  `train/rolling_episode_reward`, `train/rolling_episode_length`,
  `train/rolling_completion_rate`, `train/rolling_crash_rate`,
  `train/rolling_checkpoints`
- Online RL logs: `rollout/ep_rew_mean`, `rollout/ep_len_mean`,
  `rollout/exploration_rate`, `train/loss`, `time/fps`
- Validation metrics (`val/*`) and evaluation metrics (`eval/*` are kept for
  compatibility): `completion_rate`, `crash_rate`, `truncation_rate`,
  `mean_reward`, `std_reward`, `mean_episode_length`, `mean_episode_seconds`,
  `mean_checkpoints`, `checkpoint_completion_rate`, `mean_laps_completed`,
  `laps_completed_total`, `mean_speed`, `max_speed`, `improved`, and when a
  lap was completed `mean_lap_time` and `best_lap_time`

```powershell
tensorboard --logdir logs
```

---

## Evaluation — `python -m training.evaluate`

```powershell
python -m training.evaluate --model models/dqn/best_model.zip --all-tracks
python -m training.evaluate --model models/dqn/best_model.zip --track neon --episodes 10
python -m training.evaluate --track green_valley --model models/dqn/best_model.zip `
    --output reports/green_valley.json
```

| Option | Default | Notes |
| --- | --- | --- |
| `--model`, `-m` | required | Saved DQN `.zip` |
| `--track`, `-t` | `green_valley` | One track key/alias (mutually exclusive with `--all-tracks`) |
| `--all-tracks` | off | Evaluate `green_valley`, `silverstone_technical` and `neon_challenge` |
| `--episodes`, `-n` | `5` | Episodes per track (seeds `seed + i`) |
| `--seed` | `42` | First evaluation episode seed |
| `--stochastic` | off | Sample actions instead of greedy argmax |
| `--random-spawn` | off | Evaluate from random positions instead of the start line |
| `--max-steps` | `1800` | Per-episode step limit |
| `--max-seconds` | `30.0` | Per-episode simulated-time limit |
| `--device` | `auto` | `auto`, `cpu` or `cuda` |
| `--output`, `-o` | auto | JSON report path; default `logs/evaluation/<model>_<scope>_<timestamp>.json` |
| `--log-dir` | `logs` | Root logs directory used for the default report path |
| `--no-details` | off | Omit per-episode records from the JSON |

Each track gets a fresh headless `RacingEnv`.  The printed table and JSON
report include per-track metrics, overall equal-weight aggregates and
per-episode details.  The table prints an `OVERALL` row when evaluating
multiple tracks.

### Metric definitions

- **completion_rate** — fraction of episodes ending with a completed lap
  (all checkpoints in order and the finish line crossed).
- **crash_rate** — fraction of episodes in which the car hit a boundary /
  left the drivable area.
- **truncation_rate** — fraction of episodes hitting the step or simulated-time
  limit (`--max-steps` / `--max-seconds`).
- **mean_reward / std_reward** — mean and population standard deviation of
  total episode reward.
- **mean_episode_length / mean_episode_seconds** — mean environment steps and
  simulated seconds per episode.
- **mean_laps_completed** — mean completed laps per episode.
- **mean_checkpoints / checkpoint_completion_rate** — mean number of ordered
  checkpoints passed and mean fraction of the lap's checkpoints passed
  (a completed lap counts all checkpoints).
- **mean_speed / max_speed** — mean of per-step speeds and maximum speed seen.
- **lap_times / mean_lap_time / median_lap_time / best_lap_time /
  std_lap_time** — completed lap times pooled over episodes (`None` when no
  lap was completed; `std_lap_time` is `None` with fewer than two laps).
- **overall** — equal-weight mean of per-track rates and metrics for
  `--all-tracks`; `episodes` is the total and `lap_times` are pooled.

---

## Watching — `python -m training.watch_agent`

```powershell
python -m training.watch_agent --model models/dqn/best_model.zip --track green_valley
python -m training.watch_agent --model models/dqn/best_model.zip --track neon --episodes 2 --rays
```

The agent acts on a headless `RacingEnv` (same discrete actions and
observation as training/evaluation) while frames are drawn by the game's own
`RacingView` and HUD, with the mode label `RL AGENT`, lap timer, minimap,
checkpoint overlay, debug panel and toasts.  Episodes start from the start
line and use seeds `seed + i`.

| Option | Default | Notes |
| --- | --- | --- |
| `--model`, `-m` | required | Saved DQN `.zip` |
| `--track`, `-t` | `green_valley` | Track key or alias |
| `--episodes` | `3` | Episodes to watch |
| `--seed` | `42` | First episode seed |
| `--max-steps` | `0` | Stop after this many steps in total (`0` = watch all episodes) |
| `--device` | `auto` | `auto`, `cpu` or `cuda` |
| `--stochastic` | off | Sample actions instead of greedy argmax |
| `--fps` | `60` | Real-time pacing (`0` = as fast as possible) |
| `--width`, `--height` | `1280`, `720` | Window size (minimum `320x240`) |
| `--rays` | off | Start with sensor rays shown |
| `--centerline` | off | Start with the racing line shown |
| `--debug` | off | Start with the debug panel shown |

### Controls while watching

| Key / action | Effect |
| --- | --- |
| `Esc` or close window | Stop watching and exit cleanly |
| `F1` | Toggle debug panel |
| `F2` | Toggle sensor rays |
| `F3` | Toggle checkpoints |
| `F4` | Toggle racing line (centerline) |
| `F6` | Toggle minimap |

Headless/CI runs work with SDL's dummy video driver
(`SDL_VIDEODRIVER=dummy`, as set by `tests/conftest.py`).

---

## Reproducibility

The same config, seed and device reproduce the same DQN weights and greedy
predictions.  Seeding covers:

- Python `random` and NumPy global RNG (`seed_everything`)
- PyTorch CPU and CUDA RNG
- Stable-Baselines3 `DQN(seed=...)`
- The vectorised training environment (`vec_env.seed(seed)`)
- The fixed validation transition set (separate seeded random-policy env)
- Every evaluation episode (`reset(seed=seed + episode_index)`)

For strict bit-for-bit comparisons use `--device cpu`; CUDA kernels can
introduce non-determinism.  Training time (`duration_seconds`) naturally
differs between identical runs.

---

## Module Layout

| File | Responsibility |
| --- | --- |
| `training/config.py` | `TrainingConfig` defaults (CUDA default, epochs, validation, dry-run), validation and artifact paths, paired replay-buffer path helper |
| `training/env_factory.py` | Headless `RacingEnv`, vectorised/monitored training env factories; discrete action mode pin |
| `training/validation.py` | Fixed validation transition collection from a separate env and Huber validation loss |
| `training/metrics.py` | `EpisodeRecorder`, `EpisodeMetrics`, `EvaluationReport`, evaluation drivers, table formatting, JSON writer, model/env compatibility check |
| `training/callbacks.py` | `TrainingProgressCallback` (episode logging), `TrainingMonitor` (per-batch logs, epoch validation/eval, latest+best saving), plus legacy `RacingEvalCallback` |
| `training/train_dqn.py` | `LoggingDQN` thin subclass, device diagnostics, CUDA enforcement, tee logging, dry-run, full resume, training loop and CLI |
| `training/evaluate.py` | Multi-track evaluation CLI and JSON report |
| `training/watch_agent.py` | Pygame watcher built on `RacingView` + headless env |
| `training/agents.py` | `load_agent` helper for saved `.zip` models |

Tests live in `tests/test_training.py` (configuration and defaults, CUDA
device enforcement, dry-run step calculation and execution, env factories,
validation set/loss, metrics, scripted demo/crash/idle scenarios, tiny
end-to-end training runs, epochs/checkpoints/TensorBoard contents, full replay
resume and missing-buffer errors, determinism, evaluation CLI, watcher,
headless import guarantee).  They use temporary directories and do not touch
`models/` or `logs/`.
