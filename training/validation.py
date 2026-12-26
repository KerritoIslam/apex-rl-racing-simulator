"""Fixed validation transitions and epoch validation loss for DQN.

The validation set is collected once, before training, by stepping a separate
headless ``RacingEnv`` with a seeded random policy.  It is deliberately kept
apart from the training environment and is never inserted into the online
replay buffer.  Each epoch the monitor evaluates the current online Q-network
against the fixed target network to report a Huber validation loss.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from training.env_factory import make_headless_env


@dataclass
class ValidationTransitionSet:
    """Fixed array of Bellman-validation transitions."""

    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_observations: np.ndarray
    dones: np.ndarray
    track: str
    seed: int

    @property
    def size(self) -> int:
        return int(self.observations.shape[0])


def collect_validation_transitions(
    track: str,
    *,
    transitions: int = 512,
    seed: int = 42,
) -> ValidationTransitionSet:
    """Collect fixed transitions from a separate headless environment.

    Actions come from a seeded NumPy generator over the simulator's existing
    discrete action space.  The environment is created only for this
    collection and closed afterwards; no transition touches the training
    environment or replay buffer.
    """
    transitions = int(transitions)
    seed = int(seed)
    if transitions < 1:
        raise ValueError("transitions must be >= 1")
    if seed < 0:
        raise ValueError("seed must be a non-negative integer")

    env = make_headless_env(track)
    rng = np.random.default_rng(seed)
    observations: list[np.ndarray] = []
    actions: list[int] = []
    rewards: list[float] = []
    next_observations: list[np.ndarray] = []
    dones: list[float] = []

    try:
        obs, _ = env.reset(seed=seed)
        episode_index = 0
        num_actions = int(env.action_space.n)
        while len(observations) < transitions:
            action = int(rng.integers(0, num_actions))
            next_obs, reward, terminated, truncated, _ = env.step(action)
            observations.append(np.asarray(obs, dtype=np.float32).reshape(-1).copy())
            actions.append(action)
            rewards.append(float(reward))
            next_observations.append(np.asarray(next_obs, dtype=np.float32).reshape(-1).copy())
            dones.append(1.0 if (terminated or truncated) else 0.0)
            obs = next_obs
            if terminated or truncated:
                episode_index += 1
                obs, _ = env.reset(seed=seed + episode_index)
    finally:
        env.close()

    return ValidationTransitionSet(
        observations=np.stack(observations, axis=0).astype(np.float32),
        actions=np.asarray(actions, dtype=np.int64).reshape(-1, 1),
        rewards=np.asarray(rewards, dtype=np.float32).reshape(-1, 1),
        next_observations=np.stack(next_observations, axis=0).astype(np.float32),
        dones=np.asarray(dones, dtype=np.float32).reshape(-1, 1),
        track=str(track),
        seed=seed,
    )


def compute_validation_loss(
    model: Any,
    validation_set: ValidationTransitionSet,
    *,
    batch_size: int = 256,
) -> float:
    """Mean Huber Bellman loss on a fixed validation set.

    The Q-network and target network are evaluated in inference mode without
    gradients or optimizer updates; the policy's previous training mode is
    restored before returning.
    """
    batch_size = int(batch_size)
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if validation_set.size < 1:
        raise ValueError("validation set is empty")

    device = torch.device(getattr(model, "device", "cpu"))
    policy = model.policy
    was_training = bool(getattr(policy, "training", False))
    policy.set_training_mode(False)

    observations = torch.as_tensor(validation_set.observations, dtype=torch.float32, device=device)
    actions = torch.as_tensor(validation_set.actions, dtype=torch.int64, device=device)
    rewards = torch.as_tensor(validation_set.rewards, dtype=torch.float32, device=device)
    next_observations = torch.as_tensor(
        validation_set.next_observations, dtype=torch.float32, device=device
    )
    dones = torch.as_tensor(validation_set.dones, dtype=torch.float32, device=device)

    q_net = model.q_net
    q_net_target = model.q_net_target
    gamma = float(model.gamma)
    total_loss = 0.0
    total_count = 0

    try:
        with torch.no_grad():
            for start in range(0, validation_set.size, batch_size):
                end = min(start + batch_size, validation_set.size)
                obs_batch = observations[start:end]
                action_batch = actions[start:end]
                reward_batch = rewards[start:end]
                next_obs_batch = next_observations[start:end]
                done_batch = dones[start:end]

                next_q_values = q_net_target(next_obs_batch).max(dim=1, keepdim=True).values
                target_q_values = reward_batch + (1.0 - done_batch) * gamma * next_q_values
                current_q_values = q_net(obs_batch).gather(1, action_batch)
                loss = F.smooth_l1_loss(current_q_values, target_q_values, reduction="sum")
                total_loss += float(loss.item())
                total_count += int(end - start)
    finally:
        policy.set_training_mode(was_training)

    return total_loss / max(1, total_count)
