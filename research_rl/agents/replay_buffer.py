"""Deterministic replay buffer for masked Double DQN."""

from __future__ import annotations

from collections import deque
import random

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int = 0):
        self.capacity = int(capacity)
        self.items = deque(maxlen=self.capacity)
        self.rng = random.Random(int(seed))

    def add(self, observation, action, reward, next_observation, terminated, truncated, next_mask):
        self.items.append((
            np.asarray(observation, dtype=np.float32), int(action), float(reward),
            np.asarray(next_observation, dtype=np.float32), bool(terminated), bool(truncated),
            np.asarray(next_mask, dtype=np.bool_),
        ))

    def sample(self, batch_size: int):
        batch = self.rng.sample(list(self.items), int(batch_size))
        observations, actions, rewards, next_observations, terminated, truncated, masks = zip(*batch)
        return {
            "observations": np.stack(observations),
            "actions": np.asarray(actions, dtype=np.int64),
            "rewards": np.asarray(rewards, dtype=np.float32),
            "next_observations": np.stack(next_observations),
            "terminated": np.asarray(terminated, dtype=np.float32),
            "truncated": np.asarray(truncated, dtype=np.float32),
            "next_masks": np.stack(masks),
        }

    def __len__(self):
        return len(self.items)
