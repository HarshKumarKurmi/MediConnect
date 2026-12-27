"""CPU-only masked Double DQN implementation."""

from __future__ import annotations

from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from research_rl.agents.networks import QNetwork
from research_rl.agents.replay_buffer import ReplayBuffer


class DoubleDQNAgent:
    def __init__(self, observation_dim: int, action_count: int, config: dict, seed: int = 1000, device: str = "cpu"):
        if str(device).lower() != "cpu":
            raise ValueError("RL-1 is CPU-only; device must be 'cpu'")
        self.observation_dim = int(observation_dim)
        self.action_count = int(action_count)
        self.config = dict(config)
        self.seed = int(seed)
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        self.device = torch.device("cpu")
        hidden = tuple(int(value) for value in self.config.get("hidden_sizes", [128, 128]))
        self.online = QNetwork(self.observation_dim, self.action_count, hidden).to(self.device)
        self.target = QNetwork(self.observation_dim, self.action_count, hidden).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=float(self.config.get("learning_rate", 5e-4)))
        self.loss_fn = nn.SmoothL1Loss()
        self.replay = ReplayBuffer(int(self.config.get("replay_capacity", 20000)), seed=self.seed)
        self.steps = 0
        self.updates = 0

    @staticmethod
    def _masked_q(q_values: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        return q_values.masked_fill(~masks.bool(), torch.finfo(q_values.dtype).min)

    def epsilon(self) -> float:
        start = float(self.config.get("epsilon_start", 1.0))
        end = float(self.config.get("epsilon_end", 0.05))
        decay = max(1, int(self.config.get("epsilon_decay_steps", 5000)))
        return max(end, start - (start - end) * self.steps / decay)

    def select_action(self, observation, action_mask, *, explore: bool = True) -> int:
        mask = np.asarray(action_mask, dtype=np.bool_)
        valid = np.flatnonzero(mask)
        if not len(valid):
            raise ValueError("Action mask contains no valid action")
        if explore and random.random() < self.epsilon():
            action = int(random.choice(valid.tolist()))
        else:
            with torch.no_grad():
                tensor = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
                values = self._masked_q(self.online(tensor), torch.as_tensor(mask, dtype=torch.bool, device=self.device).unsqueeze(0))
                action = int(torch.argmax(values, dim=1).item())
        self.steps += 1
        return action

    def store(self, observation, action, reward, next_observation, terminated, truncated, next_mask):
        self.replay.add(observation, action, reward, next_observation, terminated, truncated, next_mask)

    def update(self) -> float | None:
        batch_size = int(self.config.get("batch_size", 64))
        if len(self.replay) < max(batch_size, int(self.config.get("warmup_steps", 128))):
            return None
        batch = self.replay.sample(batch_size)
        obs = torch.as_tensor(batch["observations"], dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch["actions"], dtype=torch.long, device=self.device).unsqueeze(1)
        rewards = torch.as_tensor(batch["rewards"], dtype=torch.float32, device=self.device)
        next_obs = torch.as_tensor(batch["next_observations"], dtype=torch.float32, device=self.device)
        done = torch.as_tensor(np.maximum(batch["terminated"], batch["truncated"]), dtype=torch.float32, device=self.device)
        next_masks = torch.as_tensor(batch["next_masks"], dtype=torch.bool, device=self.device)
        current = self.online(obs).gather(1, actions).squeeze(1)
        with torch.no_grad():
            online_next = self._masked_q(self.online(next_obs), next_masks)
            next_actions = torch.argmax(online_next, dim=1)
            target_next_all = self.target(next_obs)
            target_next = target_next_all.gather(1, next_actions.unsqueeze(1)).squeeze(1)
            no_next = ~next_masks.any(dim=1)
            target_next = target_next.masked_fill(no_next, 0.0)
            target = rewards + float(self.config.get("gamma", 0.99)) * (1.0 - done) * target_next
        loss = self.loss_fn(current, target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), float(self.config.get("gradient_clip_norm", 5.0)))
        self.optimizer.step()
        self.updates += 1
        if self.updates % int(self.config.get("target_update_frequency", 250)) == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    def save(self, path: str | Path, metadata: dict | None = None) -> None:
        payload = {
            "agent_version": "masked_double_dqn_v1",
            "observation_dim": self.observation_dim,
            "action_count": self.action_count,
            "seed": self.seed,
            "config": self.config,
            "online_state_dict": self.online.state_dict(),
            "target_state_dict": self.target.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "steps": self.steps,
            "updates": self.updates,
            "metadata": metadata or {},
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, Path(path))

    @classmethod
    def load(cls, path: str | Path, *, map_location: str = "cpu") -> "DoubleDQNAgent":
        payload = torch.load(Path(path), map_location=map_location, weights_only=False)
        agent = cls(payload["observation_dim"], payload["action_count"], payload["config"], seed=payload.get("seed", 1000), device="cpu")
        agent.online.load_state_dict(payload["online_state_dict"])
        agent.target.load_state_dict(payload["target_state_dict"])
        agent.optimizer.load_state_dict(payload["optimizer_state_dict"])
        agent.steps = int(payload.get("steps", 0))
        agent.updates = int(payload.get("updates", 0))
        agent.metadata = payload.get("metadata", {})
        return agent
