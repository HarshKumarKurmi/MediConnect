"""Small CPU-friendly Q-network."""

from __future__ import annotations

import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, observation_dim: int, action_count: int, hidden_sizes: tuple[int, ...] = (128, 128)):
        super().__init__()
        layers: list[nn.Module] = []
        previous = observation_dim
        for size in hidden_sizes:
            layers.extend([nn.Linear(previous, size), nn.ReLU()])
            previous = size
        layers.append(nn.Linear(previous, action_count))
        self.model = nn.Sequential(*layers)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.model(observations)
