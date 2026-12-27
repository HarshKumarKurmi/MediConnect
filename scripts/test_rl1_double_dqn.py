"""Database-independent Double DQN tests."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research_rl.agents.double_dqn import DoubleDQNAgent
from research_rl.environment.mediconnect_env import MediConnectAllocationEnv
from research_rl.environment.state import observation_dimension


CONFIG = {
    "batch_size": 4,
    "replay_capacity": 32,
    "learning_rate": 0.001,
    "gamma": 0.99,
    "epsilon_start": 0.0,
    "epsilon_end": 0.0,
    "epsilon_decay_steps": 1,
    "warmup_steps": 4,
    "target_update_frequency": 1,
    "hidden_sizes": [32, 32],
    "gradient_clip_norm": 5.0,
}


def main() -> None:
    torch.set_num_threads(1)
    agent = DoubleDQNAgent(observation_dimension(), 12, CONFIG, seed=1201)
    assert next(agent.online.parameters()).device.type == "cpu"
    observation = np.zeros(observation_dimension(), dtype=np.float32)
    mask = np.zeros(12, dtype=np.bool_)
    mask[3] = True
    assert agent.select_action(observation, mask, explore=False) == 3
    for index in range(8):
        agent.store(observation, 3, 1.0, observation, False, False, mask)
    loss = agent.update()
    assert loss is not None and np.isfinite(loss)
    assert agent.updates == 1
    assert len(agent.replay) == 8

    # Deterministic masked selection with matching seeds and weights.
    other = DoubleDQNAgent(observation_dimension(), 12, CONFIG, seed=1201)
    other.online.load_state_dict(agent.online.state_dict())
    assert agent.select_action(observation, mask, explore=False) == other.select_action(observation, mask, explore=False)

    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "agent.pt"
        agent.save(checkpoint, {"status": "PILOT_NOT_EVALUATED"})
        loaded = DoubleDQNAgent.load(checkpoint)
        assert loaded.observation_dim == observation_dimension()
        assert loaded.action_count == 12
        assert loaded.metadata["status"] == "PILOT_NOT_EVALUATED"
        assert loaded.select_action(observation, mask, explore=False) == 3

    # A short environment smoke integration confirms loaded actions respect masks.
    env = MediConnectAllocationEnv(episode_days=1)
    obs, info = env.reset(seed=1202)
    action = loaded.select_action(obs, info["action_mask"], explore=False)
    assert bool(info["action_mask"][action])
    print("RL-1 Double DQN tests passed on CPU.")


if __name__ == "__main__":
    main()
