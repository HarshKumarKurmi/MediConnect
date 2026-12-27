"""Reproducible CPU pilot training for the isolated RL-1 workstream."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_rl.agents.double_dqn import DoubleDQNAgent
from research_rl.environment.mediconnect_env import MediConnectAllocationEnv
from research_rl.environment.state import observation_dimension


DEFAULT_CONFIG = ROOT / "research_rl" / "configs" / "rl1_training_v1.json"
DEFAULT_ENV_CONFIG = ROOT / "research_rl" / "configs" / "rl1_environment_v1.json"
DEFAULT_REWARD_CONFIG = ROOT / "research_rl" / "configs" / "rl1_reward_v1.json"
DEFAULT_OUTPUT = ROOT / "research_rl" / "results" / "pilot"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def run_training(episodes: int, seed: int, output_dir: Path, checkpoint_interval: int, episode_days: int | None = None, config_path: Path = DEFAULT_CONFIG) -> dict:
    config = load_json(config_path)
    config["episodes"] = int(episodes)
    config["seed"] = int(seed)
    if episode_days is not None:
        config["episode_days"] = int(episode_days)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = MediConnectAllocationEnv(DEFAULT_ENV_CONFIG, DEFAULT_REWARD_CONFIG, scenario="normal", episode_days=config["episode_days"])
    agent = DoubleDQNAgent(observation_dimension(), env.action_space.n, config, seed=seed, device="cpu")
    rows = []
    for episode in range(config["episodes"]):
        observation, info = env.reset(seed=seed + episode)
        total_reward = 0.0
        losses = []
        allocated = unmet = 0
        distances = []
        waits = []
        episode_steps = 0
        done = False
        while not done:
            action = agent.select_action(observation, info["action_mask"], explore=True)
            next_observation, reward, terminated, truncated, next_info = env.step(action)
            agent.store(observation, action, reward, next_observation, terminated, truncated, next_info["action_mask"])
            if agent.steps % int(config.get("train_frequency", 4)) == 0:
                loss = agent.update()
                if loss is not None:
                    losses.append(loss)
            total_reward += float(reward)
            episode_steps += 1
            allocated += int(next_info.get("reason") == "allocated")
            unmet += int(next_info.get("reason") != "allocated")
            if next_info.get("selected_distance_km") is not None:
                distances.append(float(next_info["selected_distance_km"]))
            waits.append(float(next_info.get("estimated_wait_minutes", 0.0)))
            observation, info = next_observation, next_info
            done = bool(terminated or truncated)
        rows.append({
            "episode": episode + 1,
            "seed": seed + episode,
            "total_reward": total_reward,
            "mean_loss": float(np.mean(losses)) if losses else 0.0,
            "steps": episode_steps,
            "allocated": allocated,
            "unmet": unmet,
            "mean_distance_km": float(np.mean(distances)) if distances else 0.0,
            "mean_estimated_wait_minutes": float(np.mean(waits)) if waits else 0.0,
            "invalid_actions": env.invalid_action_count,
        })
        if checkpoint_interval > 0 and (episode + 1) % checkpoint_interval == 0:
            agent.save(output_dir / f"checkpoint_episode_{episode + 1}.pt", {
                "status": "PILOT_NOT_EVALUATED", "environment_config_sha256": sha256(DEFAULT_ENV_CONFIG), "reward_config_sha256": sha256(DEFAULT_REWARD_CONFIG)
            })
    output_dir.mkdir(parents=True, exist_ok=True)
    final_path = output_dir / "double_dqn_pilot.pt"
    agent.save(final_path, {
        "status": "PILOT_NOT_EVALUATED",
        "environment_config": str(DEFAULT_ENV_CONFIG.relative_to(ROOT)),
        "reward_config": str(DEFAULT_REWARD_CONFIG.relative_to(ROOT)),
        "environment_config_sha256": sha256(DEFAULT_ENV_CONFIG),
        "reward_config_sha256": sha256(DEFAULT_REWARD_CONFIG),
        "observation_dimension": observation_dimension(),
        "action_count": env.action_space.n,
        "device": "cpu",
    })
    (output_dir / "training_config_snapshot.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    with (output_dir / "training_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["episode"])
        writer.writeheader()
        writer.writerows(rows)
    return {"checkpoint": str(final_path), "episodes": rows, "observation_dimension": int(observation_dimension()), "action_count": int(env.action_space.n)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint-interval", type=int, default=None)
    parser.add_argument("--episode-days", type=int, default=None)
    args = parser.parse_args()
    base = load_json(args.config)
    result = run_training(
        args.episodes if args.episodes is not None else int(base["episodes"]),
        args.seed if args.seed is not None else int(base["seed"]),
        args.output_dir,
        args.checkpoint_interval if args.checkpoint_interval is not None else int(base.get("checkpoint_interval", 1)),
        args.episode_days,
        args.config,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
