"""RL-2 multi-initialization training and validation selection.

This module is research-only. It writes under ``research_rl/results/rl2`` and
does not import Flask, SQLAlchemy, or mutate frozen V1/V2 inputs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

# A single deterministic CPU thread avoids large per-step thread-pool overhead
# for this small research environment; it does not change model semantics.
torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_rl.agents.double_dqn import DoubleDQNAgent
from research_rl.environment.mediconnect_env import MediConnectAllocationEnv
from research_rl.environment.state import observation_dimension
from research_rl.evaluation.comparison import simulate_rl
from utils.research_pipeline_v2 import SCENARIOS, input_hashes, protected_hashes

DEFAULT_CONFIG = ROOT / "research_rl/configs/rl2_training_v1.json"
DEFAULT_OUTPUT = ROOT / "research_rl/results/rl2"
ENV_CONFIG = ROOT / "research_rl/configs/rl1_environment_v1.json"
REWARD_CONFIG = ROOT / "research_rl/configs/rl1_reward_v1.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one(init_seed: int, config: dict, output_dir: Path) -> tuple[Path, list[dict]]:
    """Train one independent initialization and return its checkpoint/metrics."""
    _set_seed(init_seed)
    agent_config = dict(config)
    agent = DoubleDQNAgent(observation_dimension(), 12, agent_config, seed=init_seed, device="cpu")
    rows: list[dict] = []
    scenarios = list(config["scenarios"])
    for episode in range(int(config["episodes_per_init"])):
        scenario = scenarios[episode % len(scenarios)]
        episode_seed = int(init_seed + episode)
        env = MediConnectAllocationEnv(ENV_CONFIG, REWARD_CONFIG, scenario=scenario,
                                       episode_days=int(config["train_episode_days"]),
                                       allowed_hospital_ids=config.get("allowed_hospital_ids"))
        observation, info = env.reset(seed=episode_seed, options={"scenario": scenario, "start_day": 0})
        total_reward = 0.0
        losses: list[float] = []
        allocated = unmet = 0
        distances: list[float] = []
        waits: list[float] = []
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
            allocated += int(next_info.get("reason") == "allocated")
            unmet += int(next_info.get("reason") != "allocated")
            if next_info.get("selected_distance_km") is not None:
                distances.append(float(next_info["selected_distance_km"]))
            waits.append(float(next_info.get("estimated_wait_minutes", 0.0)))
            observation, info = next_observation, next_info
            done = bool(terminated or truncated)
        rows.append({
            "init_seed": init_seed, "episode": episode + 1, "episode_seed": episode_seed,
            "scenario": scenario, "steps": env.episode_steps, "total_reward": total_reward,
            "mean_loss": float(np.mean(losses)) if losses else 0.0,
            "allocated": allocated, "unmet": unmet,
            "mean_distance_km": float(np.mean(distances)) if distances else 0.0,
            "mean_estimated_wait_minutes": float(np.mean(waits)) if waits else 0.0,
            "invalid_actions": env.invalid_action_count,
        })
    checkpoint = output_dir / "training" / f"checkpoint_init_{init_seed}.pt"
    agent.save(checkpoint, {
        "status": "TRAINED_PENDING_VALIDATION_SELECTION", "init_seed": init_seed,
        "environment_config_sha256": sha256(ENV_CONFIG), "reward_config_sha256": sha256(REWARD_CONFIG),
        "training_version": config["training_version"],
    })
    return checkpoint, rows


def validate_checkpoint(checkpoint: Path, config: dict) -> tuple[float, list[dict]]:
    agent = DoubleDQNAgent.load(checkpoint)
    rows: list[dict] = []
    for scenario in config["scenarios"]:
        for seed in config["validation_seeds"]:
            metrics = simulate_rl(agent, scenario, int(seed), episode_days=int(config["validation_episode_days"]),
                                  allowed_hospital_ids=config.get("allowed_hospital_ids"))
            metrics["checkpoint"] = checkpoint.name
            metrics["selection_score"] = float(metrics["unmet_allocation_rate"] + metrics["load_imbalance"])
            rows.append(metrics)
    score = float(np.mean([row["selection_score"] for row in rows])) if rows else float("inf")
    return score, rows


def run(config_path: Path = DEFAULT_CONFIG, output_dir: Path = DEFAULT_OUTPUT) -> dict:
    config = load_config(config_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    before_inputs, before_protected = input_hashes(), protected_hashes()
    all_training: list[dict] = []
    checkpoints: list[Path] = []
    for seed in config["init_seeds"]:
        checkpoint, rows = train_one(int(seed), config, output_dir)
        checkpoints.append(checkpoint)
        all_training.extend(rows)
    with (output_dir / "training" / "training_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_training[0]))
        writer.writeheader(); writer.writerows(all_training)
    validation_rows: list[dict] = []
    scored: list[tuple[float, Path]] = []
    for checkpoint in checkpoints:
        score, rows = validate_checkpoint(checkpoint, config)
        validation_rows.extend(rows)
        scored.append((score, checkpoint))
    scored.sort(key=lambda value: (value[0], value[1].name))
    selected_score, selected_checkpoint = scored[0]
    selected_dir = output_dir / "selected"
    selected_dir.mkdir(parents=True, exist_ok=True)
    selected_path = selected_dir / "rl2_selected_policy.pt"
    selected_agent = DoubleDQNAgent.load(selected_checkpoint)
    selected_agent.save(selected_path, {
        "status": "SELECTED_ON_VALIDATION_PENDING_HELD_OUT_EVALUATION",
        "selected_from": selected_checkpoint.name, "validation_selection_score": selected_score,
        "training_version": config["training_version"],
    })
    (output_dir / "validation").mkdir(parents=True, exist_ok=True)
    with (output_dir / "validation" / "validation_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(validation_rows[0]))
        writer.writeheader(); writer.writerows(validation_rows)
    (output_dir / "validation" / "validation_summary.json").write_text(json.dumps({
        "selection_metric": config["selection_metric"], "selected_checkpoint": selected_checkpoint.name,
        "selected_score": selected_score, "candidates": [{"checkpoint": p.name, "score": s} for s, p in scored],
    }, indent=2), encoding="utf-8")
    after_inputs, after_protected = input_hashes(), protected_hashes()
    if before_inputs != after_inputs or before_protected != after_protected:
        raise RuntimeError("Frozen V1/V2 hashes changed during RL-2 training")
    snapshot = {
        "config": config, "config_sha256": sha256(config_path), "input_hashes": before_inputs,
        "protected_hashes": before_protected, "selected_checkpoint": str(selected_path.relative_to(ROOT)),
        "selected_validation_score": selected_score, "status": "SELECTED_ON_VALIDATION_PENDING_HELD_OUT_EVALUATION",
    }
    (output_dir / "training_config_snapshot.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    return snapshot


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(run(args.config, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
