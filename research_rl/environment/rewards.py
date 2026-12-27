"""Versioned, configurable provisional pilot reward."""

from __future__ import annotations

from pathlib import Path
import json


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REWARD_PATH = ROOT / "research_rl" / "configs" / "rl1_reward_v1.json"


def load_reward_config(path: str | Path = DEFAULT_REWARD_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def calculate_reward(components: dict[str, float], config: dict) -> tuple[float, dict[str, float]]:
    """Calculate a bounded, auditable reward from normalized components."""
    weights = config["weights"]
    signed = {
        "waiting_time": -float(components.get("waiting_time", 0.0)),
        "travel_distance": -float(components.get("travel_distance", 0.0)),
        "load_imbalance_change": -float(components.get("load_imbalance_change", 0.0)),
        "bottleneck_pressure": -float(components.get("bottleneck_pressure", 0.0)),
        "unmet_allocation": -float(components.get("unmet_allocation", 0.0)),
        "utilization": float(components.get("utilization", 0.0)),
        "invalid_action": -float(components.get("invalid_action", 0.0)),
    }
    weighted = {key: float(weights.get(key, 0.0)) * value for key, value in signed.items()}
    return float(sum(weighted.values())), {**signed, **{f"weighted_{k}": v for k, v in weighted.items()}}
