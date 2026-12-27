"""Database-independent contract checks for RL-2 training artifacts."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.research_pipeline_v2 import input_hashes, protected_hashes


def main() -> None:
    config = json.loads((ROOT / "research_rl/configs/rl2_training_v1.json").read_text(encoding="utf-8"))
    assert set(config["init_seeds"]).isdisjoint(range(20)), "RL seeds overlap frozen V2 seeds"
    assert set(config["validation_seeds"]).isdisjoint(config["init_seeds"])
    assert config["device"] == "cpu"
    assert len(config["init_seeds"]) >= 2
    snapshot_path = ROOT / "research_rl/results/rl2/training_config_snapshot.json"
    selected = ROOT / "research_rl/results/rl2/selected/rl2_selected_policy.pt"
    assert snapshot_path.exists() and selected.exists(), "RL-2 training/selection artifacts missing"
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    assert snapshot["status"] == "SELECTED_ON_VALIDATION_PENDING_HELD_OUT_EVALUATION"
    assert snapshot["input_hashes"] == input_hashes()
    assert snapshot["protected_hashes"] == protected_hashes()
    assert len(snapshot["input_hashes"]) == 8
    print("RL-2 training contract checks passed")


if __name__ == "__main__":
    main()
