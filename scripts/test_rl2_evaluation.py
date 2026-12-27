"""Database-independent checks for held-out RL-2 comparison outputs."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    out = ROOT / "research_rl/results/rl2/held_out"
    evaluation = pd.read_csv(out / "evaluation_metrics.csv")
    summary = pd.read_csv(out / "summary_metrics.csv")
    paired = pd.read_csv(out / "paired_statistics.csv")
    report = json.loads((out / "results_summary.json").read_text(encoding="utf-8"))
    assert set(evaluation["strategy"]) == {"Nearest Eligible", "Current Score", "Predictive Demand-Aware", "Reinforcement Learning"}
    assert set(evaluation["scenario"]) == {"normal", "surge", "icu_reduction", "uneven"}
    assert evaluation["pair_key"].nunique() == 8
    assert int(evaluation["eligibility_violations"].sum()) == 0
    assert len(summary) == 5 * 4 * 13
    assert len(paired) == 5 * 3 * 13
    assert all(report["stream_fingerprints"])
    assert all(item["matched"] for item in report["stream_fingerprints"])
    assert report["row_count"] == len(evaluation)
    assert report["policy_status"] in {"RL_BETTER_ON_RESEARCH_COMPOSITE", "EVALUATED_NO_CLEAR_ADVANTAGE", "RL_WORSE_ON_RESEARCH_COMPOSITE"}
    print("RL-2 held-out evaluation checks passed")


if __name__ == "__main__":
    main()
