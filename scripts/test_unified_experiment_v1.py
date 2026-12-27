"""Integrity checks for the versioned four-strategy experiment outputs."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/research_results_unified_v1"


def main() -> None:
    evaluation = pd.read_csv(OUT / "evaluation_metrics.csv")
    summary = pd.read_csv(OUT / "summary_metrics.csv")
    paired = pd.read_csv(OUT / "paired_statistics.csv")
    manifest = json.loads((OUT / "experiment_manifest.json").read_text(encoding="utf-8"))
    assert len(evaluation) == 320, len(evaluation)
    assert len(summary) == 240, len(summary)
    assert len(paired) == 360, len(paired)
    assert evaluation[["scenario", "seed"]].drop_duplicates().shape[0] == 80
    assert set(evaluation["strategy"]) == {
        "Nearest Eligible", "Current Score", "Predictive Demand-Aware", "Reinforcement Learning"
    }
    assert set(evaluation["scenario"]) == {"normal", "surge", "icu_reduction", "uneven"}
    assert "resource_bottleneck_frequency" not in evaluation.columns
    assert "resource_bottleneck_frequency" not in summary["metric"].unique()
    assert set(paired["test"]) == {"two-sided paired Wilcoxon signed-rank"}
    assert set(summary["n"]) == {20, 80}
    assert (evaluation["eligibility_violations"] == 0).all()
    assert (evaluation[["priority_wait_critical", "priority_wait_high", "priority_wait_moderate", "priority_wait_low"]].sum(axis=1) >= 0).all()
    assert manifest["matched_stream_count"] == 80
    assert manifest["historical_artifacts_untouched"] is True
    print("Unified experiment v1 integrity checks passed")


if __name__ == "__main__":
    main()
