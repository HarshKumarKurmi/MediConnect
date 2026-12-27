"""Finalize a completed unified-v1 evaluation CSV without rerunning simulations."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from run_unified_experiment_v1 import (
    CONFIG_DEFAULT,
    COORD_AUDIT,
    RESULT_OUTPUT_DEFAULT,
    RL_OUTPUT_DEFAULT,
    load_config,
    paired_statistics,
    protected_hashes,
    input_hashes,
    sha256,
    summary,
    write_svg_figures,
)


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    result_output = RESULT_OUTPUT_DEFAULT
    evaluation_path = result_output / "evaluation_metrics.csv"
    if not evaluation_path.exists():
        raise FileNotFoundError(evaluation_path)
    config = load_config(CONFIG_DEFAULT)
    frame = pd.read_csv(evaluation_path)
    frame = frame.drop(columns=["resource_bottleneck_frequency"], errors="ignore")
    frame.to_csv(evaluation_path, index=False)
    metrics = list(config["metrics"])
    summary_frame = summary(frame, metrics)
    summary_frame.to_csv(result_output / "summary_metrics.csv", index=False)
    paired = paired_statistics(frame, metrics, list(config["scenarios"]))
    paired.to_csv(result_output / "paired_statistics.csv", index=False)
    write_svg_figures(summary_frame, result_output / "figures")
    audit_rows = pd.read_csv(COORD_AUDIT).to_dict("records") if COORD_AUDIT.exists() else []
    selected = RL_OUTPUT_DEFAULT / "selected" / "unified_selected_policy.pt"
    manifest = {
        "experiment_version": "unified_four_strategy_v1",
        "strategies": ["Nearest Eligible", "Current Score", "Predictive Demand-Aware", "Reinforcement Learning"],
        "scenarios": list(config["scenarios"]),
        "training_config": str(CONFIG_DEFAULT.relative_to(ROOT)),
        "selected_policy": str(selected.relative_to(ROOT)),
        "held_out_seeds": list(config["held_out_seeds"]),
        "held_out_episode_days": int(config["held_out_episode_days"]),
        "matched_stream_count": int(frame[["scenario", "seed"]].drop_duplicates().shape[0]),
        "coordinate_policy": config["coordinate_policy"],
        "coordinate_statuses": {row["hospital_id"]: row["verification_status"] for row in audit_rows},
        "input_hashes": input_hashes(),
        "protected_hashes": protected_hashes(),
        "metric_set": metrics,
        "statistical_test": config["paired_test"],
        "multiple_comparison_correction": config["multiple_comparison_correction"],
        "historical_artifacts_untouched": True,
    }
    (result_output / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    overall = summary_frame[summary_frame["scenario"] == "overall"]
    composite = overall[overall["metric"].isin(["unmet_allocation_rate", "load_imbalance"])]
    scores = composite.groupby("strategy")["mean"].sum().to_dict()
    report = {
        "experiment_version": "unified_four_strategy_v1",
        "row_count": int(len(frame)),
        "summary_row_count": int(len(summary_frame)),
        "paired_row_count": int(len(paired)),
        "matched_stream_count": manifest["matched_stream_count"],
        "overall_composite_scores": scores,
        "selected_policy_sha256": sha256(selected),
        "input_hashes": manifest["input_hashes"],
        "protected_hashes": manifest["protected_hashes"],
        "coordinate_statuses": manifest["coordinate_statuses"],
        "limitations": [
            "Synthetic/model-derived operational data; no clinical or production claim.",
            "Waiting metrics are estimated pre-allocation proxies.",
            "Distance is straight-line Haversine distance, not road travel time.",
            "Three coordinate records remain review-required or unresolved in provenance.",
            "RL reward weights are inherited provisional research settings.",
        ],
    }
    (result_output / "results_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "# Unified Four-Strategy Experiment v1",
        "",
        "This report is generated from `evaluation_metrics.csv`; no simulation is run by the finalizer.",
        "",
        f"- Evaluation rows: {len(frame)} (four strategies × four scenarios × 20 held-out seeds).",
        f"- Summary rows: {len(summary_frame)}; paired-statistics rows: {len(paired)}.",
        "- Statistical test: two-sided paired Wilcoxon signed-rank with Holm correction within each scenario/metric family.",
        "- Waiting metrics are estimated pre-allocation operational proxies, not measured elapsed patient waiting time.",
        "- Operational values are synthetic/model-derived; real hospital identities and coordinates are reference data only.",
        "",
        "## Overall composite (unmet allocation rate + load imbalance)",
        "",
    ]
    for strategy, score in sorted(scores.items(), key=lambda item: item[1]):
        lines.append(f"- {strategy}: {score:.6f}")
    (result_output / "research_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
