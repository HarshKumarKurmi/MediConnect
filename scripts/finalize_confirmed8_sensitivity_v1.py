"""Assemble the isolated confirmed-coordinate sensitivity outputs.

This script only reads the frozen V2 inputs, the isolated batch outputs and the
separately trained confirmed-8 policy.  It never touches the primary unified
experiment directory.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_unified_experiment_v1 import paired_statistics, summary, write_svg_figures
from utils.research_pipeline_v2 import load_v2_inputs

OUT = ROOT / "data/research_results_unified_v1_confirmed8"
BATCH = OUT / "batches"
RL = ROOT / "research_rl/results/unified_v1_confirmed8"
SCENARIOS = ["normal", "surge", "icu_reduction", "uneven"]
SEEDS = list(range(4200, 4220))
ALLOWED = ["REAL-01", "REAL-04", "REAL-05", "REAL-07", "REAL-08", "REAL-09", "REAL-10", "REAL-11"]
METRICS = [
    "avg_distance_km", "avg_estimated_wait_minutes", "p90_estimated_wait_minutes",
    "p95_estimated_wait_minutes", "load_imbalance", "unmet_allocation_rate",
    "resource_utilization", "eligibility_violations", "priority_wait_critical",
    "priority_wait_high", "priority_wait_moderate", "priority_wait_low",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    frames = []
    streams = []
    for scenario in SCENARIOS:
        candidates = sorted(BATCH.glob(f"{scenario}*.csv"))
        candidates = [p for p in candidates if not p.name.endswith("_streams.csv")]
        if not candidates:
            raise FileNotFoundError(f"No batches for {scenario}")
        scenario_frames = [pd.read_csv(p) for p in candidates]
        scenario_frame = pd.concat(scenario_frames, ignore_index=True)
        expected = {f"{scenario}|{seed}" for seed in SEEDS}
        actual = set(scenario_frame["pair_key"].astype(str))
        if actual != expected or len(scenario_frame) != 80:
            raise ValueError(f"Unexpected {scenario} batches: rows={len(scenario_frame)} keys={len(actual)}")
        frames.append(scenario_frame)
        stream_files = sorted(BATCH.glob(f"{scenario}*_streams.csv"))
        streams.extend(pd.concat([pd.read_csv(p) for p in stream_files], ignore_index=True).to_dict("records"))

    frame = pd.concat(frames, ignore_index=True)
    if len(frame) != 320:
        raise ValueError(f"Expected 320 evaluation rows, got {len(frame)}")
    frame = frame.drop(columns=["resource_bottleneck_frequency"], errors="ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "evaluation_metrics.csv", index=False)
    stream_frame = pd.DataFrame(streams).drop_duplicates(subset=["scenario", "seed"])
    if len(stream_frame) != 80:
        raise ValueError(f"Expected 80 stream fingerprints, got {len(stream_frame)}")
    stream_frame.to_csv(OUT / "stream_fingerprints.csv", index=False)
    summary_frame = summary(frame, METRICS)
    paired_frame = paired_statistics(frame, METRICS, SCENARIOS)
    summary_frame.to_csv(OUT / "summary_metrics.csv", index=False)
    paired_frame.to_csv(OUT / "paired_statistics.csv", index=False)
    write_svg_figures(summary_frame, OUT / "figures")

    hospitals, _, _ = load_v2_inputs()
    candidate = hospitals[hospitals["real_hospital_id"].isin(ALLOWED)].copy()
    candidate[[c for c in ["real_hospital_id", "hospital_name", "latitude", "longitude"] if c in candidate.columns]].to_csv(OUT / "candidate_hospital_manifest.csv", index=False)
    manifest = {
        "experiment_version": "unified_four_strategy_confirmed8_v1",
        "status": "coordinate_sensitivity_only",
        "allowed_hospital_ids": ALLOWED,
        "excluded_hospital_ids": [f"REAL-{i:02d}" for i in [2, 3, 6]],
        "scenarios": SCENARIOS,
        "held_out_seeds": SEEDS,
        "held_out_episode_days": 3,
        "matched_stream_count": 80,
        "evaluation_row_count": 320,
        "strategies": sorted(frame["strategy"].unique().tolist()),
        "metrics": METRICS,
        "coordinate_policy": "confirmed-coordinate sensitivity subset; deterministic streams regenerated from frozen V2 inputs",
        "training_config": "research_rl/configs/unified_v1_confirmed8_training.json",
        "selected_policy": "research_rl/results/unified_v1_confirmed8/selected/confirmed8_selected_policy.pt",
        "selected_policy_sha256": sha256(RL / "selected/confirmed8_selected_policy.pt"),
        "statistical_test": "two-sided paired Wilcoxon signed-rank",
        "multiple_comparison_correction": "Holm within each scenario/metric family",
        "historical_artifacts_untouched": True,
        "operational_claim": False,
    }
    (OUT / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    overall = summary_frame[summary_frame["scenario"] == "overall"]
    report = {
        "experiment_version": manifest["experiment_version"],
        "row_count": len(frame),
        "summary_row_count": len(summary_frame),
        "paired_row_count": len(paired_frame),
        "matched_stream_count": len(stream_frame),
        "candidate_hospital_ids": ALLOWED,
        "excluded_hospital_ids": manifest["excluded_hospital_ids"],
        "overall_means": overall.to_dict("records"),
        "limitations": [
            "Coordinate sensitivity only; not a replacement for the primary unified experiment.",
            "Operational state, demand and waiting values are synthetic/model-derived.",
            "Estimated waiting is a pre-allocation proxy, not measured elapsed patient time.",
            "Three V2 hospitals with unresolved/review-required coordinates are excluded from this sensitivity subset.",
        ],
    }
    (OUT / "results_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (OUT / "research_report.md").write_text(
        "# Confirmed-coordinate sensitivity report\n\n"
        "This isolated analysis re-evaluates the frozen four-strategy experiment on the eight hospitals whose V2 coordinates are confirmed. "
        "The same 80 deterministic patient streams (four scenarios × 20 seeds) and three-day horizon are used; only the eligible hospital set changes. "
        "Results are sensitivity evidence, not operational or clinical claims. Waiting values are estimated pre-allocation proxies.\n\n"
        "Excluded coordinate records: REAL-02, REAL-03 and REAL-06 (review-required or unresolved in the V2 coordinate audit).\n",
        encoding="utf-8",
    )
    print(json.dumps({"rows": len(frame), "summary_rows": len(summary_frame), "paired_rows": len(paired_frame), "streams": len(stream_frame)}, indent=2))


if __name__ == "__main__":
    main()
