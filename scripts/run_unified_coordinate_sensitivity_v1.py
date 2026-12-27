"""Run the confirmed-coordinate sensitivity experiment only.

The primary unified-v1 outputs are never overwritten. Patient streams are
regenerated deterministically from the frozen V2 inputs and the same held-out
scenario/seed pairs; only the candidate hospital network is restricted.
"""
from __future__ import annotations

import hashlib
import json
import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_unified_experiment_v1 import (  # noqa: E402
    CONFIG_DEFAULT,
    COORD_AUDIT,
    RL_OUTPUT_DEFAULT,
    holm_adjust,
    input_hashes,
    load_config,
    paired_statistics,
    protected_hashes,
    sha256,
    summary,
    write_svg_figures,
)
from research_rl.evaluation.comparison import (  # noqa: E402
    ALL_STRATEGIES,
    BASELINE_NAMES,
    matched_stream_fingerprint,
    simulate_baseline,
    simulate_rl,
)
from research_rl.training.train_rl2 import train_one, validate_checkpoint  # noqa: E402
from research_rl.agents.double_dqn import DoubleDQNAgent  # noqa: E402
from utils.research_pipeline_v2 import (  # noqa: E402
    _load_los,
    generate_patient_stream,
    load_v2_inputs,
    transform_demand,
)


CONFIG = ROOT / "research_rl/configs/unified_v1_confirmed8_training.json"
RL_OUTPUT = ROOT / "research_rl/results/unified_v1_confirmed8"
RESULT_OUTPUT = ROOT / "data/research_results_unified_v1_confirmed8"
CONFIRMED8 = ["REAL-01", "REAL-04", "REAL-05", "REAL-07", "REAL-08", "REAL-09", "REAL-10", "REAL-11"]


def stream_hash(fingerprint: list[str]) -> str:
    return hashlib.sha256("\n".join(fingerprint).encode("utf-8")).hexdigest()


def train_policy(config: dict) -> Path:
    checkpoints = []
    training_rows = []
    scored = []
    for seed in config["init_seeds"]:
        checkpoint, rows = train_one(int(seed), config, RL_OUTPUT)
        checkpoints.append(checkpoint)
        training_rows.extend(rows)
    (RL_OUTPUT / "training").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(training_rows).to_csv(RL_OUTPUT / "training/training_metrics.csv", index=False)
    validation_rows = []
    for checkpoint in checkpoints:
        score, rows = validate_checkpoint(checkpoint, config)
        scored.append((score, checkpoint))
        validation_rows.extend(rows)
    scored.sort(key=lambda value: (value[0], value[1].name))
    score, selected = scored[0]
    selected_path = RL_OUTPUT / "selected/confirmed8_selected_policy.pt"
    selected_path.parent.mkdir(parents=True, exist_ok=True)
    agent = DoubleDQNAgent.load(selected)
    agent.save(selected_path, {"status": "SELECTED_ON_CONFIRMED8_VALIDATION", "selected_from": selected.name,
                               "validation_selection_score": score, "training_version": config["training_version"]})
    pd.DataFrame(validation_rows).to_csv(RL_OUTPUT / "validation_metrics.csv", index=False)
    (RL_OUTPUT / "validation_summary.json").write_text(json.dumps({"selected_checkpoint": selected.name,
        "selected_score": score, "candidates": [{"checkpoint": p.name, "score": s} for s, p in scored]}, indent=2), encoding="utf-8")
    return selected_path


def main(skip_training: bool = False) -> None:
    config = load_config(CONFIG)
    before_inputs, before_protected = input_hashes(), protected_hashes()
    hospitals, profiles, demand = load_v2_inputs()
    filtered_hospitals = hospitals[hospitals["real_hospital_id"].isin(CONFIRMED8)].copy()
    if filtered_hospitals["real_hospital_id"].tolist() != CONFIRMED8:
        raise RuntimeError("Confirmed hospital subset does not match the approved order")
    policy = RL_OUTPUT / "selected/confirmed8_selected_policy.pt" if skip_training else train_policy(config)
    if not policy.exists():
        raise FileNotFoundError(policy)
    agent = DoubleDQNAgent.load(policy)
    los = _load_los(profiles)
    rows = []
    fingerprints = []
    for scenario in config["scenarios"]:
        transformed = transform_demand(demand, scenario)
        dates = sorted(transformed["date"].unique())[:int(config["held_out_episode_days"])]
        window = transformed[transformed["date"].isin(dates)].copy()
        for seed in config["held_out_seeds"]:
            seed = int(seed)
            fingerprint = matched_stream_fingerprint(hospitals, profiles, demand, scenario, seed, int(config["held_out_episode_days"]))
            stream = generate_patient_stream(profiles, hospitals, window, seed, los)
            actual = [f"{r['arrival_date']}|{r['required_department']}|{r['required_care_level']}|{r['requires_ventilator']}|{r['requires_oxygen']}|{r['latitude']:.8f}|{r['longitude']:.8f}" for r in stream]
            if fingerprint != actual:
                raise RuntimeError(f"Stream mismatch for {scenario}/{seed}")
            fingerprints.append({"scenario": scenario, "seed": seed, "arrivals": len(fingerprint), "stream_sha256": stream_hash(fingerprint), "matched_primary_stream": True})
            for strategy in BASELINE_NAMES:
                metrics = simulate_baseline(strategy, filtered_hospitals, profiles, demand, scenario, seed,
                                            episode_days=int(config["held_out_episode_days"]), stream=stream)
                metrics["pair_key"] = f"{scenario}|{seed}"
                rows.append(metrics)
            metrics, rl_fingerprint = simulate_rl(agent, scenario, seed, episode_days=int(config["held_out_episode_days"]),
                                                  return_stream=True, allowed_hospital_ids=CONFIRMED8)
            if rl_fingerprint != fingerprint:
                raise RuntimeError(f"RL stream mismatch for {scenario}/{seed}")
            metrics["pair_key"] = f"{scenario}|{seed}"
            rows.append(metrics)
    frame = pd.DataFrame(rows).drop(columns=["resource_bottleneck_frequency"], errors="ignore")
    RESULT_OUTPUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(RESULT_OUTPUT / "evaluation_metrics.csv", index=False)
    metrics = list(config["metrics"])
    summary_frame = summary(frame, metrics)
    summary_frame.to_csv(RESULT_OUTPUT / "summary_metrics.csv", index=False)
    paired = paired_statistics(frame, metrics, list(config["scenarios"]))
    paired.to_csv(RESULT_OUTPUT / "paired_statistics.csv", index=False)
    write_svg_figures(summary_frame, RESULT_OUTPUT / "figures")
    pd.DataFrame(fingerprints).to_csv(RESULT_OUTPUT / "stream_fingerprints.csv", index=False)
    audit = pd.read_csv(COORD_AUDIT).set_index("hospital_id")
    manifest = {
        "experiment_version": "unified_four_strategy_confirmed8_v1",
        "candidate_hospital_ids": CONFIRMED8,
        "excluded_hospital_ids": ["REAL-02", "REAL-03", "REAL-06"],
        "coordinate_statuses": {hid: str(audit.loc[hid, "verification_status"]) for hid in audit.index if hid in CONFIRMED8},
        "source_primary_experiment": "data/research_results_unified_v1/evaluation_metrics.csv",
        "stream_reuse_policy": "deterministic regeneration from frozen V2 inputs and identical held-out scenario/seed pairs",
        "strategies": list(ALL_STRATEGIES), "scenarios": list(config["scenarios"]),
        "held_out_seeds": list(config["held_out_seeds"]), "held_out_episode_days": config["held_out_episode_days"],
        "matched_stream_count": len(fingerprints), "training_config": str(CONFIG.relative_to(ROOT)),
        "selected_policy": str(policy.relative_to(ROOT)), "input_hashes": before_inputs,
        "protected_hashes": before_protected, "metric_set": metrics,
        "statistical_test": config["paired_test"], "multiple_comparison_correction": config["multiple_comparison_correction"],
        "primary_unified_v1_untouched": True,
    }
    (RESULT_OUTPUT / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    overall = summary_frame[summary_frame["scenario"] == "overall"]
    composite = overall[overall["metric"].isin(["unmet_allocation_rate", "load_imbalance"])]
    scores = composite.groupby("strategy")["mean"].sum().to_dict()
    report = {"experiment_version": manifest["experiment_version"], "row_count": len(frame), "summary_row_count": len(summary_frame),
              "paired_row_count": len(paired), "matched_stream_count": len(fingerprints), "overall_composite_scores": scores,
              "candidate_hospital_ids": CONFIRMED8, "excluded_hospital_ids": manifest["excluded_hospital_ids"],
              "selected_policy_sha256": sha256(policy), "input_hashes": before_inputs, "protected_hashes": before_protected,
              "limitations": ["Sensitivity tests coordinate-provenance exclusions, not a directly comparable network change.",
                              "Operational values are synthetic/model-derived.", "Waiting values are estimated pre-allocation proxies.",
                              "RL was retrained with independent confirmed8 training/validation seeds; held-out seeds are unchanged."]}
    (RESULT_OUTPUT / "results_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (RESULT_OUTPUT / "research_report.md").write_text("# Confirmed-coordinate sensitivity experiment v1\n\n" +
        "This experiment reuses the primary held-out scenario/seed streams and restricts all methods to the eight confirmed-coordinate hospitals.\n\n" +
        "Overall composite values (unmet rate + load imbalance):\n" + "\n".join(f"- {k}: {v:.6f}" for k, v in sorted(scores.items(), key=lambda x: x[1])) + "\n", encoding="utf-8")
    if before_inputs != input_hashes() or before_protected != protected_hashes():
        raise RuntimeError("Frozen V1/V2 artifact hashes changed")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-training", action="store_true")
    args = parser.parse_args()
    main(skip_training=args.skip_training)
