"""Held-out, matched-stream RL-2 comparative evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_rl.agents.double_dqn import DoubleDQNAgent
from research_rl.evaluation.comparison import (
    ALL_STRATEGIES, BASELINE_NAMES, matched_stream_fingerprint, paired_wilcoxon,
    simulate_baseline, simulate_rl,
)
from utils.research_pipeline_v2 import (
    _load_los, generate_patient_stream, input_hashes, load_v2_inputs,
    protected_hashes, transform_demand,
)

TRAINING_SNAPSHOT = ROOT / "research_rl/results/rl2/training_config_snapshot.json"
DEFAULT_CONFIG = ROOT / "research_rl/configs/rl2_evaluation_v1.json"
DEFAULT_OUTPUT = ROOT / "research_rl/results/rl2/held_out"
SELECTED_POLICY = ROOT / "research_rl/results/rl2/selected/rl2_selected_policy.pt"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _summary(frame: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    rows = []
    for (scenario, strategy), group in frame.groupby(["scenario", "strategy"], sort=True):
        for metric in metrics:
            values = group[metric].astype(float)
            n = len(values)
            mean_value = float(values.mean()) if n else 0.0
            std_value = float(values.std(ddof=1)) if n > 1 else 0.0
            margin = 1.96 * std_value / np.sqrt(n) if n > 1 else 0.0
            rows.append({"scenario": scenario, "strategy": strategy, "metric": metric,
                         "n": n, "mean": mean_value, "std": std_value,
                         "ci95_low": mean_value - margin, "ci95_high": mean_value + margin})
    for strategy, group in frame.groupby("strategy", sort=True):
        for metric in metrics:
            values = group[metric].astype(float)
            n = len(values)
            mean_value = float(values.mean()) if n else 0.0
            std_value = float(values.std(ddof=1)) if n > 1 else 0.0
            margin = 1.96 * std_value / np.sqrt(n) if n > 1 else 0.0
            rows.append({"scenario": "overall", "strategy": strategy, "metric": metric,
                         "n": n, "mean": mean_value, "std": std_value,
                         "ci95_low": mean_value - margin, "ci95_high": mean_value + margin})
    return pd.DataFrame(rows)


def _paired(frame: pd.DataFrame, metrics: list[str], scenarios: list[str]) -> pd.DataFrame:
    rows = []
    candidate = "Reinforcement Learning"
    for scenario in list(scenarios) + ["overall"]:
        subset = frame if scenario == "overall" else frame[frame["scenario"] == scenario]
        subset = subset.copy()
        subset["pair_key"] = subset["scenario"].astype(str) + "|" + subset["seed"].astype(str)
        for baseline in BASELINE_NAMES:
            for metric in metrics:
                result = paired_wilcoxon(subset, metric, candidate, baseline)
                rows.append({"scenario": scenario, "candidate": candidate, "baseline": baseline,
                             "metric": metric, **result})
    return pd.DataFrame(rows)


def run(config_path: Path = DEFAULT_CONFIG, output_dir: Path = DEFAULT_OUTPUT,
        selected_policy: Path = SELECTED_POLICY) -> dict:
    config = load_json(config_path)
    if not selected_policy.exists():
        raise FileNotFoundError(f"Selected validation checkpoint not found: {selected_policy}")
    before_inputs, before_protected = input_hashes(), protected_hashes()
    hospitals, profiles, demand = load_v2_inputs()
    los_predictions = _load_los(profiles)
    agent = DoubleDQNAgent.load(selected_policy)
    rows: list[dict] = []
    fingerprints: list[dict] = []
    for scenario in config["scenarios"]:
        for seed in config["held_out_seeds"]:
            fingerprint_a = matched_stream_fingerprint(hospitals, profiles, demand, scenario, int(seed), int(config["episode_days"]))
            fingerprint_b = matched_stream_fingerprint(hospitals, profiles, demand, scenario, int(seed), int(config["episode_days"]))
            if fingerprint_a != fingerprint_b:
                raise RuntimeError(f"Non-reproducible matched stream: {scenario}/{seed}")
            fingerprints.append({"scenario": scenario, "seed": int(seed), "arrivals": len(fingerprint_a), "matched": True})
            transformed = transform_demand(demand, scenario)
            dates = sorted(transformed["date"].unique())[:int(config["episode_days"])]
            window = transformed[transformed["date"].isin(dates)].copy()
            matched_stream = generate_patient_stream(profiles, hospitals, window, int(seed), los_predictions)
            for strategy in BASELINE_NAMES:
                metrics = simulate_baseline(strategy, hospitals, profiles, demand, scenario, int(seed), episode_days=int(config["episode_days"]), stream=matched_stream)
                metrics["pair_key"] = f"{scenario}|{seed}"
                rows.append(metrics)
            metrics, rl_fingerprint = simulate_rl(agent, scenario, int(seed), episode_days=int(config["episode_days"]), return_stream=True)
            if rl_fingerprint != fingerprint_a:
                raise RuntimeError(f"RL stream differs from baseline stream: {scenario}/{seed}")
            metrics["pair_key"] = f"{scenario}|{seed}"
            rows.append(metrics)
    frame = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "evaluation_metrics.csv", index=False)
    metrics = list(config["metrics"])
    summary = _summary(frame, metrics)
    summary.to_csv(output_dir / "summary_metrics.csv", index=False)
    paired = _paired(frame, metrics, list(config["scenarios"]))
    paired.to_csv(output_dir / "paired_statistics.csv", index=False)
    after_inputs, after_protected = input_hashes(), protected_hashes()
    if before_inputs != after_inputs or before_protected != after_protected:
        raise RuntimeError("Frozen V1/V2 hashes changed during RL-2 evaluation")
    composite = summary[(summary["scenario"] == "overall") & (summary["metric"].isin(["unmet_allocation_rate", "load_imbalance"]))]
    means = composite.groupby("strategy")["mean"].sum().to_dict()
    rl_score = float(means.get("Reinforcement Learning", float("inf")))
    baseline_best = min((float(means.get(name, float("inf"))) for name in BASELINE_NAMES), default=float("inf"))
    if rl_score < baseline_best:
        policy_status = "RL_BETTER_ON_RESEARCH_COMPOSITE"
    elif np.isclose(rl_score, baseline_best):
        policy_status = "EVALUATED_NO_CLEAR_ADVANTAGE"
    else:
        policy_status = "RL_WORSE_ON_RESEARCH_COMPOSITE"
    result = {
        "evaluation_version": config["evaluation_version"], "policy_status": policy_status,
        "status_interpretation": "Research comparison only; no clinical or production claim.",
        "selected_policy": str(selected_policy.relative_to(ROOT)),
        "selected_policy_sha256": sha256(selected_policy), "config": config,
        "input_hashes": before_inputs, "protected_hashes": before_protected,
        "stream_fingerprints": fingerprints, "strategy_names": list(ALL_STRATEGIES),
        "row_count": int(len(frame)), "summary_row_count": int(len(summary)),
        "paired_row_count": int(len(paired)), "overall_composite_scores": means,
    }
    (output_dir / "results_summary.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--selected-policy", type=Path, default=SELECTED_POLICY)
    args = parser.parse_args()
    print(json.dumps(run(args.config, args.output_dir, args.selected_policy), indent=2))


if __name__ == "__main__":
    main()
