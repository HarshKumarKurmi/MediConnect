"""Run the new harmonized four-strategy research experiment.

This script is intentionally versioned and writes only under
``research_rl/results/unified_v1`` and ``data/research_results_unified_v1``.
Historical V1, V2 and RL-2 artifacts are never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

# Existing forecasting artifacts were trained under an older scikit-learn
# release.  The warning is expected and is documented in the experiment
# manifest; suppressing it keeps long held-out runs' progress readable.
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_rl.agents.double_dqn import DoubleDQNAgent
from research_rl.evaluation.comparison import (
    ALL_STRATEGIES,
    BASELINE_NAMES,
    matched_stream_fingerprint,
    simulate_baseline,
    simulate_rl,
)
from research_rl.training.train_rl2 import train_one, validate_checkpoint
from utils.research_pipeline_v2 import (
    _load_los,
    generate_patient_stream,
    input_hashes,
    load_v2_inputs,
    protected_hashes,
    transform_demand,
)

CONFIG_DEFAULT = ROOT / "research_rl/configs/unified_v1_training.json"
RL_OUTPUT_DEFAULT = ROOT / "research_rl/results/unified_v1"
RESULT_OUTPUT_DEFAULT = ROOT / "data/research_results_unified_v1"
COORD_AUDIT = ROOT / "data/real_hospitals_coordinate_audit_v2.csv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def holm_adjust(p_values: list[float]) -> list[float]:
    """Return Holm step-down adjusted p-values in original order."""
    if not p_values:
        return []
    order = np.argsort(np.asarray(p_values, dtype=float))
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (len(p_values) - rank) * float(p_values[index]))
        running = max(running, value)
        adjusted[index] = running
    return adjusted.tolist()


def summary(frame: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    rows: list[dict] = []
    grouped_rows = list(frame.groupby(["scenario", "strategy"], sort=True))
    grouped_rows.extend(("overall", strategy, group) for strategy, group in frame.groupby("strategy", sort=True))
    for item in grouped_rows:
        if len(item) == 2:
            (scenario, strategy), group = item
        else:
            scenario, strategy, group = item
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce").dropna().astype(float)
            n = len(values)
            mean_value = float(values.mean()) if n else float("nan")
            std_value = float(values.std(ddof=1)) if n > 1 else 0.0
            margin = 1.96 * std_value / math.sqrt(n) if n > 1 else 0.0
            rows.append({
                "scenario": scenario,
                "strategy": strategy,
                "metric": metric,
                "n": n,
                "mean": mean_value,
                "std": std_value,
                "ci95_low": mean_value - margin if n else float("nan"),
                "ci95_high": mean_value + margin if n else float("nan"),
            })
    return pd.DataFrame(rows)


def paired_statistics(frame: pd.DataFrame, metrics: list[str], scenarios: list[str]) -> pd.DataFrame:
    rows: list[dict] = []
    comparisons = list(itertools.combinations(ALL_STRATEGIES, 2))
    for scenario in [*scenarios, "overall"]:
        subset = frame if scenario == "overall" else frame[frame["scenario"] == scenario]
        subset = subset.copy()
        subset["pair_key"] = subset["scenario"].astype(str) + "|" + subset["seed"].astype(str)
        for metric in metrics:
            pending: list[dict] = []
            for left, right in comparisons:
                left_values = subset[subset["strategy"] == left].set_index("pair_key")[metric]
                right_values = subset[subset["strategy"] == right].set_index("pair_key")[metric]
                joined = pd.concat([left_values, right_values], axis=1, keys=["left", "right"]).dropna()
                differences = (joined["left"] - joined["right"]).astype(float).to_numpy()
                if len(differences) == 0 or np.allclose(differences, 0.0):
                    statistic = float("nan")
                    p_value = 1.0 if len(differences) else float("nan")
                else:
                    test = wilcoxon(differences, zero_method="wilcox", alternative="two-sided")
                    statistic = float(test.statistic)
                    p_value = float(test.pvalue)
                sd = float(np.std(differences, ddof=1)) if len(differences) > 1 else 0.0
                pending.append({
                    "scenario": scenario,
                    "left_strategy": left,
                    "right_strategy": right,
                    "metric": metric,
                    "n": int(len(differences)),
                    "mean_difference_left_minus_right": float(np.mean(differences)) if len(differences) else float("nan"),
                    "std_difference": sd,
                    "p_value": p_value,
                    "statistic": statistic,
                    "effect_size": float(np.mean(differences) / sd) if sd else 0.0,
                    "effect_size_definition": "standardized paired difference (mean_difference / std_difference)",
                    "test": "two-sided paired Wilcoxon signed-rank",
                    "alpha": 0.05,
                })
            adjusted = holm_adjust([row["p_value"] for row in pending if np.isfinite(row["p_value"])])
            cursor = 0
            for row in pending:
                if np.isfinite(row["p_value"]):
                    row["p_value_holm"] = adjusted[cursor]
                    cursor += 1
                else:
                    row["p_value_holm"] = float("nan")
                rows.append(row)
    return pd.DataFrame(rows)


def write_svg_figures(summary_frame: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    colors = {
        "Nearest Eligible": "#2563eb",
        "Current Score": "#16a34a",
        "Predictive Demand-Aware": "#7c3aed",
        "Reinforcement Learning": "#ea580c",
    }
    strategies = list(ALL_STRATEGIES)

    def val(scenario: str, strategy: str, metric: str) -> float:
        row = summary_frame[(summary_frame.scenario == scenario) & (summary_frame.strategy == strategy) & (summary_frame.metric == metric)]
        return float(row.iloc[0]["mean"])

    def write(name: str, title: str, body: str, width: int = 900, height: int = 460) -> None:
        svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="{title}"><rect width="100%" height="100%" fill="white"/><text x="30" y="36" font-family="Arial,sans-serif" font-size="22" font-weight="bold" fill="#17233f">{title}</text>{body}</svg>'''
        (output_dir / name).write_text(svg, encoding="utf-8")

    # Overall composite = unmet allocation rate + load imbalance.
    rows = []
    composites = {}
    for strategy in strategies:
        composite = val("overall", strategy, "unmet_allocation_rate") + val("overall", strategy, "load_imbalance")
        composites[strategy] = composite
    maximum = max(composites.values()) or 1.0
    for index, strategy in enumerate(strategies):
        y = 90 + index * 75
        width = 690 * composites[strategy] / maximum
        rows.append(f'<text x="30" y="{y + 22}" font-family="Arial" font-size="16" fill="#17233f">{strategy}</text><rect x="250" y="{y}" width="{width:.2f}" height="30" rx="6" fill="{colors[strategy]}"/><text x="{270 + width:.2f}" y="{y + 22}" font-family="Arial" font-size="16" fill="#17233f">{composites[strategy]:.5f}</text>')
    write("01_overall_composite.svg", "Unified experiment: overall composite score", "".join(rows))

    # Scenario imbalance lines.
    scenarios = ["normal", "surge", "icu_reduction", "uneven"]
    plot_x, plot_y, plot_w, plot_h = 80, 70, 760, 300
    lines = [f'<line x1="{plot_x}" y1="{plot_y}" x2="{plot_x}" y2="{plot_y + plot_h}" stroke="#94a3b8"/><line x1="{plot_x}" y1="{plot_y + plot_h}" x2="{plot_x + plot_w}" y2="{plot_y + plot_h}" stroke="#94a3b8"/>']
    max_value = max(val(s, strategy, "load_imbalance") for s in scenarios for strategy in strategies) or 1.0
    for strategy in strategies:
        points = []
        for i, scenario in enumerate(scenarios):
            x = plot_x + i * plot_w / (len(scenarios) - 1)
            y = plot_y + plot_h - plot_h * val(scenario, strategy, "load_imbalance") / max_value
            points.append(f"{x:.1f},{y:.1f}")
        lines.append(f'<polyline fill="none" stroke="{colors[strategy]}" stroke-width="4" points="{" ".join(points)}"/><text x="{plot_x + plot_w - 170}" y="{plot_y + 25 + strategies.index(strategy) * 24}" font-family="Arial" font-size="14" fill="{colors[strategy]}">{strategy}</text>')
    for i, scenario in enumerate(scenarios):
        x = plot_x + i * plot_w / (len(scenarios) - 1)
        lines.append(f'<text x="{x - 35}" y="{plot_y + plot_h + 28}" font-family="Arial" font-size="14" fill="#17233f">{scenario}</text>')
    write("02_load_imbalance_scenarios.svg", "Unified experiment: load imbalance by scenario", "".join(lines))

    # Distance versus imbalance.
    points = []
    for strategy in strategies:
        x = 100 + 680 * val("overall", strategy, "avg_distance_km") / max(val("overall", s, "avg_distance_km") for s in strategies)
        y = 380 - 280 * val("overall", strategy, "load_imbalance") / max_value
        points.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="9" fill="{colors[strategy]}"/><text x="{x + 14:.2f}" y="{y + 5:.2f}" font-family="Arial" font-size="14" fill="#17233f">{strategy}</text>')
    write("03_distance_vs_imbalance.svg", "Unified experiment: distance versus load imbalance", ''.join(points) + '<text x="390" y="445" font-family="Arial" font-size="16" fill="#17233f">Average distance (km)</text><text x="18" y="230" transform="rotate(-90 18 230)" font-family="Arial" font-size="16" fill="#17233f">Load imbalance</text>')

    # Forecast/operational placeholder is deliberately not fabricated; use a
    # text-only provenance figure for the fourth paper asset if needed.
    write("04_experiment_scope.svg", "Unified experiment scope", '<text x="50" y="110" font-family="Arial" font-size="18" fill="#17233f">Four strategies receive identical streams, scenarios, horizons and resource constraints.</text><text x="50" y="155" font-family="Arial" font-size="18" fill="#17233f">Operational values are synthetic/model-derived; hospital identities and coordinates are reference data.</text><text x="50" y="200" font-family="Arial" font-size="18" fill="#17233f">Waiting values are estimated pre-allocation proxies, not measured elapsed patient waiting.</text>')


def train_policy(config: dict, config_path: Path, output_dir: Path) -> Path:
    training_dir = output_dir / "training"
    training_dir.mkdir(parents=True, exist_ok=True)
    checkpoints: list[Path] = []
    training_rows: list[dict] = []
    scored: list[tuple[float, Path]] = []
    for seed in config["init_seeds"]:
        checkpoint, rows = train_one(int(seed), config, output_dir)
        checkpoints.append(checkpoint)
        training_rows.extend(rows)
    pd.DataFrame(training_rows).to_csv(training_dir / "training_metrics.csv", index=False)
    validation_rows: list[dict] = []
    for checkpoint in checkpoints:
        score, rows = validate_checkpoint(checkpoint, {**config, "validation_episode_days": config["validation_episode_days"]})
        validation_rows.extend(rows)
        scored.append((score, checkpoint))
    scored.sort(key=lambda item: (item[0], item[1].name))
    selected_score, selected_checkpoint = scored[0]
    selected_path = output_dir / "selected" / "unified_selected_policy.pt"
    selected_path.parent.mkdir(parents=True, exist_ok=True)
    agent = DoubleDQNAgent.load(selected_checkpoint)
    agent.save(selected_path, {"status": "SELECTED_ON_VALIDATION", "selected_from": selected_checkpoint.name, "validation_selection_score": selected_score, "training_version": config["training_version"]})
    pd.DataFrame(validation_rows).to_csv(output_dir / "validation_metrics.csv", index=False)
    (output_dir / "validation_summary.json").write_text(json.dumps({"selected_checkpoint": selected_checkpoint.name, "selected_score": selected_score, "candidates": [{"checkpoint": path.name, "score": score} for score, path in scored]}, indent=2), encoding="utf-8")
    return selected_path


def run(config_path: Path = CONFIG_DEFAULT, rl_output: Path = RL_OUTPUT_DEFAULT, result_output: Path = RESULT_OUTPUT_DEFAULT) -> dict:
    config = load_config(config_path)
    before_inputs, before_protected = input_hashes(), protected_hashes()
    hospitals, profiles, demand = load_v2_inputs()
    policy_path = train_policy(config, config_path, rl_output)
    agent = DoubleDQNAgent.load(policy_path)
    los_predictions = _load_los(profiles)
    rows: list[dict] = []
    fingerprints: list[dict] = []
    for scenario in config["scenarios"]:
        print(f"Evaluating scenario: {scenario}", flush=True)
        transformed = transform_demand(demand, scenario)
        dates = sorted(transformed["date"].unique())[:int(config["held_out_episode_days"])]
        window = transformed[transformed["date"].isin(dates)].copy()
        for seed in config["held_out_seeds"]:
            seed = int(seed)
            fingerprint = matched_stream_fingerprint(hospitals, profiles, demand, scenario, seed, int(config["held_out_episode_days"]))
            matched_stream = generate_patient_stream(profiles, hospitals, window, seed, los_predictions)
            if fingerprint != [f"{row['arrival_date']}|{row['required_department']}|{row['required_care_level']}|{row['requires_ventilator']}|{row['requires_oxygen']}|{row['latitude']:.8f}|{row['longitude']:.8f}" for row in matched_stream]:
                raise RuntimeError(f"Non-reproducible stream: {scenario}/{seed}")
            fingerprints.append({"scenario": scenario, "seed": seed, "arrivals": len(fingerprint), "matched": True})
            for strategy in BASELINE_NAMES:
                metrics = simulate_baseline(strategy, hospitals, profiles, demand, scenario, seed, episode_days=int(config["held_out_episode_days"]), stream=matched_stream)
                metrics["pair_key"] = f"{scenario}|{seed}"
                rows.append(metrics)
            metrics, rl_fingerprint = simulate_rl(agent, scenario, seed, episode_days=int(config["held_out_episode_days"]), return_stream=True)
            if rl_fingerprint != fingerprint:
                raise RuntimeError(f"RL stream differs from baseline: {scenario}/{seed}")
            metrics["pair_key"] = f"{scenario}|{seed}"
            rows.append(metrics)
            if seed == int(config["held_out_seeds"][-1]):
                print(f"Completed scenario: {scenario}", flush=True)
    frame = pd.DataFrame(rows)
    # ``resource_bottleneck_frequency`` is retained only inside the shared
    # compatibility evaluator for historical RL-2 readers.  It is deliberately
    # excluded from this harmonized experiment's public result artifact.
    frame = frame.drop(columns=["resource_bottleneck_frequency"], errors="ignore")
    result_output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(result_output / "evaluation_metrics.csv", index=False)
    metrics = list(config["metrics"])
    summary_frame = summary(frame, metrics)
    summary_frame.to_csv(result_output / "summary_metrics.csv", index=False)
    paired = paired_statistics(frame, metrics, list(config["scenarios"]))
    paired.to_csv(result_output / "paired_statistics.csv", index=False)
    write_svg_figures(summary_frame, result_output / "figures")
    audit_rows = list(pd.read_csv(COORD_AUDIT).to_dict("records")) if COORD_AUDIT.exists() else []
    manifest = {
        "experiment_version": "unified_four_strategy_v1",
        "strategies": list(ALL_STRATEGIES),
        "scenarios": list(config["scenarios"]),
        "training_config": str(config_path.relative_to(ROOT)),
        "selected_policy": str(policy_path.relative_to(ROOT)),
        "held_out_seeds": list(config["held_out_seeds"]),
        "held_out_episode_days": int(config["held_out_episode_days"]),
        "matched_stream_count": len(fingerprints),
        "coordinate_policy": config["coordinate_policy"],
        "coordinate_statuses": {row["hospital_id"]: row["verification_status"] for row in audit_rows},
        "input_hashes": before_inputs,
        "protected_hashes": before_protected,
        "metric_set": metrics,
        "statistical_test": config["paired_test"],
        "multiple_comparison_correction": config["multiple_comparison_correction"],
        "historical_artifacts_untouched": True,
    }
    (result_output / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    after_inputs, after_protected = input_hashes(), protected_hashes()
    if before_inputs != after_inputs or before_protected != after_protected:
        raise RuntimeError("Frozen inputs or protected V1 artifacts changed")
    composite = summary_frame[summary_frame["scenario"] == "overall"]
    composite = composite[composite["metric"].isin(["unmet_allocation_rate", "load_imbalance"])]
    scores = composite.groupby("strategy")["mean"].sum().to_dict()
    report = {
        "experiment_version": "unified_four_strategy_v1",
        "row_count": int(len(frame)),
        "summary_row_count": int(len(summary_frame)),
        "paired_row_count": int(len(paired)),
        "matched_stream_count": len(fingerprints),
        "overall_composite_scores": scores,
        "selected_policy_sha256": sha256(policy_path),
        "input_hashes": before_inputs,
        "protected_hashes": before_protected,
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
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG_DEFAULT)
    parser.add_argument("--rl-output", type=Path, default=RL_OUTPUT_DEFAULT)
    parser.add_argument("--result-output", type=Path, default=RESULT_OUTPUT_DEFAULT)
    args = parser.parse_args()
    print(json.dumps(run(args.config, args.rl_output, args.result_output), indent=2))


if __name__ == "__main__":
    main()
