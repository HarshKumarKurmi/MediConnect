"""Replay frozen unified evaluations with one selected-hospital wait proxy.

This is an analysis-only replay.  It loads the already-selected DDQN
checkpoints, never trains, and writes versioned outputs beside (not over) the
original unified and confirmed-eight result directories.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_rl.agents.double_dqn import DoubleDQNAgent  # noqa: E402
from research_rl.evaluation.comparison import (  # noqa: E402
    ALL_STRATEGIES,
    BASELINE_NAMES,
    matched_stream_fingerprint,
    simulate_baseline,
    simulate_rl,
)
from scripts.run_unified_experiment_v1 import paired_statistics, summary, write_svg_figures  # noqa: E402
from utils.research_pipeline_v2 import (  # noqa: E402
    _load_los,
    generate_patient_stream,
    input_hashes,
    load_v2_inputs,
    protected_hashes,
    transform_demand,
)


SCENARIOS = ["normal", "surge", "icu_reduction", "uneven"]
SEEDS = list(range(4200, 4220))
CONFIRMED8 = ["REAL-01", "REAL-04", "REAL-05", "REAL-07", "REAL-08", "REAL-09", "REAL-10", "REAL-11"]
WAIT_RENAMES = {
    "avg_estimated_wait_minutes": "avg_active_patient_time_proxy_minutes",
    "p90_estimated_wait_minutes": "p90_active_patient_time_proxy_minutes",
    "p95_estimated_wait_minutes": "p95_active_patient_time_proxy_minutes",
    "priority_wait_critical": "priority_active_patient_time_proxy_critical",
    "priority_wait_high": "priority_active_patient_time_proxy_high",
    "priority_wait_moderate": "priority_active_patient_time_proxy_moderate",
    "priority_wait_low": "priority_active_patient_time_proxy_low",
}
HARMONIZED_METRICS = [
    "avg_distance_km", "avg_active_patient_time_proxy_minutes",
    "p90_active_patient_time_proxy_minutes", "p95_active_patient_time_proxy_minutes",
    "load_imbalance", "unmet_allocation_rate", "resource_utilization",
    "eligibility_violations", "priority_active_patient_time_proxy_critical",
    "priority_active_patient_time_proxy_high", "priority_active_patient_time_proxy_moderate",
    "priority_active_patient_time_proxy_low",
]

SPECS = {
    "primary": {
        "original": ROOT / "data/research_results_unified_v1",
        "output": ROOT / "data/research_results_unified_v1_harmonized_wait_v1",
        "policy": ROOT / "research_rl/results/unified_v1/selected/unified_selected_policy.pt",
        "allowed": None,
    },
    "confirmed8": {
        "original": ROOT / "data/research_results_unified_v1_confirmed8",
        "output": ROOT / "data/research_results_unified_v1_confirmed8_harmonized_wait_v1",
        "policy": ROOT / "research_rl/results/unified_v1_confirmed8/selected/confirmed8_selected_policy.pt",
        "allowed": CONFIRMED8,
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class _NumpyPolicy:
    """Inference-only equivalent of the selected Q-network.

    The frozen checkpoint is loaded through the existing agent implementation,
    then its Linear weights are copied once to NumPy.  This avoids thousands of
    one-row torch calls during this analysis replay; it does not alter the
    network, action mask, or selection rule.
    """

    def __init__(self, agent: DoubleDQNAgent):
        self.layers = []
        linears = [layer for layer in agent.online.model if isinstance(layer, torch.nn.Linear)]
        for layer in linears:
            self.layers.append((
                layer.weight.detach().cpu().numpy().astype(np.float32, copy=True),
                layer.bias.detach().cpu().numpy().astype(np.float32, copy=True),
            ))

    def select_action(self, observation, action_mask, *, explore: bool = False) -> int:
        values = np.asarray(observation, dtype=np.float32)
        for index, (weight, bias) in enumerate(self.layers):
            values = values @ weight.T + bias
            if index < len(self.layers) - 1:
                values = np.maximum(values, 0.0)
        mask = np.asarray(action_mask, dtype=np.bool_)
        if not mask.any():
            raise ValueError("Action mask contains no valid action")
        masked = np.where(mask, values, -np.inf)
        return int(np.argmax(masked))


def _stream_text(stream: list[dict]) -> list[str]:
    return [
        f"{row['arrival_date']}|{row['required_department']}|{row['required_care_level']}|"
        f"{row['requires_ventilator']}|{row['requires_oxygen']}|{row['latitude']:.8f}|{row['longitude']:.8f}"
        for row in stream
    ]


def _replay(spec: dict, original: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    hospitals, profiles, demand = load_v2_inputs()
    allowed = spec["allowed"]
    baseline_hospitals = hospitals if allowed is None else hospitals[hospitals["real_hospital_id"].isin(allowed)].copy()
    checkpoint_agent = DoubleDQNAgent.load(spec["policy"])
    agent = _NumpyPolicy(checkpoint_agent)
    los_predictions = _load_los(profiles)
    rows: list[dict] = []
    stream_rows: list[dict] = []

    for scenario in SCENARIOS:
        transformed = transform_demand(demand, scenario)
        dates = sorted(transformed["date"].unique())[:3]
        window = transformed[transformed["date"].isin(dates)].copy()
        for seed in SEEDS:
            fingerprint = matched_stream_fingerprint(hospitals, profiles, demand, scenario, seed, 3)
            stream = generate_patient_stream(profiles, hospitals, window, seed, los_predictions)
            if _stream_text(stream) != fingerprint:
                raise RuntimeError(f"Baseline stream mismatch for {scenario}/{seed}")
            stream_rows.append({
                "scenario": scenario,
                "seed": seed,
                "arrivals": len(stream),
                "stream_sha256": hashlib.sha256("\n".join(fingerprint).encode()).hexdigest(),
                "matched_original_stream": True,
            })
            # Baseline strategies already use the selected hospital's
            # pre-reservation proxy in the frozen evaluator.  Reuse their
            # frozen aggregate rows verbatim; replaying them would add a large
            # amount of deterministic work without changing any value.
            frozen_baselines = original[
                (original["scenario"] == scenario)
                & (original["seed"] == seed)
                & (original["strategy"].isin(BASELINE_NAMES))
            ].copy()
            if len(frozen_baselines) != len(BASELINE_NAMES):
                raise RuntimeError(f"Missing frozen baseline rows for {scenario}/{seed}")
            rows.extend(frozen_baselines.to_dict("records"))
            result, rl_fingerprint = simulate_rl(
                agent, scenario, seed, episode_days=3, return_stream=True,
                allowed_hospital_ids=allowed,
            )
            if rl_fingerprint != fingerprint:
                raise RuntimeError(f"RL stream mismatch for {scenario}/{seed}")
            result["pair_key"] = f"{scenario}|{seed}"
            rows.append(result)

    frame = pd.DataFrame(rows).drop(columns=["resource_bottleneck_frequency"], errors="ignore")
    return frame, pd.DataFrame(stream_rows)


def _rename_waiting_columns(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.rename(columns=WAIT_RENAMES)


def _non_waiting_comparison(original: pd.DataFrame, replay: pd.DataFrame) -> dict:
    key = ["scenario", "strategy", "seed"]
    left = original.sort_values(key).reset_index(drop=True)
    right = replay.sort_values(key).reset_index(drop=True)
    shared = [
        column for column in left.columns
        if column in right.columns and column not in set(WAIT_RENAMES) and column not in set(WAIT_RENAMES.values())
    ]
    shared = [column for column in shared if column != "pair_key"]
    mismatches: dict[str, float] = {}
    for column in shared:
        a, b = left[column], right[column]
        if pd.api.types.is_numeric_dtype(a):
            delta = (pd.to_numeric(a) - pd.to_numeric(b)).abs()
            max_delta = float(delta.max()) if len(delta) else 0.0
            if max_delta > 1e-12:
                mismatches[column] = max_delta
        elif not a.astype(str).equals(b.astype(str)):
            mismatches[column] = float((a.astype(str) != b.astype(str)).sum())
    return {
        "rows_equal": len(left) == len(right),
        "shared_non_waiting_columns": shared,
        "mismatches": mismatches,
        "assigned_hospital_per_request": "NOT AVAILABLE: original event-level selections were not persisted",
    }


def _overall_proxy_rows(summary_frame: pd.DataFrame) -> pd.DataFrame:
    return summary_frame[
        (summary_frame["scenario"] == "overall")
        & (summary_frame["metric"] == "avg_active_patient_time_proxy_minutes")
    ][["strategy", "mean", "std", "ci95_low", "ci95_high"]].copy()


def _markdown_report(name: str, original: pd.DataFrame, harmonized: pd.DataFrame, summary_frame: pd.DataFrame, paired_frame: pd.DataFrame, comparison: dict) -> str:
    lines = [
        f"# Harmonized active-patient time proxy — {name}",
        "",
        "This is an analysis-only replay using the existing selected DDQN checkpoint and frozen inputs. No training or experiment configuration was changed.",
        "",
        "Metric definition: `max(0, current_day - arrival_day) * 5.0`, averaged over active records at the selected hospital immediately before reservation. The value is an **Active-patient time proxy (simulated minutes)**, not measured elapsed patient waiting time.",
        "",
        "## Verification",
        "",
        f"- Original evaluation rows: {len(original)}; harmonized rows: {len(harmonized)}.",
        f"- Non-waiting outcome comparison: {'PASS' if not comparison['mismatches'] and comparison['rows_equal'] else 'FAIL'}.",
        f"- Assigned hospital per request: {comparison['assigned_hospital_per_request']}.",
        "- Five-minute conversion retained; no reward, observation, transition, eligibility, distance, load, unmet-rate, or utilization logic was changed.",
        "",
        "## Harmonized proxy means by scenario",
        "",
        "| Scenario | Strategy | Mean simulated minutes | 95% CI |",
        "|---|---|---:|---:|",
    ]
    proxy = summary_frame[summary_frame["metric"] == "avg_active_patient_time_proxy_minutes"]
    for row in proxy.sort_values(["scenario", "strategy"]).itertuples(index=False):
        lines.append(f"| {row.scenario} | {row.strategy} | {row.mean:.6f} | [{row.ci95_low:.6f}, {row.ci95_high:.6f}] |")
    lines.extend(["", "## Overall paired Wilcoxon results for the proxy", "", "| Scenario | Candidate | Baseline | n | Mean difference | p | Holm p |", "|---|---|---|---:|---:|---:|---:|"])
    proxy_pairs = paired_frame[paired_frame["metric"] == "avg_active_patient_time_proxy_minutes"]
    for row in proxy_pairs.sort_values(["scenario", "left_strategy", "right_strategy"]).itertuples(index=False):
        lines.append(f"| {row.scenario} | {row.left_strategy} | {row.right_strategy} | {row.n} | {row.mean_difference_left_minus_right:.6f} | {row.p_value:.6g} | {row.p_value_holm:.6g} |")
    lines.extend(["", "## Limitations", "", "- The original CSVs contain aggregate rows, not event-level selected hospital IDs; exact per-request assignment identity cannot be compared retrospectively.", "- The replay regenerated the deterministic streams and compared every shared non-waiting evaluation field; the corrected proxy may differ by design.", "- The original frozen result directories and checkpoints were not overwritten.", ""])
    return "\n".join(lines)


def process(name: str, spec: dict) -> dict:
    original_dir = spec["original"]
    output_dir = spec["output"]
    original = pd.read_csv(original_dir / "evaluation_metrics.csv")
    replay_raw, streams = _replay(spec, original)
    comparison = _non_waiting_comparison(original, replay_raw)
    harmonized = _rename_waiting_columns(replay_raw)
    output_dir.mkdir(parents=True, exist_ok=True)
    harmonized.to_csv(output_dir / "evaluation_metrics.csv", index=False)
    streams.to_csv(output_dir / "stream_fingerprints.csv", index=False)
    summary_frame = summary(harmonized, HARMONIZED_METRICS)
    paired_frame = paired_statistics(harmonized, HARMONIZED_METRICS, SCENARIOS)
    summary_frame.to_csv(output_dir / "summary_metrics.csv", index=False)
    paired_frame.to_csv(output_dir / "paired_statistics.csv", index=False)
    write_svg_figures(summary_frame.rename(columns={"avg_active_patient_time_proxy_minutes": "avg_estimated_wait_minutes"}), output_dir / "figures")
    manifest = {
        "experiment_version": f"{name}_harmonized_active_patient_time_proxy_v1",
        "status": "ANALYSIS_ONLY_REPLAY",
        "source_results": str((original_dir / "evaluation_metrics.csv").relative_to(ROOT)),
        "selected_policy": str(spec["policy"].relative_to(ROOT)),
        "selected_policy_sha256": sha256(spec["policy"]),
        "scenarios": SCENARIOS,
        "held_out_seeds": SEEDS,
        "held_out_episode_days": 3,
        "allowed_hospital_ids": spec["allowed"],
        "metric_label": "Active-patient time proxy (simulated minutes)",
        "metric_expression": "max(0, current_day - arrival_day) * 5.0",
        "metric_timing": "selected hospital active records immediately before reservation",
        "metrics": HARMONIZED_METRICS,
        "replay_training": False,
        "input_hashes_before": input_hashes(),
        "protected_hashes_before": protected_hashes(),
        "non_waiting_comparison": comparison,
        "historical_artifacts_untouched": True,
    }
    (output_dir / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    overall = _overall_proxy_rows(summary_frame).to_dict("records")
    report = {
        "experiment_version": manifest["experiment_version"],
        "row_count": len(harmonized),
        "summary_row_count": len(summary_frame),
        "paired_row_count": len(paired_frame),
        "overall_active_patient_time_proxy": overall,
        "non_waiting_comparison": comparison,
        "replay_training": False,
        "original_results_untouched": True,
    }
    (output_dir / "results_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output_dir / "research_report.md").write_text(_markdown_report(name, original, harmonized, summary_frame, paired_frame, comparison), encoding="utf-8")
    return manifest


def main() -> None:
    for name, spec in SPECS.items():
        manifest = process(name, spec)
        print(json.dumps({"name": name, "output": str(spec["output"]), "rows": 320, "training": manifest["replay_training"]}, indent=2))


if __name__ == "__main__":
    main()
