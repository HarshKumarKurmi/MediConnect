"""Read-only adapter for the RL-2 Allocation Research Lab.

This module deliberately consumes only the committed RL-2 CSV/JSON result
artifacts.  It does not import Flask, SQLAlchemy, torch, the RL environment,
or any training/evaluation code.  The application passes no filesystem path
from a request to this loader; the optional ``base_dir`` argument exists only
for isolated contract tests.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "research_rl" / "results" / "rl2" / "held_out"
TRAIN_CONFIG = PROJECT_ROOT / "research_rl" / "configs" / "rl2_training_v1.json"
EVAL_CONFIG = PROJECT_ROOT / "research_rl" / "configs" / "rl2_evaluation_v1.json"

SCENARIOS = ("normal", "surge", "icu_reduction", "uneven")
SCENARIO_LABELS = {
    "normal": "Normal operations",
    "surge": "Demand surge",
    "icu_reduction": "ICU capacity reduction",
    "uneven": "Uneven resource redistribution",
}
STRATEGIES = (
    "Nearest Eligible",
    "Current Score",
    "Predictive Demand-Aware",
    "Reinforcement Learning",
)

METRIC_META = {
    "avg_distance_km": {"label": "Average travel distance", "unit": "km", "direction": "lower", "note": "Mean simulated distance."},
    "avg_estimated_wait_minutes": {"label": "Average estimated waiting time", "unit": "minutes", "direction": "lower", "note": "Estimated pre-allocation operational proxy; not elapsed patient waiting time."},
    "p90_estimated_wait_minutes": {"label": "P90 estimated waiting time", "unit": "minutes", "direction": "lower", "note": "Estimated pre-allocation operational proxy."},
    "p95_estimated_wait_minutes": {"label": "P95 estimated waiting time", "unit": "minutes", "direction": "lower", "note": "Estimated pre-allocation operational proxy."},
    "load_imbalance": {"label": "Load imbalance", "unit": "unitless (std. dev.)", "direction": "lower", "note": "Standard deviation of simulated hospital load."},
    "unmet_allocation_rate": {"label": "Unmet allocation rate", "unit": "%", "direction": "lower", "note": "Requests that could not be allocated in the simulation."},
    "resource_utilization": {"label": "Resource utilization", "unit": "%", "direction": "contextual", "note": "Contextual capacity-use indicator; not optimized as a stand-alone lower-is-better metric."},
    "resource_bottleneck_frequency": {"label": "Resource bottleneck frequency", "unit": "%", "direction": "lower", "note": "Share of simulated requests encountering a bottleneck."},
    "priority_wait_critical": {"label": "Critical-priority estimated wait", "unit": "minutes", "direction": "lower", "note": "Estimated pre-allocation proxy."},
    "priority_wait_high": {"label": "High-priority estimated wait", "unit": "minutes", "direction": "lower", "note": "Estimated pre-allocation proxy."},
    "priority_wait_moderate": {"label": "Moderate-priority estimated wait", "unit": "minutes", "direction": "lower", "note": "Estimated pre-allocation proxy."},
    "priority_wait_low": {"label": "Low-priority estimated wait", "unit": "minutes", "direction": "lower", "note": "Estimated pre-allocation proxy."},
    "eligibility_violations": {"label": "Eligibility violations", "unit": "count", "direction": "lower", "note": "Must remain zero for a valid comparison."},
}
CORE_METRICS = (
    "avg_distance_km", "avg_estimated_wait_minutes", "p90_estimated_wait_minutes",
    "p95_estimated_wait_minutes", "load_imbalance", "unmet_allocation_rate",
    "resource_utilization", "resource_bottleneck_frequency", "eligibility_violations",
)
PRIORITY_METRICS = (
    "priority_wait_critical", "priority_wait_high", "priority_wait_moderate", "priority_wait_low",
)


class ResearchArtifactError(RuntimeError):
    """Raised when a required, immutable RL-2 artifact is missing or invalid."""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, UnicodeError, ValueError) as exc:
        raise ResearchArtifactError(f"Unable to read {path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise ResearchArtifactError(f"{path.name} must contain a JSON object")
    return value


def _read_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields = set(reader.fieldnames or [])
            missing = required - fields
            if missing:
                raise ResearchArtifactError(f"{path.name} is missing columns: {sorted(missing)}")
            return list(reader)
    except ResearchArtifactError:
        raise
    except (OSError, UnicodeError, csv.Error) as exc:
        raise ResearchArtifactError(f"Unable to read {path.name}: {exc}") from exc


def _number(value: str | int | float | None) -> float | None:
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ResearchArtifactError(f"Non-numeric metric value: {value!r}")
    if not math.isfinite(number):
        raise ResearchArtifactError(f"Non-finite metric value: {value!r}")
    return number


def _display_value(metric: str, value: float | None) -> str:
    if value is None:
        return "—"
    if metric in {"unmet_allocation_rate", "resource_utilization", "resource_bottleneck_frequency"}:
        return f"{value * 100:.1f}%"
    if metric == "eligibility_violations":
        return f"{value:.0f}"
    if metric == "load_imbalance":
        return f"{value:.3f}"
    return f"{value:.2f}"


def _metric_row(row: dict[str, str]) -> dict[str, Any]:
    metric = row["metric"]
    if metric not in METRIC_META:
        raise ResearchArtifactError(f"Unknown RL-2 metric: {metric}")
    value = _number(row.get("mean"))
    low = _number(row.get("ci95_low"))
    high = _number(row.get("ci95_high"))
    return {
        "metric": metric,
        "label": METRIC_META[metric]["label"],
        "unit": METRIC_META[metric]["unit"],
        "direction": METRIC_META[metric]["direction"],
        "note": METRIC_META[metric]["note"],
        "mean": value,
        "display": _display_value(metric, value),
        "ci95_low": low,
        "ci95_high": high,
        "ci_display": (f"{_display_value(metric, low)} – {_display_value(metric, high)}" if low is not None and high is not None else "—"),
        "n": int(row["n"]),
    }


def _load(base_dir: Path) -> dict[str, Any]:
    evaluation_rows = _read_csv(base_dir / "evaluation_metrics.csv", {"strategy", "scenario", "seed", "avg_distance_km", "avg_estimated_wait_minutes", "load_imbalance", "unmet_allocation_rate", "resource_utilization", "resource_bottleneck_frequency", "eligibility_violations", "priority_wait_critical", "priority_wait_high", "priority_wait_moderate", "priority_wait_low"})
    summary_rows = _read_csv(base_dir / "summary_metrics.csv", {"scenario", "strategy", "metric", "n", "mean", "std", "ci95_low", "ci95_high"})
    paired_rows = _read_csv(base_dir / "paired_statistics.csv", {"scenario", "candidate", "baseline", "metric", "n", "mean_difference", "std_difference", "p_value", "test", "effect_size", "effect_size_definition"})
    metadata = _read_json(base_dir / "results_summary.json")
    training = _read_json(TRAIN_CONFIG)
    evaluation = _read_json(EVAL_CONFIG)

    actual_strategies = {row["strategy"] for row in summary_rows}
    if actual_strategies != set(STRATEGIES):
        raise ResearchArtifactError(f"Unexpected strategy set: {sorted(actual_strategies)}")
    unknown_metrics = {row["metric"] for row in summary_rows} - set(METRIC_META)
    if unknown_metrics:
        raise ResearchArtifactError(f"Unexpected metrics: {sorted(unknown_metrics)}")
    if len(evaluation_rows) != int(metadata.get("row_count", len(evaluation_rows))):
        raise ResearchArtifactError("evaluation_metrics.csv row count does not match metadata")
    evaluation_by_scenario: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for row in evaluation_rows:
        if row["scenario"] not in SCENARIOS or row["strategy"] not in STRATEGIES:
            raise ResearchArtifactError(f"Unexpected evaluation row: {row.get('scenario')}/{row.get('strategy')}")
        parsed = {"seed": int(row["seed"]), "strategy": row["strategy"], "scenario": row["scenario"]}
        for metric in METRIC_META:
            parsed[metric] = _number(row.get(metric))
        evaluation_by_scenario.setdefault(row["scenario"], {}).setdefault(row["strategy"], []).append(parsed)
    if set(evaluation_by_scenario) != set(SCENARIOS) or any(
        set(evaluation_by_scenario[scenario]) != set(STRATEGIES)
        or any(len(evaluation_by_scenario[scenario][strategy]) != 2 for strategy in STRATEGIES)
        for scenario in SCENARIOS
    ):
        raise ResearchArtifactError("evaluation_metrics.csv does not contain two seed rows for every strategy/scenario")

    grouped: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for row in summary_rows:
        grouped.setdefault(row["scenario"], {}).setdefault(row["strategy"], {})[row["metric"]] = _metric_row(row)
    if set(grouped) != set(SCENARIOS) | {"overall"}:
        raise ResearchArtifactError(f"Unexpected scenarios: {sorted(grouped)}")
    for scenario in (*SCENARIOS, "overall"):
        if set(grouped[scenario]) != set(STRATEGIES):
            raise ResearchArtifactError(f"Incomplete strategy rows for {scenario}")
        for strategy in STRATEGIES:
            if set(grouped[scenario][strategy]) != set(METRIC_META):
                raise ResearchArtifactError(f"Incomplete metric rows for {scenario}/{strategy}")

    overall_scores = {}
    for strategy in STRATEGIES:
        overall_scores[strategy] = grouped["overall"][strategy]["unmet_allocation_rate"]["mean"] + grouped["overall"][strategy]["load_imbalance"]["mean"]
    recorded_scores = metadata.get("overall_composite_scores", {})
    for strategy, score in overall_scores.items():
        if not math.isclose(score, float(recorded_scores.get(strategy, float("nan"))), rel_tol=1e-10, abs_tol=1e-10):
            raise ResearchArtifactError(f"Composite mismatch for {strategy}")

    scenario_cards = []
    for scenario in SCENARIOS:
        rows = []
        for strategy in STRATEGIES:
            metrics = grouped[scenario][strategy]
            score = metrics["unmet_allocation_rate"]["mean"] + metrics["load_imbalance"]["mean"]
            rows.append({"strategy": strategy, "composite": score, "composite_display": f"{score:.4f}", "unmet": metrics["unmet_allocation_rate"]["display"], "imbalance": metrics["load_imbalance"]["display"]})
        scenario_cards.append({"key": scenario, "label": SCENARIO_LABELS[scenario], "strategies": rows})

    paired = []
    for row in paired_rows:
        if row["scenario"] != "overall" and row["scenario"] not in SCENARIOS:
            raise ResearchArtifactError(f"Unexpected paired scenario: {row['scenario']}")
        if row["candidate"] != "Reinforcement Learning" or row["metric"] not in METRIC_META:
            continue
        paired.append({
            "scenario": row["scenario"], "baseline": row["baseline"], "metric": row["metric"], "label": METRIC_META[row["metric"]]["label"],
            "mean_difference": _number(row["mean_difference"]), "p_value": _number(row["p_value"]), "test": row["test"], "effect_size": _number(row["effect_size"]), "effect_definition": row["effect_size_definition"], "n": int(row["n"]),
        })

    stream_fingerprints = metadata.get("stream_fingerprints", [])
    methodology = {
        "training_seeds": training.get("init_seeds", []),
        "validation_seeds": training.get("validation_seeds", []),
        "held_out_seeds": evaluation.get("held_out_seeds", []),
        "scenarios": list(SCENARIOS),
        "episode_days": evaluation.get("episode_days"),
        "evaluation_rows": int(metadata.get("row_count", 0)),
        "summary_rows": int(metadata.get("summary_row_count", 0)),
        "paired_rows": int(metadata.get("paired_row_count", 0)),
        "matched_streams": sum(1 for item in stream_fingerprints if item.get("matched")),
        "paired_test": evaluation.get("paired_test", "Paired Wilcoxon signed-rank"),
        "alpha": evaluation.get("alpha"),
    }
    return {
        "available": True,
        "status": metadata.get("policy_status", "UNKNOWN"),
        "status_interpretation": metadata.get("status_interpretation", "Research comparison only; no clinical or production claim."),
        "score_direction": "lower_is_better",
        "score_definition": "Configured research composite = unmet allocation rate + load imbalance (both reported as rates/stddev; lower is better).",
        "strategies": [{"name": strategy, "composite": overall_scores[strategy], "composite_display": f"{overall_scores[strategy]:.5f}"} for strategy in sorted(STRATEGIES, key=lambda item: overall_scores[item])],
        "scenario_cards": scenario_cards,
        "selected_scenario_metrics": grouped,
        "evaluation_by_scenario": evaluation_by_scenario,
        "paired": paired,
        "metric_meta": METRIC_META,
        "core_metrics": CORE_METRICS,
        "priority_metrics": PRIORITY_METRICS,
        "methodology": methodology,
        "limitations": [
            "Synthetic development environment and generated demand; not real-hospital operational evidence.",
            "Held-out evaluation uses only two seeds and three-day episodes.",
            "Waiting values are estimated pre-allocation operational proxies, not measured elapsed patient waiting time.",
            "No live resource feeds, clinical outcomes, or prospective validation are included.",
            "The LOS artifact emitted a scikit-learn version-compatibility warning during inference; it was not retrained or rewritten.",
        ],
    }


def load_research_lab() -> dict[str, Any]:
    """Load the fixed, read-only RL-2 result set for the Flask page."""
    try:
        return _load(RESULT_DIR)
    except Exception as exc:  # fail closed for malformed or partial artifacts
        return {"available": False, "error": str(exc)}


def load_research_lab_from_dir(base_dir: Path) -> dict[str, Any]:
    """Test-only loader entry point for copied/malformed artifact fixtures."""
    try:
        return _load(Path(base_dir))
    except ResearchArtifactError:
        raise
    except Exception as exc:
        raise ResearchArtifactError(str(exc)) from exc
