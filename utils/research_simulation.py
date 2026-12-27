"""Deterministic, read-only research simulations for hospital allocation.

This module deliberately does not use SQLAlchemy sessions or mutate the
production allocation dataframe.  It evaluates three research strategies on
the same synthetic requests and in-memory hospital snapshots:

* nearest eligible hospital;
* the current production operational score; and
* an experimental, configurable demand-aware score.

The demand-aware strategy is a research heuristic, not a clinical model.  It
uses the existing eligibility checks and current score, then adds explicit
distance and forecast-pressure terms.  No result from this module is used by
production allocation.
"""

from __future__ import annotations

import random
from statistics import mean, pstdev

import pandas as pd

from utils.allocation import (
    calculate_score,
    check_beds,
    check_department,
    check_equipment,
)
from utils.distance import calculate_distance_km


STRATEGY_NAMES = ["Nearest Eligible", "Current Score", "Predictive Demand-Aware"]
METRIC_DEFINITIONS = {
    "average_distance_km": "Mean haversine distance for requests that were allocated.",
    "average_waiting_time_minutes": "Mean pre-allocation queue wait estimate at selection time.",
    "load_imbalance_stddev": "Population standard deviation of final hospital utilization.",
    "unmet_allocation_rate": "Requests with no eligible hospital/resource divided by all requests.",
    "resource_utilization": "Allocated/occupied beds divided by configured total beds.",
    "icu_utilization": "Occupied ICU beds divided by configured ICU beds.",
    "capacity_pressure_events": "Distinct simulated hospital-step states where forecast pressure plus occupancy exceeds configured beds.",
}
DEFAULT_RESEARCH_PARAMETERS = {
    "operational_weight": 0.45,
    "distance_weight": 0.20,
    "future_pressure_weight": 0.35,
    "distance_scale_km": 25.0,
    "scenario_pressure_cap": 2.0,
    "wait_minutes_per_step": 5.0,
}


def _number(value, default=0.0):
    try:
        if pd.isna(value):
            return default
    except (TypeError, ValueError):
        pass
    return float(value)


def _bool(value):
    return bool(int(_number(value, 0)))


def _hospital_id(row):
    return int(_number(row.get("hospital_id"), 0))


def _departments(row):
    return [item.strip() for item in str(row.get("departments_available", "")).split(",") if item.strip()]


def _care_column(care_level):
    return {
        "ICU": "available_icu_beds",
        "Emergency": "available_emergency_beds",
    }.get(care_level, "available_general_beds")


def _total_column(care_level):
    return {
        "ICU": "total_icu_beds",
        "Emergency": "total_emergency_beds",
    }.get(care_level, "total_general_beds")


def _copy_hospital_state(hospitals_df, scenario):
    """Create a private mutable state snapshot for one scenario."""
    states = []
    for _, row in hospitals_df.iterrows():
        state = row.to_dict()
        for field in (
            "available_general_beds", "available_icu_beds", "available_emergency_beds",
            "ventilators_available", "oxygen_units",
        ):
            state[field] = int(max(0, _number(state.get(field), 0)))
        state["total_beds"] = int(max(1, _number(state.get("total_beds"), 1)))
        for field in ("total_general_beds", "total_icu_beds", "total_emergency_beds"):
            state[field] = int(max(1, _number(state.get(field), 1)))
        state["queue"] = []
        state["occupied_beds"] = 0
        state["distance_km"] = None
        # Shortage is intentionally applied only to this in-memory copy.
        if scenario.get("icu_availability_factor", 1.0) < 1:
            state["available_icu_beds"] = int(
                state["available_icu_beds"] * scenario["icu_availability_factor"]
            )
        if scenario.get("equipment_availability_factor", 1.0) < 1:
            factor = scenario["equipment_availability_factor"]
            state["ventilators_available"] = int(state["ventilators_available"] * factor)
            state["oxygen_units"] = int(state["oxygen_units"] * factor)
        state["occupied_beds"] = int(
            state["total_general_beds"] - state["available_general_beds"]
            + state["total_icu_beds"] - state["available_icu_beds"]
            + state["total_emergency_beds"] - state["available_emergency_beds"]
        )
        states.append(state)
    return states


def _current_utilization(state):
    total = max(1.0, _number(state.get("total_beds"), 1))
    occupied = (
        _number(state.get("total_general_beds"), 0) - _number(state.get("available_general_beds"), 0)
        + _number(state.get("total_icu_beds"), 0) - _number(state.get("available_icu_beds"), 0)
        + _number(state.get("total_emergency_beds"), 0) - _number(state.get("available_emergency_beds"), 0)
    )
    return max(0.0, occupied / total)


def _state_for_ranking(state, step, wait_minutes_per_step):
    """Return production-shaped operational fields for a private snapshot."""
    state["hospital_load"] = _current_utilization(state)
    state["patient_queue_length"] = len(state["queue"])
    if state["queue"]:
        state["avg_waiting_time_minutes"] = mean(
            max(0, step - item["allocated_step"]) * wait_minutes_per_step
            for item in state["queue"]
        )
    else:
        state["avg_waiting_time_minutes"] = 0.0
    return state


def _eligible(request, state):
    return (
        check_department(request, state)
        and check_beds(request, state)
        and check_equipment(request, state)
    )


def _candidate(request, state, distance_km, forecast_pressure, parameters):
    operational_score = float(calculate_score(state))
    normalized_score = operational_score / max(1.0, 10.0)
    pressure = min(
        max(0.0, _number(forecast_pressure, 0.0)),
        parameters["scenario_pressure_cap"],
    )
    predictive_score = (
        parameters["operational_weight"] * normalized_score
        + parameters["distance_weight"] * min(
            distance_km / max(0.1, parameters["distance_scale_km"]), 1.0
        )
        + parameters["future_pressure_weight"] * pressure
    )
    return {
        "hospital_id": _hospital_id(state),
        "hospital_name": state.get("hospital_name", "Hospital"),
        "distance_km": float(distance_km),
        "current_score": operational_score,
        "hospital_load": float(state["hospital_load"]),
        "avg_waiting_time_minutes": float(state["avg_waiting_time_minutes"]),
        "patient_queue_length": int(state["patient_queue_length"]),
        "predictive_score": float(predictive_score),
        "forecast_pressure": float(pressure),
        "state": state,
    }


def select_nearest(candidates):
    """Select the nearest candidate, retaining dataframe/list order on ties."""
    return min(candidates, key=lambda item: item["distance_km"]) if candidates else None


def select_current_score(candidates):
    """Select by the exact production score; stable min preserves input order."""
    return min(candidates, key=lambda item: item["current_score"]) if candidates else None


def select_predictive(candidates):
    """Select by the configured experimental predictive score."""
    return min(candidates, key=lambda item: item["predictive_score"]) if candidates else None


def _target_weights(hospitals_df, history_df, scenario):
    latest = history_df.sort_values("date").groupby("hospital_id").tail(7)
    demand = latest.groupby("hospital_id")["patient_demand"].mean().to_dict()
    weights = []
    for _, row in hospitals_df.iterrows():
        value = max(1.0, _number(demand.get(_hospital_id(row), 1.0), 1.0))
        value *= scenario.get("target_weight_multiplier", {}).get(_hospital_id(row), 1.0)
        weights.append(value)
    return weights


def generate_research_requests(hospitals_df, history_df, scenario_name, seed, request_count=160, scenario=None):
    """Generate one deterministic request list shared by every strategy."""
    scenario = scenario or {}
    rng = random.Random(seed)
    rows = list(hospitals_df.to_dict("records"))
    weights = _target_weights(hospitals_df, history_df, scenario)
    requests = []
    for request_id in range(request_count):
        target = rng.choices(rows, weights=weights, k=1)[0]
        departments = _departments(target) or ["General Medicine"]
        required_department = rng.choice(departments)
        care_roll = rng.random()
        if scenario_name == "icu_shortage" and care_roll < 0.45:
            required_care_level = "ICU"
        elif care_roll < 0.16:
            required_care_level = "ICU"
        elif care_roll < 0.38:
            required_care_level = "Emergency"
        else:
            required_care_level = "General"
        requires_ventilator = int(required_care_level == "ICU" and rng.random() < (0.24 if scenario_name == "icu_shortage" else 0.12))
        requires_oxygen = int(required_care_level in {"ICU", "Emergency"} and rng.random() < (0.48 if scenario_name == "icu_shortage" else 0.28))
        lat = _number(target.get("latitude"), 0.0) + rng.gauss(0, 0.035)
        lon = _number(target.get("longitude"), 0.0) + rng.gauss(0, 0.035)
        requests.append({
            "request_id": request_id,
            "required_department": required_department,
            "required_care_level": required_care_level,
            "requires_ventilator": requires_ventilator,
            "requires_oxygen": requires_oxygen,
            "latitude": lat,
            "longitude": lon,
        })
    return requests


def _forecast_maps(history_df, forecast_df=None):
    maps = {}
    if forecast_df is not None and not forecast_df.empty:
        for hospital_id, frame in forecast_df.groupby("hospital_id"):
            maps[int(hospital_id)] = {
                "patient": float(frame["patient_demand"].mean()),
                "bed": float(frame["bed_demand"].mean()),
            }
    else:
        recent = history_df.sort_values("date").groupby("hospital_id").tail(7)
        for hospital_id, frame in recent.groupby("hospital_id"):
            maps[int(hospital_id)] = {
                "patient": float(frame["patient_demand"].mean()),
                "bed": float(frame["bed_demand"].mean()),
            }
    return maps


def _reserve(state, request, step):
    bed_column = _care_column(request["required_care_level"])
    if state[bed_column] <= 0:
        return False
    state[bed_column] -= 1
    state["occupied_beds"] += 1
    if request["requires_ventilator"]:
        if state["ventilators_available"] <= 0:
            state[bed_column] += 1
            state["occupied_beds"] -= 1
            return False
        state["ventilators_available"] -= 1
    if request["requires_oxygen"]:
        if state["oxygen_units"] <= 0:
            state[bed_column] += 1
            state["occupied_beds"] -= 1
            if request["requires_ventilator"]:
                state["ventilators_available"] += 1
            return False
        state["oxygen_units"] -= 1
    state["queue"].append({"allocated_step": step, "care_level": request["required_care_level"]})
    return True


def _simulate_strategy(strategy_name, hospitals_df, requests, forecast_map, scenario, parameters):
    states = _copy_hospital_state(hospitals_df, scenario)
    distances = []
    waits = []
    unmet = 0
    overload_events = 0
    overload_keys = set()
    for step, request in enumerate(requests):
        candidates = []
        for state in states:
            _state_for_ranking(state, step, parameters["wait_minutes_per_step"])
            if not _eligible(request, state):
                continue
            try:
                distance = calculate_distance_km(
                    request["latitude"], request["longitude"],
                    state.get("latitude"), state.get("longitude"),
                )
            except (TypeError, ValueError):
                continue
            hospital_forecast = forecast_map.get(_hospital_id(state), {"bed": 0.0})
            pressure = (
                hospital_forecast["bed"] * scenario.get("demand_multiplier", 1.0)
            ) / max(1.0, _number(state.get("total_beds"), 1.0))
            candidates.append(_candidate(request, state, distance, pressure, parameters))
        if strategy_name == "Nearest Eligible":
            selected = select_nearest(candidates)
        elif strategy_name == "Current Score":
            selected = select_current_score(candidates)
        else:
            selected = select_predictive(candidates)
        if selected is None or not _reserve(selected["state"], request, step):
            unmet += 1
        else:
            distances.append(selected["distance_km"])
            waits.append(selected["avg_waiting_time_minutes"])
        for state in states:
            pressure = (
                forecast_map.get(_hospital_id(state), {"bed": 0.0})["bed"]
                * scenario.get("demand_multiplier", 1.0)
            )
            if state["occupied_beds"] + pressure > _number(state.get("total_beds"), 1.0):
                key = (step, _hospital_id(state))
                if key not in overload_keys:
                    overload_keys.add(key)
                    overload_events += 1
    final_loads = [_current_utilization(state) for state in states]
    total_beds = sum(_number(state.get("total_beds"), 0) for state in states)
    occupied = sum(state["occupied_beds"] for state in states)
    icu_total = sum(_number(state.get("total_icu_beds"), 0) for state in states)
    icu_occupied = sum(
        _number(state.get("total_icu_beds"), 0) - _number(state.get("available_icu_beds"), 0)
        for state in states
    )
    return {
        "strategy": strategy_name,
        "average_distance_km": round(mean(distances), 3) if distances else 0.0,
        "average_waiting_time_minutes": round(mean(waits), 3) if waits else 0.0,
        "load_imbalance_stddev": round(pstdev(final_loads), 5) if len(final_loads) > 1 else 0.0,
        "unmet_allocation_rate": round(unmet / max(1, len(requests)), 5),
        "resource_utilization": round(occupied / max(1.0, total_beds), 5),
        "icu_utilization": round(icu_occupied / max(1.0, icu_total), 5),
        "capacity_pressure_events": int(overload_events),
        "allocations": int(len(requests) - unmet),
        "unmet_count": int(unmet),
        "before_after_load": [round(value, 5) for value in final_loads],
    }


def run_research_experiment(
    hospitals_df,
    history_df,
    *,
    forecast_df=None,
    seed=2026,
    request_count=160,
    parameters=None,
):
    """Run controlled synthetic scenarios and return JSON-ready chart data."""
    parameters = {**DEFAULT_RESEARCH_PARAMETERS, **(parameters or {})}
    scenarios = [
        {"name": "normal", "label": "Normal operations", "demand_multiplier": 1.0, "icu_availability_factor": 1.0},
        {"name": "surge", "label": "Demand surge", "demand_multiplier": 1.8, "icu_availability_factor": 1.0},
        {"name": "icu_shortage", "label": "ICU / equipment shortage", "demand_multiplier": 1.0, "icu_availability_factor": 0.25, "equipment_availability_factor": 0.7},
        {"name": "uneven", "label": "Uneven hospital demand", "demand_multiplier": 1.0, "icu_availability_factor": 1.0, "target_weight_multiplier": {1: 3.0, 4: 2.5}},
    ]
    forecast_map = _forecast_maps(history_df, forecast_df)
    all_scenario_results = []
    for index, scenario in enumerate(scenarios):
        requests = generate_research_requests(
            hospitals_df, history_df, scenario["name"], seed + index, request_count, scenario
        )
        strategy_rows = [
            _simulate_strategy(name, hospitals_df, requests, forecast_map, scenario, parameters)
            for name in STRATEGY_NAMES
        ]
        all_scenario_results.append({
            "name": scenario["name"],
            "label": scenario["label"],
            "same_requests_across_strategies": True,
            "request_fingerprint": [
                (item["required_care_level"], item["required_department"], item["requires_ventilator"], item["requires_oxygen"])
                for item in requests
            ],
            "strategies": strategy_rows,
        })

    # Aggregate each strategy across identical scenario/request counts.
    aggregate = []
    for strategy in STRATEGY_NAMES:
        rows = [next(item for item in scenario["strategies"] if item["strategy"] == strategy) for scenario in all_scenario_results]
        aggregate.append({
            "strategy": strategy,
            "average_distance_km": round(mean(row["average_distance_km"] for row in rows), 3),
            "average_waiting_time_minutes": round(mean(row["average_waiting_time_minutes"] for row in rows), 3),
            "load_imbalance_stddev": round(mean(row["load_imbalance_stddev"] for row in rows), 5),
            "unmet_allocation_rate": round(mean(row["unmet_allocation_rate"] for row in rows), 5),
            "resource_utilization": round(mean(row["resource_utilization"] for row in rows), 5),
            "icu_utilization": round(mean(row["icu_utilization"] for row in rows), 5),
            "capacity_pressure_events": int(round(mean(row["capacity_pressure_events"] for row in rows))),
        })

    normal = all_scenario_results[0]["strategies"]
    charts = {
        "strategy_names": STRATEGY_NAMES,
        "distance": [row["average_distance_km"] for row in aggregate],
        "waiting": [row["average_waiting_time_minutes"] for row in aggregate],
        "imbalance": [row["load_imbalance_stddev"] for row in aggregate],
        "unmet": [row["unmet_allocation_rate"] for row in aggregate],
        "utilization": [row["resource_utilization"] for row in aggregate],
        "icu_utilization": [row["icu_utilization"] for row in aggregate],
        "overload": [row["capacity_pressure_events"] for row in aggregate],
        "scenario_names": [scenario["label"] for scenario in all_scenario_results],
        "scenario_unmet": [[row["unmet_allocation_rate"] for row in scenario["strategies"]] for scenario in all_scenario_results],
        "before_load": [round(_current_utilization(row.to_dict()), 5) for _, row in hospitals_df.iterrows()],
        "after_load": [
            normal[1]["before_after_load"][index] if index < len(normal[1]["before_after_load"]) else 0.0
            for index in range(len(hospitals_df))
        ],
        "hospital_names": [str(value) for value in hospitals_df["hospital_name"].tolist()],
    }
    predictive = next(row for row in aggregate if row["strategy"] == "Predictive Demand-Aware")
    current = next(row for row in aggregate if row["strategy"] == "Current Score")
    findings = [
        f"Predictive Demand-Aware averaged {predictive['average_distance_km']:.2f} km travel across the controlled scenarios.",
        f"Current Score averaged a {current['unmet_allocation_rate']:.1%} unmet-allocation rate; results are synthetic comparisons, not clinical validation.",
        f"The simulation recorded {sum(row['capacity_pressure_events'] for row in aggregate)} strategy-level capacity-pressure events across the scenario set.",
    ]
    return {
        "seed": int(seed),
        "request_count": int(request_count),
        "parameters": parameters,
        "metric_definitions": METRIC_DEFINITIONS,
        "strategy_names": STRATEGY_NAMES,
        "heuristic_description": (
            "Predictive Demand-Aware = operational_weight × (current allocation score / 10) "
            "+ distance_weight × capped distance "
            "+ future_pressure_weight × capped forecast bed demand / configured beds. "
            "Weights are research parameters only and do not change production allocation."
        ),
        "strategies": aggregate,
        "scenarios": all_scenario_results,
        "charts": charts,
        "key_findings": findings,
        "synthetic_notice": "Read-only synthetic research simulation. It is not clinical validation or a live operational recommendation.",
    }
