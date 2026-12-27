"""Fair matched-stream evaluation for the three V2 baselines and RL.

Priority normalisation
----------------------
Patient streams generated from the frozen V2 profiles carry ``priority =
"Medium"`` for approximately 18.5 % of patients.  The RL canonical label for
that category is ``"Moderate"``.  All priority-keyed accumulators in this
module use ``normalize_priority`` (from ``research_rl.environment.state``) to
resolve "Medium" → "Moderate" before recording per-priority waiting estimates.
This ensures that every patient contributes to exactly one priority bucket and
that ``priority_wait_moderate`` is not spuriously zero.
"""

from __future__ import annotations

import copy
from math import sqrt
from statistics import mean, pstdev

import numpy as np
import pandas as pd

from research_rl.environment.action_mask import NO_ALLOCATION_ACTION, hospital_is_eligible
from research_rl.environment.mediconnect_env import MediConnectAllocationEnv
from research_rl.environment.state import HOSPITAL_IDS, normalize_priority
from research_rl.environment.transitions import occupied_beds, release_due
from utils.research_pipeline_v2 import (
    SCENARIOS,
    _initial_states,
    _load_los,
    _select,
    generate_patient_stream,
    load_v2_inputs,
    transform_demand,
)


BASELINE_NAMES = ("Nearest Eligible", "Current Score", "Predictive Demand-Aware")
ALL_STRATEGIES = BASELINE_NAMES + ("Reinforcement Learning",)


def stream_fingerprint(stream):
    """Stable representation used to verify matched synthetic arrivals."""
    return [
        f"{row['arrival_date']}|{row['required_department']}|{row['required_care_level']}|"
        f"{row['requires_ventilator']}|{row['requires_oxygen']}|{row['latitude']:.8f}|{row['longitude']:.8f}"
        for row in stream
    ]


def _load_metrics(states, day):
    loads = []
    utilization = []
    for state in states:
        total = max(1, int(state["total_beds"]))
        loads.append(occupied_beds(state) / total)
        utilization.append(loads[-1])
    return float(pstdev(loads)) if len(loads) > 1 else 0.0, float(mean(utilization)) if utilization else 0.0


def _wait_minutes(state, day):
    active = state.get("active", [])
    return float(mean(max(0, day - int(item["arrival_day"])) * 5.0 for item in active)) if active else 0.0


def _selected_active_patient_time_proxy(state, day):
    """Return the selected hospital's pre-transition active-patient proxy.

    This helper is intentionally evaluation-only.  It does not change the
    environment reward, observation, reservation, or transition semantics.
    Empty active sets retain the baseline convention of a zero-valued proxy.
    """
    return _wait_minutes(state, day)


def _pressure_from_history(demand, date_value, states):
    prior = demand[demand["date"] < date_value]
    if prior.empty:
        return {str(state["real_hospital_id"]): 0.0 for state in states}
    recent = prior.sort_values("date").groupby("real_hospital_id").tail(7)
    values = recent.groupby("real_hospital_id")["bed_demand"].mean().to_dict()
    return {str(state["real_hospital_id"]): min(1.0, max(0.0, float(values.get(state["real_hospital_id"], 0.0)) / max(1, int(state["total_beds"])))) for state in states}


def _baseline_candidates(patient, states, distances, pressure, day):
    candidates = []
    for state in states:
        if not hospital_is_eligible(patient, state):
            continue
        occupied = occupied_beds(state)
        hospital_load = occupied / max(1, int(state["total_beds"]))
        waiting = _wait_minutes(state, day)
        queue = len(state.get("active", []))
        current_score = hospital_load * 0.5 + waiting * 0.3 + queue * 0.2
        candidates.append({
            "state": state,
            "distance": float(distances[str(state["real_hospital_id"])]),
            "current_score": float(current_score),
            "hospital_load": hospital_load,
            "avg_waiting_time_minutes": waiting,
            "patient_queue_length": queue,
            "pressure": float(pressure.get(str(state["real_hospital_id"]), 0.0)),
        })
    if not candidates:
        return []
    scores = [row["current_score"] for row in candidates]
    pressures = [row["pressure"] for row in candidates]
    lo, hi = min(scores), max(scores)
    plo, phi = min(pressures), max(pressures)
    for row in candidates:
        row["score_normalized"] = (row["current_score"] - lo) / max(hi - lo, 1e-12)
        row["pressure_normalized"] = (row["pressure"] - plo) / max(phi - plo, 1e-12)
        row["research_score"] = 0.25 * row["score_normalized"] + 0.75 * row["pressure_normalized"]
    return candidates


def _select_baseline(name, candidates):
    if not candidates:
        return None
    if name == "Nearest Eligible":
        return min(candidates, key=lambda row: row["distance"])
    if name == "Current Score":
        winner = min(candidates, key=lambda row: row["current_score"])
        tolerance = max(1.0, winner["current_score"] * 0.10)
        acceptable = [row for row in candidates if row["current_score"] <= winner["current_score"] + tolerance]
        return min(acceptable, key=lambda row: row["distance"])
    return min(candidates, key=lambda row: (row["research_score"], row["distance"]))


def _reserve(state, patient, day):
    if patient["required_care_level"] == "ICU":
        bed = "available_icu_beds"
    elif patient["required_care_level"] == "Emergency":
        bed = "available_emergency_beds"
    else:
        bed = "available_general_beds"
    state[bed] -= 1
    if patient["requires_ventilator"]:
        state["ventilators_available"] -= 1
    if patient["requires_oxygen"]:
        state["oxygen_units"] -= 1
    state["active"].append({"arrival_day": day, "discharge_day": day + max(1, int(patient["predicted_los"])), "patient": patient})


def _empty_metrics(strategy, scenario, seed):
    return {
        "strategy": strategy, "scenario": scenario, "seed": int(seed), "total_requests": 0,
        "allocated_requests": 0, "unmet_requests": 0, "avg_distance_km": 0.0,
        "avg_estimated_wait_minutes": 0.0, "p90_estimated_wait_minutes": 0.0,
        "p95_estimated_wait_minutes": 0.0, "load_imbalance": 0.0,
        "unmet_allocation_rate": 0.0, "resource_utilization": 0.0,
        # Retained for compatibility with the historical RL-2 evaluator.
        # The new harmonized experiment deliberately excludes this metric
        # because the legacy implementation counts it from unmet requests.
        "resource_bottleneck_frequency": 0.0,
        "eligibility_violations": 0,
        "priority_wait_critical": 0.0, "priority_wait_high": 0.0,
        "priority_wait_moderate": 0.0, "priority_wait_low": 0.0,
    }


def _finalize(metrics, distances, waits, daily_loads, daily_util, priority_waits, unmet, allocated, bottleneck_events, total, violations):
    metrics.update({
        "total_requests": int(total), "allocated_requests": int(allocated), "unmet_requests": int(unmet),
        "avg_distance_km": float(mean(distances)) if distances else 0.0,
        "avg_estimated_wait_minutes": float(mean(waits)) if waits else 0.0,
        "p90_estimated_wait_minutes": float(np.percentile(waits, 90)) if waits else 0.0,
        "p95_estimated_wait_minutes": float(np.percentile(waits, 95)) if waits else 0.0,
        "load_imbalance": float(mean(daily_loads)) if daily_loads else 0.0,
        "unmet_allocation_rate": float(unmet / max(1, total)),
        "resource_utilization": float(mean(daily_util)) if daily_util else 0.0,
        # Historical RL-2 meaning retained for compatibility only.  The
        # harmonized experiment does not report this as an independent
        # outcome because it is derived from the unmet-request event count.
        "resource_bottleneck_frequency": float(bottleneck_events / max(1, total)),
        "eligibility_violations": int(violations),
    })
    for priority in ("Critical", "High", "Moderate", "Low"):
        values = priority_waits.get(priority, [])
        metrics[f"priority_wait_{priority.lower()}"] = float(mean(values)) if values else 0.0
    return metrics


def simulate_baseline(strategy, hospitals, profiles, demand, scenario_name, seed, episode_days=30, start_day=0, *, stream=None):
    transformed = transform_demand(demand, scenario_name)
    dates = sorted(transformed["date"].unique())[start_day:start_day + episode_days]
    window = transformed[transformed["date"].isin(dates)].copy()
    if stream is None:
        los = _load_los(profiles)
        stream = generate_patient_stream(profiles, hospitals, window, seed, los)
    else:
        stream = copy.deepcopy(stream)
    states = _initial_states(hospitals, scenario_name)
    distances, waits, daily_loads, daily_util = [], [], [], []
    priority_waits = {key: [] for key in ("Critical", "High", "Moderate", "Low")}
    unmet = allocated = bottlenecks = violations = 0
    last_day = -1
    for patient in stream:
        day = int(patient["arrival_day"])
        if day != last_day:
            if last_day >= 0:
                load, util = _load_metrics(states, last_day)
                daily_loads.append(load); daily_util.append(util)
            for state in states:
                release_due(state, day)
            last_day = day
        pressure = _pressure_from_history(demand, patient["arrival_date"], states)
        candidates = _baseline_candidates(patient, states, patient["distances"], pressure, day)
        selected = _select_baseline(strategy, candidates)
        if selected is None:
            unmet += 1; bottlenecks += 1
            continue
        wait = float(selected["avg_waiting_time_minutes"])
        waits.append(wait); distances.append(float(selected["distance"]))
        # V2 calls the intermediate priority ``Medium`` while the RL
        # feature/metric contract calls it ``Moderate``.  Normalize at the
        # RL boundary so every valid profile contributes to exactly one
        # canonical bucket.
        priority_waits.setdefault(normalize_priority(patient["priority"]), []).append(wait)
        if not hospital_is_eligible(patient, selected["state"]):
            violations += 1
            unmet += 1
            continue
        _reserve(selected["state"], patient, day)
        allocated += 1
    if last_day >= 0:
        load, util = _load_metrics(states, last_day)
        daily_loads.append(load); daily_util.append(util)
    return _finalize(_empty_metrics(strategy, scenario_name, seed), distances, waits, daily_loads, daily_util, priority_waits, unmet, allocated, bottlenecks, len(stream), violations)


def simulate_rl(agent, scenario_name, seed, *, episode_days=30, start_day=0, return_stream=False, allowed_hospital_ids=None):
    env = MediConnectAllocationEnv(scenario=scenario_name, episode_days=episode_days, allowed_hospital_ids=allowed_hospital_ids)
    observation, info = env.reset(seed=seed, options={"scenario": scenario_name, "start_day": start_day})
    distances, waits, daily_loads, daily_util = [], [], [], []
    priority_waits = {key: [] for key in ("Critical", "High", "Moderate", "Low")}
    allocated = unmet = bottlenecks = violations = 0
    last_day = None
    while True:
        action_day = int(env.current_day)
        if last_day is not None and action_day != last_day:
            # Record the completed day before the environment releases the
            # next day's discharges, matching baseline day-boundary semantics.
            daily_loads.append(float(env._load_state()))
            included = [state for state in env.states if state["real_hospital_id"] in env.allowed_hospital_ids]
            daily_util.append(float(mean(occupied_beds(state) / max(1, int(state["total_beds"])) for state in included)))
        current_priority = normalize_priority(env.current_patient["priority"]) if env.current_patient is not None else "Low"
        action = agent.select_action(observation, info["action_mask"], explore=False)
        selected_proxy = None
        if (
            isinstance(action, (int, np.integer))
            and 0 <= int(action) < NO_ALLOCATION_ACTION
            and bool(info["action_mask"][int(action)])
        ):
            selected_state = env._state_by_id(HOSPITAL_IDS[int(action)])
            selected_proxy = _selected_active_patient_time_proxy(selected_state, action_day)
        if not bool(info["action_mask"][action]):
            violations += 1
        observation, reward, terminated, truncated, next_info = env.step(action)
        if next_info["reason"] == "allocated":
            allocated += 1
            if next_info["selected_distance_km"] is not None:
                distances.append(float(next_info["selected_distance_km"]))
            # Harmonized evaluation metric: use the same selected-hospital
            # pre-transition active-patient proxy as the baseline strategies.
            # This value is analysis-only and does not feed reward or state.
            waits.append(float(selected_proxy if selected_proxy is not None else 0.0))
            priority_waits.setdefault(current_priority, []).append(float(selected_proxy if selected_proxy is not None else 0.0))
        else:
            unmet += 1; bottlenecks += int(next_info["reason"] == "no_eligible_hospital")
        last_day = action_day
        observation, info = observation, next_info
        if terminated or truncated:
            break
    if last_day is not None:
        daily_loads.append(float(env._load_state()))
        included = [state for state in env.states if state["real_hospital_id"] in env.allowed_hospital_ids]
        daily_util.append(float(mean(occupied_beds(state) / max(1, int(state["total_beds"])) for state in included)))
    metrics = _finalize(_empty_metrics("Reinforcement Learning", scenario_name, seed), distances, waits, daily_loads, daily_util, priority_waits, unmet, allocated, bottlenecks, allocated + unmet, violations)
    metrics["invalid_action_count"] = int(env.invalid_action_count)
    if return_stream:
        return metrics, stream_fingerprint(env.stream)
    return metrics


def matched_stream_fingerprint(hospitals, profiles, demand, scenario_name, seed, episode_days=30, start_day=0):
    transformed = transform_demand(demand, scenario_name)
    dates = sorted(transformed["date"].unique())[start_day:start_day + episode_days]
    window = transformed[transformed["date"].isin(dates)].copy()
    stream = generate_patient_stream(profiles, hospitals, window, seed, _load_los(profiles))
    return stream_fingerprint(stream)


def paired_wilcoxon(rows: pd.DataFrame, metric: str, candidate: str, baseline: str) -> dict:
    from scipy.stats import wilcoxon
    key = "pair_key" if "pair_key" in rows.columns else "seed"
    left = rows[rows["strategy"] == candidate].set_index(key)[metric]
    right = rows[rows["strategy"] == baseline].set_index(key)[metric]
    differences = (left - right).dropna().astype(float).to_numpy()
    if len(differences) == 0:
        return {"n": 0, "mean_difference": 0.0, "p_value": None, "test": "paired Wilcoxon signed-rank"}
    if np.allclose(differences, 0):
        p_value = None
    else:
        p_value = float(wilcoxon(differences, zero_method="wilcox").pvalue)
    sd = float(np.std(differences, ddof=1)) if len(differences) > 1 else 0.0
    return {"n": int(len(differences)), "mean_difference": float(np.mean(differences)), "std_difference": sd, "p_value": p_value, "test": "paired Wilcoxon signed-rank", "effect_size": float(np.mean(differences) / sd) if sd else 0.0, "effect_size_definition": "standardized paired difference (mean_difference / std_difference)"}
