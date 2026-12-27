"""Reproducible, file-based research experiment for MediConnect.

This module is intentionally separate from the production allocation path.
It reads the checked-in synthetic CSV/model artifacts, copies all state into
memory, and writes only research outputs.  No SQLAlchemy session is opened and
no production resource, patient, or database record is mutated.
"""

from __future__ import annotations

import copy
import json
import math
import random
from pathlib import Path
from statistics import mean, pstdev, stdev

import joblib
import numpy as np
import pandas as pd

from utils.allocation import calculate_score, check_beds, check_department, check_equipment
from utils.distance import calculate_distance_km
from models.train_demand_model import build_training_frame, prepare_features


PROJECT_ROOT = Path(__file__).resolve().parent.parent
HOSPITALS_PATH = PROJECT_ROOT / "data" / "hospitals.csv"
PATIENTS_PATH = PROJECT_ROOT / "data" / "patients.csv"
DEMAND_PATH = PROJECT_ROOT / "data" / "demand_history.csv"
LOS_MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"
PATIENT_DEMAND_MODEL_PATH = PROJECT_ROOT / "models" / "demand_model.pkl"
BED_DEMAND_MODEL_PATH = PROJECT_ROOT / "models" / "bed_demand_model.pkl"

STRATEGIES = ("Nearest Eligible", "Current Score", "Predictive Demand-Aware")
# The current production evaluator applies a 10% operational-score tolerance
# and then uses proximity among acceptable candidates when coordinates exist.
CURRENT_SCORE_USES_PRODUCTION_PROXIMITY = True
RESEARCH_SCORE_TIE_EPSILON = 1e-9
ALPHA_CANDIDATES = (0.25, 0.50, 0.75)
PRIMARY_METRICS = ("load_imbalance", "unmet_allocation_rate", "capacity_pressure_events")
METRIC_COLUMNS = (
    "avg_distance_km", "avg_allocation_delay", "load_imbalance",
    "unmet_allocation_rate", "bed_utilization", "icu_utilization",
    "capacity_pressure_events", "icu_pressure_events",
)

SCENARIOS = {
    "normal": {
        "label": "Normal Demand",
        "demand_multiplier": 1.0,
        "icu_capacity_multiplier": 1.0,
        "uneven": False,
    },
    "surge": {
        "label": "High Demand Surge",
        "demand_multiplier": 1.25,
        "icu_capacity_multiplier": 1.0,
        "uneven": False,
    },
    "icu_shortage": {
        "label": "ICU Shortage",
        "demand_multiplier": 1.0,
        "icu_capacity_multiplier": 0.75,
        "uneven": False,
    },
    "uneven": {
        "label": "Uneven Demand",
        "demand_multiplier": 1.0,
        "icu_capacity_multiplier": 1.0,
        "uneven": True,
    },
}

SCENARIO_TRANSFORMATIONS = {
    "normal": "Use the held-out demand rows unchanged.",
    "surge": "Multiply daily patient and category bed demand by 1.25 and round arrivals to whole patients.",
    "icu_shortage": "Multiply configured ICU capacity and starting available ICU beds by 0.75; other capacities are unchanged.",
    "uneven": "For hospital h, multiply demand by m_h = (0.55 + 0.90 * mean_h / network_mean), normalize the multipliers by the demand-weighted mean, then rescale each day back to its original network total.",
}


def load_inputs(
    hospitals_path=HOSPITALS_PATH,
    patients_path=PATIENTS_PATH,
    demand_path=DEMAND_PATH,
):
    """Load and validate the checked-in synthetic research inputs."""
    hospitals = pd.read_csv(hospitals_path).sort_values("hospital_id").reset_index(drop=True)
    patients = pd.read_csv(patients_path)
    demand = pd.read_csv(demand_path)
    demand["date"] = pd.to_datetime(demand["date"])
    required_hospital_columns = {
        "hospital_id", "hospital_name", "latitude", "longitude", "total_beds",
        "available_general_beds", "available_icu_beds", "available_emergency_beds",
        "total_general_beds", "total_icu_beds", "total_emergency_beds",
        "ventilators_available", "oxygen_units", "total_ventilators", "total_oxygen_units",
        "departments_available",
    }
    required_patient_columns = {
        "patient_id", "age", "symptoms", "severity_score", "priority_level",
        "required_department", "required_care_level", "requires_ventilator",
        "requires_oxygen",
    }
    required_demand_columns = {
        "date", "hospital_id", "patient_demand", "bed_demand",
        "general_bed_demand", "icu_bed_demand", "emergency_bed_demand",
        "average_severity",
    }
    for label, frame, required in (
        ("hospital", hospitals, required_hospital_columns),
        ("patient", patients, required_patient_columns),
        ("demand", demand, required_demand_columns),
    ):
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise ValueError(f"{label} input is missing required columns: {missing}")
    if len(hospitals) != 10:
        raise ValueError(f"Expected the ten-hospital synthetic environment, found {len(hospitals)}.")
    if len(patients) != 1000:
        raise ValueError(f"Expected 1,000 patient profile templates, found {len(patients)}.")
    if demand["hospital_id"].nunique() != 10 or len(demand) != 1800:
        raise ValueError("Demand history is not the expected 1,800 hospital-day observations.")
    return hospitals, patients, demand


def chronological_split(demand):
    """Return strict 60/20/20 date partitions."""
    dates = sorted(pd.Timestamp(value) for value in demand["date"].unique())
    train_count = int(math.floor(len(dates) * 0.60))
    calibration_count = int(math.floor(len(dates) * 0.20))
    train_dates = dates[:train_count]
    calibration_dates = dates[train_count:train_count + calibration_count]
    final_dates = dates[train_count + calibration_count:]
    if not train_dates or not calibration_dates or not final_dates:
        raise ValueError("Demand history cannot be split into train, calibration, and final periods.")
    return {
        "train": train_dates,
        "calibration": calibration_dates,
        "final": final_dates,
    }


def _train_research_demand_models(demand, splits, random_state=42):
    """Train research-local copies using only the first 60% of dates."""
    frame = build_training_frame(demand)
    calibration_start = pd.Timestamp(splits["calibration"][0])
    # A row's target is the following date. Do not include a target from the
    # calibration period in the training data.
    train = frame[frame["date"] + pd.Timedelta(days=1) < calibration_start].copy()
    if train.empty:
        raise ValueError("No demand rows remain for the research training split.")
    train_features = prepare_features(train)
    feature_names = list(train_features.columns)
    models = {}
    for target in ("patient_demand", "bed_demand"):
        model = __import__("sklearn.ensemble", fromlist=["RandomForestRegressor"]).RandomForestRegressor(
            n_estimators=100,
            random_state=random_state,
            n_jobs=1,
        )
        model.fit(train_features, train[f"target_{target}"])
        models[target] = model
    return models, feature_names


def _one_step_feature(history, hospital_id, target_date):
    prior = history[(history["hospital_id"] == hospital_id) & (history["date"] < target_date)].sort_values("date")
    if prior.empty:
        return None
    latest = prior.iloc[-1]
    recent = prior.tail(7)
    row = {
        "date": target_date,
        "hospital_id": hospital_id,
        "day_of_week": pd.Timestamp(target_date).weekday(),
    }
    for column in (
        "patient_demand", "bed_demand", "general_bed_demand",
        "icu_bed_demand", "emergency_bed_demand", "average_severity",
    ):
        row[f"{column}_lag_1"] = float(latest[column])
        row[f"{column}_rolling_7"] = float(recent[column].mean())
    return pd.DataFrame([row])


def walk_forward_forecasts(demand, models, feature_names, dates, hospital_ids):
    """Generate one-step forecasts using only rows strictly before each date."""
    rows = []
    for date in dates:
        for hospital_id in hospital_ids:
            features = _one_step_feature(demand, hospital_id, pd.Timestamp(date))
            if features is None:
                continue
            encoded = prepare_features(features, feature_names)
            rows.append({
                "date": pd.Timestamp(date),
                "hospital_id": int(hospital_id),
                "patient_demand": max(0.0, float(models["patient_demand"].predict(encoded)[0])),
                "bed_demand": max(0.0, float(models["bed_demand"].predict(encoded)[0])),
            })
    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("Walk-forward forecasting produced no rows.")
    return result


def _load_los_predictions(patients, model_path=LOS_MODEL_PATH):
    """Load the persisted LOS model and predict once per profile template."""
    try:
        model = joblib.load(model_path)
    except Exception as error:
        raise RuntimeError(f"Unable to load persisted LOS model at {model_path}: {error}") from error
    features = patients.drop(columns=["symptoms", "expected_los_days"], errors="ignore").copy()
    encoded = pd.get_dummies(features)
    encoded = encoded.reindex(columns=list(model.feature_names_in_), fill_value=0)
    predictions = model.predict(encoded)
    return [max(1, int(math.ceil(float(value)))) for value in predictions]


def _uneven_multipliers(hospitals, demand):
    means = demand.groupby("hospital_id")["patient_demand"].mean()
    network_mean = float(means.mean())
    raw = {int(hospital_id): 0.55 + 0.90 * (float(value) / max(network_mean, 1.0)) for hospital_id, value in means.items()}
    weighted_mean = sum(float(means.get(hospital_id, network_mean)) * raw[hospital_id] for hospital_id in raw) / max(float(means.sum()), 1.0)
    return {hospital_id: multiplier / max(weighted_mean, 1e-9) for hospital_id, multiplier in raw.items()}


def transform_scenario_demand(demand, hospitals, scenario_name):
    """Apply documented scenario transformations without changing source CSV."""
    if scenario_name not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario_name}")
    scenario = SCENARIOS[scenario_name]
    transformed = demand.copy()
    if scenario_name == "surge":
        for column in ("patient_demand", "bed_demand", "general_bed_demand", "icu_bed_demand", "emergency_bed_demand"):
            transformed[column] = np.rint(transformed[column] * 1.25)
    elif scenario_name == "uneven":
        multipliers = _uneven_multipliers(hospitals, demand)
        transformed["_uneven_multiplier"] = transformed["hospital_id"].map(multipliers)
        transformed["patient_demand"] = transformed["patient_demand"] * transformed["_uneven_multiplier"]
        transformed["bed_demand"] = transformed["bed_demand"] * transformed["_uneven_multiplier"]
        for column in ("general_bed_demand", "icu_bed_demand", "emergency_bed_demand"):
            transformed[column] = transformed[column] * transformed["_uneven_multiplier"]
        # Rescale every day so redistribution does not materially change the
        # total network demand.
        for date, indexes in transformed.groupby("date").groups.items():
            original_total = float(demand.loc[indexes, "patient_demand"].sum())
            new_total = float(transformed.loc[indexes, "patient_demand"].sum())
            if new_total:
                factor = original_total / new_total
                for column in ("patient_demand", "bed_demand", "general_bed_demand", "icu_bed_demand", "emergency_bed_demand"):
                    transformed.loc[indexes, column] *= factor
        transformed = transformed.drop(columns=["_uneven_multiplier"])
    return transformed


def transform_scenario_forecasts(forecasts, hospitals, demand, scenario_name):
    """Apply the same known scenario transformation to forecast pressure."""
    transformed = forecasts.copy()
    if scenario_name == "surge":
        transformed["bed_demand"] = transformed["bed_demand"] * SCENARIOS[scenario_name]["demand_multiplier"]
    elif scenario_name == "uneven":
        multipliers = _uneven_multipliers(hospitals, demand)
        transformed["bed_demand"] = transformed["bed_demand"] * transformed["hospital_id"].map(multipliers)
    return transformed


def _location_bounds(hospitals):
    margin = 0.04
    return (
        float(hospitals["latitude"].min()) - margin,
        float(hospitals["latitude"].max()) + margin,
        float(hospitals["longitude"].min()) - margin,
        float(hospitals["longitude"].max()) + margin,
    )


def generate_patient_instances(profiles, hospitals, daily_demand, seed, predicted_los=None):
    """Resample profile templates into a deterministic dated patient stream."""
    rng = random.Random(int(seed))
    predicted_los = predicted_los or _load_los_predictions(profiles)
    lat_min, lat_max, lon_min, lon_max = _location_bounds(hospitals)
    instances = []
    for day_index, date in enumerate(sorted(pd.Timestamp(value) for value in daily_demand["date"].unique())):
        day_rows = daily_demand[daily_demand["date"] == date]
        arrivals = int(round(float(day_rows["patient_demand"].sum())))
        for sequence in range(max(0, arrivals)):
            profile_index = rng.randrange(len(profiles))
            profile = profiles.iloc[profile_index]
            instances.append({
                "instance_id": f"{seed}-{day_index}-{sequence}",
                "arrival_day": day_index,
                "arrival_date": pd.Timestamp(date).date().isoformat(),
                "profile_id": int(profile["patient_id"]),
                "age": int(profile["age"]),
                "symptoms": str(profile["symptoms"]),
                "severity_score": int(profile["severity_score"]),
                "priority": str(profile["priority_level"]),
                "required_department": str(profile["required_department"]),
                "required_care_level": str(profile["required_care_level"]),
                "requires_ventilator": int(profile["requires_ventilator"]),
                "requires_oxygen": int(profile["requires_oxygen"]),
                "predicted_los": int(predicted_los[profile_index]),
                # Synthetic locations within the hospital study area.
                "latitude": rng.uniform(lat_min, lat_max),
                "longitude": rng.uniform(lon_min, lon_max),
            })
    return instances


def attach_patient_distances(instances, hospitals):
    """Precompute fixed synthetic patient-to-hospital distances once per stream."""
    hospital_rows = hospitals[["hospital_id", "latitude", "longitude"]].to_dict("records")
    for patient in instances:
        patient["_distances"] = {
            int(row["hospital_id"]): float(calculate_distance_km(
                patient["latitude"], patient["longitude"], row["latitude"], row["longitude"]
            ))
            for row in hospital_rows
        }
    return instances


def _initial_states(hospitals, scenario_name):
    scenario = SCENARIOS[scenario_name]
    states = []
    for _, row in hospitals.iterrows():
        state = row.to_dict()
        for column in (
            "available_general_beds", "available_icu_beds", "available_emergency_beds",
            "total_general_beds", "total_icu_beds", "total_emergency_beds",
            "ventilators_available", "oxygen_units", "total_ventilators", "total_oxygen_units",
        ):
            state[column] = int(row[column])
        if scenario["icu_capacity_multiplier"] < 1:
            state["total_icu_beds"] = max(1, int(round(state["total_icu_beds"] * scenario["icu_capacity_multiplier"])))
            state["available_icu_beds"] = min(
                state["total_icu_beds"],
                int(round(state["available_icu_beds"] * scenario["icu_capacity_multiplier"])),
            )
        state["total_beds"] = state["total_general_beds"] + state["total_icu_beds"] + state["total_emergency_beds"]
        state["baseline_queue"] = int(row.get("patient_queue_length", 0))
        state["baseline_wait"] = float(row.get("avg_waiting_time_minutes", 0))
        state["active"] = []
        states.append(state)
    return states


def _state_metrics(state, day_index):
    total = max(1, state["total_beds"])
    occupied = (
        state["total_general_beds"] - state["available_general_beds"]
        + state["total_icu_beds"] - state["available_icu_beds"]
        + state["total_emergency_beds"] - state["available_emergency_beds"]
    )
    active_wait = [max(0, day_index - patient["arrival_day"]) * 5 for patient in state["active"]]
    return {
        "hospital_load": occupied / total,
        "patient_queue_length": state["baseline_queue"] + len(state["active"]),
        "avg_waiting_time_minutes": state["baseline_wait"] + (mean(active_wait) if active_wait else 0.0),
        "occupied_beds": occupied,
    }


def _eligible_candidates(patient, states, forecast_by_hospital, day_index, alpha):
    candidates = []
    for state in states:
        metrics = _state_metrics(state, day_index)
        ranked_state = {**state, **metrics}
        if not (check_department(patient, ranked_state) and check_beds(patient, ranked_state) and check_equipment(patient, ranked_state)):
            continue
        distance = patient.get("_distances", {}).get(int(state["hospital_id"]))
        if distance is None:
            distance = calculate_distance_km(
                patient["latitude"], patient["longitude"], state["latitude"], state["longitude"]
            )
        current_score = float(calculate_score(ranked_state))
        forecast_bed = float(forecast_by_hospital.get(state["hospital_id"], 0.0))
        pressure = forecast_bed / max(1, state["total_beds"])
        candidates.append({
            "state": state,
            "hospital_id": int(state["hospital_id"]),
            "distance": float(distance),
            "current_score": current_score,
            "pressure": pressure,
        })
    if not candidates:
        return []
    score_values = [item["current_score"] for item in candidates]
    pressure_values = [item["pressure"] for item in candidates]
    score_min, score_max = min(score_values), max(score_values)
    pressure_min, pressure_max = min(pressure_values), max(pressure_values)
    for item in candidates:
        item["score_normalized"] = (item["current_score"] - score_min) / max(score_max - score_min, 1e-12)
        item["pressure_normalized"] = (item["pressure"] - pressure_min) / max(pressure_max - pressure_min, 1e-12)
        item["research_score"] = alpha * item["score_normalized"] + (1 - alpha) * item["pressure_normalized"]
    return candidates


def _select(strategy, candidates):
    if not candidates:
        return None
    if strategy == "Nearest Eligible":
        return min(candidates, key=lambda item: (item["distance"], item["hospital_id"]))
    if strategy == "Current Score":
        # ``min`` is stable: equal operational scores retain the dataframe
        # iteration order used by the production evaluator.
        raw_winner = min(candidates, key=lambda item: item["current_score"])
        best_score = raw_winner["current_score"]
        tolerance = max(1.0, best_score * 0.10)
        acceptable = [item for item in candidates if item["current_score"] <= best_score + tolerance]
        # This mirrors the existing production proximity policy: proximity is
        # applied only within the operational tolerance, never as a score term.
        # The production implementation's stable minimum keeps dataframe
        # order for equal distances as well.
        return min(acceptable, key=lambda item: item["distance"])
    # Distance is only a deterministic final tie-breaker; it is not part of R.
    # Treat numerically indistinguishable research scores as a tie rather than
    # allowing floating-point noise to change the selected hospital.
    best_research_score = min(item["research_score"] for item in candidates)
    tied = [
        item for item in candidates
        if abs(item["research_score"] - best_research_score) <= RESEARCH_SCORE_TIE_EPSILON
    ]
    return min(tied, key=lambda item: (item["distance"], item["hospital_id"]))


def _reserve(state, patient, day_index):
    bed_column = {
        "ICU": "available_icu_beds",
        "Emergency": "available_emergency_beds",
    }.get(patient["required_care_level"], "available_general_beds")
    if state[bed_column] <= 0:
        return False
    state[bed_column] -= 1
    if patient["requires_ventilator"]:
        if state["ventilators_available"] <= 0:
            state[bed_column] += 1
            return False
        state["ventilators_available"] -= 1
    if patient["requires_oxygen"]:
        if state["oxygen_units"] <= 0:
            state[bed_column] += 1
            if patient["requires_ventilator"]:
                state["ventilators_available"] += 1
            return False
        state["oxygen_units"] -= 1
    state["active"].append({
        **patient,
        "discharge_day": day_index + max(1, int(patient["predicted_los"])),
    })
    return True


def _release(state, patient):
    bed_column = {
        "ICU": "available_icu_beds",
        "Emergency": "available_emergency_beds",
    }.get(patient["required_care_level"], "available_general_beds")
    state[bed_column] = min(state[bed_column] + 1, state[bed_column.replace("available", "total")])
    if patient["requires_ventilator"]:
        state["ventilators_available"] = min(state["ventilators_available"] + 1, state["total_ventilators"])
    if patient["requires_oxygen"]:
        state["oxygen_units"] = min(state["oxygen_units"] + 1, state["total_oxygen_units"])


def simulate_strategy(
    strategy,
    hospitals,
    patients,
    demand,
    forecasts,
    scenario_name,
    seed,
    alpha=0.5,
    predicted_los=None,
):
    """Run one strategy on an isolated state copy and return metrics/details."""
    # ``demand`` is already transformed by the caller for the selected
    # scenario. Keeping this function agnostic prevents accidental double
    # application of surge/redistribution factors.
    transformed = demand.copy()
    dates = sorted(pd.Timestamp(value) for value in transformed["date"].unique())
    stream = patients if patients is not None else generate_patient_instances(
        pd.DataFrame(), hospitals, transformed, seed, predicted_los
    )
    # The caller normally supplies one shared stream. Grouping by day avoids
    # any strategy-specific sampling.
    by_day = {}
    for patient in stream:
        by_day.setdefault(patient["arrival_date"], []).append(patient)
    states = _initial_states(hospitals, scenario_name)
    forecast_frame = forecasts[forecasts["date"].isin(dates)] if isinstance(forecasts, pd.DataFrame) else forecasts
    forecast_lookup = {
        (pd.Timestamp(row["date"]).date().isoformat(), int(row["hospital_id"])): float(row["bed_demand"])
        for _, row in forecast_frame.iterrows()
    }
    distances = []
    delays = []
    daily_imbalances = []
    daily_bed_utilization = []
    daily_icu_utilization = []
    allocated = 0
    unmet = 0
    pressure_events = 0
    icu_pressure_events = 0
    for day_index, date in enumerate(dates):
        date_key = pd.Timestamp(date).date().isoformat()
        for state in states:
            remaining = []
            for active in state["active"]:
                if active["discharge_day"] <= day_index:
                    _release(state, active)
                else:
                    remaining.append(active)
            state["active"] = remaining
        for _, row in transformed[transformed["date"] == date].iterrows():
            total_beds = sum(state["total_beds"] for state in states if state["hospital_id"] == int(row["hospital_id"]))
            if float(row["bed_demand"]) > total_beds:
                pressure_events += 1
            state = next(item for item in states if item["hospital_id"] == int(row["hospital_id"]))
            if float(row["icu_bed_demand"]) > state["total_icu_beds"]:
                icu_pressure_events += 1
        forecast_by_hospital = {
            state["hospital_id"]: forecast_lookup.get((date_key, state["hospital_id"]), 0.0)
            for state in states
        }
        for patient in by_day.get(date_key, []):
            candidates = _eligible_candidates(patient, states, forecast_by_hospital, day_index, alpha)
            selected = _select(strategy, candidates)
            if selected is None or not _reserve(selected["state"], patient, day_index):
                unmet += 1
            else:
                allocated += 1
                distances.append(selected["distance"])
                # This simulation allocates immediately; retain the explicit
                # delay metric rather than silently omitting it.
                delays.append(0)
        loads = [_state_metrics(state, day_index)["hospital_load"] for state in states]
        daily_imbalances.append(pstdev(loads) if len(loads) > 1 else 0.0)
        daily_bed_utilization.append(mean(loads))
        icu_loads = [
            (state["total_icu_beds"] - state["available_icu_beds"]) / max(1, state["total_icu_beds"])
            for state in states
        ]
        daily_icu_utilization.append(mean(icu_loads))
    final_loads = [_state_metrics(state, len(dates))["hospital_load"] for state in states]
    total_requests = len(stream)
    return {
        "scenario": scenario_name,
        "strategy": strategy,
        "seed": int(seed),
        "total_requests": int(total_requests),
        "allocated_requests": int(allocated),
        "unmet_requests": int(unmet),
        "avg_distance_km": float(mean(distances)) if distances else 0.0,
        "avg_allocation_delay": float(mean(delays)) if delays else 0.0,
        "load_imbalance": float(mean(daily_imbalances)) if daily_imbalances else 0.0,
        "unmet_allocation_rate": float(unmet / max(1, total_requests)),
        "bed_utilization": float(mean(daily_bed_utilization)) if daily_bed_utilization else 0.0,
        "icu_utilization": float(mean(daily_icu_utilization)) if daily_icu_utilization else 0.0,
        "capacity_pressure_events": int(pressure_events),
        "icu_pressure_events": int(icu_pressure_events),
        "final_hospital_loads": final_loads,
    }


def _calibrate_alpha(hospitals, profiles, demand, forecasts, splits, repetitions, predicted_los):
    calibration_dates = set(pd.Timestamp(value) for value in splits["calibration"])
    calibration_demand = demand[demand["date"].isin(calibration_dates)].copy()
    # Forecasts are generated with the training-only model and filtered to the
    # calibration period; no final-period rows participate here.
    calibration_forecasts = forecasts[forecasts["date"].isin(calibration_dates)]
    rows = []
    # Keep one seed's stream in memory while evaluating all candidate alphas;
    # do not retain twenty large distance-enriched streams simultaneously.
    for seed in range(repetitions):
        stream = attach_patient_distances(
            generate_patient_instances(profiles, hospitals, calibration_demand, seed, predicted_los),
            hospitals,
        )
        for alpha in ALPHA_CANDIDATES:
            result = simulate_strategy(
                "Predictive Demand-Aware", hospitals, stream, calibration_demand,
                calibration_forecasts, "normal", seed, alpha, predicted_los,
            )
            rows.append({"alpha": alpha, **{metric: result[metric] for metric in PRIMARY_METRICS if metric in result}, "unmet_allocation_rate": result["unmet_allocation_rate"], "capacity_pressure_events": result["capacity_pressure_events"]})
    calibration_frame = pd.DataFrame(rows)
    aggregate = calibration_frame.groupby("alpha", as_index=False)[list(PRIMARY_METRICS)].mean()
    # Deterministic rule: load imbalance, then unmet rate, then smaller alpha.
    selected = sorted(
        aggregate.to_dict("records"),
        key=lambda row: (round(float(row["load_imbalance"]), 12), round(float(row["unmet_allocation_rate"]), 12), float(row["alpha"])),
    )[0]
    reason = (
        "Selected by minimum mean calibration load imbalance; unmet allocation "
        "rate was the secondary criterion and alpha was the final tie-break."
    )
    return float(selected["alpha"]), calibration_frame, aggregate, reason


def _summary_statistics(raw):
    rows = []
    for (scenario, strategy), group in raw.groupby(["scenario", "strategy"]):
        for metric in METRIC_COLUMNS:
            values = group[metric].astype(float).tolist()
            average = float(mean(values)) if values else 0.0
            standard_deviation = float(stdev(values)) if len(values) > 1 else 0.0
            half_width = 1.96 * standard_deviation / math.sqrt(len(values)) if values else 0.0
            rows.append({
                "scenario": scenario,
                "strategy": strategy,
                "metric": metric,
                "mean": average,
                "std": standard_deviation,
                "ci95_low": average - half_width,
                "ci95_high": average + half_width,
                "n": len(values),
            })
    summary = pd.DataFrame(rows)
    baseline = summary[summary["strategy"] == "Current Score"][["scenario", "metric", "mean"]].rename(columns={"mean": "baseline_mean"})
    summary = summary.merge(baseline, on=["scenario", "metric"], how="left")
    summary["percentage_change_vs_current_score"] = np.where(
        summary["baseline_mean"].abs() > 1e-12,
        (summary["mean"] - summary["baseline_mean"]) / summary["baseline_mean"] * 100,
        np.where(summary["mean"].abs() <= 1e-12, 0.0, np.nan),
    )
    return summary


def _paired_statistics(raw):
    rows = []
    try:
        from scipy.stats import wilcoxon
    except Exception:
        wilcoxon = None
    for scenario in sorted(raw["scenario"].unique()):
        baseline = raw[raw["scenario"] == scenario].set_index("seed")
        baseline = baseline[baseline["strategy"] == "Current Score"]
        for strategy in ("Nearest Eligible", "Predictive Demand-Aware"):
            candidate = raw[(raw["scenario"] == scenario) & (raw["strategy"] == strategy)].set_index("seed")
            for metric in PRIMARY_METRICS:
                joined = baseline[[metric]].join(candidate[[metric]], lsuffix="_baseline", rsuffix="_strategy", how="inner")
                differences = (joined[f"{metric}_strategy"] - joined[f"{metric}_baseline"]).astype(float)
                p_value = None
                statistic = None
                test_name = "not run"
                if wilcoxon is not None and len(differences) and differences.abs().sum() > 0:
                    test = wilcoxon(differences, zero_method="wilcox", alternative="two-sided", method="auto")
                    statistic = float(test.statistic)
                    p_value = float(test.pvalue)
                    test_name = "paired Wilcoxon signed-rank"
                effect = float(differences.mean() / differences.std(ddof=1)) if len(differences) > 1 and differences.std(ddof=1) else 0.0
                rows.append({
                    "scenario": scenario,
                    "strategy": strategy,
                    "metric": metric,
                    "paired_mean_difference_vs_current_score": float(differences.mean()) if len(differences) else 0.0,
                    "test": test_name,
                    "statistic": statistic,
                    "p_value": p_value,
                    "paired_effect_size": effect,
                    "n": int(len(differences)),
                })
    return pd.DataFrame(rows)


def _svg_bar(path, title, labels, series, y_label=""):
    width, height = 1000, 560
    left, bottom, plot_width, plot_height = 90, 80, 850, 390
    max_value = max([float(value) for values in series.values() for value in values] or [1.0])
    max_value = max(max_value * 1.15, 1e-9)
    colors = ["#5b55e8", "#14a58c", "#d78727", "#d84d5e"]
    bar_count = len(labels) * max(1, len(series))
    bar_width = plot_width / max(1, bar_count * 1.5)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">', '<rect width="100%" height="100%" fill="#ffffff"/>', f'<text x="{width/2}" y="35" text-anchor="middle" font-family="Arial" font-size="22" fill="#13233f">{title}</text>']
    parts.append(f'<text x="20" y="{bottom-plot_height/2}" transform="rotate(-90 20 {bottom-plot_height/2})" text-anchor="middle" font-family="Arial" font-size="12" fill="#64748b">{y_label}</text>')
    names = list(series)
    for index, label in enumerate(labels):
        center = left + (index + 0.5) * plot_width / len(labels)
        for series_index, name in enumerate(names):
            value = float(series[name][index])
            x = center + (series_index - (len(names)-1)/2) * (bar_width * 1.15) - bar_width/2
            bar_height = value / max_value * plot_height
            y = bottom + plot_height - bar_height
            parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_width:.2f}" height="{bar_height:.2f}" fill="{colors[series_index % len(colors)]}"/>')
        parts.append(f'<text x="{center:.2f}" y="{bottom+plot_height+25}" text-anchor="middle" font-family="Arial" font-size="11" fill="#526078">{label}</text>')
    for index, name in enumerate(names):
        x = left + index * 190
        parts.append(f'<rect x="{x}" y="{height-35}" width="14" height="14" fill="{colors[index % len(colors)]}"/><text x="{x+20}" y="{height-23}" font-family="Arial" font-size="11" fill="#526078">{name}</text>')
    parts.append("</svg>")
    Path(path).write_text("\n".join(parts), encoding="utf-8")


def _generate_figures(raw, summary, output_dir, distribution):
    figures = Path(output_dir) / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    overall = raw.groupby("strategy", as_index=False).mean(numeric_only=True)
    labels = list(overall["strategy"])
    _svg_bar(figures / "01_average_travel_distance.svg", "Average Travel Distance", labels, {"km": list(overall["avg_distance_km"])}, "km")
    _svg_bar(figures / "02_average_allocation_delay.svg", "Average Allocation Delay", labels, {"steps": list(overall["avg_allocation_delay"])}, "steps")
    _svg_bar(figures / "03_load_imbalance.svg", "Hospital Load Imbalance", labels, {"stddev": list(overall["load_imbalance"])}, "stddev")
    _svg_bar(figures / "04_unmet_allocation_rate.svg", "Unmet Allocation Rate", labels, {"rate": list(overall["unmet_allocation_rate"])}, "rate")
    _svg_bar(figures / "05_resource_utilization.svg", "Resource Utilization", labels, {"beds": list(overall["bed_utilization"]), "ICU": list(overall["icu_utilization"])}, "utilization")
    scenario_values = {scenario: [float(raw[(raw["scenario"] == scenario) & (raw["strategy"] == strategy)]["unmet_allocation_rate"].mean()) for strategy in STRATEGIES] for scenario in SCENARIOS}
    _svg_bar(figures / "06_scenario_performance.svg", "Unmet Rate Across Scenarios", list(scenario_values), {strategy: [scenario_values[scenario][index] for scenario in scenario_values] for index, strategy in enumerate(STRATEGIES)}, "rate")
    _svg_bar(figures / "07_hospital_utilization_distribution.svg", "Hospital Utilization Before vs After", distribution["hospital_names"], {"before": distribution["before"], "after Current Score": distribution["after"]}, "utilization")
    _svg_bar(figures / "08_capacity_pressure_events.svg", "Capacity-Pressure Events", labels, {"events": list(overall["capacity_pressure_events"])}, "events")
    return sorted(str(path) for path in figures.glob("*.svg"))


def _write_report(output_dir, config, summary, paired, figure_paths):
    path = Path(output_dir) / "research_report.md"
    lines = [
        "# MediConnect Synthetic Allocation Research",
        "",
        "> Results are based on synthetic simulation and are not clinical validation.",
        "",
        "## Research question",
        "Does incorporating predicted near-term hospital demand into patient-to-hospital allocation improve system-level outcomes compared with conventional allocation strategies?",
        "",
        "## Configuration",
        f"- Repetitions: {config['repetitions']}; seeds: {config['seeds']}",
        f"- Train dates: {config['date_ranges']['train']['start']} to {config['date_ranges']['train']['end']}",
        f"- Calibration dates: {config['date_ranges']['calibration']['start']} to {config['date_ranges']['calibration']['end']}",
        f"- Final evaluation dates: {config['date_ranges']['final']['start']} to {config['date_ranges']['final']['end']}",
        f"- Selected alpha: {config['selected_alpha']} ({config['alpha_selection_reason']})",
        "",
        "## Scenario transformations",
        *[f"- {SCENARIOS[name]['label']}: {SCENARIO_TRANSFORMATIONS[name]}" for name in SCENARIOS],
        "",
        "## Strategy definitions",
        "- Nearest Eligible: production eligibility, then minimum Haversine distance and hospital ID tie-break.",
        "- Current Score: production score `load * 0.5 + waiting * 0.3 + queue * 0.2`, lower is better; the current production 10% operational-tolerance proximity behavior is retained when coordinates are valid.",
        "- Predictive Demand-Aware: `R = alpha * normalized operational score + (1 - alpha) * normalized predicted bed pressure`; distance is only a final tie-break.",
        "",
        "## Metric-specific observations",
    ]
    report_metrics = [
        "avg_distance_km", "avg_allocation_delay", "load_imbalance",
        "unmet_allocation_rate", "bed_utilization", "icu_utilization",
        "capacity_pressure_events",
    ]
    for report_scenario in SCENARIOS:
        lines.extend([
            "",
            f"### Table - {SCENARIOS[report_scenario]['label']}",
            "",
            "| Strategy | " + " | ".join(report_metrics) + " |",
            "|---|" + "---|" * len(report_metrics),
        ])
        for strategy in STRATEGIES:
            values = summary[(summary["scenario"] == report_scenario) & (summary["strategy"] == strategy)].set_index("metric")["mean"]
            lines.append("| " + strategy + " | " + " | ".join(f"{float(values.get(metric, 0.0)):.5f}" for metric in report_metrics) + " |")
    for scenario in sorted(summary["scenario"].unique()):
        lines.append(f"### {SCENARIOS[scenario]['label']}")
        scenario_summary = summary[(summary["scenario"] == scenario) & (summary["strategy"] != "Current Score")]
        for _, row in scenario_summary.iterrows():
            if row["metric"] in ("load_imbalance", "unmet_allocation_rate", "capacity_pressure_events"):
                change = float(row["percentage_change_vs_current_score"])
                if not math.isfinite(change):
                    lines.append(f"- {row['strategy']} and Current Score both recorded zero mean {row['metric']}; a percentage change is not defined.")
                else:
                    if change < 0:
                        lines.append(f"- {row['strategy']} had lower mean {row['metric']} than Current Score ({change:.2f}% relative change).")
                    elif change > 0:
                        lines.append(f"- {row['strategy']} had higher mean {row['metric']} than Current Score ({change:.2f}% relative change).")
                    else:
                        lines.append(f"- {row['strategy']} had the same mean {row['metric']} as Current Score (0.00% relative change).")
        lines.append("")
    lines.extend(["### Table - Average Across Scenarios", "", "| Strategy | " + " | ".join(report_metrics) + " |", "|---|" + "---|" * len(report_metrics)])
    overall_summary = summary.groupby(["strategy", "metric"], as_index=False)["mean"].mean()
    for strategy in STRATEGIES:
        values = overall_summary[overall_summary["strategy"] == strategy].set_index("metric")["mean"]
        lines.append("| " + strategy + " | " + " | ".join(f"{float(values.get(metric, 0.0)):.5f}" for metric in report_metrics) + " |")
    lines.extend([
        "## Paired statistical analysis",
        "Paired seed-level differences were calculated against Current Score. The paired Wilcoxon signed-rank test was used for non-zero primary-metric differences because each strategy receives the same seeded patient stream; effect size is the paired mean difference divided by its sample standard deviation.",
        "",
        "## Limitations",
        "- Hospitals, patient profiles, capacities, demand, and locations are synthetic development data.",
        "- Initial occupancy and queue values come from the checked-in hospital snapshot; historical patient identities are unavailable, so baseline occupants are held as starting state while simulated arrivals receive model-predicted LOS.",
        "- Allocation delay is zero when a request is immediately allocated; the simulator does not add a waiting admission queue.",
        "- Results are comparative simulation evidence, not clinical or real-world effectiveness claims.",
        "",
        "## Generated figures",
    ])
    lines.extend(f"- `{path}`" for path in figure_paths)
    lines.extend(["", "## Machine-readable tables", ""])
    for scenario in list(SCENARIOS) + ["overall"]:
        table_path = Path(output_dir) / "tables" / f"{scenario}.csv"
        if table_path.exists():
            lines.append(f"- `{table_path}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_tables(summary, output_dir):
    """Write paper-ready scenario and across-scenario CSV tables."""
    tables_dir = Path(output_dir) / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    table_metrics = [
        "avg_distance_km", "avg_allocation_delay", "load_imbalance",
        "unmet_allocation_rate", "bed_utilization", "icu_utilization",
        "capacity_pressure_events", "icu_pressure_events",
    ]
    paths = []
    for scenario in SCENARIOS:
        frame = summary[(summary["scenario"] == scenario) & summary["metric"].isin(table_metrics)]
        table = frame.pivot(index="strategy", columns="metric", values="mean").reset_index()
        path = tables_dir / f"{scenario}.csv"
        table.to_csv(path, index=False)
        paths.append(path)
    overall = summary[summary["metric"].isin(table_metrics)].groupby(["strategy", "metric"], as_index=False)["mean"].mean()
    overall = overall.pivot(index="strategy", columns="metric", values="mean").reset_index()
    overall_path = tables_dir / "overall.csv"
    overall.to_csv(overall_path, index=False)
    paths.append(overall_path)
    return paths


def run_full_research_experiment(
    *,
    output_dir=PROJECT_ROOT / "data" / "research_results",
    repetitions=20,
    seeds=None,
    hospitals_path=HOSPITALS_PATH,
    patients_path=PATIENTS_PATH,
    demand_path=DEMAND_PATH,
):
    """Run calibration, final evaluation, aggregation, figures, and report."""
    if seeds is None:
        seeds = list(range(repetitions))
    seeds = [int(seed) for seed in seeds]
    if len(seeds) != repetitions:
        raise ValueError("The number of seeds must equal repetitions.")
    hospitals, profiles, demand = load_inputs(hospitals_path, patients_path, demand_path)
    splits = chronological_split(demand)
    models, feature_names = _train_research_demand_models(demand, splits)
    forecast_dates = splits["calibration"] + splits["final"]
    forecasts = walk_forward_forecasts(demand, models, feature_names, forecast_dates, hospitals["hospital_id"].tolist())
    predicted_los = _load_los_predictions(profiles)
    selected_alpha, calibration_rows, calibration_summary, alpha_reason = _calibrate_alpha(
        hospitals, profiles, demand, forecasts, splits, repetitions, predicted_los
    )

    raw_rows = []
    distribution = None
    for scenario_name in SCENARIOS:
        scenario_demand = transform_scenario_demand(demand, hospitals, scenario_name)
        final_dates = set(pd.Timestamp(value) for value in splits["final"])
        final_demand = scenario_demand[scenario_demand["date"].isin(final_dates)].copy()
        final_forecasts = transform_scenario_forecasts(
            forecasts[forecasts["date"].isin(final_dates)].copy(),
            hospitals,
            demand,
            scenario_name,
        )
        for seed in seeds:
            stream = attach_patient_distances(
                generate_patient_instances(profiles, hospitals, final_demand, seed, predicted_los),
                hospitals,
            )
            for strategy in STRATEGIES:
                result = simulate_strategy(
                    strategy, hospitals, stream, final_demand, final_forecasts,
                    scenario_name, seed, selected_alpha, predicted_los,
                )
                if scenario_name == "normal" and seed == seeds[0] and strategy == "Current Score":
                    distribution = {
                        "hospital_names": hospitals["hospital_name"].tolist(),
                        "before": [
                            _state_metrics(state, 0)["hospital_load"]
                            for state in _initial_states(hospitals, scenario_name)
                        ],
                        "after": result["final_hospital_loads"],
                    }
                raw_rows.append({key: value for key, value in result.items() if key != "final_hospital_loads"})
    raw = pd.DataFrame(raw_rows)
    summary = _summary_statistics(raw)
    paired = _paired_statistics(raw)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "raw_results.csv"
    summary_path = output_dir / "summary_results.csv"
    calibration_path = output_dir / "calibration_results.csv"
    paired_path = output_dir / "paired_statistics.csv"
    raw.to_csv(raw_path, index=False)
    summary.to_csv(summary_path, index=False)
    calibration_rows.to_csv(calibration_path, index=False)
    paired.to_csv(paired_path, index=False)
    date_ranges = {
        name: {"start": pd.Timestamp(values[0]).date().isoformat(), "end": pd.Timestamp(values[-1]).date().isoformat(), "days": len(values)}
        for name, values in splits.items()
    }
    config = {
        "synthetic": True,
        "repetitions": repetitions,
        "seeds": seeds,
        "alpha_candidates": list(ALPHA_CANDIDATES),
        "selected_alpha": selected_alpha,
        "alpha_selection_reason": alpha_reason,
        "calibration_metrics": calibration_summary.to_dict("records"),
        "date_ranges": date_ranges,
        "scenario_parameters": SCENARIOS,
        "scenario_transformations": SCENARIO_TRANSFORMATIONS,
        "model_settings": {
            "demand_architecture": "RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1)",
            "training_split": "first 60% chronological dates",
            "forecast": "one-step-ahead; lag/rolling features use rows strictly before forecast date",
            "los_model": str(LOS_MODEL_PATH),
            "production_proximity": "current score winner plus existing 10% operational tolerance, then nearest acceptable hospital",
        },
        "patient_locations": "deterministic synthetic coordinates uniformly sampled within hospital study-area bounds",
    }
    (output_dir / "experiment_config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
    table_paths = _write_tables(summary, output_dir)
    figure_paths = _generate_figures(raw, summary, output_dir, distribution or {"hospital_names": [], "before": [], "after": []})
    report_path = _write_report(output_dir, config, summary, paired, figure_paths)
    return {
        "raw_results": raw_path,
        "summary_results": summary_path,
        "calibration_results": calibration_path,
        "paired_statistics": paired_path,
        "config": output_dir / "experiment_config.json",
        "report": report_path,
        "figures": figure_paths,
        "tables": [str(path) for path in table_paths],
        "selected_alpha": selected_alpha,
        "raw": raw,
        "summary": summary,
        "paired": paired,
        "calibration": calibration_rows,
    }
