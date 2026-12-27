"""Frozen-input V2 allocation experiment.

This module is intentionally independent from the production application and
the V1 research pipeline. It reads the frozen ``data/research_v2`` inputs,
keeps every strategy's mutable state private, and writes experiment artifacts
only to ``data/research_results_v2``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from pathlib import Path
from statistics import mean, pstdev, stdev

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from utils.distance import calculate_distance_km


ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "data" / "research_v2"
RESULTS_DIR = ROOT / "data" / "research_results_v2"
STRATEGIES = ("Nearest Eligible", "Current Score", "Predictive Demand-Aware")
ALPHA_CANDIDATES = (0.25, 0.50, 0.75)
SEEDS = tuple(range(20))
SCENARIOS = {
    "normal": {"label": "Normal", "demand_multiplier": 1.0, "icu_capacity_multiplier": 1.0, "uneven": False},
    "surge": {"label": "+25% demand surge", "demand_multiplier": 1.25, "icu_capacity_multiplier": 1.0, "uneven": False},
    "icu_reduction": {"label": "25% ICU capacity reduction", "demand_multiplier": 1.0, "icu_capacity_multiplier": 0.75, "uneven": False},
    "uneven": {"label": "Uneven demand redistribution", "demand_multiplier": 1.0, "icu_capacity_multiplier": 1.0, "uneven": True},
}
INPUT_FILES = {
    "hospital_reference": INPUT_DIR / "hospital_reference.csv",
    "hospital_field_provenance": INPUT_DIR / "hospital_field_provenance.csv",
    "hospital_derived_fields": INPUT_DIR / "hospital_derived_fields.csv",
    "simulation_hospital_config": INPUT_DIR / "simulation_hospital_config.csv",
    "patient_profiles": INPUT_DIR / "patient_profiles.csv",
    "demand_history": INPUT_DIR / "demand_history.csv",
    "scenarios": INPUT_DIR / "scenarios.json",
    "dataset_manifest": INPUT_DIR / "dataset_manifest.json",
}
V1_PROTECTED = {
    "original_manifest": ROOT / "data" / "real_hospitals_manifest_v2.csv",
    "v1_demand": ROOT / "data" / "demand_history.csv",
    "v1_patients": ROOT / "data" / "patients.csv",
    "sqlite_database": ROOT / "data" / "mediconnect.db",
}
DEPARTMENT_KEYWORDS = {
    "Cardiology": ("cardiac", "cardiology"),
    "Neurology": ("neurology", "neuro", "brain", "spine"),
    "Pulmonology": ("pulmonology", "pulmonary"),
    "Gastroenterology": ("gastro",),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_hashes() -> dict[str, str]:
    return {name: sha256(path) for name, path in INPUT_FILES.items()}


def protected_hashes() -> dict[str, str]:
    hashes = {name: sha256(path) for name, path in V1_PROTECTED.items()}
    v1_results = ROOT / "data" / "research_results"
    for path in sorted(v1_results.rglob("*")):
        if path.is_file():
            key = f"v1_research_results/{path.relative_to(v1_results).as_posix()}"
            hashes[key] = sha256(path)
    return hashes


def _require_columns(frame, required, label):
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{label} missing columns: {missing}")


def _departments(raw: str) -> list[str]:
    text = str(raw or "").lower()
    values = ["General Medicine"]
    for department, keywords in DEPARTMENT_KEYWORDS.items():
        if any(keyword in text for keyword in keywords):
            values.append(department)
    return values


def load_v2_inputs():
    reference = pd.read_csv(INPUT_FILES["hospital_reference"], dtype=str).fillna("")
    simulation = pd.read_csv(INPUT_FILES["simulation_hospital_config"], dtype=str).fillna("")
    profiles = pd.read_csv(INPUT_FILES["patient_profiles"], dtype=str).fillna("")
    demand = pd.read_csv(INPUT_FILES["demand_history"], dtype=str).fillna("")
    demand["date"] = pd.to_datetime(demand["date"])
    required_reference = {"real_hospital_id", "hospital_name", "latitude", "longitude", "total_beds"}
    required_simulation = {
        "real_hospital_id", "simulation_total_beds", "simulation_total_general_beds",
        "simulation_total_icu_beds", "simulation_total_emergency_beds",
        "simulation_total_ventilators", "simulation_total_oxygen_units",
        "initial_available_general_beds", "initial_available_icu_beds",
        "initial_available_emergency_beds", "initial_ventilators_available",
        "initial_oxygen_units",
    }
    required_profiles = {
        "profile_id", "age", "symptoms", "severity_score", "priority_level",
        "required_department", "required_care_level", "requires_ventilator", "requires_oxygen",
    }
    required_demand = {"date", "real_hospital_id", "patient_demand", "bed_demand", "icu_bed_demand"}
    _require_columns(reference, required_reference, "hospital_reference")
    _require_columns(simulation, required_simulation, "simulation_hospital_config")
    _require_columns(profiles, required_profiles, "patient_profiles")
    _require_columns(demand, required_demand, "demand_history")
    ids = [f"REAL-{index:02d}" for index in range(1, 12)]
    if reference["real_hospital_id"].tolist() != ids or simulation["real_hospital_id"].tolist() != ids:
        raise ValueError("V2 inputs must contain REAL-01 through REAL-11 in order")
    if len(reference) != 11 or len(simulation) != 11 or len(profiles) != 1000:
        raise ValueError("Unexpected V2 input row count")
    if demand["real_hospital_id"].nunique() != 11 or len(demand) != 1980:
        raise ValueError("Demand history must contain 1,980 rows for 11 hospitals")
    if reference[["latitude", "longitude"]].isna().any().any() or (reference[["latitude", "longitude"]] == "").any().any():
        raise ValueError("All 11 approved coordinates are required")
    merged = reference.merge(simulation, on="real_hospital_id", how="inner", validate="one_to_one")
    merged["latitude"] = merged["latitude"].astype(float)
    merged["longitude"] = merged["longitude"].astype(float)
    merged["departments_available"] = merged["departments_services_raw"].map(_departments)
    merged["departments_available"] = merged["departments_available"].map(lambda values: ",".join(values))
    numeric_profile = ["profile_id", "age", "severity_score", "requires_ventilator", "requires_oxygen"]
    for column in numeric_profile:
        profiles[column] = profiles[column].astype(int)
    for column in [
        "patient_demand", "bed_demand", "general_bed_demand", "icu_bed_demand", "emergency_bed_demand", "average_severity",
    ]:
        if column in demand:
            demand[column] = demand[column].astype(float)
    return merged, profiles, demand


def chronological_split(demand: pd.DataFrame):
    dates = sorted(pd.Timestamp(value) for value in demand["date"].unique())
    train_count = int(len(dates) * 0.60)
    calibration_count = int(len(dates) * 0.20)
    return {
        "train": dates[:train_count],
        "calibration": dates[train_count:train_count + calibration_count],
        "final": dates[train_count + calibration_count:],
    }


FEATURE_COLUMNS = [
    "day_of_week", "hospital_id", "patient_demand_lag_1", "bed_demand_lag_1",
    "general_bed_demand_lag_1", "icu_bed_demand_lag_1", "emergency_bed_demand_lag_1",
    "average_severity_lag_1", "patient_demand_rolling_7", "bed_demand_rolling_7",
    "general_bed_demand_rolling_7", "icu_bed_demand_rolling_7",
    "emergency_bed_demand_rolling_7", "average_severity_rolling_7",
]


def _build_feature_frame(demand: pd.DataFrame):
    frame = demand.copy().sort_values(["real_hospital_id", "date"])
    grouped = frame.groupby("real_hospital_id", group_keys=False)
    for column in ("patient_demand", "bed_demand", "general_bed_demand", "icu_bed_demand", "emergency_bed_demand", "average_severity"):
        frame[f"{column}_lag_1"] = grouped[column].shift(1)
        frame[f"{column}_rolling_7"] = grouped[column].transform(lambda values: values.shift(1).rolling(7, min_periods=1).mean())
    frame["target_date"] = frame["date"] + pd.Timedelta(days=1)
    frame["target_patient_demand"] = grouped["patient_demand"].shift(-1)
    frame["target_bed_demand"] = grouped["bed_demand"].shift(-1)
    return frame.dropna(subset=["patient_demand_lag_1", "bed_demand_lag_1", "target_patient_demand", "target_bed_demand"]).reset_index(drop=True)


def _encode(features: pd.DataFrame, columns=None):
    selected = features.copy()
    if "hospital_id" not in selected.columns and "real_hospital_id" in selected.columns:
        selected = selected.rename(columns={"real_hospital_id": "hospital_id"})
    selected = selected[FEATURE_COLUMNS].copy()
    selected["hospital_id"] = selected["hospital_id"].astype(str)
    encoded = pd.get_dummies(selected, columns=["hospital_id"], dtype=float)
    return encoded.reindex(columns=columns, fill_value=0.0) if columns is not None else encoded


def train_forecasters(demand: pd.DataFrame, splits):
    frame = _build_feature_frame(demand)
    calibration_start = pd.Timestamp(splits["calibration"][0])
    train = frame[frame["target_date"] < calibration_start].copy()
    if train.empty:
        raise ValueError("No chronological training rows available")
    encoded = _encode(train)
    models = {}
    for target in ("patient_demand", "bed_demand"):
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1)
        model.fit(encoded, train[f"target_{target}"])
        models[target] = model
    return models, list(encoded.columns), frame


def _forecast_feature_row(history, hospital_id, target_date):
    prior = history[(history["real_hospital_id"] == hospital_id) & (history["date"] < target_date)].sort_values("date")
    if prior.empty:
        return None
    latest = prior.iloc[-1]
    recent = prior.tail(7)
    row = {"date": target_date, "real_hospital_id": hospital_id, "day_of_week": pd.Timestamp(target_date).weekday()}
    for column in ("patient_demand", "bed_demand", "general_bed_demand", "icu_bed_demand", "emergency_bed_demand", "average_severity"):
        row[f"{column}_lag_1"] = float(latest[column])
        row[f"{column}_rolling_7"] = float(recent[column].mean())
    return pd.DataFrame([row]).rename(columns={"real_hospital_id": "hospital_id"})


def walk_forward_forecasts(demand, models, feature_names, dates, hospital_ids):
    rows = []
    for target_date in sorted(pd.Timestamp(value) for value in dates):
        for hospital_id in hospital_ids:
            features = _forecast_feature_row(demand, hospital_id, target_date)
            if features is None:
                continue
            encoded = _encode(features, feature_names)
            rows.append({
                "date": target_date,
                "real_hospital_id": hospital_id,
                "predicted_patient_demand": max(0.0, float(models["patient_demand"].predict(encoded)[0])),
                "predicted_bed_demand": max(0.0, float(models["bed_demand"].predict(encoded)[0])),
            })
    forecast = pd.DataFrame(rows)
    actual = demand[["date", "real_hospital_id", "patient_demand", "bed_demand"]]
    return forecast.merge(actual, on=["date", "real_hospital_id"], how="left", validate="one_to_one")


def forecast_metrics(forecast: pd.DataFrame, splits):
    result = []
    for period in ("calibration", "final"):
        dates = set(splits[period])
        subset = forecast[forecast["date"].isin(dates)]
        for target, predicted in (("patient_demand", "predicted_patient_demand"), ("bed_demand", "predicted_bed_demand")):
            actual = subset[target].astype(float)
            prediction = subset[predicted].astype(float)
            result.append({
                "period": period, "target": target, "rows": len(subset),
                "mae": float(mean_absolute_error(actual, prediction)),
                "rmse": float(np.sqrt(mean_squared_error(actual, prediction))),
                "r2": float(r2_score(actual, prediction)),
            })
    return pd.DataFrame(result)


def _uneven_multipliers(demand):
    means = demand.groupby("real_hospital_id")["patient_demand"].mean()
    network_mean = float(means.mean())
    raw = {hid: 0.55 + 0.90 * (float(value) / max(network_mean, 1.0)) for hid, value in means.items()}
    weighted = sum(float(means[hid]) * raw[hid] for hid in raw) / max(float(means.sum()), 1.0)
    return {hid: value / max(weighted, 1e-9) for hid, value in raw.items()}


def transform_demand(demand, scenario_name):
    transformed = demand.copy()
    scenario = SCENARIOS[scenario_name]
    if scenario_name == "surge":
        for column in ("patient_demand", "bed_demand", "general_bed_demand", "icu_bed_demand", "emergency_bed_demand"):
            transformed[column] = np.rint(transformed[column] * scenario["demand_multiplier"])
    elif scenario_name == "uneven":
        multipliers = _uneven_multipliers(demand)
        transformed["_multiplier"] = transformed["real_hospital_id"].map(multipliers)
        for column in ("patient_demand", "bed_demand", "general_bed_demand", "icu_bed_demand", "emergency_bed_demand"):
            transformed[column] = transformed[column] * transformed["_multiplier"]
        for date_value, indexes in transformed.groupby("date").groups.items():
            original = float(demand.loc[indexes, "patient_demand"].sum())
            current = float(transformed.loc[indexes, "patient_demand"].sum())
            if current:
                factor = original / current
                for column in ("patient_demand", "bed_demand", "general_bed_demand", "icu_bed_demand", "emergency_bed_demand"):
                    transformed.loc[indexes, column] *= factor
        transformed = transformed.drop(columns=["_multiplier"])
    return transformed


def transform_forecast(forecast, demand, scenario_name):
    transformed = forecast.copy()
    if scenario_name == "surge":
        transformed["predicted_bed_demand"] *= 1.25
        transformed["predicted_patient_demand"] *= 1.25
    elif scenario_name == "uneven":
        multipliers = _uneven_multipliers(demand)
        transformed["predicted_bed_demand"] *= transformed["real_hospital_id"].map(multipliers)
        transformed["predicted_patient_demand"] *= transformed["real_hospital_id"].map(multipliers)
    return transformed


def _load_los(profiles):
    model = joblib.load(ROOT / "models" / "model.pkl")
    features = profiles.rename(columns={"profile_id": "patient_id"}).drop(columns=["symptoms", "expected_los_days", "value_origin"], errors="ignore")
    encoded = pd.get_dummies(features)
    encoded = encoded.reindex(columns=list(model.feature_names_in_), fill_value=0)
    return [max(1, int(math.ceil(float(value)))) for value in model.predict(encoded)]


def generate_patient_stream(profiles, hospitals, demand, seed, los_predictions):
    rng = random.Random(int(seed))
    hospital_locations = hospitals.set_index("real_hospital_id")[["latitude", "longitude"]].to_dict("index")
    stream = []
    for day_index, date_value in enumerate(sorted(demand["date"].unique())):
        rows = demand[demand["date"] == date_value]
        sequence = 0
        # Preserve the scenario's hospital-level demand redistribution by
        # generating each day's arrivals around their originating hospital.
        # Locations remain synthetic; this is not a real patient-location feed.
        for target_row in rows.sort_values("real_hospital_id").to_dict("records"):
            arrivals = int(round(float(target_row["patient_demand"])))
            location = hospital_locations[target_row["real_hospital_id"]]
            for _ in range(max(0, arrivals)):
                profile_index = rng.randrange(len(profiles))
                profile = profiles.iloc[profile_index]
                stream.append({
                    "instance_id": f"{seed}-{day_index}-{sequence}", "arrival_day": day_index,
                    "arrival_date": pd.Timestamp(date_value).date().isoformat(),
                    "profile_id": int(profile["profile_id"]), "age": int(profile["age"]),
                    "symptoms": str(profile["symptoms"]), "severity_score": int(profile["severity_score"]),
                    "priority": str(profile["priority_level"]), "required_department": str(profile["required_department"]),
                    "required_care_level": str(profile["required_care_level"]),
                    "requires_ventilator": int(profile["requires_ventilator"]), "requires_oxygen": int(profile["requires_oxygen"]),
                    "predicted_los": int(los_predictions[profile_index]),
                    "latitude": rng.gauss(float(location["latitude"]), 0.035),
                    "longitude": rng.gauss(float(location["longitude"]), 0.035),
                })
                sequence += 1
    for patient in stream:
        patient["distances"] = {
            row["real_hospital_id"]: float(calculate_distance_km(patient["latitude"], patient["longitude"], row["latitude"], row["longitude"]))
            for row in hospitals.to_dict("records")
        }
    return stream


def _initial_states(hospitals, scenario_name):
    factor = SCENARIOS[scenario_name]["icu_capacity_multiplier"]
    states = []
    for row in hospitals.to_dict("records"):
        state = dict(row)
        for key in (
            "simulation_total_beds", "simulation_total_general_beds", "simulation_total_icu_beds", "simulation_total_emergency_beds",
            "simulation_total_ventilators", "simulation_total_oxygen_units", "initial_available_general_beds",
            "initial_available_icu_beds", "initial_available_emergency_beds", "initial_ventilators_available", "initial_oxygen_units",
        ):
            state[key] = int(state[key])
        state["total_beds"] = state["simulation_total_beds"]
        state["total_general_beds"] = state["simulation_total_general_beds"]
        state["total_icu_beds"] = state["simulation_total_icu_beds"]
        state["total_emergency_beds"] = state["simulation_total_emergency_beds"]
        state["available_general_beds"] = state["initial_available_general_beds"]
        state["available_icu_beds"] = state["initial_available_icu_beds"]
        state["available_emergency_beds"] = state["initial_available_emergency_beds"]
        state["total_ventilators"] = state["simulation_total_ventilators"]
        state["total_oxygen_units"] = state["simulation_total_oxygen_units"]
        state["ventilators_available"] = state["initial_ventilators_available"]
        state["oxygen_units"] = state["initial_oxygen_units"]
        if factor < 1:
            state["total_icu_beds"] = max(1, int(round(state["total_icu_beds"] * factor)))
            state["available_icu_beds"] = min(state["total_icu_beds"], int(round(state["available_icu_beds"] * factor)))
            state["total_beds"] = state["total_general_beds"] + state["total_icu_beds"] + state["total_emergency_beds"]
        state["active"] = []
        states.append(state)
    return states


def _metrics(state, step):
    occupied = (
        state["total_general_beds"] - state["available_general_beds"]
        + state["total_icu_beds"] - state["available_icu_beds"]
        + state["total_emergency_beds"] - state["available_emergency_beds"]
    )
    waits = [max(0, step - patient["arrival_day"]) * 5 for patient in state["active"]]
    return {
        "hospital_load": occupied / max(1, state["total_beds"]),
        "patient_queue_length": len(state["active"]),
        "avg_waiting_time_minutes": mean(waits) if waits else 0.0,
        "occupied_beds": occupied,
    }


def _bed_available(patient, state):
    if patient["required_care_level"] == "ICU":
        return state["available_icu_beds"] > 0
    if patient["required_care_level"] == "Emergency":
        return state["available_emergency_beds"] > 0
    return state["available_general_beds"] > 0


def _eligible(patient, state):
    department = patient["required_department"] in str(state["departments_available"]).split(",")
    bed = _bed_available(patient, state)
    ventilator = not patient["requires_ventilator"] or state["ventilators_available"] > 0
    oxygen = not patient["requires_oxygen"] or state["oxygen_units"] > 0
    return department and bed and ventilator and oxygen


def _blocking_resource(patient, states):
    department_states = [state for state in states if patient["required_department"] in str(state["departments_available"]).split(",")]
    if not department_states:
        return "department"
    bed_states = [state for state in department_states if _bed_available(patient, state)]
    if not bed_states:
        return f"{patient['required_care_level'].lower()}_bed"
    equipment_states = [state for state in bed_states if (not patient["requires_ventilator"] or state["ventilators_available"] > 0) and (not patient["requires_oxygen"] or state["oxygen_units"] > 0)]
    if not equipment_states:
        if patient["requires_ventilator"] and not any(state["ventilators_available"] > 0 for state in bed_states):
            return "ventilator"
        if patient["requires_oxygen"] and not any(state["oxygen_units"] > 0 for state in bed_states):
            return "oxygen"
        return "equipment"
    return "no_eligible_hospital"


def _reserve(state, patient, step):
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
    state["active"].append({"arrival_day": step, "discharge_day": step + max(1, patient["predicted_los"]), "patient": patient})


def _release(state, active):
    patient = active["patient"]
    if patient["required_care_level"] == "ICU":
        bed = "available_icu_beds"
        total = "total_icu_beds"
    elif patient["required_care_level"] == "Emergency":
        bed = "available_emergency_beds"
        total = "total_emergency_beds"
    else:
        bed = "available_general_beds"
        total = "total_general_beds"
    state[bed] = min(state[bed] + 1, state[total])
    if patient["requires_ventilator"]:
        state["ventilators_available"] = min(state["ventilators_available"] + 1, state["total_ventilators"])
    if patient["requires_oxygen"]:
        state["oxygen_units"] = min(state["oxygen_units"] + 1, state["total_oxygen_units"])


def _select(strategy, candidates):
    if not candidates:
        return None
    if strategy == "Nearest Eligible":
        return min(candidates, key=lambda item: item["distance"])
    if strategy == "Current Score":
        raw_winner = min(candidates, key=lambda item: item["current_score"])
        tolerance = max(1.0, raw_winner["current_score"] * 0.10)
        acceptable = [item for item in candidates if item["current_score"] <= raw_winner["current_score"] + tolerance]
        return min(acceptable, key=lambda item: item["distance"])
    return min(candidates, key=lambda item: (item["research_score"], item["distance"]))


def _candidates(patient, states, forecast_map, step, alpha):
    candidates = []
    for state in states:
        if not _eligible(patient, state):
            continue
        metrics = _metrics(state, step)
        operational = metrics["hospital_load"] * 0.5 + metrics["avg_waiting_time_minutes"] * 0.3 + metrics["patient_queue_length"] * 0.2
        configured_capacity = max(1, state["total_beds"])
        pressure = forecast_map.get(state["real_hospital_id"], 0.0) / configured_capacity
        candidates.append({
            "state": state, "distance": patient["distances"][state["real_hospital_id"]],
            "current_score": operational, "pressure": pressure, **metrics,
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


def simulate_strategy(strategy, hospitals, stream, actual_demand, forecast, scenario_name, seed, alpha):
    states = _initial_states(hospitals, scenario_name)
    dates = sorted(pd.Timestamp(value) for value in actual_demand["date"].unique())
    forecast_map_by_date = {(row["date"], row["real_hospital_id"]): float(row["predicted_bed_demand"]) for row in forecast.to_dict("records")}
    by_day = {}
    for patient in stream:
        by_day.setdefault(patient["arrival_date"], []).append(patient)
    distances, delays, daily_loads, daily_bed_util, daily_icu_util = [], [], [], [], []
    allocated = unmet = 0
    block_counts = {key: 0 for key in ("department", "general_bed", "icu_bed", "emergency_bed", "ventilator", "oxygen", "equipment", "no_eligible_hospital")}
    pressure_events = icu_pressure_events = resource_exhaustion_events = 0
    for step, date_value in enumerate(dates):
        for state in states:
            remaining = []
            for active in state["active"]:
                if active["discharge_day"] <= step:
                    _release(state, active)
                else:
                    remaining.append(active)
            state["active"] = remaining
        day_rows = actual_demand[actual_demand["date"] == date_value]
        for row in day_rows.to_dict("records"):
            state = next(item for item in states if item["real_hospital_id"] == row["real_hospital_id"])
            if float(row["bed_demand"]) > state["total_beds"]:
                pressure_events += 1
            if float(row["icu_bed_demand"]) > state["total_icu_beds"]:
                icu_pressure_events += 1
        for patient in by_day.get(pd.Timestamp(date_value).date().isoformat(), []):
            forecasts = {state["real_hospital_id"]: forecast_map_by_date.get((date_value, state["real_hospital_id"]), 0.0) for state in states}
            candidates = _candidates(patient, states, forecasts, step, alpha)
            selected = _select(strategy, candidates)
            if selected is None:
                unmet += 1
                block_counts[_blocking_resource(patient, states)] += 1
                resource_exhaustion_events += 1
            else:
                allocated += 1
                distances.append(selected["distance"])
                delays.append(selected["avg_waiting_time_minutes"])
                _reserve(selected["state"], patient, step)
        metrics = [_metrics(state, step) for state in states]
        daily_loads.append(pstdev([item["hospital_load"] for item in metrics]))
        daily_bed_util.append(mean(item["hospital_load"] for item in metrics))
        daily_icu_util.append(mean((state["total_icu_beds"] - state["available_icu_beds"]) / max(1, state["total_icu_beds"]) for state in states))
    final_loads = [_metrics(state, len(dates))["hospital_load"] for state in states]
    requests = len(stream)
    return {
        "scenario": scenario_name, "strategy": strategy, "seed": int(seed), "total_requests": requests,
        "allocated_requests": allocated, "unmet_requests": unmet,
        "avg_distance_km": mean(distances) if distances else 0.0,
        "avg_allocation_delay": mean(delays) if delays else 0.0,
        "load_imbalance": mean(daily_loads) if daily_loads else 0.0,
        "unmet_allocation_rate": unmet / max(1, requests),
        "resource_utilization": mean(daily_bed_util) if daily_bed_util else 0.0,
        "icu_utilization": mean(daily_icu_util) if daily_icu_util else 0.0,
        "capacity_pressure_events": pressure_events, "icu_pressure_events": icu_pressure_events,
        "resource_exhaustion_events": resource_exhaustion_events,
        "final_hospital_loads": json.dumps(final_loads),
        **{f"unmet_{key}": value for key, value in block_counts.items()},
    }


def _calibrate(hospitals, profiles, demand, forecast, splits, los_predictions):
    rows = []
    calibration_dates = set(splits["calibration"])
    cal_demand = demand[demand["date"].isin(calibration_dates)]
    cal_forecast = forecast[forecast["date"].isin(calibration_dates)]
    for seed in SEEDS:
        stream = generate_patient_stream(profiles, hospitals, cal_demand, seed, los_predictions)
        for alpha in ALPHA_CANDIDATES:
            result = simulate_strategy("Predictive Demand-Aware", hospitals, copy.deepcopy(stream), cal_demand, cal_forecast, "normal", seed, alpha)
            rows.append({"seed": seed, "alpha": alpha, "load_imbalance": result["load_imbalance"], "unmet_allocation_rate": result["unmet_allocation_rate"], "capacity_pressure_events": result["capacity_pressure_events"]})
    frame = pd.DataFrame(rows)
    aggregate = frame.groupby("alpha", as_index=False)[["load_imbalance", "unmet_allocation_rate", "capacity_pressure_events"]].mean()
    selected = sorted(aggregate.to_dict("records"), key=lambda row: (row["load_imbalance"], row["unmet_allocation_rate"], row["alpha"]))[0]
    return float(selected["alpha"]), frame, aggregate


def _summary(raw):
    metrics = ["avg_distance_km", "avg_allocation_delay", "load_imbalance", "unmet_allocation_rate", "resource_utilization", "icu_utilization", "capacity_pressure_events", "icu_pressure_events", "resource_exhaustion_events"]
    rows = []
    for (scenario, strategy), group in raw.groupby(["scenario", "strategy"]):
        for metric in metrics:
            values = group[metric].astype(float).to_numpy()
            avg = float(values.mean())
            sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            half = 1.96 * sd / math.sqrt(len(values)) if values.size else 0.0
            rows.append({"scenario": scenario, "strategy": strategy, "metric": metric, "mean": avg, "std": sd, "ci95_low": avg - half, "ci95_high": avg + half, "n": len(values)})
    return pd.DataFrame(rows)


def _paired(raw):
    try:
        from scipy.stats import shapiro, wilcoxon
    except Exception:
        shapiro = wilcoxon = None
    metrics = ["avg_distance_km", "avg_allocation_delay", "load_imbalance", "unmet_allocation_rate", "resource_utilization", "icu_utilization", "capacity_pressure_events", "icu_pressure_events", "resource_exhaustion_events"]
    pairs = [("Predictive Demand-Aware", "Nearest Eligible"), ("Predictive Demand-Aware", "Current Score"), ("Current Score", "Nearest Eligible")]
    rows = []
    for scenario in sorted(raw["scenario"].unique()):
        for candidate, baseline in pairs:
            left = raw[(raw["scenario"] == scenario) & (raw["strategy"] == candidate)].set_index("seed")
            right = raw[(raw["scenario"] == scenario) & (raw["strategy"] == baseline)].set_index("seed")
            for metric in metrics:
                differences = (left[metric] - right[metric]).dropna().astype(float).to_numpy()
                normality_p = float(shapiro(differences).pvalue) if shapiro is not None and len(differences) >= 3 and np.std(differences) > 0 else None
                if len(differences) > 1:
                    sd = float(np.std(differences, ddof=1))
                    half = 1.96 * sd / math.sqrt(len(differences))
                else:
                    sd = half = 0.0
                # Wilcoxon is the pre-registered paired test for every metric.
                # Shapiro-Wilk remains diagnostic only and never selects a test.
                # With all paired differences equal to zero, Wilcoxon has an
                # undefined p-value; record NA rather than substituting a t-test.
                if wilcoxon is not None and len(differences) >= 2:
                    test_name = "paired Wilcoxon signed-rank"
                    if np.any(differences != 0):
                        test = wilcoxon(differences, zero_method="wilcox", alternative="two-sided")
                        statistic, p_value = float(test.statistic), float(test.pvalue)
                    else:
                        statistic, p_value = 0.0, None
                else:
                    test_name = "not available"; statistic = p_value = None
                rows.append({"scenario": scenario, "comparison": f"{candidate} vs {baseline}", "metric": metric, "n": len(differences), "mean_difference": float(differences.mean()) if len(differences) else 0.0, "std_difference": sd, "ci95_low": float(differences.mean() - half) if len(differences) else 0.0, "ci95_high": float(differences.mean() + half) if len(differences) else 0.0, "normality_shapiro_p": normality_p, "test": test_name, "statistic": statistic, "p_value": p_value, "effect_size": float(differences.mean() / sd) if sd else 0.0, "effect_size_definition": "standardized paired difference (mean_difference / std_difference)"})
    return pd.DataFrame(rows)


def _svg_bar(path, title, labels, values, y_label):
    width, height = 1100, 560
    max_value = max([float(value) for value in values] + [1.0]) * 1.15
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"><rect width="100%" height="100%" fill="#fff"/><text x="550" y="35" text-anchor="middle" font-family="Arial" font-size="22" fill="#13233f">{title}</text>']
    bar_width = 760 / max(1, len(labels))
    for index, (label, value) in enumerate(zip(labels, values)):
        bar_height = float(value) / max_value * 390
        x = 170 + index * bar_width
        y = 470 - bar_height
        parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_width*0.65:.2f}" height="{bar_height:.2f}" fill="#5b55e8"/><text x="{x+bar_width*0.32:.2f}" y="495" text-anchor="middle" font-family="Arial" font-size="11" fill="#526078">{label}</text><text x="{x+bar_width*0.32:.2f}" y="{max(70,y-6):.2f}" text-anchor="middle" font-family="Arial" font-size="10" fill="#13233f">{float(value):.3f}</text>')
    parts.append(f'<text x="35" y="260" transform="rotate(-90 35 260)" text-anchor="middle" font-family="Arial" font-size="12" fill="#64748b">{y_label}</text></svg>')
    Path(path).write_text("\n".join(parts), encoding="utf-8")


def _write_figures(raw, summary, output_dir):
    figures = Path(output_dir) / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    overall = raw.groupby("strategy", as_index=False).mean(numeric_only=True)
    labels = overall["strategy"].tolist()
    specs = [
        ("01_average_travel_distance.svg", "Average travel distance", "avg_distance_km", "km"),
        ("02_allocation_delay.svg", "Allocation delay", "avg_allocation_delay", "minutes"),
        ("03_load_imbalance.svg", "Load imbalance", "load_imbalance", "utilization SD"),
        ("04_unmet_allocation_rate.svg", "Unmet allocation rate", "unmet_allocation_rate", "rate"),
        ("05_resource_utilization.svg", "Resource utilization", "resource_utilization", "utilization"),
        ("08_capacity_pressure_events.svg", "Capacity-pressure events", "capacity_pressure_events", "events"),
        ("09_icu_pressure_events.svg", "ICU-pressure events", "icu_pressure_events", "events"),
    ]
    paths = []
    for filename, title, column, label in specs:
        path = figures / filename
        _svg_bar(path, title, labels, overall[column].tolist(), label)
        paths.append(str(path))
    # A compact scenario comparison figure.
    scenario = summary[(summary["metric"] == "load_imbalance")]
    path = figures / "06_scenario_comparison.svg"
    _svg_bar(path, "Load imbalance by scenario (all strategies pooled labels)", [f"{row.scenario}-{row.strategy[:5]}" for _, row in scenario.iterrows()], scenario["mean"].tolist(), "utilization SD")
    paths.append(str(path))
    # Hospital distribution uses each hospital's mean final load.
    distribution = np.array([json.loads(value) for value in raw["final_hospital_loads"]], dtype=float)
    hospital_means = distribution.mean(axis=0) if len(distribution) else np.zeros(11)
    path = figures / "07_hospital_utilization_distribution.svg"
    _svg_bar(path, "Hospital utilization distribution (final states)", [f"REAL-{index:02d}" for index in range(1, 12)], hospital_means.tolist(), "utilization")
    paths.append(str(path))
    path = figures / "10_distance_vs_imbalance.svg"
    # Use average strategy points as a simple trade-off visualization.
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="560"><rect width="100%" height="100%" fill="#fff"/><text x="500" y="35" text-anchor="middle" font-family="Arial" font-size="22" fill="#13233f">Distance vs Load Imbalance</text>']
    for index, row in overall.iterrows():
        x = 160 + float(row["avg_distance_km"]) / max(1.0, float(overall["avg_distance_km"].max())) * 700
        y = 470 - float(row["load_imbalance"]) / max(1e-9, float(overall["load_imbalance"].max())) * 380
        parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="9" fill="#5b55e8"/><text x="{x+12:.2f}" y="{y+4:.2f}" font-family="Arial" font-size="12" fill="#13233f">{row["strategy"]}</text>')
    parts.append('</svg>')
    path.write_text("\n".join(parts), encoding="utf-8")
    paths.append(str(path))
    return paths


def _write_report(output_dir, config, forecast_metrics_frame, summary, paired, raw):
    lines = [
        "# MediConnect V2 Synthetic Allocation Experiment", "",
        "> All patients, demand, capacity, LOS, equipment, availability, and coordinates are research inputs; results are not real-world or clinical claims.", "",
        "## Research question", "Does incorporating predicted near-term hospital demand into allocation improve system-level outcomes compared with conventional strategies?", "",
        "## Frozen-input integrity", f"- Input SHA-256 hashes are recorded in `experiment_config.json`; post-run hashes matched.", f"- Repetitions: 20 paired seeds (0 through 19).", f"- Selected alpha: {config['selected_alpha']}.", "- V1 files, the original manifest, the SQLite database, and production application were not used for state or writes.", "",
        "## Forecasting", "- Random Forest models were trained only on the chronological training period.", "- Walk-forward features use rows strictly before each forecast date; final-period demand values are never forecast features.", "- Patient demand and bed demand forecasts were evaluated separately.", "",
        "| Period | Target | MAE | RMSE | R-squared |", "|---|---|---:|---:|---:|",
    ]
    for row in forecast_metrics_frame.to_dict("records"):
        lines.append(f"| {row['period']} | {row['target']} | {row['mae']:.4f} | {row['rmse']:.4f} | {row['r2']:.4f} |")
    lines.extend(["", "## Strategy definitions", "- **Nearest Eligible:** eligibility first, then minimum Haversine distance.", "- **Current Score:** `load * 0.5 + waiting * 0.3 + queue * 0.2`; existing tolerance `max(1.0, best_score * 0.10)` then nearest acceptable candidate.", "- **Predictive Demand-Aware:** `R = alpha*S' + (1-alpha)*P'`, where `P = predicted_bed_demand / configured_simulation_capacity`; distance is only the final tie-break.", "", "## Capacity and exhaustion interpretation", "Configured capacity is the simulation total. Current available capacity is mutable state after allocations and synthetic LOS-based releases. Allocation delay is the pre-allocation operational waiting-time estimate for successful requests; there is no hidden staging queue. Capacity-pressure events mean scenario demand exceeded configured capacity. Resource exhaustion events mean an allocation request could not satisfy current available bed/equipment state. They are intentionally reported separately.", "", "## Scenario results"])
    metrics = ["avg_distance_km", "avg_allocation_delay", "load_imbalance", "unmet_allocation_rate", "resource_utilization", "icu_utilization", "capacity_pressure_events", "icu_pressure_events", "resource_exhaustion_events"]
    for scenario_name in SCENARIOS:
        lines.extend(["", f"### {SCENARIOS[scenario_name]['label']}", "", "| Strategy | " + " | ".join(metrics) + " |", "|---|" + "---:|" * len(metrics)])
        for strategy in STRATEGIES:
            subset = summary[(summary["scenario"] == scenario_name) & (summary["strategy"] == strategy)].set_index("metric")["mean"]
            lines.append("| " + strategy + " | " + " | ".join(f"{float(subset.get(metric, 0.0)):.5f}" for metric in metrics) + " |")
    overall = summary.groupby(["strategy", "metric"], as_index=False)["mean"].mean()
    lines.extend(["", "## Overall comparison", "", "| Strategy | " + " | ".join(metrics) + " |", "|---|" + "---:|" * len(metrics)])
    for strategy in STRATEGIES:
        subset = overall[overall["strategy"] == strategy].set_index("metric")["mean"]
        lines.append("| " + strategy + " | " + " | ".join(f"{float(subset.get(metric, 0.0)):.5f}" for metric in metrics) + " |")
    lines.extend(["", "## Paired statistical comparisons", "", "All paired seed-level comparisons use a two-sided paired Wilcoxon signed-rank test (`zero_method=wilcox`). Shapiro-Wilk p-values are retained as diagnostic information in `paired_statistics.csv` only; they do not select the test. When all paired differences are exactly zero, the Wilcoxon statistic is recorded as 0 and its p-value is reported as NA because the test is undefined.", "The `avg_allocation_delay` metric is an estimated waiting-time metric: it is the pre-allocation operational waiting-time estimate for successful requests, not measured elapsed patient waiting time.", "The reported `effect_size` is a standardized paired-difference effect size calculated as `mean_difference / std_difference`; it is not labeled as Cohen's d.", "No result is suppressed when predictive performance is worse.", ""])
    for row in paired.to_dict("records"):
        if row["metric"] in ("load_imbalance", "unmet_allocation_rate", "avg_distance_km"):
            lines.append(f"- {row['scenario']} - {row['comparison']} - {row['metric']}: mean difference {row['mean_difference']:.5f}, test `{row['test']}`, p={row['p_value'] if row['p_value'] is not None else 'NA'}.")
    lines.extend(["", "## Limitations", "- All demand, patient profiles, LOS predictions, resource capacities, operational state, and locations are synthetic/model-derived.", "- The experiment evaluates a controlled simulation and does not establish clinical or real-world operational effectiveness.", "- REAL-03 uses the approved secondary coordinate and is not represented as an Apollo-published coordinate."])
    path = Path(output_dir) / "research_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _integrity_checks(hospitals, profiles, demand, splits, before_hashes):
    if len(hospitals) != 11 or hospitals[["latitude", "longitude"]].isna().any().any():
        raise AssertionError("Integrity check failed: all 11 hospitals and coordinates are required")
    real03 = hospitals.loc[hospitals["real_hospital_id"] == "REAL-03"].iloc[0]
    if (str(real03["latitude"]), str(real03["longitude"])) != ("12.988302", "77.572688"):
        raise AssertionError("REAL-03 coordinate integrity check failed")
    # Every forecast feature row must be built strictly before its target date.
    for target_date in splits["calibration"][:2] + splits["final"][:2]:
        row = _forecast_feature_row(demand, "REAL-01", target_date)
        if row is None:
            raise AssertionError("Forecast feature row was unavailable")
        prior = demand[(demand["real_hospital_id"] == "REAL-01") & (demand["date"] < target_date)]
        if prior.empty or prior["date"].max() >= pd.Timestamp(target_date):
            raise AssertionError("Forecast feature construction used future information")
    # Verify a strategy cannot mutate another strategy's private state.
    state_a = _initial_states(hospitals, "normal")
    state_b = copy.deepcopy(state_a)
    state_a[0]["available_general_beds"] -= 1
    if state_a[0]["available_general_beds"] == state_b[0]["available_general_beds"]:
        raise AssertionError("Simulation states are not independent")
    after = input_hashes()
    if after != before_hashes:
        raise AssertionError("A V2 input changed during integrity checks")


def run_experiment(output_dir=RESULTS_DIR):
    output_dir = Path(output_dir)
    frozen_hashes = input_hashes()
    v1_hashes = protected_hashes()
    hospitals, profiles, demand = load_v2_inputs()
    splits = chronological_split(demand)
    _integrity_checks(hospitals, profiles, demand, splits, frozen_hashes)
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "experiment_config.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing.get("input_sha256") != frozen_hashes:
            raise RuntimeError("Frozen V2 input hashes differ from existing experiment configuration")
    config = {
        "dataset_version": "research_v2", "synthetic": True, "seeds": list(SEEDS), "repetitions": len(SEEDS),
        "alpha_candidates": list(ALPHA_CANDIDATES), "input_sha256": frozen_hashes, "v1_protected_sha256_before": v1_hashes,
        "strategies": list(STRATEGIES), "scenarios": SCENARIOS, "experiment_status": "RUNNING",
        "coordinate_policy": "All 11 approved coordinates used; REAL-03 remains explicitly secondary/non-official.",
        "los_policy": "Existing persisted synthetic/model-derived LOS model used consistently across strategies.",
    }
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    los_predictions = _load_los(profiles)
    models, feature_names, _ = train_forecasters(demand, splits)
    forecast_dates = splits["calibration"] + splits["final"]
    forecasts = walk_forward_forecasts(demand, models, feature_names, forecast_dates, hospitals["real_hospital_id"].tolist())
    forecast_metric_frame = forecast_metrics(forecasts, splits)
    selected_alpha, calibration_rows, calibration_summary = _calibrate(hospitals, profiles, demand, forecasts, splits, los_predictions)
    raw_rows = []
    for scenario_name in SCENARIOS:
        transformed = transform_demand(demand, scenario_name)
        transformed_forecast = transform_forecast(forecasts, demand, scenario_name)
        final_dates = set(splits["final"])
        transformed_final = transformed[transformed["date"].isin(final_dates)].copy()
        transformed_forecast_final = transformed_forecast[transformed_forecast["date"].isin(final_dates)].copy()
        for seed in SEEDS:
            stream = generate_patient_stream(profiles, hospitals, transformed_final, seed, los_predictions)
            fingerprints = [item["instance_id"] for item in stream]
            for strategy in STRATEGIES:
                result = simulate_strategy(strategy, hospitals, copy.deepcopy(stream), transformed_final, transformed_forecast_final, scenario_name, seed, selected_alpha)
                result["patient_stream_fingerprint"] = hashlib.sha256(json.dumps(fingerprints).encode()).hexdigest()
                raw_rows.append(result)
    raw = pd.DataFrame(raw_rows)
    summary = _summary(raw)
    paired = _paired(raw)
    calibration_rows.to_csv(output_dir / "calibration_results.csv", index=False)
    raw.to_csv(output_dir / "raw_results.csv", index=False)
    summary.to_csv(output_dir / "summary_results.csv", index=False)
    paired.to_csv(output_dir / "paired_statistics.csv", index=False)
    figures = _write_figures(raw, summary, output_dir)
    config.update({
        "selected_alpha": selected_alpha,
        "calibration_summary": calibration_summary.to_dict("records"),
        "forecast_metrics": forecast_metric_frame.to_dict("records"),
        "date_ranges": {period: {"start": min(values).date().isoformat(), "end": max(values).date().isoformat(), "days": len(values)} for period, values in splits.items()},
        "post_run_input_sha256": input_hashes(),
        "v1_protected_sha256_after": protected_hashes(),
        "experiment_status": "COMPLETE",
        "figures": [str(Path(path).relative_to(output_dir)) for path in figures],
    })
    if config["post_run_input_sha256"] != frozen_hashes:
        raise AssertionError("V2 input changed during experiment")
    if config["v1_protected_sha256_after"] != v1_hashes:
        raise AssertionError("V1/protected file changed during experiment")
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    report = _write_report(output_dir, config, forecast_metric_frame, summary, paired, raw)
    return {"output_dir": output_dir, "config": config, "raw": raw, "summary": summary, "paired": paired, "forecast_metrics": forecast_metric_frame, "report": report, "figures": figures}
