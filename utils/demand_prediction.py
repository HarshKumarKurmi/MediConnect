"""Reusable helpers for synthetic hospital demand forecasts."""

from pathlib import Path

import joblib
import pandas as pd

from models.train_demand_model import prepare_features


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "demand_history.csv"
PATIENT_MODEL_PATH = PROJECT_ROOT / "models" / "demand_model.pkl"
BED_MODEL_PATH = PROJECT_ROOT / "models" / "bed_demand_model.pkl"


def projected_gap(predicted_demand, configured_capacity):
    """Return model-estimated demand minus configured capacity."""
    return float(predicted_demand) - float(configured_capacity)


def planning_suggestion(predicted_demand, configured_capacity, recent_demand=None):
    """Return a plain-language, advisory planning suggestion."""
    gap = projected_gap(predicted_demand, configured_capacity)
    if gap > 0:
        beds = max(1, round(gap))
        return f"Potential bed-capacity shortfall of approximately {beds} beds. Consider adding capacity or preparing overflow arrangements."
    if recent_demand is not None and predicted_demand > recent_demand:
        return "Demand is showing an upward trend. Consider reviewing staffing and equipment readiness."
    return "Predicted demand remains within current configured capacity."


def _load_model(path):
    try:
        return joblib.load(path)
    except Exception as error:
        raise RuntimeError(f"Unable to load demand model at {path}: {error}") from error


def _predict(model_path, features):
    model = _load_model(model_path)
    frame = features if isinstance(features, pd.DataFrame) else pd.DataFrame([features])
    try:
        encoded = prepare_features(frame, list(model.feature_names_in_))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Demand prediction features are invalid: {error}") from error
    prediction = float(model.predict(encoded)[0])
    return max(0.0, prediction)


def predict_patient_demand(features):
    """Predict non-negative next-period patient arrivals for one feature row."""
    return _predict(PATIENT_MODEL_PATH, features)


def predict_bed_demand(features):
    """Predict non-negative next-period total bed demand for one feature row."""
    return _predict(BED_MODEL_PATH, features)


def _feature_row(history, hospital_id, target_date):
    hospital_history = history[history["hospital_id"] == hospital_id].sort_values("date")
    latest = hospital_history.iloc[-1]
    recent = hospital_history.tail(7)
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


def forecast_next_7_days(history_path=DATA_PATH, horizon=7):
    """Return a recursive seven-day forecast for every hospital in history."""
    if horizon <= 0:
        raise ValueError("Forecast horizon must be positive.")
    history = pd.read_csv(history_path)
    history["date"] = pd.to_datetime(history["date"])
    working = history.copy()
    start = history["date"].max() + pd.Timedelta(days=1)
    rows = []

    for offset in range(horizon):
        forecast_date = start + pd.Timedelta(days=offset)
        for hospital_id in sorted(history["hospital_id"].unique()):
            features = _feature_row(working, hospital_id, forecast_date)
            patient_demand = predict_patient_demand(features)
            bed_demand = predict_bed_demand(features)
            recent = working[working["hospital_id"] == hospital_id].tail(7)
            category_total = recent[[
                "general_bed_demand", "icu_bed_demand", "emergency_bed_demand"
            ]].sum(axis=1).mean()
            if category_total <= 0:
                category_total = 1.0
            category_scale = bed_demand / category_total
            forecast_bed_demand = round(max(0.0, bed_demand), 2)
            icu = min(
                forecast_bed_demand,
                round(max(0.0, float(recent["icu_bed_demand"].mean()) * category_scale), 2),
            )
            emergency = min(
                max(0.0, forecast_bed_demand - icu),
                round(max(0.0, float(recent["emergency_bed_demand"].mean()) * category_scale), 2),
            )
            # Keep category forecasts internally consistent with the total;
            # general demand absorbs rounding and remains non-negative.
            general = round(max(0.0, forecast_bed_demand - icu - emergency), 2)
            rows.append({
                "date": forecast_date.date().isoformat(),
                "hospital_id": int(hospital_id),
                "day_of_week": forecast_date.weekday(),
                "patient_demand": round(patient_demand, 2),
                "bed_demand": forecast_bed_demand,
                "general_bed_demand": general,
                "icu_bed_demand": icu,
                "emergency_bed_demand": emergency,
            })
            working = pd.concat([
                working,
                pd.DataFrame([{
                    "date": forecast_date,
                    "hospital_id": hospital_id,
                    "day_of_week": forecast_date.weekday(),
                    "patient_demand": patient_demand,
                    "bed_demand": bed_demand,
                    "general_bed_demand": general,
                    "icu_bed_demand": icu,
                    "emergency_bed_demand": emergency,
                    "average_severity": recent["average_severity"].mean(),
                }]),
            ], ignore_index=True)
    return pd.DataFrame(rows)
