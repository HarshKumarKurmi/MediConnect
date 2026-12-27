"""Focused verification for Sprint 4.0 synthetic demand analytics."""

from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile

import joblib
import numpy as np
import pandas as pd
from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.app import app
from models.train_demand_model import build_training_frame, prepare_features, train_models
from scripts.generate_demand_data import generate_demand_history
from utils.demand_prediction import (
    forecast_next_7_days,
    planning_suggestion,
    predict_bed_demand,
    predict_patient_demand,
    projected_gap,
)
import utils.database as database


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


demand_path = PROJECT_ROOT / "data" / "demand_history.csv"
assert demand_path.is_file()
before_hospitals = digest(PROJECT_ROOT / "data" / "hospitals.csv")
before_patients = digest(PROJECT_ROOT / "data" / "patients.csv")
before_database = digest(PROJECT_ROOT / "data" / "mediconnect.db")
history = pd.read_csv(demand_path, parse_dates=["date"])
assert len(history) == 1800
assert set([
    "date", "hospital_id", "day_of_week", "patient_demand",
    "general_bed_demand", "icu_bed_demand", "emergency_bed_demand",
    "bed_demand", "average_severity",
]) <= set(history.columns)
assert history["patient_demand"].ge(1).all()
assert history["bed_demand"].ge(0).all()
assert history[[
    "general_bed_demand", "icu_bed_demand", "emergency_bed_demand"
]].ge(0).all().all()
assert (history["bed_demand"] == history[[
    "general_bed_demand", "icu_bed_demand", "emergency_bed_demand"
]].sum(axis=1)).all()
assert (history["patient_demand"] != history["bed_demand"]).mean() >= 0.50
assert (history["bed_demand"] > history["patient_demand"]).any()
assert history["patient_demand"].corr(history["bed_demand"]) < 0.99

with tempfile.TemporaryDirectory() as directory:
    first = Path(directory) / "first.csv"
    second = Path(directory) / "second.csv"
    generate_demand_history(first)
    generate_demand_history(second)
    assert digest(first) == digest(second)

frame = build_training_frame(history)
assert frame["date"].max() > frame["date"].min()
cutoff = history["date"].max() - pd.Timedelta(days=36)
assert frame[frame["date"] < cutoff]["date"].max() < frame[frame["date"] >= cutoff]["date"].min()
features = prepare_features(frame.head(3))
assert all(not str(column).startswith("target_") for column in features.columns)
assert "patient_demand" not in features.columns
assert "bed_demand" not in features.columns
assert not frame["target_patient_demand"].equals(frame["target_bed_demand"])
train_frame = frame[frame["date"] < cutoff]
test_frame = frame[frame["date"] >= cutoff]

metrics = train_models(demand_path)
assert set(metrics["models"]) == {"patient_demand", "bed_demand"}
assert all(metric in metrics["models"]["patient_demand"] for metric in ("mae", "rmse", "r2"))
assert (PROJECT_ROOT / "models" / "demand_model.pkl").is_file()
assert (PROJECT_ROOT / "models" / "bed_demand_model.pkl").is_file()

forecast = forecast_next_7_days(demand_path)
assert len(forecast) == 70
assert forecast["date"].nunique() == 7
assert forecast["hospital_id"].nunique() == 10
assert (forecast[["patient_demand", "bed_demand"]] >= 0).all().all()
assert (forecast["bed_demand"] == forecast[[
    "general_bed_demand", "icu_bed_demand", "emergency_bed_demand"
]].sum(axis=1).round(2)).all()
assert isinstance(predict_patient_demand(forecast.iloc[[0]].assign(
    patient_demand_lag_1=1, bed_demand_lag_1=1,
    general_bed_demand_lag_1=1, icu_bed_demand_lag_1=1,
    emergency_bed_demand_lag_1=1, average_severity_lag_1=5,
    patient_demand_rolling_7=1, bed_demand_rolling_7=1,
    general_bed_demand_rolling_7=1, icu_bed_demand_rolling_7=1,
    emergency_bed_demand_rolling_7=1, average_severity_rolling_7=5,
)), float)
assert isinstance(predict_bed_demand(forecast.iloc[[0]].assign(
    patient_demand_lag_1=1, bed_demand_lag_1=1,
    general_bed_demand_lag_1=1, icu_bed_demand_lag_1=1,
    emergency_bed_demand_lag_1=1, average_severity_lag_1=5,
    patient_demand_rolling_7=1, bed_demand_rolling_7=1,
    general_bed_demand_rolling_7=1, icu_bed_demand_rolling_7=1,
    emergency_bed_demand_rolling_7=1, average_severity_rolling_7=5,
)), float)

assert projected_gap(14, 12) == 2
assert "shortfall" in planning_suggestion(14, 12)
assert "within current configured capacity" in planning_suggestion(8, 12)
assert "upward trend" in planning_suggestion(10, 12, recent_demand=8)

session = database.SessionLocal()
before_counts = {
    "hospitals": session.execute(text("SELECT COUNT(*) FROM hospitals")).scalar_one(),
}
before_patient_count = session.query(database.Patient).count()
before_account_count = session.query(database.PatientAccount).count()
before_resources = [
    (resource.hospital_id, resource.available_general_beds,
     resource.available_icu_beds, resource.available_emergency_beds,
     resource.ventilators_available, resource.oxygen_units)
    for resource in session.query(database.HospitalResource).order_by(database.HospitalResource.hospital_id)
]
session.close()

client = app.test_client()
assert client.get("/analytics").status_code == 302
with client.session_transaction() as flask_session:
    flask_session["hospital_id"] = 1
analytics = client.get("/analytics")
assert analytics.status_code == 200
analytics_html = analytics.get_data(as_text=True)
assert "synthetic development estimates" in analytics_html
assert "Historical vs predicted patient arrivals" in analytics_html
assert "Historical vs predicted required / occupied beds" in analytics_html
assert "Predicted patient arrivals" in analytics_html
assert "Projected required / occupied beds" in analytics_html
assert "Historical bed demand by category" in analytics_html
assert "Projected required beds vs configured capacity" in analytics_html
assert "Total hospitals" not in analytics_html
assert "Highest-demand hospital" not in analytics_html
assert "Demand comparison by hospital" not in analytics_html

patient_model = joblib.load(PROJECT_ROOT / "models" / "demand_model.pkl")
bed_model = joblib.load(PROJECT_ROOT / "models" / "bed_demand_model.pkl")
assert list(patient_model.feature_names_in_) == list(bed_model.feature_names_in_)
test_features = prepare_features(test_frame, list(patient_model.feature_names_in_))
patient_predictions = patient_model.predict(test_features)
bed_predictions = bed_model.predict(test_features)
assert not np.array_equal(patient_predictions, bed_predictions)
assert np.corrcoef(patient_predictions, bed_predictions)[0, 1] < 0.99

metrics_path = PROJECT_ROOT / "models" / "demand_metrics.json"
metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
assert metrics["dataset"]["train_dates_through"] == train_frame["date"].max().date().isoformat()
assert metrics["dataset"]["test_dates_from"] == test_frame["date"].min().date().isoformat()
assert metrics["models"]["patient_demand"]["features"] == metrics["models"]["bed_demand"]["features"]

session = database.SessionLocal()
assert session.execute(text("SELECT COUNT(*) FROM hospitals")).scalar_one() == before_counts["hospitals"]
assert session.query(database.Patient).count() == before_patient_count
assert session.query(database.PatientAccount).count() == before_account_count
after_resources = [
    (resource.hospital_id, resource.available_general_beds,
     resource.available_icu_beds, resource.available_emergency_beds,
     resource.ventilators_available, resource.oxygen_units)
    for resource in session.query(database.HospitalResource).order_by(database.HospitalResource.hospital_id)
]
session.close()
assert after_resources == before_resources
assert digest(PROJECT_ROOT / "data" / "hospitals.csv") == before_hospitals
assert digest(PROJECT_ROOT / "data" / "patients.csv") == before_patients
assert digest(PROJECT_ROOT / "data" / "mediconnect.db") == before_database

print("Demand prediction tests passed.")
