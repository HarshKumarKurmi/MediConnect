"""Tests for distance-aware tie-breaking without changing allocation scoring."""

from pathlib import Path
import sys
from math import isclose

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.allocation import (
    SCORE_TIE_EPSILON,
    assign_hospital,
    calculate_score,
    evaluate_hospitals,
)
from utils.distance import calculate_distance_km


PATIENT = {
    "required_department": "General Medicine",
    "required_care_level": "General",
    "requires_ventilator": 0,
    "requires_oxygen": 0,
}


def hospital(name, score, latitude=0, longitude=0, *, department=True, **extra):
    row = {
        "hospital_id": len(name),
        "hospital_name": name,
        "latitude": latitude,
        "longitude": longitude,
        "available_general_beds": 5,
        "available_icu_beds": 2,
        "available_emergency_beds": 1,
        "ventilators_available": 2,
        "oxygen_units": 2,
        "hospital_load": score,
        "avg_waiting_time_minutes": 0,
        "patient_queue_length": 0,
        "departments_available": "General Medicine" if department else "Cardiology",
    }
    row.update(extra)
    return row


# Different scores: the lower-score hospital wins even when it is farther away.
farther_better = pd.DataFrame([
    hospital("Farther Better", 10, 0, 20),
    hospital("Near Worse", 13, 0, 2),
])
result = evaluate_hospitals(PATIENT, farther_better, 0, 0)
assert result["selected_hospital_name"] == "Farther Better"
assert result["distance_tiebreak_used"] is False
assert assign_hospital(PATIENT, farther_better) == "Farther Better"

# Equal scores: the nearest eligible hospital wins.
equal_scores = pd.DataFrame([
    hospital("Far", 10, 0, 20),
    hospital("Near", 10, 0, 2),
])
result = evaluate_hospitals(PATIENT, equal_scores, 0, 0)
assert result["selected_hospital_name"] == "Near"
assert result["distance_tiebreak_used"] is True
assert isclose(result["selected_distance_km"], 2 * 111.195, abs_tol=1)

# Equal score and equal distance: dataframe order remains authoritative.
same_distance = pd.DataFrame([
    hospital("First", 10, 0, 5),
    hospital("Second", 10, 0, -5),
])
result = evaluate_hospitals(PATIENT, same_distance, 0, 0)
assert result["selected_hospital_name"] == "First"
assert result["distance_tiebreak_used"] is False

# No location preserves the old score-only, dataframe-order behavior.
result = evaluate_hospitals(PATIENT, equal_scores)
assert result["selected_hospital_name"] == "Far"
assert result["patient_location_available"] is False
assert result["selected_distance_km"] is None
assert result["distance_tiebreak_used"] is False

# Missing/invalid hospital coordinates do not crash or become eligibility rules.
invalid_coordinates = pd.DataFrame([
    hospital("Invalid", 1, None, None),
    hospital("Valid", 1, 0, 1),
])
result = evaluate_hospitals(PATIENT, invalid_coordinates, 0, 0)
assert result["selected_hospital_name"] == "Valid"
assert result["eligible_hospitals"][0]["distance_km"] is None
assert len(result["eligible_hospitals"]) == 2

far_eligible = pd.DataFrame([
    hospital("Far Eligible", 1, 0, 100),
    hospital("Ineligible", 0.1, 0, 0, department=False),
])
result = evaluate_hospitals(PATIENT, far_eligible, 0, 0)
assert result["selected_hospital_name"] == "Far Eligible"
assert all(item["hospital_name"] != "Ineligible" for item in result["eligible_hospitals"])

# A tiny score difference remains within the operational tolerance, while a
# materially larger difference does not.
assert SCORE_TIE_EPSILON == 1e-9
within_tolerance = pd.DataFrame([
    hospital("Far", 10, 0, 20),
    hospital("Near", 10 + (SCORE_TIE_EPSILON / 2), 0, 2),
])
assert evaluate_hospitals(PATIENT, within_tolerance, 0, 0)["selected_hospital_name"] == "Near"
outside_tolerance = pd.DataFrame([
    hospital("Far", 10, 0, 20),
    hospital("Near", 13, 0, 2),
])
assert evaluate_hospitals(PATIENT, outside_tolerance, 0, 0)["selected_hospital_name"] == "Far"

# Explainability retains the pre-reservation score and distance snapshot.
snapshot_rows = pd.DataFrame([
    hospital("Snapshot Far", 10, 0, 20),
    hospital("Snapshot Near", 10, 0, 2),
])
snapshot = evaluate_hospitals(PATIENT, snapshot_rows, 0, 0)
selected_row = snapshot_rows.iloc[1]
assert snapshot["selected_score"] == calculate_score(selected_row)
assert snapshot["selected_distance_km"] == calculate_distance_km(0, 0, 0, 2)
assert snapshot["eligible_hospitals"][1]["score"] == calculate_score(selected_row)
assert "other" not in str(snapshot).lower()

print("Distance-aware allocation tests passed.")
