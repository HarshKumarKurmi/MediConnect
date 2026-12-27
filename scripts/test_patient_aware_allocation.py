"""Focused tests for Sprint 2.6C patient-aware proximity allocation."""

from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.app import app
from utils.allocation import assign_hospital, calculate_score, evaluate_hospitals


PATIENT = {
    "required_department": "General Medicine",
    "required_care_level": "General",
    "requires_ventilator": 0,
    "requires_oxygen": 0,
}


def row(hospital_id, name, score, latitude=0, longitude=0, **overrides):
    item = {
        "hospital_id": hospital_id,
        "hospital_name": name,
        "latitude": latitude,
        "longitude": longitude,
        "departments_available": "General Medicine",
        "available_general_beds": 1,
        "available_icu_beds": 1,
        "available_emergency_beds": 1,
        "ventilators_available": 1,
        "oxygen_units": 1,
        "hospital_load": score,
        "avg_waiting_time_minutes": 0,
        "patient_queue_length": 0,
    }
    item.update(overrides)
    return item


# A materially worse score can win when it is nearby and remains within the
# approved tolerance of max(1, best_score * 10%).
within_range = pd.DataFrame([
    row(1, "Operational Winner", 5.0, 0, 10),
    row(2, "Nearby", 5.8, 0, 1),
])
evaluation = evaluate_hospitals(PATIENT, within_range, 0, 0)
assert evaluation["selected_hospital_name"] == "Nearby"
assert evaluation["raw_score_winner_hospital_name"] == "Operational Winner"
assert evaluation["proximity_influenced_selection"] is True
assert evaluation["selected_is_raw_score_winner"] is False
assert evaluation["operational_tolerance"] == 1.0
assert evaluation["selected_score"] == calculate_score(within_range.iloc[1])
assert evaluation["selected_hospital_load"] == within_range.iloc[1]["hospital_load"]
assert evaluation["selected_avg_waiting_time_minutes"] == within_range.iloc[1]["avg_waiting_time_minutes"]
assert evaluation["selected_patient_queue_length"] == within_range.iloc[1]["patient_queue_length"]

# A candidate outside the tolerance cannot displace the operational winner.
outside_range = pd.DataFrame([
    row(1, "Operational Winner", 5.0, 0, 10),
    row(2, "Too Far From Score", 8.0, 0, 1),
])
evaluation = evaluate_hospitals(PATIENT, outside_range, 0, 0)
assert evaluation["selected_hospital_name"] == "Operational Winner"
assert evaluation["proximity_influenced_selection"] is False
assert evaluation["selected_is_raw_score_winner"] is True
assert evaluation["eligible_hospitals"][1]["operationally_acceptable"] is False

# No patient location preserves score-only behavior and does not apply a
# proximity tolerance.
no_location = evaluate_hospitals(PATIENT, within_range)
assert no_location["selected_hospital_name"] == "Operational Winner"
assert no_location["operational_tolerance"] is None
assert no_location["proximity_influenced_selection"] is False
assert assign_hospital(PATIENT, within_range) == "Operational Winner"

# Missing hospital coordinates do not make a hospital ineligible. If no
# acceptable candidate has a usable coordinate, selection falls back to score.
missing_coordinates = pd.DataFrame([
    row(1, "Score Winner", 5.0, None, None),
    row(2, "Nearby But Invalid", 5.2, None, None),
])
evaluation = evaluate_hospitals(PATIENT, missing_coordinates, 0, 0)
assert evaluation["selected_hospital_name"] == "Score Winner"
assert all(item["distance_km"] is None for item in evaluation["eligible_hospitals"])
assert evaluation["proximity_influenced_selection"] is False

# Eligibility remains exactly department/care-bed/equipment based, and
# ineligible hospitals are absent from the comparison.
critical = {**PATIENT, "required_care_level": "ICU", "requires_ventilator": 1, "requires_oxygen": 1}
eligible = row(1, "Eligible", 1, available_icu_beds=1)
ineligible = row(2, "No ICU Or Equipment", 0, available_icu_beds=0, ventilators_available=0, oxygen_units=0)
evaluation = evaluate_hospitals(critical, pd.DataFrame([eligible, ineligible]))
assert evaluation["selected_hospital_name"] == "Eligible"
assert [item["hospital_name"] for item in evaluation["comparison"]] == ["Eligible"]
assert [check["label"] for check in evaluation["selected_eligibility_checks"]] == [
    "Required department available", "ICU bed available", "Ventilator available", "Oxygen available"
]

no_match = evaluate_hospitals({**PATIENT, "required_department": "Unavailable"}, pd.DataFrame([eligible]))
assert no_match["selected_hospital_name"] == "No Hospital Available (no beds/equipment match)"
assert no_match["selected_score"] is None

# Same score and same distance retain dataframe order.
tied = pd.DataFrame([row(1, "First", 2, 0, 1), row(2, "Second", 2, 0, -1)])
evaluation = evaluate_hospitals(PATIENT, tied, 0, 0)
assert evaluation["selected_hospital_name"] == "First"
assert evaluation["distance_tiebreak_used"] is False

# The result page consumes explanation metadata without exposing another
# patient's data, and remains compatible with the existing result context.
context = {
    "hospital": "Nearby", "patient_id": 1, "los": 2.0, "priority": "Low",
    "department": "General Medicine", "severity": 1, "care_level": "General",
    "symptoms": ["private test symptom"], "ventilator": 0, "oxygen": 0,
    "hospital_details": None, "reservation_success": True,
    "allocation_explanation": evaluate_hospitals(PATIENT, within_range, 0, 0),
}
with app.test_request_context("/predict"):
    html = app.jinja_env.get_template("result.html").render(**context)
assert "Why this hospital?" in html
assert "product/design heuristic" in html.lower()
assert "Operational Winner" in html
assert "other patient" not in html.lower()

print("Patient-aware allocation tests passed.")
