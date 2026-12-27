"""Isolated tests for allocation explainability metadata."""

from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.app import app
from utils.allocation import (
    assign_hospital,
    calculate_score,
    evaluate_hospitals,
)


def hospital_row(
    hospital_id,
    name,
    *,
    department="Cardiology",
    care_level="ICU",
    icu=2,
    emergency=2,
    general=2,
    ventilators=2,
    oxygen=2,
    load=0.2,
    wait=4,
    queue=1,
):
    return {
        "hospital_id": hospital_id,
        "hospital_name": name,
        "departments_available": department,
        "available_general_beds": general,
        "available_icu_beds": icu,
        "available_emergency_beds": emergency,
        "ventilators_available": ventilators,
        "oxygen_units": oxygen,
        "hospital_load": load,
        "avg_waiting_time_minutes": wait,
        "patient_queue_length": queue,
    }


def patient_row(*, department="Cardiology", care_level="ICU", vent=1, oxygen=1):
    return pd.Series({
        "required_department": department,
        "required_care_level": care_level,
        "requires_ventilator": vent,
        "requires_oxygen": oxygen,
    })


def test_algorithm_and_metadata():
    patient = patient_row()
    hospitals = pd.DataFrame([
        hospital_row(1, "Alpha", load=0.4, wait=5, queue=2),
        hospital_row(2, "Beta", load=0.1, wait=2, queue=0),
        hospital_row(3, "No Department", department="Neurology"),
        hospital_row(4, "No ICU", icu=0),
        hospital_row(5, "No Ventilator", ventilators=0),
        hospital_row(6, "No Oxygen", oxygen=0),
    ])

    evaluation = evaluate_hospitals(patient, hospitals)
    assert evaluation["selected_hospital_id"] == 2
    assert evaluation["selected_hospital_name"] == "Beta"
    assert assign_hospital(patient, hospitals) == "Beta"
    assert len(evaluation["eligible_hospitals"]) == 2
    assert {item["hospital_name"] for item in evaluation["eligible_hospitals"]} == {"Alpha", "Beta"}

    selected_row = hospitals[hospitals["hospital_id"] == 2].iloc[0]
    assert evaluation["selected_score"] == calculate_score(selected_row)
    assert evaluation["selected_hospital_load"] == selected_row["hospital_load"]
    assert evaluation["selected_avg_waiting_time_minutes"] == selected_row["avg_waiting_time_minutes"]
    assert evaluation["selected_patient_queue_length"] == selected_row["patient_queue_length"]
    assert [check["label"] for check in evaluation["selected_eligibility_checks"]] == [
        "Required department available",
        "ICU bed available",
        "Ventilator available",
        "Oxygen available",
    ]


def test_care_level_and_equipment_conditions():
    for care_level, available_key, label in [
        ("ICU", "available_icu_beds", "ICU bed available"),
        ("Emergency", "available_emergency_beds", "Emergency bed available"),
        ("General", "available_general_beds", "General bed available"),
    ]:
        patient = patient_row(care_level=care_level, vent=0, oxygen=0)
        available = hospital_row(1, "Care Hospital", care_level=care_level)
        assert evaluate_hospitals(patient, pd.DataFrame([available]))["selected_hospital_name"] == "Care Hospital"
        available[available_key] = 0
        failed = evaluate_hospitals(patient, pd.DataFrame([available]))
        assert failed["selected_hospital_name"] == "No Hospital Available (no beds/equipment match)"
        assert label not in [check["label"] for check in failed["selected_eligibility_checks"]]

    base = hospital_row(1, "Equipment Hospital")
    no_vent = evaluate_hospitals(patient_row(vent=1, oxygen=0), pd.DataFrame([{**base, "ventilators_available": 0}]))
    assert no_vent["selected_hospital_name"] == "No Hospital Available (no beds/equipment match)"
    no_oxygen = evaluate_hospitals(patient_row(vent=0, oxygen=1), pd.DataFrame([{**base, "oxygen_units": 0}]))
    assert no_oxygen["selected_hospital_name"] == "No Hospital Available (no beds/equipment match)"

    checks_without_equipment = evaluate_hospitals(patient_row(vent=0, oxygen=0), pd.DataFrame([base]))["selected_eligibility_checks"]
    labels = [check["label"] for check in checks_without_equipment]
    assert "Ventilator available" not in labels
    assert "Oxygen available" not in labels


def test_ties_and_fallback():
    patient = patient_row(vent=0, oxygen=0)
    tied = pd.DataFrame([
        hospital_row(1, "First", ventilators=0, oxygen=0, load=0.2, wait=2, queue=0),
        hospital_row(2, "Second", ventilators=0, oxygen=0, load=0.2, wait=2, queue=0),
    ])
    result = evaluate_hospitals(patient, tied)
    assert result["selected_hospital_name"] == "First"
    assert [item["hospital_name"] for item in result["comparison"]] == ["First", "Second"]

    no_match = evaluate_hospitals(patient_row(department="Missing"), tied)
    assert no_match["selected_hospital_name"] == "No Hospital Available (no beds/equipment match)"
    assert assign_hospital(patient_row(department="Missing"), tied) == no_match["selected_hospital_name"]


def test_result_template_and_reservation_failure():
    patient = patient_row(vent=0, oxygen=0)
    hospitals = pd.DataFrame([hospital_row(1, "Visible Hospital", ventilators=0, oxygen=0)])
    explanation = evaluate_hospitals(patient, hospitals)
    result_context = {
        "hospital": "Visible Hospital",
        "patient_id": 1,
        "los": 2.0,
        "priority": "Low",
        "department": "Cardiology",
        "severity": 1,
        "care_level": "ICU",
        "symptoms": ["private test symptom"],
        "ventilator": 0,
        "oxygen": 0,
        "hospital_details": None,
        "reservation_success": True,
        "allocation_explanation": explanation,
    }
    with app.test_request_context("/predict"):
        html = app.jinja_env.get_template("result.html").render(**result_context)
    assert "Why this hospital?" in html
    assert "Allocation score" in html
    assert "Lower score is better." in html
    assert "private test symptom" in html  # patient summary is expected
    assert "Selected because it had the lowest allocation score" in html

    failed_context = {**result_context, "reservation_success": False, "allocation_explanation": None}
    with app.test_request_context("/predict"):
        failed_html = app.jinja_env.get_template("result.html").render(**failed_context)
    assert "No allocation was completed." in failed_html
    assert "Selected because it had the lowest allocation score" not in failed_html


test_algorithm_and_metadata()
test_care_level_and_equipment_conditions()
test_ties_and_fallback()
test_result_template_and_reservation_failure()
print("Allocation explainability tests passed.")
