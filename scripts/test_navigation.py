"""Deterministic tests for Sprint 2.5D external navigation links."""

from pathlib import Path
import sys
import tempfile
from urllib.parse import parse_qs, urlparse

import pandas as pd
from sqlalchemy import create_engine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import utils.database as database
from app.app import app
from utils.allocation import evaluate_hospitals
from utils.navigation import MAPS_DIRECTIONS_BASE_URL, build_directions_url


def assert_invalid(*args, **kwargs):
    try:
        build_directions_url(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError("Expected invalid navigation coordinates to fail")


destination_only = build_directions_url(12.9716, 77.5946)
parsed_destination = urlparse(destination_only)
destination_query = parse_qs(parsed_destination.query)
assert destination_only.startswith(f"{MAPS_DIRECTIONS_BASE_URL}?")
assert destination_query == {
    "api": ["1"],
    "destination": ["12.9716,77.5946"],
}
assert "origin" not in destination_query

with_origin = build_directions_url(
    12.9716,
    77.5946,
    origin_latitude=12.9352,
    origin_longitude=77.6245,
)
origin_query = parse_qs(urlparse(with_origin).query)
assert origin_query["destination"] == ["12.9716,77.5946"]
assert origin_query["origin"] == ["12.9352,77.6245"]
assert "%2C" in with_origin

assert_invalid(None, 77.5946)
assert_invalid(12.9716, None)
assert_invalid(91, 77.5946)
assert_invalid(12.9716, 181)
assert_invalid(12.9716, 77.5946, origin_latitude=12.9)
assert_invalid(12.9716, 77.5946, origin_longitude=77.5)
assert_invalid(12.9716, 77.5946, origin_latitude=91, origin_longitude=77.5)


patient = pd.Series({
    "required_department": "General Medicine",
    "required_care_level": "General",
    "requires_ventilator": 0,
    "requires_oxygen": 0,
})
hospitals = pd.DataFrame([
    {
        "hospital_id": 1,
        "hospital_name": "First Hospital",
        "departments_available": "General Medicine",
        "available_general_beds": 4,
        "available_icu_beds": 0,
        "available_emergency_beds": 0,
        "ventilators_available": 0,
        "oxygen_units": 0,
        "hospital_load": 0.2,
        "avg_waiting_time_minutes": 10,
        "patient_queue_length": 2,
        "latitude": 12.9,
        "longitude": 77.5,
    },
    {
        "hospital_id": 2,
        "hospital_name": "Second Hospital",
        "departments_available": "General Medicine",
        "available_general_beds": 4,
        "available_icu_beds": 0,
        "available_emergency_beds": 0,
        "ventilators_available": 0,
        "oxygen_units": 0,
        "hospital_load": 0.8,
        "avg_waiting_time_minutes": 20,
        "patient_queue_length": 3,
        "latitude": 13.0,
        "longitude": 77.6,
    },
])
before = evaluate_hospitals(patient, hospitals)
after = evaluate_hospitals(patient, hospitals)
assert before["selected_hospital_name"] == after["selected_hospital_name"] == "First Hospital"
assert before["selected_score"] == after["selected_score"]
assert before["eligible_hospitals"] == after["eligible_hospitals"]
assert all(item["hospital_name"] in {"First Hospital", "Second Hospital"} for item in before["comparison"])


def render_result(directions_url):
    with app.test_request_context("/result"):
        from flask import render_template

        return render_template(
            "result.html",
            hospital="First Hospital",
            patient_id=1,
            los=2.0,
            priority="Low",
            department="General Medicine",
            severity=2,
            care_level="General",
            symptoms=["cough"],
            ventilator=False,
            oxygen=False,
            hospital_details=None,
            distance_km=None,
            location_provided=False,
            directions_url=directions_url,
            reservation_success=False,
            allocation_explanation=None,
        )


assert "Get Directions" in render_result(destination_only)
assert "https://www.google.com/maps/dir/" in render_result(destination_only)
assert "Directions are unavailable" in render_result(None)

# Coordinates belong to the request/navigation layer, not clinical records.
patient_columns = set(database.Patient.__table__.columns.keys())
assert "latitude" not in patient_columns
assert "longitude" not in patient_columns

# Exercise the real prediction route against an isolated database.  The
# production database is never rebound or written by this test process.
with tempfile.TemporaryDirectory() as temporary_directory:
    test_engine = create_engine(
        f"sqlite:///{Path(temporary_directory) / 'navigation.db'}",
        connect_args={"check_same_thread": False},
    )
    database.engine = test_engine
    database.SessionLocal.configure(bind=test_engine)
    database.Base.metadata.create_all(bind=test_engine)

    session = database.SessionLocal()
    hospital = database.Hospital(
        hospital_id=1,
        hospital_name="Navigation Test Hospital",
        latitude=12.9716,
        longitude=77.5946,
        total_beds=10,
    )
    hospital.resources = database.HospitalResource(
        available_general_beds=5,
        available_icu_beds=2,
        available_emergency_beds=1,
        total_general_beds=5,
        total_icu_beds=2,
        total_emergency_beds=1,
        ventilators_available=2,
        oxygen_units=2,
        total_ventilators=2,
        total_oxygen_units=2,
        operation_theatres=1,
    )
    hospital.departments.append(
        database.HospitalDepartment(department_name="General Medicine")
    )
    session.add(hospital)
    session.commit()
    session.close()

    client = app.test_client()
    assert client.post(
        "/register",
        data={
            "name": "Navigation Patient",
            "address": "Bengaluru",
            "email": "navigation@example.com",
            "password": "secret",
            "confirm_password": "secret",
        },
    ).status_code == 302

    route_result = client.post(
        "/predict",
        data={
            "name": "Navigation Patient",
            "address": "Bengaluru",
            "age": "30",
            "symptoms": "cough",
            "latitude": "12.9352",
            "longitude": "77.6245",
        },
    )
    assert route_result.status_code == 200
    route_html = route_result.get_data(as_text=True)
    assert "Navigation Test Hospital" in route_html
    assert "Get Directions" in route_html
    assert "Opens Google Maps" in route_html
    assert "origin=12.9352%2C77.6245" in route_html
    assert "destination=12.9716%2C77.5946" in route_html

    route_without_location = client.post(
        "/predict",
        data={
            "name": "Navigation Patient",
            "address": "Bengaluru",
            "age": "30",
            "symptoms": "cough",
        },
    )
    assert route_without_location.status_code == 200
    route_without_location_html = route_without_location.get_data(as_text=True)
    assert "Get Directions" in route_without_location_html
    assert "origin=" not in route_without_location_html

    test_engine.dispose()

print("Navigation URL and rendering tests passed.")
