"""Tests for transient patient location and local Haversine distances."""

from math import isclose
from pathlib import Path
import sys
import tempfile

from sqlalchemy import create_engine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.distance import calculate_distance_km
import utils.database as database
from app.app import app


def assert_value_error(*coordinates):
    try:
        calculate_distance_km(*coordinates)
    except ValueError:
        return
    raise AssertionError("Expected invalid coordinates to raise ValueError")


assert calculate_distance_km(0, 0, 0, 0) == 0
assert isclose(
    calculate_distance_km(40.7128, -74.0060, 51.5074, -0.1278),
    5570,
    abs_tol=25,
)
assert isclose(calculate_distance_km(10, 20, -10, 20), 2223.9, abs_tol=2)
assert isclose(calculate_distance_km(10, 20, 10, 30), 1095.0, abs_tol=2)
assert calculate_distance_km(12.9, 77.5, 12.9, 77.5) == calculate_distance_km(
    12.9, 77.5, 12.9, 77.5
)
assert_value_error(91, 0, 0, 0)
assert_value_error(-91, 0, 0, 0)
assert_value_error(0, 181, 0, 0)
assert_value_error(0, 0, 0, -181)
assert_value_error("not-a-number", 0, 0, 0)


with tempfile.TemporaryDirectory() as temporary_directory:
    test_engine = create_engine(
        f"sqlite:///{Path(temporary_directory) / 'distance.db'}",
        connect_args={"check_same_thread": False},
    )
    database.engine = test_engine
    database.SessionLocal.configure(bind=test_engine)
    database.Base.metadata.create_all(bind=test_engine)

    session = database.SessionLocal()
    hospital = database.Hospital(
        hospital_id=1,
        hospital_name="Distance Test Hospital",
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
            "name": "Distance Patient",
            "address": "Bengaluru",
            "email": "distance@example.com",
            "password": "secret",
            "confirm_password": "secret",
        },
    ).status_code == 302

    valid = client.post(
        "/predict",
        data={
            "name": "Distance Patient",
            "address": "Bengaluru",
            "age": "30",
            "symptoms": "cough",
            "latitude": "12.9716",
            "longitude": "77.5946",
        },
    )
    assert valid.status_code == 200
    valid_html = valid.get_data(as_text=True)
    assert "Distance Test Hospital" in valid_html
    assert "Distance from your location" in valid_html
    assert "Straight-line geographic distance" in valid_html
    assert "0.00 km" in valid_html

    no_location = client.post(
        "/predict",
        data={
            "name": "Distance Patient",
            "address": "Bengaluru",
            "age": "30",
            "symptoms": "cough",
        },
    )
    assert no_location.status_code == 200
    assert "Location not provided" in no_location.get_data(as_text=True)

    session = database.SessionLocal()
    patient_count = session.query(database.Patient).count()
    session.close()

    for field_data, message in [
        ({"latitude": "91", "longitude": "77.5"}, "between -90 and 90"),
        ({"latitude": "12.9", "longitude": "181"}, "between -180 and 180"),
        ({"latitude": "12.9"}, "both latitude and longitude"),
        ({"longitude": "77.5"}, "both latitude and longitude"),
    ]:
        payload = {
            "name": "Distance Patient",
            "address": "Bengaluru",
            "age": "30",
            "symptoms": "cough",
            **field_data,
        }
        response = client.post("/predict", data=payload)
        assert response.status_code == 400
        assert message in response.get_data(as_text=True)

    session = database.SessionLocal()
    assert session.query(database.Patient).count() == patient_count
    session.close()
    test_engine.dispose()

print("Distance and patient location tests passed.")
