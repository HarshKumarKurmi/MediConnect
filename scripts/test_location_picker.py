"""Focused HTML and server-contract checks for the map location picker."""

from pathlib import Path
import sys
import tempfile

from sqlalchemy import create_engine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import utils.database as database
from app.app import app


with tempfile.TemporaryDirectory() as temporary_directory:
    test_engine = create_engine(
        f"sqlite:///{Path(temporary_directory) / 'location-picker.db'}",
        connect_args={"check_same_thread": False},
    )
    original_engine = database.engine
    original_bind = database.SessionLocal.kw["bind"]
    database.engine = test_engine
    database.SessionLocal.configure(bind=test_engine)
    database.Base.metadata.create_all(bind=test_engine)

    try:
        session = database.SessionLocal()
        hospital = database.Hospital(
            hospital_id=1,
            hospital_name="Location Test Hospital",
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
                "name": "Location Patient",
                "address": "Bengaluru",
                "email": "location-picker@example.com",
                "password": "secret",
                "confirm_password": "secret",
            },
        ).status_code == 302

        intake = client.get("/input")
        assert intake.status_code == 200
        html = intake.get_data(as_text=True)

        assert 'id="location-map"' in html
        assert 'https://unpkg.com/leaflet@1.9.4/dist/leaflet.css' in html
        assert 'https://unpkg.com/leaflet@1.9.4/dist/leaflet.js' in html
        assert 'integrity="sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY="' in html
        assert 'integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo="' in html
        assert 'id="use-location"' in html
        assert 'Use my current location' in html
        assert 'type="hidden" id="latitude" name="latitude"' in html
        assert 'type="hidden" id="longitude" name="longitude"' in html
        assert 'Location <span>(optional)</span>' in html
        assert "Map starting location:" in html
        assert "not your selected location" in html
        assert 'name="age"' in html
        assert 'name="symptoms"' in html
        assert 'action="/predict"' in html

        # Raw coordinate inputs have been replaced by map selection.
        assert 'id="manual-latitude"' not in html
        assert 'id="manual-longitude"' not in html
        assert 'map.on("click"' in html
        assert 'draggable: true' in html
        assert 'navigator.geolocation.getCurrentPosition' in html
        assert 'form.submit' not in html
        assert 'Your location is optional' in html

        valid = client.post(
            "/predict",
            data={
                "age": "30",
                "name": "Location Patient",
                "address": "Bengaluru",
                "symptoms": "cough",
                "latitude": "12.9716",
                "longitude": "77.5946",
            },
        )
        assert valid.status_code == 200
        assert "Distance from your location" in valid.get_data(as_text=True)

        no_location = client.post(
            "/predict",
            data={
                "name": "Location Patient",
                "address": "Bengaluru",
                "age": "30",
                "symptoms": "cough",
            },
        )
        assert no_location.status_code == 200

        session = database.SessionLocal()
        patient_count = session.query(database.Patient).count()
        assert patient_count == 2
        assert "latitude" not in database.Patient.__table__.columns
        assert "longitude" not in database.Patient.__table__.columns
        assert "latitude" not in database.PatientAccount.__table__.columns
        assert "longitude" not in database.PatientAccount.__table__.columns
        session.close()

        for field_data, message in [
            ({"latitude": "91", "longitude": "77.5"}, "between -90 and 90"),
            ({"latitude": "12.9", "longitude": "181"}, "between -180 and 180"),
            ({"latitude": "12.9"}, "both latitude and longitude"),
            ({"longitude": "77.5"}, "both latitude and longitude"),
        ]:
            response = client.post(
                "/predict",
                data={
                    "name": "Location Patient",
                    "address": "Bengaluru",
                    "age": "30",
                    "symptoms": "cough",
                    **field_data,
                },
            )
            assert response.status_code == 400
            assert message in response.get_data(as_text=True)

        session = database.SessionLocal()
        assert session.query(database.Patient).count() == patient_count
        session.close()
    finally:
        database.engine = original_engine
        database.SessionLocal.configure(bind=original_bind)
        test_engine.dispose()

print("Location picker tests passed.")
