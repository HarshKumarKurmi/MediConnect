"""Focused tests for assessment name/address inputs and hospital display."""

from pathlib import Path
import sys
import tempfile

from sqlalchemy import create_engine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import utils.database as database
from app.app import app


def add_hospital(session, hospital_id, name):
    hospital = database.Hospital(
        hospital_id=hospital_id,
        hospital_name=name,
        latitude=12.9,
        longitude=77.5,
        total_beds=8,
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


with tempfile.TemporaryDirectory() as temporary_directory:
    test_engine = create_engine(
        f"sqlite:///{Path(temporary_directory) / 'patient-intake.db'}",
        connect_args={"check_same_thread": False},
    )
    original_engine = database.engine
    original_bind = database.SessionLocal.kw["bind"]
    database.engine = test_engine
    database.SessionLocal.configure(bind=test_engine)
    database.Base.metadata.create_all(bind=test_engine)

    try:
        session = database.SessionLocal()
        add_hospital(session, 1, "Intake Test Hospital A")
        add_hospital(session, 2, "Intake Test Hospital B")
        session.commit()
        session.close()

        client = app.test_client()
        assert client.post(
            "/register",
            data={
                "name": "Original Name",
                "address": "Original Address",
                "email": "intake@example.com",
                "password": "secret",
                "confirm_password": "secret",
            },
        ).status_code == 302

        intake = client.get("/input")
        assert intake.status_code == 200
        html = intake.get_data(as_text=True)
        assert 'name="name"' in html
        assert 'name="address"' in html
        assert 'name="age"' in html
        assert 'value="Original Name"' in html
        assert "Original Address" in html
        assert html.index("Patient Information") < html.index("Critical")
        assert html.index("Critical") < html.index("Location")
        assert html.index("Location") < html.index("Find Best Hospital")
        assert 'id="latitude" name="latitude"' in html
        assert 'id="longitude" name="longitude"' in html
        assert "Use my current location" in html
        assert "Hospital Portal" not in html

        missing_name = client.post(
            "/predict",
            data={"address": "Address", "age": "30", "symptoms": "cough"},
        )
        assert missing_name.status_code == 400
        assert "Full name is required" in missing_name.get_data(as_text=True)

        missing_address = client.post(
            "/predict",
            data={"name": "Name", "age": "30", "symptoms": "cough"},
        )
        assert missing_address.status_code == 400
        assert "Address is required" in missing_address.get_data(as_text=True)

        response = client.post(
            "/predict",
            data={
                "name": "Updated Patient",
                "address": "12 Updated Street, Bengaluru",
                "age": "30",
                "symptoms": "cough",
            },
        )
        assert response.status_code == 200
        assert "Updated Patient" in response.get_data(as_text=True)

        session = database.SessionLocal()
        account = session.query(database.PatientAccount).one()
        assert account.full_name == "Updated Patient"
        assert account.address == "12 Updated Street, Bengaluru"
        patient = session.query(database.Patient).one()
        assert patient.patient_account_id == account.patient_account_id
        assert "latitude" not in database.Patient.__table__.columns
        assert "longitude" not in database.Patient.__table__.columns
        session.close()

        with client.session_transaction() as flask_session:
            flask_session["hospital_id"] = 1
        dashboard = client.get("/hospital/dashboard")
        dashboard_html = dashboard.get_data(as_text=True)
        assert dashboard.status_code == 200
        assert "Updated Patient" not in dashboard_html
        assert "Overview" in dashboard_html
        patients_page = client.get("/hospital/patients")
        patients_html = patients_page.get_data(as_text=True)
        assert patients_page.status_code == 200
        assert "Updated Patient" in patients_html
        assert "12 Updated Street, Bengaluru" in patients_html
        assert "patient@example.com" not in patients_html

        other_hospital = app.test_client()
        with other_hospital.session_transaction() as flask_session:
            flask_session["hospital_id"] = 2
        other_html = other_hospital.get("/hospital/patients").get_data(as_text=True)
        assert "Updated Patient" not in other_html
        assert "12 Updated Street, Bengaluru" not in other_html
    finally:
        database.engine = original_engine
        database.SessionLocal.configure(bind=original_bind)
        test_engine.dispose()

print("Patient intake profile tests passed.")
