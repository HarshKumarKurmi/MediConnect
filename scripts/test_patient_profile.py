"""Isolated tests for authenticated patient profile fields."""

from pathlib import Path
import sys
import tempfile

from sqlalchemy import create_engine, inspect
from werkzeug.security import check_password_hash

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import utils.database as database
from app.app import app


with tempfile.TemporaryDirectory() as temporary_directory:
    test_engine = create_engine(
        f"sqlite:///{Path(temporary_directory) / 'patient-profile.db'}",
        connect_args={"check_same_thread": False},
    )
    original_engine = database.engine
    original_bind = database.SessionLocal.kw["bind"]
    database.engine = test_engine
    database.SessionLocal.configure(bind=test_engine)
    database.Base.metadata.create_all(bind=test_engine)
    database.migrate_patient_profile_schema()
    database.migrate_patient_profile_schema()

    try:
        session = database.SessionLocal()
        hospital = database.Hospital(
            hospital_id=1,
            hospital_name="Profile Test Hospital",
            latitude=12.9,
            longitude=77.5,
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
        legacy = database.Patient(
            age=65,
            symptoms="legacy symptom",
            severity_score=1,
            priority="Low",
            department="General Medicine",
            care_level="General",
            predicted_los=1.0,
            allocated_hospital_id=None,
            patient_account_id=None,
        )
        session.add_all([hospital, legacy])
        session.commit()
        patient_count_before = session.query(database.Patient).count()
        session.close()

        client = app.test_client()
        registration = client.post(
            "/register",
            data={
                "name": "Alex Morgan",
                "address": "42 Health Avenue, Bengaluru",
                "email": "alex@example.com",
                "password": "secret",
                "confirm_password": "secret",
            },
        )
        assert registration.status_code == 302

        session = database.SessionLocal()
        account = session.query(database.PatientAccount).one()
        account_id = account.patient_account_id
        assert account.full_name == "Alex Morgan"
        assert account.address == "42 Health Avenue, Bengaluru"
        assert account.password_hash != "secret"
        assert check_password_hash(account.password_hash, "secret")
        assert {column["name"] for column in inspect(test_engine).get_columns("patient_accounts")} >= {
            "full_name", "address"
        }
        session.close()

        intake = client.get("/input")
        assert intake.status_code == 200
        intake_html = intake.get_data(as_text=True)
        assert "Alex Morgan" in intake_html
        assert "42 Health Avenue, Bengaluru" in intake_html

        client.get("/patient/logout")
        assert client.post(
            "/login",
            data={"email": "alex@example.com", "password": "secret"},
        ).status_code == 302
        assert "Alex Morgan" in client.get("/input").get_data(as_text=True)

        profile_patient = database.Patient(
            age=30,
            symptoms="cough",
            severity_score=1,
            priority="Low",
            department="General Medicine",
            care_level="General",
            predicted_los=1.0,
            allocated_hospital_id=1,
            patient_account_id=account_id,
        )
        session = database.SessionLocal()
        session.add(profile_patient)
        session.commit()
        profile_patient_id = profile_patient.patient_id
        session.close()

        history = client.get("/patient/history")
        assert history.status_code == 200
        history_html = history.get_data(as_text=True)
        assert "Alex Morgan" in history_html
        assert "42 Health Avenue, Bengaluru" in history_html
        assert "legacy symptom" not in history_html

        result = client.get(f"/patient/result/{profile_patient_id}")
        assert result.status_code == 200
        result_html = result.get_data(as_text=True)
        assert "Assessment for" in result_html
        assert "Alex Morgan" in result_html

        duplicate = app.test_client().post(
            "/register",
            data={
                "name": "Another Name",
                "address": "Another Address",
                "email": "ALEX@example.com",
                "password": "secret",
                "confirm_password": "secret",
            },
        )
        assert duplicate.status_code == 200
        assert "Unable to create an account" in duplicate.get_data(as_text=True)

        missing_name = app.test_client().post(
            "/register",
            data={
                "address": "Some Address",
                "email": "missing-name@example.com",
                "password": "secret",
                "confirm_password": "secret",
            },
        )
        assert missing_name.status_code == 200
        assert "Full name is required" in missing_name.get_data(as_text=True)

        missing_address = app.test_client().post(
            "/register",
            data={
                "name": "Missing Address",
                "email": "missing-address@example.com",
                "password": "secret",
                "confirm_password": "secret",
            },
        )
        assert missing_address.status_code == 200
        assert "Address is required" in missing_address.get_data(as_text=True)

        client_b = app.test_client()
        assert client_b.post(
            "/register",
            data={
                "name": "Other Patient",
                "address": "Private Other Address",
                "email": "other@example.com",
                "password": "secret",
                "confirm_password": "secret",
            },
        ).status_code == 302
        assert client_b.get(f"/patient/result/{profile_patient_id}").status_code == 404
        assert "Alex Morgan" not in client_b.get("/patient/history").get_data(as_text=True)
        assert "Private Other Address" in client_b.get("/input").get_data(as_text=True)

        unauthenticated = app.test_client()
        assert unauthenticated.get("/input").status_code == 302
        assert unauthenticated.get("/patient/history").status_code == 302
        assert unauthenticated.get(f"/patient/result/{profile_patient_id}").status_code == 302

        session = database.SessionLocal()
        assert session.query(database.Patient).count() == patient_count_before + 1
        assert session.query(database.Patient).filter(
            database.Patient.patient_account_id == account_id
        ).count() == 1
        assert session.query(database.PatientAccount).count() == 2
        session.close()
    finally:
        database.engine = original_engine
        database.SessionLocal.configure(bind=original_bind)
        test_engine.dispose()

print("Patient profile tests passed.")
