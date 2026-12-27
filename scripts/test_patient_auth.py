"""Isolated regression tests for patient accounts and ownership checks."""

from pathlib import Path
import sys
import tempfile

from sqlalchemy import create_engine
from werkzeug.security import check_password_hash, generate_password_hash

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
    # Hospital authentication requires an account row when the application is
    # running in external/real-demo mode. Use the same hashing mechanism as the
    # application; this remains isolated to the temporary test database.
    session.add(
        database.HospitalAccount(
            hospital_id=hospital_id,
            password_hash=generate_password_hash("hospital123"),
        )
    )


with tempfile.TemporaryDirectory() as temporary_directory:
    legacy_engine = create_engine(
        f"sqlite:///{Path(temporary_directory) / 'legacy.db'}",
        connect_args={"check_same_thread": False},
    )
    with legacy_engine.begin() as connection:
        connection.exec_driver_sql(
            "CREATE TABLE patients (patient_id INTEGER PRIMARY KEY, "
            "age INTEGER NOT NULL, symptoms VARCHAR NOT NULL, "
            "severity_score INTEGER NOT NULL, priority VARCHAR NOT NULL, "
            "department VARCHAR NOT NULL, care_level VARCHAR NOT NULL, "
            "predicted_los FLOAT NOT NULL, requires_ventilator INTEGER NOT NULL, "
            "requires_oxygen INTEGER NOT NULL)"
        )
        connection.exec_driver_sql(
            "INSERT INTO patients VALUES (1, 40, 'legacy', 1, 'Low', "
            "'General Medicine', 'General', 1.0, 0, 0)"
        )
    database.engine = legacy_engine
    database.migrate_patient_auth_schema()
    database.migrate_patient_auth_schema()
    with legacy_engine.connect() as connection:
        assert connection.execute(
            database.text("SELECT COUNT(*) FROM patients")
        ).scalar_one() == 1
        assert any(
            column["name"] == "patient_account_id"
            for column in database.inspect(legacy_engine).get_columns("patients")
        )
    legacy_engine.dispose()

    test_engine = create_engine(
        f"sqlite:///{Path(temporary_directory) / 'patient-auth.db'}",
        connect_args={"check_same_thread": False},
    )
    database.engine = test_engine
    database.SessionLocal.configure(bind=test_engine)
    database.Base.metadata.create_all(bind=test_engine)
    database.migrate_patient_auth_schema()
    database.migrate_patient_auth_schema()

    session = database.SessionLocal()
    add_hospital(session, 1, "Auth Test Hospital A")
    add_hospital(session, 2, "Auth Test Hospital B")
    session.add(
        database.Patient(
            age=50,
            symptoms="historical",
            severity_score=1,
            priority="Low",
            department="General Medicine",
            care_level="General",
            predicted_los=1.0,
            allocated_hospital_id=None,
            patient_account_id=None,
        )
    )
    session.commit()
    session.close()

    client = app.test_client()
    assert client.get("/register").status_code == 200
    assert client.post(
        "/register",
        data={"name": "Test Patient", "address": "Bengaluru", "email": "  PATIENT@Example.COM ", "password": "secret", "confirm_password": "secret"},
    ).status_code == 302

    session = database.SessionLocal()
    account = session.query(database.PatientAccount).one()
    assert account.email == "patient@example.com"
    assert account.password_hash != "secret"
    assert check_password_hash(account.password_hash, "secret")
    session.close()

    with client.session_transaction() as flask_session:
        assert flask_session["patient_account_id"] == account.patient_account_id
    assert client.get("/input").status_code == 200

    duplicate = app.test_client().post(
        "/register",
        data={"name": "Duplicate Patient", "address": "Bengaluru", "email": "PATIENT@example.com", "password": "secret", "confirm_password": "secret"},
    )
    assert duplicate.status_code == 200
    assert "Unable to create an account" in duplicate.get_data(as_text=True)

    mismatch = app.test_client().post(
        "/register",
        data={"name": "Other Patient", "address": "Bengaluru", "email": "other@example.com", "password": "secret", "confirm_password": "different"},
    )
    assert mismatch.status_code == 200
    assert "Passwords do not match" in mismatch.get_data(as_text=True)

    unauthenticated = app.test_client()
    assert unauthenticated.get("/input").status_code == 302
    assert unauthenticated.post("/predict", data={"age": "30", "symptoms": "cough"}).status_code == 302
    assert unauthenticated.post(
        "/login", data={"email": "patient@example.com", "password": "wrong"}
    ).status_code == 200
    assert unauthenticated.post(
        "/login", data={"email": "missing@example.com", "password": "secret"}
    ).status_code == 200
    assert unauthenticated.post(
        "/login", data={"email": " PATIENT@example.com ", "password": "secret"}
    ).status_code == 302
    unauthenticated.get("/patient/logout")
    with unauthenticated.session_transaction() as flask_session:
        assert "patient_account_id" not in flask_session

    # A successful authenticated prediction creates exactly one owned row.
    session = database.SessionLocal()
    before = session.query(database.Patient).count()
    session.close()
    response = client.post("/predict", data={
        "name": "Test Patient",
        "address": "Bengaluru",
        "age": "30",
        "symptoms": "cough",
    })
    assert response.status_code == 200
    session = database.SessionLocal()
    owned = session.query(database.Patient).filter(
        database.Patient.patient_account_id == account.patient_account_id
    ).all()
    assert len(owned) == 1
    assert session.query(database.Patient).count() == before + 1
    owned_patient_id = owned[0].patient_id
    session.close()

    history = client.get("/patient/history")
    assert history.status_code == 200
    assert f"Patient #{owned_patient_id}" in history.get_data(as_text=True)
    assert "historical" not in history.get_data(as_text=True)
    result = client.get(f"/patient/result/{owned_patient_id}")
    assert result.status_code == 200

    # A second account cannot see the first account's record.
    client_b = app.test_client()
    assert client_b.post(
        "/register",
        data={"name": "Second Patient", "address": "Mysuru", "email": "second@example.com", "password": "secret", "confirm_password": "secret"},
    ).status_code == 302
    assert client_b.get(f"/patient/result/{owned_patient_id}").status_code == 404
    assert f"Patient #{owned_patient_id}" not in client_b.get("/patient/history").get_data(as_text=True)

    # Patient and hospital sessions are independent.
    with client.session_transaction() as flask_session:
        flask_session["patient_account_id"] = account.patient_account_id
    assert client.post(
        "/hospital/login", data={"hospital_id": "1", "password": "hospital123"}
    ).status_code == 302
    with client.session_transaction() as flask_session:
        assert flask_session["patient_account_id"] == account.patient_account_id
        assert flask_session["hospital_id"] == 1
    assert client.get("/hospital/dashboard").status_code == 200
    client.get("/hospital/logout")
    with client.session_transaction() as flask_session:
        assert flask_session["patient_account_id"] == account.patient_account_id
        assert "hospital_id" not in flask_session

    test_engine.dispose()

print("Patient authentication tests passed.")
