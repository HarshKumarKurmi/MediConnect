"""Focused hospital-page, history, scoping, and symptom-selection checks."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
import sys
import tempfile

from sqlalchemy import create_engine, inspect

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
    for department_name in ("General Medicine", "Cardiology", "Neurology"):
        hospital.departments.append(
            database.HospitalDepartment(department_name=department_name)
        )
    session.add(hospital)


with tempfile.TemporaryDirectory() as temporary_directory:
    test_engine = create_engine(
        f"sqlite:///{Path(temporary_directory) / 'hospital-workflow.db'}",
        connect_args={"check_same_thread": False},
    )
    original_engine = database.engine
    original_bind = database.SessionLocal.kw["bind"]
    database.engine = test_engine
    database.SessionLocal.configure(bind=test_engine)
    database.Base.metadata.create_all(bind=test_engine)
    database.migrate_patient_clinical_record_schema()
    database.migrate_patient_clinical_record_schema()

    try:
        columns = {column["name"] for column in inspect(test_engine).get_columns("patients")}
        assert {"clinical_tests", "clinical_notes"}.issubset(columns)

        session = database.SessionLocal()
        add_hospital(session, 1, "Hospital A")
        add_hospital(session, 2, "Hospital B")
        session.commit()

        account = database.PatientAccount(
            full_name="Workflow Patient",
            address="Bengaluru",
            email="workflow@example.com",
            password_hash="test-hash",
        )
        session.add(account)
        session.flush()
        now = datetime.now(UTC).replace(tzinfo=None)
        allocated = database.Patient(
            age=40, symptoms="chest pain", severity_score=8, priority="High",
            department="Cardiology", care_level="General", predicted_los=2.0,
            status="ALLOCATED", allocated_at=now,
            allocated_hospital_id=1, patient_account_id=account.patient_account_id,
        )
        admitted = database.Patient(
            age=41, symptoms="headache", severity_score=2, priority="Low",
            department="Neurology", care_level="General", predicted_los=1.0,
            status="ADMITTED", allocated_at=now - timedelta(hours=3),
            admitted_at=now - timedelta(hours=2), allocated_hospital_id=1,
            patient_account_id=account.patient_account_id,
        )
        discharged = database.Patient(
            age=42, symptoms="cough", severity_score=1, priority="Low",
            department="General Medicine", care_level="General", predicted_los=1.0,
            status="DISCHARGED", allocated_at=now - timedelta(days=2),
            admitted_at=now - timedelta(days=1, hours=2),
            discharged_at=now - timedelta(days=1), allocated_hospital_id=1,
            patient_account_id=account.patient_account_id,
            clinical_tests="Blood pressure recorded",
            clinical_notes="Recovered well.",
        )
        foreign = database.Patient(
            age=50, symptoms="fever", severity_score=1, priority="Low",
            department="General Medicine", care_level="General", predicted_los=1.0,
            status="DISCHARGED", allocated_at=now - timedelta(days=2),
            admitted_at=now - timedelta(days=1), discharged_at=now,
            allocated_hospital_id=2,
        )
        session.add_all([allocated, admitted, discharged, foreign])
        session.commit()
        account_id = account.patient_account_id
        allocated_id = allocated.patient_id
        admitted_id = admitted.patient_id
        discharged_id = discharged.patient_id
        foreign_id = foreign.patient_id
        session.close()

        client = app.test_client()
        with client.session_transaction() as flask_session:
            flask_session["patient_account_id"] = account_id
        intake_html = client.get("/input").get_data(as_text=True)
        assert 'role="combobox"' in intake_html
        assert "symptom-search-result" in intake_html
        assert "selectSymptom" in intake_html
        assert 'name="symptoms"' in intake_html

        # The same canonical form contract used by autocomplete is accepted by
        # the backend and stored once in the clinical record.
        prediction = client.post(
            "/predict",
            data={
                "name": "Workflow Patient",
                "address": "Bengaluru",
                "age": "40",
                "symptoms": "chest pain",
            },
        )
        assert prediction.status_code == 200
        session = database.SessionLocal()
        assert session.query(database.Patient).filter(
            database.Patient.symptoms == "chest pain"
        ).count() >= 1
        session.close()

        hospital_client = app.test_client()
        with hospital_client.session_transaction() as flask_session:
            flask_session["hospital_id"] = 1
        for path in (
            "/hospital/dashboard", "/hospital/patients", "/hospital/resources",
            "/hospital/departments", "/hospital/analytics", "/hospital/history",
        ):
            response = hospital_client.get(path)
            assert response.status_code == 200, (path, response.status_code)

        patients_html = hospital_client.get("/hospital/patients").get_data(as_text=True)
        research_redirect = hospital_client.get("/hospital/research")
        assert research_redirect.status_code in {301, 302, 303, 307, 308}
        assert "/research" in research_redirect.headers["Location"]
        research_html = hospital_client.get("/research").get_data(as_text=True)
        assert "Allocation Research Lab" in research_html
        assert "Predictive Demand-Aware" in research_html
        assert "/research" in research_html
        assert "Admission Queue" in patients_html
        assert "Currently Admitted" in patients_html
        assert f"/hospital/patients/{allocated_id}/admit" in patients_html
        assert f"/hospital/patients/{allocated_id}/cancel" in patients_html
        assert f"/hospital/patients/{admitted_id}/discharge" in patients_html
        assert f"/hospital/patients/{admitted_id}/admit" not in patients_html
        assert f"/hospital/patients/{admitted_id}/cancel" not in patients_html
        assert "Save Record" in patients_html

        record_response = hospital_client.post(
            f"/hospital/patients/{admitted_id}/record",
            data={"clinical_tests": "ECG", "clinical_notes": "Stable."},
        )
        assert record_response.status_code == 302
        session = database.SessionLocal()
        assert session.get(database.Patient, admitted_id).clinical_tests == "ECG"
        assert session.get(database.Patient, admitted_id).clinical_notes == "Stable."
        session.close()

        history_html = hospital_client.get("/hospital/history").get_data(as_text=True)
        assert "History" in history_html
        assert f"/hospital/history/{discharged_id}" in history_html
        assert f"/hospital/history/{foreign_id}" not in history_html
        detail = hospital_client.get(f"/hospital/history/{discharged_id}")
        assert detail.status_code == 200
        detail_html = detail.get_data(as_text=True)
        assert "Blood pressure recorded" in detail_html
        assert "Recovered well." in detail_html
        assert "Actual admission duration" in detail_html
        assert hospital_client.get(f"/hospital/history/{foreign_id}").status_code == 404

        other_client = app.test_client()
        with other_client.session_transaction() as flask_session:
            flask_session["hospital_id"] = 2
        assert other_client.get(f"/hospital/history/{discharged_id}").status_code == 404
        other_patients_html = other_client.get("/hospital/patients").get_data(as_text=True)
        assert f"/hospital/patients/{allocated_id}/" not in other_patients_html
    finally:
        database.engine = original_engine
        database.SessionLocal.configure(bind=original_bind)
        test_engine.dispose()

print("Hospital workflow and symptom selection tests passed.")
