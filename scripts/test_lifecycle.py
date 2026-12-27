import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import create_engine, event

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import utils.database as database
from app.app import app


def resource_snapshot(resources):
    return (
        resources.available_general_beds,
        resources.available_icu_beds,
        resources.available_emergency_beds,
        resources.ventilators_available,
        resources.oxygen_units,
    )


def create_hospital(session, hospital_id, name, general_beds=3):
    hospital = database.Hospital(
        hospital_id=hospital_id,
        hospital_name=name,
        latitude=12.9,
        longitude=77.5,
        total_beds=general_beds + 3,
    )
    hospital.resources = database.HospitalResource(
        available_general_beds=general_beds,
        available_icu_beds=2,
        available_emergency_beds=1,
        total_general_beds=general_beds,
        total_icu_beds=2,
        total_emergency_beds=1,
        ventilators_available=2,
        oxygen_units=2,
        total_ventilators=2,
        total_oxygen_units=2,
        operation_theatres=1,
        hospital_load=0.0,
        avg_waiting_time_minutes=0,
        patient_queue_length=0,
    )
    hospital.departments.append(
        database.HospitalDepartment(department_name="General Medicine")
    )
    session.add(hospital)


with tempfile.TemporaryDirectory() as temporary_directory:
    test_database = Path(temporary_directory) / "lifecycle.db"
    test_engine = create_engine(
        f"sqlite:///{test_database}",
        connect_args={"check_same_thread": False},
    )
    database.engine = test_engine
    database.SessionLocal.configure(bind=test_engine)
    database.Base.metadata.create_all(bind=test_engine)

    session = database.SessionLocal()
    create_hospital(session, 1, "Test Hospital A")
    create_hospital(session, 2, "Test Hospital B", general_beds=1)
    session.commit()
    session.close()

    # Allocation reserves the exact ICU bed/equipment and creates one patient.
    session = database.SessionLocal()
    hospital = session.get(database.Hospital, 1)
    before = resource_snapshot(hospital.resources)
    session.close()
    patient_id = database.allocate_patient_atomically(
        1, 40, ["test"], 10, "High", "Cardiology", "ICU", 4.0, 1, 1
    )
    assert patient_id is not None
    session = database.SessionLocal()
    hospital = session.get(database.Hospital, 1)
    patient = session.get(database.Patient, patient_id)
    assert session.query(database.Patient).count() == 1
    assert patient.status == "ALLOCATED" and patient.allocated_at is not None
    assert resource_snapshot(hospital.resources) == (
        before[0], before[1] - 1, before[2], before[3] - 1, before[4] - 1
    )
    state = database.get_derived_hospital_state(session, hospital)
    assert state["patient_queue_length"] == 1
    assert state["hospital_load"] == round(1 / hospital.total_beds, 4)
    patient.allocated_at = (
        datetime.now(UTC).replace(tzinfo=None) - timedelta(minutes=12)
    )
    session.commit()
    state = database.get_derived_hospital_state(session, hospital)
    assert 11 <= state["avg_waiting_time_minutes"] <= 13
    session.close()

    # Admission removes the patient from queue without releasing resources.
    session = database.SessionLocal()
    before_admission = resource_snapshot(session.get(database.Hospital, 1).resources)
    session.close()
    assert database.transition_patient_lifecycle(1, patient_id, "admit") == (True, None)
    assert database.transition_patient_lifecycle(1, patient_id, "admit")[0] is False
    session = database.SessionLocal()
    hospital = session.get(database.Hospital, 1)
    patient = session.get(database.Patient, patient_id)
    assert patient.status == "ADMITTED" and patient.admitted_at is not None
    assert resource_snapshot(hospital.resources) == before_admission
    assert database.get_derived_hospital_state(session, hospital)["patient_queue_length"] == 0
    session.close()

    # Discharge restores exactly the previously reserved bed/equipment.
    assert database.transition_patient_lifecycle(1, patient_id, "discharge") == (True, None)
    session = database.SessionLocal()
    hospital = session.get(database.Hospital, 1)
    patient = session.get(database.Patient, patient_id)
    assert patient.status == "DISCHARGED" and patient.discharged_at is not None
    assert resource_snapshot(hospital.resources) == before
    assert database.get_derived_hospital_state(session, hospital)["hospital_load"] == 0
    session.close()

    # Cancellation restores a queued patient's resources and invalid transitions fail.
    cancelled_patient_id = database.allocate_patient_atomically(
        1, 30, ["test"], 2, "Low", "General Medicine", "General", 1.0, 0, 0
    )
    assert cancelled_patient_id is not None
    assert database.transition_patient_lifecycle(1, cancelled_patient_id, "discharge")[0] is False
    assert database.transition_patient_lifecycle(1, cancelled_patient_id, "cancel") == (True, None)
    assert database.transition_patient_lifecycle(1, cancelled_patient_id, "cancel")[0] is False
    session = database.SessionLocal()
    hospital = session.get(database.Hospital, 1)
    assert all(
        available <= total
        for available, total in zip(
            resource_snapshot(hospital.resources),
            (
                hospital.resources.total_general_beds,
                hospital.resources.total_icu_beds,
                hospital.resources.total_emergency_beds,
                hospital.resources.total_ventilators,
                hospital.resources.total_oxygen_units,
            ),
        )
    )
    session.close()

    # Hospital B cannot modify Hospital A's patient through the authenticated route.
    protected_patient_id = database.allocate_patient_atomically(
        1, 35, ["test"], 2, "Low", "General Medicine", "General", 1.0, 0, 0
    )
    client = app.test_client()
    with client.session_transaction() as flask_session:
        flask_session["hospital_id"] = 2
    response = client.post(f"/hospital/patients/{protected_patient_id}/cancel")
    assert response.status_code == 302 and "error=" in response.location
    session = database.SessionLocal()
    assert session.get(database.Patient, protected_patient_id).status == "ALLOCATED"
    session.close()

    # A before-flush failure rolls back both patient creation and reservation.
    session = database.SessionLocal()
    hospital = session.get(database.Hospital, 1)
    rollback_before = resource_snapshot(hospital.resources)
    patient_count_before = session.query(database.Patient).count()
    session.close()

    def fail_patient_insert(flush_session, flush_context, instances):
        if any(patient.priority == "FAIL_TEST" for patient in flush_session.new):
            raise RuntimeError("intentional test failure")

    event.listen(database.SessionLocal, "before_flush", fail_patient_insert)
    failed_patient_id = database.allocate_patient_atomically(
        1, 25, ["test"], 2, "FAIL_TEST", "General Medicine", "General", 1.0, 0, 0
    )
    event.remove(database.SessionLocal, "before_flush", fail_patient_insert)
    assert failed_patient_id is None
    session = database.SessionLocal()
    assert session.query(database.Patient).count() == patient_count_before
    assert resource_snapshot(session.get(database.Hospital, 1).resources) == rollback_before
    session.close()

    # Only one concurrent request can consume Hospital B's final general bed.
    def reserve_final_bed():
        return database.allocate_patient_atomically(
            2, 28, ["test"], 2, "Low", "General Medicine", "General", 1.0, 0, 0
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        concurrent_results = list(executor.map(lambda _: reserve_final_bed(), range(2)))
    assert sum(result is not None for result in concurrent_results) == 1
    session = database.SessionLocal()
    hospital_b = session.get(database.Hospital, 2)
    assert hospital_b.resources.available_general_beds == 0
    assert hospital_b.resources.available_general_beds >= 0
    session.close()

    # The real Flask intake route continues to use the atomic allocation path.
    session = database.SessionLocal()
    count_before_predict = session.query(database.Patient).count()
    session.close()
    client = app.test_client()
    registration = client.post(
        "/register",
        data={
            "name": "Lifecycle Patient",
            "address": "Bengaluru",
            "email": "lifecycle@example.com",
            "password": "secret",
            "confirm_password": "secret",
        },
    )
    assert registration.status_code == 302
    response = client.post(
        "/predict",
        data={
            "name": "Lifecycle Patient",
            "address": "Bengaluru",
            "age": "32",
            "symptoms": "cough",
        },
    )
    assert response.status_code == 200
    session = database.SessionLocal()
    assert session.query(database.Patient).count() == count_before_predict + 1
    predicted_patient = session.query(database.Patient).order_by(
        database.Patient.patient_id.desc()
    ).first()
    assert predicted_patient.status == "ALLOCATED"
    assert predicted_patient.allocated_at is not None
    session.close()
    test_engine.dispose()

print("Sprint 2.1B lifecycle tests passed.")
