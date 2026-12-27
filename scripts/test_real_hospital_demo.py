"""Isolated smoke/regression tests for the real-hospital demo target.

Every database operation in this file points at a temporary demo target under
``data/``.  The live synthetic database is never imported or opened.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import uuid


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PASSWORD = "isolated-demo-test-secret"


def main():
    target = DATA / f"mediconnect_real_demo_test_{uuid.uuid4().hex}.db"
    command = [
        sys.executable,
        str(ROOT / "scripts" / "seed_real_hospital_demo.py"),
        "--target", str(target),
        "--hospital-password", PASSWORD,
    ]
    try:
        result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
        if result.returncode:
            raise AssertionError(result.stdout + result.stderr)
        child = r'''
from app.app import app
from utils.database import (
    Hospital, HospitalAccount, HospitalFieldProvenance, Patient, PatientAccount,
    SessionLocal, allocate_patient_atomically, get_derived_hospital_state,
    transition_patient_lifecycle,
    get_hospitals_dataframe,
)
from utils.allocation import assign_hospital

session = SessionLocal()
try:
    hospitals = session.query(Hospital).order_by(Hospital.external_branch_id).all()
    assert [h.external_branch_id for h in hospitals] == [f"REAL-{i:02d}" for i in range(1, 12)]
    assert session.query(Patient).count() == 0
    assert session.query(PatientAccount).count() == 0
    assert session.query(HospitalAccount).count() == 11
    assert session.query(HospitalFieldProvenance).count() >= 11 * 10
    for hospital in hospitals:
        resource = hospital.resources
        assert resource is not None
        assert resource.available_general_beds <= resource.total_general_beds
        assert resource.available_icu_beds <= resource.total_icu_beds
        assert resource.available_emergency_beds <= resource.total_emergency_beds
        assert resource.ventilators_available <= resource.total_ventilators
        assert resource.oxygen_units <= resource.total_oxygen_units
        assert hospital.coordinate_verification_status in {"CONFIRMED", "REVIEW_REQUIRED", "UNRESOLVED"}
        assert get_derived_hospital_state(session, hospital)["patient_queue_length"] == 0

    h = hospitals[0]
    initial_state = get_derived_hospital_state(session, h)
    before = (
        h.resources.available_general_beds,
        h.resources.available_icu_beds,
        h.resources.available_emergency_beds,
        h.resources.ventilators_available,
        h.resources.oxygen_units,
    )
    frame = get_hospitals_dataframe()
    canonical = {
        "Cardiology", "Pulmonology", "Neurology", "Gastroenterology",
        "General Medicine", "Ophthalmology", "ENT", "Orthopedics",
        "Dermatology", "Urology", "Endocrinology", "Mental Health",
        "Emergency Medicine", "Gynecology", "Pediatrics",
    }
    for department in canonical:
        candidate = {
            "required_department": department,
            "required_care_level": "General",
            "requires_ventilator": 0,
            "requires_oxygen": 0,
        }
        assert assign_hospital(candidate, frame) is not None
finally:
    session.close()

patient_id = allocate_patient_atomically(
    hospital_id=h.hospital_id,
    age=41,
    symptoms=["fever"],
    severity_score=5,
    priority="Medium",
    department="General Medicine",
    care_level="General",
    predicted_los=2.5,
    requires_ventilator=1,
    requires_oxygen=1,
)
assert patient_id is not None
session = SessionLocal()
try:
    h = session.get(Hospital, h.hospital_id)
    after_allocate = (h.resources.available_general_beds, h.resources.ventilators_available, h.resources.oxygen_units)
    assert after_allocate == (before[0] - 1, before[3] - 1, before[4] - 1)
    assert get_derived_hospital_state(session, h)["patient_queue_length"] == 1
    assert get_derived_hospital_state(session, h)["hospital_load"] > initial_state["hospital_load"]
finally:
    session.close()
ok, error = transition_patient_lifecycle(h.hospital_id, patient_id, "admit")
assert ok and error is None
ok, error = transition_patient_lifecycle(h.hospital_id, patient_id, "discharge")
assert ok and error is None
session = SessionLocal()
try:
    h = session.get(Hospital, h.hospital_id)
    assert (
        h.resources.available_general_beds,
        h.resources.available_icu_beds,
        h.resources.available_emergency_beds,
        h.resources.ventilators_available,
        h.resources.oxygen_units,
    ) == before
    assert session.get(Patient, patient_id).status == "DISCHARGED"
finally:
    session.close()

client = app.test_client()
response = client.post("/hospital/login", data={"hospital_id": "1", "password": "isolated-demo-test-secret"})
assert response.status_code == 302
dashboard = client.get("/hospital/dashboard")
assert dashboard.status_code == 200
assert b"Simulated demonstration resources" in dashboard.data
resources = client.get("/hospital/resources")
assert resources.status_code == 200
updated = client.post(
    "/hospital/resources/update",
    data={
        "available_general_beds": str(before[0]),
        "available_icu_beds": str(before[1]),
        "available_emergency_beds": str(before[2]),
        "ventilators_available": str(before[3]),
        "oxygen_units": str(before[4]),
        "operation_theatres": "0",
    },
)
assert updated.status_code == 302
'''
        env = os.environ.copy()
        env["MEDICONNECT_DB_PATH"] = str(target)
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        checked = subprocess.run([sys.executable, "-c", child], cwd=ROOT, env=env, text=True, capture_output=True)
        if checked.returncode:
            raise AssertionError(checked.stdout + checked.stderr)
        print("PASS: isolated real-hospital demo seed, provenance, auth, allocation, and lifecycle")
    finally:
        for path in (target, Path(str(target) + "-wal"), Path(str(target) + "-shm")):
            if path.exists():
                path.unlink()


if __name__ == "__main__":
    main()
