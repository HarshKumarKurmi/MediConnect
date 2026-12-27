"""Focused verification for Sprint 4.1 deterministic patient scheduling."""

from datetime import datetime, timedelta
from pathlib import Path
import sys

from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.app import app
import utils.database as database
from utils.scheduling import schedule_patients, waiting_minutes


NOW = datetime(2026, 1, 1, 12, 0, 0)


class PatientStub:
    def __init__(self, patient_id, priority, allocated_at, hospital_id=1, status="ALLOCATED"):
        self.patient_id = patient_id
        self.priority = priority
        self.allocated_at = allocated_at
        self.allocated_hospital_id = hospital_id
        self.status = status


critical = PatientStub(1, "Critical", NOW - timedelta(minutes=5))
high = PatientStub(2, "High", NOW - timedelta(minutes=60))
medium = PatientStub(3, "Medium", NOW - timedelta(minutes=90))
low = PatientStub(4, "Low", NOW - timedelta(minutes=120))
assert [p.patient_id for p in schedule_patients([low, medium, high, critical], hospital_id=1, now=NOW)] == [1, 2, 3, 4]

high_recent = PatientStub(5, "High", NOW - timedelta(minutes=10))
high_waiting = PatientStub(6, "High", NOW - timedelta(minutes=40))
assert [p.patient_id for p in schedule_patients([high_recent, high_waiting], hospital_id=1, now=NOW)] == [6, 5]

same_wait_late = PatientStub(8, "Medium", NOW - timedelta(minutes=20))
same_wait_early = PatientStub(7, "Medium", NOW - timedelta(minutes=20))
assert [p.patient_id for p in schedule_patients([same_wait_late, same_wait_early], hospital_id=1, now=NOW)] == [7, 8]

legacy = PatientStub(9, "High", None)
assert [p.patient_id for p in schedule_patients([legacy, high_recent], hospital_id=1, now=NOW)] == [5, 9]
assert waiting_minutes(legacy, NOW) is None

other_hospital = PatientStub(10, "Critical", NOW - timedelta(hours=4), hospital_id=2)
scoped = schedule_patients([other_hospital, high_recent], hospital_id=1, now=NOW)
assert [p.patient_id for p in scoped] == [5]

non_allocated = [
    PatientStub(11, "Critical", NOW - timedelta(days=1), status="ADMITTED"),
    PatientStub(12, "Critical", NOW - timedelta(days=1), status="DISCHARGED"),
    PatientStub(13, "Critical", NOW - timedelta(days=1), status="CANCELLED"),
]
assert schedule_patients(non_allocated, hospital_id=1, now=NOW) == []
assert schedule_patients([], hospital_id=1, now=NOW) == []
assert schedule_patients([critical], hospital_id=1, now=NOW)[0] is critical
assert critical.status == "ALLOCATED"

session = database.SessionLocal()
before_counts = {
    "hospitals": session.execute(text("SELECT COUNT(*) FROM hospitals")).scalar_one(),
    "patients": session.query(database.Patient).count(),
    "accounts": session.query(database.PatientAccount).count(),
}
before_resources = [
    (r.hospital_id, r.available_general_beds, r.available_icu_beds,
     r.available_emergency_beds, r.ventilators_available, r.oxygen_units)
    for r in session.query(database.HospitalResource).order_by(database.HospitalResource.hospital_id)
]
session.close()

client = app.test_client()
assert client.get("/hospital/dashboard").status_code == 302
with client.session_transaction() as flask_session:
    flask_session["hospital_id"] = 1
dashboard = client.get("/hospital/patients")
assert dashboard.status_code == 200
dashboard_html = dashboard.get_data(as_text=True)
assert "Recommended admission order" in dashboard_html
assert "priority-based deterministic scheduling" in dashboard_html
assert "ALLOCATED patients only" in dashboard_html

session = database.SessionLocal()
assert session.execute(text("SELECT COUNT(*) FROM hospitals")).scalar_one() == before_counts["hospitals"]
assert session.query(database.Patient).count() == before_counts["patients"]
assert session.query(database.PatientAccount).count() == before_counts["accounts"]
after_resources = [
    (r.hospital_id, r.available_general_beds, r.available_icu_beds,
     r.available_emergency_beds, r.ventilators_available, r.oxygen_units)
    for r in session.query(database.HospitalResource).order_by(database.HospitalResource.hospital_id)
]
session.close()
assert after_resources == before_resources

print("Scheduling tests passed.")

