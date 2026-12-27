"""Isolated validation for the Sprint 3.0 real-hospital importer."""

from hashlib import sha256
from pathlib import Path
import sys
import tempfile

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import utils.database as database
from app.app import app
from scripts.import_real_hospitals import (
    EXPECTED_HOSPITALS,
    import_real_hospitals,
    normalize_departments,
)
from utils.allocation import evaluate_hospitals


MANIFEST = PROJECT_ROOT / "data" / "real_hospitals_manifest_v2.csv"
SYNTHETIC_CSV = PROJECT_ROOT / "data" / "hospitals.csv"


def db_snapshot(session):
    hospitals = session.query(database.Hospital).order_by(
        database.Hospital.hospital_id
    ).all()
    return {
        "hospital_count": len(hospitals),
        "resource_count": session.query(database.HospitalResource).count(),
        "patient_count": session.query(database.Patient).count(),
        "account_count": session.query(database.PatientAccount).count(),
        "resources": [
            (
                hospital.hospital_id,
                hospital.resources.available_general_beds,
                hospital.resources.available_icu_beds,
                hospital.resources.available_emergency_beds,
                hospital.resources.ventilators_available,
                hospital.resources.oxygen_units,
            )
            for hospital in hospitals
        ],
    }


def imported_snapshot(path):
    engine = create_engine(
        f"sqlite:///{path}",
        connect_args={"check_same_thread": False},
    )
    session = sessionmaker(bind=engine)()
    hospitals = session.query(database.Hospital).order_by(
        database.Hospital.external_branch_id
    ).all()
    snapshot = [
        (
            hospital.external_branch_id,
            hospital.hospital_name,
            hospital.branch_name,
            hospital.total_beds,
            hospital.total_beds_qualifier,
            hospital.latitude,
            hospital.longitude,
            hospital.resources.total_general_beds,
            hospital.resources.total_icu_beds,
            hospital.resources.total_emergency_beds,
            hospital.resources.available_general_beds,
            hospital.resources.available_icu_beds,
            hospital.resources.available_emergency_beds,
            hospital.resources.total_ventilators,
            hospital.resources.total_oxygen_units,
        )
        for hospital in hospitals
    ]
    session.close()
    engine.dispose()
    return snapshot


before_live_session = database.SessionLocal()
before_live = db_snapshot(before_live_session)
before_csv_hash = sha256(SYNTHETIC_CSV.read_bytes()).hexdigest()
before_live_session.close()

assert normalize_departments("Cardiac Sciences; Neurology & Neurosurgery") == [
    ("Cardiac Sciences", "Cardiology"),
    ("Neurology & Neurosurgery", "Neurology"),
]
assert normalize_departments("Critical Care; Multispecialty") == [
    ("Critical Care", "Critical Care"),
    ("Multispecialty", "Multispecialty"),
]

with tempfile.TemporaryDirectory() as temporary_directory:
    first_path = Path(temporary_directory) / "real-one.db"
    second_path = Path(temporary_directory) / "real-two.db"
    import_real_hospitals(MANIFEST, first_path)
    import_real_hospitals(MANIFEST, second_path)

    first_engine = create_engine(
        f"sqlite:///{first_path}",
        connect_args={"check_same_thread": False},
    )
    FirstSession = sessionmaker(bind=first_engine)
    session = FirstSession()
    hospitals = session.query(database.Hospital).all()
    assert len(hospitals) == 11
    assert {hospital.external_branch_id for hospital in hospitals} == set(EXPECTED_HOSPITALS)
    assert session.query(database.Patient).count() == 0
    assert session.query(database.PatientAccount).count() == 0

    by_external_id = {
        hospital.external_branch_id: hospital for hospital in hospitals
    }
    assert by_external_id["REAL-03"].latitude is None
    assert by_external_id["REAL-03"].longitude is None
    assert by_external_id["REAL-03"].resources.total_general_beds == 150
    assert by_external_id["REAL-03"].resources.total_icu_beds == 40
    assert by_external_id["REAL-03"].resources.total_emergency_beds == 10
    assert by_external_id["REAL-06"].resources.total_icu_beds == 36
    assert by_external_id["REAL-07"].total_beds == 500
    assert by_external_id["REAL-07"].total_beds_qualifier == "lower_bound"
    assert by_external_id["REAL-08"].total_beds_qualifier == "lower_bound"
    assert by_external_id["REAL-10"].total_beds_qualifier == "lower_bound"
    assert by_external_id["REAL-01"].resources.operation_theatres is None

    for hospital in hospitals:
        resources = hospital.resources
        assert resources.available_general_beds <= resources.total_general_beds
        assert resources.available_icu_beds <= resources.total_icu_beds
        assert resources.available_emergency_beds <= resources.total_emergency_beds
        assert resources.ventilators_available <= resources.total_ventilators
        assert resources.oxygen_units <= resources.total_oxygen_units
        assert (
            hospital.source_url
            and hospital.source_type
            and hospital.verified_at
            and hospital.research_status
        )
        assert session.query(database.HospitalFieldProvenance).filter_by(
            hospital_id=hospital.hospital_id
        ).count() >= 8

    real03_provenance = session.query(database.HospitalFieldProvenance).filter_by(
        hospital_id=by_external_id["REAL-03"].hospital_id,
        field_name="total_general_beds",
    ).one()
    assert real03_provenance.value_origin == "SOURCE_BACKED"
    synthetic01_provenance = session.query(database.HospitalFieldProvenance).filter_by(
        hospital_id=by_external_id["REAL-01"].hospital_id,
        field_name="total_general_beds",
    ).one()
    assert synthetic01_provenance.value_origin == "SYNTHETIC_DEVELOPMENT"
    assert synthetic01_provenance.source_url is None
    unavailable_ot = session.query(database.HospitalFieldProvenance).filter_by(
        hospital_id=by_external_id["REAL-01"].hospital_id,
        field_name="operation_theatres",
    ).one()
    assert unavailable_ot.value_origin == "UNAVAILABLE"
    assert unavailable_ot.source_type == "not available in manifest"

    real07_departments = {
        department.department_name
        for department in by_external_id["REAL-07"].departments
    }
    assert "Critical Care" in real07_departments
    assert "ICU" not in real07_departments
    real06_departments = {
        department.department_name
        for department in by_external_id["REAL-06"].departments
    }
    assert "Emergency" not in real06_departments
    assert "Pulmonology" in real06_departments
    assert "Gastroenterology" in real06_departments

    # Re-import is idempotent and does not overwrite operational availability.
    by_external_id["REAL-01"].resources.available_general_beds = 1
    session.commit()
    session.close()
    first_engine.dispose()
    import_real_hospitals(MANIFEST, first_path)

    verify_engine = create_engine(
        f"sqlite:///{first_path}",
        connect_args={"check_same_thread": False},
    )
    verify_session = sessionmaker(bind=verify_engine)()
    real01 = verify_session.query(database.Hospital).filter_by(
        external_branch_id="REAL-01"
    ).one()
    assert real01.resources.available_general_beds == 1
    verify_session.close()
    verify_engine.dispose()

    # Fresh imports are deterministic before any operational mutation.
    first_snapshot = imported_snapshot(second_path)
    third_path = Path(temporary_directory) / "real-three.db"
    import_real_hospitals(MANIFEST, third_path)
    assert first_snapshot == imported_snapshot(third_path)

    # A valid allocator evaluation works against the fresh real dataset.
    target_engine = create_engine(
        f"sqlite:///{second_path}",
        connect_args={"check_same_thread": False},
    )
    original_engine = database.engine
    original_session_bind = database.SessionLocal.kw["bind"]
    database.engine = target_engine
    database.SessionLocal.configure(bind=target_engine)
    try:
        hospitals_df = database.get_hospitals_dataframe()
        patient = {
            "required_department": "Pulmonology",
            "required_care_level": "General",
            "requires_ventilator": 0,
            "requires_oxygen": 0,
        }
        evaluation = evaluate_hospitals(patient, hospitals_df)
        assert evaluation["selected_hospital_name"] != "No Hospital Available (no beds/equipment match)"

        hospital_id = evaluation["selected_hospital_id"]
        patient_id = database.allocate_patient_atomically(
            hospital_id,
            35,
            ["test"],
            2,
            "Low",
            "Pulmonology",
            "General",
            1.0,
            0,
            0,
        )
        assert patient_id is not None

        client = app.test_client()
        with client.session_transaction() as flask_session:
            flask_session["hospital_id"] = hospital_id
        dashboard = client.get("/hospital/dashboard")
        assert dashboard.status_code == 200
        assert evaluation["selected_hospital_name"] in dashboard.get_data(as_text=True)
    finally:
        database.engine = original_engine
        database.SessionLocal.configure(bind=original_session_bind)
        target_engine.dispose()

after_live_session = database.SessionLocal()
after_live = db_snapshot(after_live_session)
after_csv_hash = sha256(SYNTHETIC_CSV.read_bytes()).hexdigest()
after_live_session.close()
assert before_live == after_live
assert before_csv_hash == after_csv_hash

print("Real hospital manifest import tests passed.")
