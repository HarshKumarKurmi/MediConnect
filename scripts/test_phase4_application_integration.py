"""Isolated application tests for the feature-flagged Phase 4 intake path.

Each subprocess receives an explicitly copied temporary SQLite database before
``app.app`` is imported. Neither operational database is opened for writing.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import textwrap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REAL_DEMO = ROOT / "data" / "mediconnect_real_demo.db"


def run_child(database: Path, enabled: str, body: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["MEDICONNECT_DB_PATH"] = str(database)
    environment["MEDICONNECT_V3_INTAKE_ENABLED"] = enabled
    script = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        + textwrap.dedent(body).strip()
        + "\n"
    )
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
    )


def assert_child(result: subprocess.CompletedProcess[str]) -> None:
    assert result.returncode == 0, result.stdout + "\n" + result.stderr


def make_unmigrated_copy(source: Path, target: Path) -> None:
    """Copy a database while intentionally removing activation tables."""
    shutil.copy2(source, target)
    connection = sqlite3.connect(target)
    try:
        connection.executescript(
            """
            DROP TABLE IF EXISTS pending_clinical_intakes;
            DROP TABLE IF EXISTS patient_clinical_snapshots;
            """
        )
        connection.commit()
    finally:
        connection.close()


def main() -> None:
    from scripts.migrate_phase4_patient_metadata import migrate_database
    from scripts.migrate_phase5_pending_intake import migrate_database as migrate_pending_database

    with tempfile.TemporaryDirectory() as temporary_directory:
        directory = Path(temporary_directory)

        off_db = directory / "feature-off.db"
        shutil.copy2(REAL_DEMO, off_db)
        off = run_child(off_db, "", """
            from app.app import app, V3_INTAKE_ENABLED
            assert V3_INTAKE_ENABLED is False
            client = app.test_client()
            with client.session_transaction() as state:
                state["patient_account_id"] = 1
            response = client.get("/input")
            assert response.status_code == 200
            html = response.get_data(as_text=True)
            assert 'name=\"symptoms\"' in html
            assert 'name=\"presentation_ids\"' not in html
            assert 'id=\"symptom-search\"' in html
            print("feature flag OFF passed")
        """)
        assert_child(off)

        explicit_off = run_child(off_db, "0", """
            from app.app import app, V3_INTAKE_ENABLED
            assert V3_INTAKE_ENABLED is False
            print("explicit feature flag OFF passed")
        """)
        assert_child(explicit_off)

        invalid_db = directory / "invalid-flag.db"
        shutil.copy2(REAL_DEMO, invalid_db)
        invalid = run_child(invalid_db, "definitely-not-true", """
            from app.app import app, V3_INTAKE_ENABLED
            assert V3_INTAKE_ENABLED is False
            print("invalid feature flag safely disabled")
        """)
        assert_child(invalid)

        on_db = directory / "feature-on.db"
        shutil.copy2(REAL_DEMO, on_db)
        migrate_database(on_db, directory / "feature-on-backup.db")
        migrate_pending_database(on_db, directory / "feature-on-pending-backup.db")
        on = run_child(on_db, "true", """
            from app.app import app, V3_INTAKE_ENABLED
            from utils.database import SessionLocal, Patient, PatientAccount, PatientClinicalSnapshot, PendingClinicalIntake, Hospital, allocate_patient_atomically
            from utils.symptom_catalogue import get_catalogue

            assert V3_INTAKE_ENABLED is True
            catalogue = get_catalogue()
            legacy = catalogue.legacy_presentation_for("chest pain")
            unsupported_los = catalogue.legacy_presentation_for("acne")
            nonlegacy = next(item for item in catalogue.presentations if not catalogue.is_legacy_canonical(item.presentation_id))
            contextual = catalogue.legacy_presentation_for("animal bite")
            assert legacy is not None and unsupported_los is not None and nonlegacy is not None and contextual is not None

            client = app.test_client()
            with client.session_transaction() as state:
                state["patient_account_id"] = 1
            intake = client.get("/input")
            assert intake.status_code == 200
            html = intake.get_data(as_text=True)
            assert 'name=\"presentation_ids\"' in html
            assert 'name=\"symptoms\"' not in html
            assert legacy.presentation_id in html

            session = SessionLocal()
            before_patients = session.query(Patient).count()
            before_snapshots = session.query(PatientClinicalSnapshot).count()
            before_pending = session.query(PendingClinicalIntake).count()
            before_name = session.get(PatientAccount, 1).full_name
            session.close()

            invalid = client.post("/predict", data={
                "name": "Should Not Persist",
                "address": "Bengaluru",
                "age": "30",
                "presentation_ids": [nonlegacy.presentation_id],
            })
            assert invalid.status_code == 200
            assert "Automated clinical assessment and hospital allocation were not performed" in invalid.get_data(as_text=True)
            session = SessionLocal()
            assert session.query(Patient).count() == before_patients
            assert session.query(PendingClinicalIntake).count() == before_pending + 1
            assert session.get(PatientAccount, 1).full_name == before_name
            session.close()

            duplicate = client.post("/predict", data={
                "name": "Should Not Persist",
                "address": "Bengaluru",
                "age": "30",
                "presentation_ids": [legacy.presentation_id, legacy.presentation_id],
            })
            assert duplicate.status_code == 400
            assert "Duplicate catalogue presentations" in duplicate.get_data(as_text=True)

            mixed = client.post("/predict", data={
                "name": "Should Not Persist",
                "address": "Bengaluru",
                "age": "30",
                "presentation_ids": [legacy.presentation_id, nonlegacy.presentation_id],
            })
            assert mixed.status_code == 200
            assert "Automated clinical assessment and hospital allocation were not performed" in mixed.get_data(as_text=True)

            contextual_response = client.post("/predict", data={
                "name": "Should Not Persist",
                "address": "Bengaluru",
                "age": "30",
                "presentation_ids": [contextual.presentation_id],
            })
            assert contextual_response.status_code == 200
            assert "CONTEXT_UNCONFIGURED" in contextual_response.get_data(as_text=True)

            unsupported_response = client.post("/predict", data={
                "name": "Should Not Persist",
                "address": "Bengaluru",
                "age": "30",
                "presentation_ids": [unsupported_los.presentation_id],
            })
            assert unsupported_response.status_code == 400
            assert "existing LOS model" in unsupported_response.get_data(as_text=True)

            unknown = client.post("/predict", data={
                "name": "Should Not Persist",
                "address": "Bengaluru",
                "age": "30",
                "presentation_ids": ["not-a-real-presentation"],
            })
            assert unknown.status_code == 400

            successful = client.post("/predict", data={
                "name": "Guarded Legacy Patient",
                "address": "Bengaluru",
                "age": "30",
                "presentation_ids": [legacy.presentation_id],
            })
            assert successful.status_code == 200, successful.get_data(as_text=True)

            session = SessionLocal()
            assert session.query(Patient).count() == before_patients + 1
            assert session.query(PatientClinicalSnapshot).count() == before_snapshots + 1
            assert session.get(PatientAccount, 1).full_name == "Guarded Legacy Patient"
            snapshot = session.query(PatientClinicalSnapshot).one()
            assert snapshot.catalogue_version == catalogue.catalogue_version
            assert snapshot.triage_rule_version is None
            assert snapshot.routing_status == "LEGACY_COMPATIBILITY"
            assert legacy.presentation_id in snapshot.selected_presentation_ids_json
            assert before_name != "Guarded Legacy Patient"
            session.close()

            # An invalid snapshot must roll back both the new patient and the
            # resource reservation in the same transaction.
            session = SessionLocal()
            hospital_before = session.get(Hospital, 2).resources.available_general_beds
            patients_before_failure = session.query(Patient).count()
            session.close()
            failed_id = allocate_patient_atomically(
                hospital_id=2,
                age=30,
                symptoms=["cough"],
                severity_score=1,
                priority="Low",
                department="General Medicine",
                care_level="General",
                predicted_los=1.0,
                requires_ventilator=0,
                requires_oxygen=0,
                patient_account_id=1,
                clinical_snapshot_payload={
                    "catalogue_version": "v3-proposed",
                    "triage_rule_version": None,
                    "selected_presentation_ids_json": "not-json",
                    "presentation_snapshot_json": "[]",
                    "context_answers_json": "{}",
                    "routing_status": "LEGACY_COMPATIBILITY",
                },
            )
            assert failed_id is None
            session = SessionLocal()
            assert session.query(Patient).count() == patients_before_failure
            assert session.get(Hospital, 2).resources.available_general_beds == hospital_before
            session.close()
            print("feature flag ON, validation, guarded legacy path, and snapshot persistence passed")
        """)
        assert_child(on)

        unmigrated_db = directory / "feature-on-unmigrated.db"
        make_unmigrated_copy(REAL_DEMO, unmigrated_db)
        unmigrated = run_child(unmigrated_db, "1", """
            from app.app import app
            from utils.database import SessionLocal, Patient
            from utils.symptom_catalogue import get_catalogue
            client = app.test_client()
            with client.session_transaction() as state:
                state["patient_account_id"] = 1
            presentation = get_catalogue().legacy_presentation_for("chest pain")
            session = SessionLocal()
            before = session.query(Patient).count()
            session.close()
            response = client.post("/predict", data={
                "name": "Should Not Persist",
                "address": "Bengaluru",
                "age": "30",
                "presentation_ids": [presentation.presentation_id],
            })
            assert response.status_code == 400
            assert "snapshot migration has not been applied" in response.get_data(as_text=True)
            session = SessionLocal()
            assert session.query(Patient).count() == before
            session.close()
            print("unmigrated guarded workflow failed closed")
        """)
        assert_child(unmigrated)

    print("Phase 4 application integration tests passed.")


if __name__ == "__main__":
    main()
