"""Isolated Phase 5C expanded-intake and pending-review tests."""
from __future__ import annotations

import os
import hashlib
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import textwrap

ROOT = Path(__file__).resolve().parents[1]
REAL_DEMO = ROOT / "data/mediconnect_real_demo.db"
sys.path.insert(0, str(ROOT))


def protected_files() -> list[Path]:
    paths = [
        ROOT / "data/symptom_catalog_v3_proposed.json",
        ROOT / "data/presentation_department_routing_proposal_v5.csv",
        ROOT / "data/hospital_department_capability_review_v3.csv",
        ROOT / "data/department_catalog_v1.json",
        ROOT / "data/context_question_definitions_v1.json",
        ROOT / "data/triage_rules_v1.json",
        ROOT / "data/patients.csv",
        ROOT / "models/model.pkl",
        ROOT / "data/real_hospitals_manifest_v2.csv",
    ]
    for directory in (ROOT / "data/research_results", ROOT / "data/research_results_v2"):
        if directory.is_dir(): paths.extend(p for p in directory.rglob("*") if p.is_file())
    models = ROOT / "models"
    if models.is_dir(): paths.extend(p for p in models.rglob("*") if p.is_file())
    for name in ("mediconnect.db", "mediconnect_real_demo.db"):
        path = ROOT / "data" / name
        if path.is_file(): paths.append(path)
    return sorted(set(paths))


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_child(database: Path, enabled: str, body: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["MEDICONNECT_DB_PATH"] = str(database)
    env["MEDICONNECT_V3_INTAKE_ENABLED"] = enabled
    script = f"import sys; sys.path.insert(0, {str(ROOT)!r})\n" + textwrap.dedent(body)
    return subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=env, text=True, capture_output=True)


def assert_child(result: subprocess.CompletedProcess[str]) -> None:
    assert result.returncode == 0, result.stdout + "\n" + result.stderr


def make_unmigrated_copy(source: Path, target: Path) -> None:
    """Copy a database while intentionally removing activation tables.

    The canonical real-demo database is now activated; this fixture preserves
    the test's missing-migration scenario without touching the canonical file.
    """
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
    protected_before = {path: file_hash(path) for path in protected_files()}
    from scripts.migrate_phase4_patient_metadata import migrate_database as migrate_snapshot
    from scripts.migrate_phase5_pending_intake import migrate_database as migrate_pending

    with tempfile.TemporaryDirectory() as directory_name:
        directory = Path(directory_name)
        enabled_db = directory / "phase5c-enabled.db"
        shutil.copy2(REAL_DEMO, enabled_db)
        migrate_snapshot(enabled_db, directory / "snapshot-backup.db")
        migrate_pending(enabled_db, directory / "pending-backup.db")
        migrate_pending(enabled_db, directory / "pending-backup-2.db")
        enabled = run_child(enabled_db, "true", """
            import json
            from app.app import app, _v3_catalogue_selection, V3_INTAKE_ENABLED
            from utils.database import SessionLocal, Patient, PatientClinicalSnapshot, PendingClinicalIntake, Hospital
            from utils.symptom_catalogue import get_catalogue

            assert V3_INTAKE_ENABLED is True
            catalogue = get_catalogue()
            assert len(catalogue.presentations) == 1154
            assert len({p.presentation_id for p in catalogue.presentations}) == 1154
            assert len(_v3_catalogue_selection([catalogue.presentations[0].presentation_id])[1]) == 1
            try:
                _v3_catalogue_selection([catalogue.presentations[0].presentation_id] * 2)
                raise AssertionError("duplicate IDs were accepted")
            except ValueError as error:
                assert "Duplicate" in str(error)

            client = app.test_client()
            with client.session_transaction() as state:
                state["patient_account_id"] = 1
            intake = client.get("/input")
            assert intake.status_code == 200
            html = intake.get_data(as_text=True)
            assert html.count('name="presentation_ids"') == 1154
            assert all(p.presentation_id in html for p in catalogue.presentations)

            legacy = catalogue.legacy_presentation_for("chest pain")
            nonlegacy = next(p for p in catalogue.presentations if not catalogue.is_legacy_canonical(p.presentation_id))
            contextual = catalogue.legacy_presentation_for("animal bite")
            assert legacy and nonlegacy and contextual
            session = SessionLocal()
            patients_before = session.query(Patient).count()
            snapshots_before = session.query(PatientClinicalSnapshot).count()
            pending_before = session.query(PendingClinicalIntake).count()
            resources_before = session.get(Hospital, 1).resources.available_general_beds
            session.close()

            unknown = client.post("/predict", data={"name":"Unknown","address":"Bengaluru","age":"30","presentation_ids":["unknown-id"]})
            assert unknown.status_code == 400 and "not in the current catalogue" in unknown.get_data(as_text=True)

            pending = client.post("/predict", data={"name":"Pending","address":"Bengaluru","age":"30","presentation_ids":[nonlegacy.presentation_id]})
            assert pending.status_code == 200
            assert "Automated clinical assessment and hospital allocation were not performed" in pending.get_data(as_text=True)
            session = SessionLocal()
            row = session.query(PendingClinicalIntake).order_by(PendingClinicalIntake.pending_intake_id.desc()).first()
            assert row and row.review_lifecycle_status == "AWAITING_APPROVED_RULES"
            assert row.triage_evaluation_status == "NOT_EVALUATED"
            assert row.routing_status == "NOT_EVALUATED_PENDING_REVIEW"
            assert row.los_compatibility_status == "NOT_EVALUATED"
            assert json.loads(row.selected_presentation_ids_json) == [nonlegacy.presentation_id]
            assert session.query(Patient).count() == patients_before
            assert session.query(PatientClinicalSnapshot).count() == snapshots_before
            assert session.get(Hospital, 1).resources.available_general_beds == resources_before
            session.close()

            mixed = client.post("/predict", data={"name":"Mixed","address":"Bengaluru","age":"30","presentation_ids":[legacy.presentation_id,nonlegacy.presentation_id]})
            assert mixed.status_code == 200
            session = SessionLocal(); row = session.query(PendingClinicalIntake).order_by(PendingClinicalIntake.pending_intake_id.desc()).first()
            assert set(json.loads(row.selected_presentation_ids_json)) == {legacy.presentation_id, nonlegacy.presentation_id}
            assert row.review_lifecycle_status == "AWAITING_APPROVED_RULES"
            session.close()

            contextual_response = client.post("/predict", data={"name":"Context","address":"Bengaluru","age":"30","presentation_ids":[contextual.presentation_id]})
            assert contextual_response.status_code == 200
            session = SessionLocal(); row = session.query(PendingClinicalIntake).order_by(PendingClinicalIntake.pending_intake_id.desc()).first()
            assert row.review_lifecycle_status == "CONTEXT_UNCONFIGURED"
            assert row.routing_status == "CONTEXT_UNCONFIGURED"
            assert "injury_trauma" in row.context_dependencies_json
            session.close()

            legacy_response = client.post("/predict", data={"name":"Legacy","address":"Bengaluru","age":"30","presentation_ids":[legacy.presentation_id]})
            assert legacy_response.status_code == 200
            session = SessionLocal()
            assert session.query(Patient).count() == patients_before + 1
            assert session.query(PatientClinicalSnapshot).count() == snapshots_before + 1
            assert session.query(PendingClinicalIntake).count() == pending_before + 3
            assert session.query(Patient).order_by(Patient.patient_id.desc()).first().status == "ALLOCATED"
            session.close()

            history = client.get("/patient/history")
            assert history.status_code == 200
            assert "Legacy" in history.get_data(as_text=True) or "Patient History" in history.get_data(as_text=True)
            print("enabled catalogue, validation, pending, mixed, context, legacy and lifecycle separation passed")
        """)
        assert_child(enabled)

        # Missing pending migration fails closed and cannot create either a
        # pending row or an allocated Patient.
        unmigrated_db = directory / "phase5c-unmigrated.db"
        make_unmigrated_copy(REAL_DEMO, unmigrated_db)
        unmigrated = run_child(unmigrated_db, "true", """
            from app.app import app
            from utils.database import SessionLocal, Patient
            from utils.symptom_catalogue import get_catalogue
            client=app.test_client()
            with client.session_transaction() as state: state["patient_account_id"] = 1
            p=next(x for x in get_catalogue().presentations if not get_catalogue().is_legacy_canonical(x.presentation_id))
            before=SessionLocal().query(Patient).count()
            response=client.post('/predict',data={'name':'No Migration','address':'Bengaluru','age':'30','presentation_ids':[p.presentation_id]})
            assert response.status_code == 503
            assert 'explicit migration' in response.get_data(as_text=True)
            assert SessionLocal().query(Patient).count() == before
            print('missing pending migration failed closed')
        """)
        assert_child(unmigrated)

        # Flag OFF still exposes only the legacy form contract.
        off_db = directory / "phase5c-off.db"
        shutil.copy2(REAL_DEMO, off_db)
        off = run_child(off_db, "", """
            from app.app import app, V3_INTAKE_ENABLED
            from utils.database import SessionLocal, PendingClinicalIntake
            assert V3_INTAKE_ENABLED is False
            client=app.test_client()
            with client.session_transaction() as state: state['patient_account_id']=1
            html=client.get('/input').get_data(as_text=True)
            assert 'name="symptoms"' in html and 'name="presentation_ids"' not in html
            print('feature flag OFF preserved legacy intake')
        """)
        assert_child(off)

    protected_after = {path: file_hash(path) for path in protected_before}
    assert protected_before == protected_after, "Protected source/model/research/database file changed during tests"
    print("Phase 5C expanded-intake tests passed.")
    print(f"Protected hashes unchanged for {len(protected_before)} files.")


if __name__ == "__main__":
    main()
