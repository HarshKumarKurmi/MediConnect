"""Isolated tests for the Phase 4 patient-metadata migration.

All writes target temporary SQLite files. The canonical operational databases,
research artefacts, and model files are read only for before/after hashes.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.migrate_phase4_patient_metadata import (
    MigrationError,
    SNAPSHOT_TABLE,
    migrate_database,
    restore_backup,
)
from utils.patient_metadata import SnapshotValidationError, validate_snapshot_payload


SYNTHETIC_DATABASE = (ROOT / "data" / "mediconnect.db").resolve()
REAL_DEMO_DATABASE = (ROOT / "data" / "mediconnect_real_demo.db").resolve()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def protected_files() -> list[Path]:
    files = [SYNTHETIC_DATABASE, REAL_DEMO_DATABASE]
    files.extend(
        path
        for directory in (ROOT / "data" / "research_results", ROOT / "data" / "research_results_v2")
        for path in directory.rglob("*")
        if path.is_file()
    )
    files.extend((ROOT / "models").glob("*.pkl"))
    return sorted(set(files))


def tables(path: Path) -> set[str]:
    connection = sqlite3.connect(str(path))
    try:
        return {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
    finally:
        connection.close()


def patient_rows(path: Path) -> list[tuple]:
    connection = sqlite3.connect(str(path))
    try:
        return connection.execute(
            "SELECT * FROM patients ORDER BY patient_id"
        ).fetchall()
    finally:
        connection.close()


def create_legacy_database(path: Path, *, incompatible: bool = False) -> None:
    connection = sqlite3.connect(str(path))
    try:
        if incompatible:
            connection.execute("CREATE TABLE patients (id INTEGER PRIMARY KEY)")
        else:
            connection.executescript(
                """
                CREATE TABLE patients (
                    patient_id INTEGER PRIMARY KEY,
                    age INTEGER NOT NULL,
                    symptoms VARCHAR NOT NULL,
                    severity_score INTEGER NOT NULL,
                    priority VARCHAR NOT NULL,
                    department VARCHAR NOT NULL,
                    care_level VARCHAR NOT NULL,
                    predicted_los FLOAT NOT NULL,
                    requires_ventilator INTEGER NOT NULL,
                    requires_oxygen INTEGER NOT NULL
                );
                INSERT INTO patients VALUES
                    (1, 40, 'chest pain', 8, 'High', 'Cardiology', 'ICU', 4.0, 0, 0),
                    (2, 31, 'cough', 1, 'Low', 'General Medicine', 'General', 1.0, 0, 0);
                """
            )
        connection.commit()
    finally:
        connection.close()


def snapshot_values():
    return validate_snapshot_payload(
        catalogue_version="v3-proposed",
        triage_rule_version=None,
        selected_presentation_ids=["abdominal-pain"],
        presentation_snapshot=[{
            "presentation_id": "abdominal-pain",
            "display_name": "abdominal pain",
        }],
        context_answers={"onset": "today"},
        routing_status="REVIEW_REQUIRED",
    )


def test_migration_and_idempotence(directory: Path) -> None:
    target = directory / "legacy.db"
    create_legacy_database(target)
    before_rows = patient_rows(target)
    backup = migrate_database(target, directory / "legacy-before.db")
    assert backup == (directory / "legacy-before.db").resolve()
    assert SNAPSHOT_TABLE in tables(target)
    assert patient_rows(target) == before_rows

    connection = sqlite3.connect(str(target))
    try:
        columns = {
            row[1]
            for row in connection.execute(f"PRAGMA table_info({SNAPSHOT_TABLE})")
        }
        assert {
            "snapshot_id", "patient_id", "catalogue_version", "triage_rule_version",
            "selected_presentation_ids_json", "presentation_snapshot_json",
            "context_answers_json", "routing_status", "snapshot_created_at",
        } == columns
        assert connection.execute(
            f"SELECT COUNT(*) FROM {SNAPSHOT_TABLE}"
        ).fetchone()[0] == 0
    finally:
        connection.close()

    second_backup = migrate_database(target, directory / "legacy-before-second.db")
    assert second_backup.exists()
    assert patient_rows(target) == before_rows
    assert SNAPSHOT_TABLE in tables(target)


def test_snapshot_constraints(directory: Path) -> None:
    target = directory / "constraints.db"
    create_legacy_database(target)
    migrate_database(target, directory / "constraints-before.db")
    valid = snapshot_values()
    connection = sqlite3.connect(str(target))
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        connection.execute(
            f"""
            INSERT INTO {SNAPSHOT_TABLE} (
                patient_id, catalogue_version, triage_rule_version,
                selected_presentation_ids_json, presentation_snapshot_json,
                context_answers_json, routing_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                1,
                valid["catalogue_version"],
                valid["triage_rule_version"],
                valid["selected_presentation_ids_json"],
                valid["presentation_snapshot_json"],
                valid["context_answers_json"],
                valid["routing_status"],
            ),
        )
        connection.commit()

        for values in (
            (1, "v3", None, "[]", "[]", "{}", "REVIEW"),
            (2, "v3", None, "{}", "[]", "{}", "REVIEW"),
            (2, "v3", None, "[]", "not-json", "{}", "REVIEW"),
            (2, "v3", None, "[]", "[]", "[]", "REVIEW"),
        ):
            try:
                connection.execute(
                    f"INSERT INTO {SNAPSHOT_TABLE} (patient_id, catalogue_version, triage_rule_version, selected_presentation_ids_json, presentation_snapshot_json, context_answers_json, routing_status) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    values,
                )
                connection.commit()
            except sqlite3.IntegrityError:
                connection.rollback()
            else:
                raise AssertionError("Invalid/duplicate snapshot data was accepted")

        try:
            connection.execute(
                f"INSERT INTO {SNAPSHOT_TABLE} (patient_id, catalogue_version, selected_presentation_ids_json, presentation_snapshot_json, context_answers_json, routing_status) VALUES (99, 'v3', '[]', '[]', '{{}}', 'REVIEW')"
            )
            connection.commit()
        except sqlite3.IntegrityError:
            connection.rollback()
        else:
            raise AssertionError("Unknown patient foreign key was accepted")
    finally:
        connection.close()


def test_invalid_schema_and_rollback(directory: Path) -> None:
    incompatible = directory / "incompatible.db"
    create_legacy_database(incompatible, incompatible=True)
    try:
        migrate_database(incompatible, directory / "incompatible-backup.db")
    except MigrationError as error:
        assert "patients table" in str(error)
    else:
        raise AssertionError("Incompatible patients schema should fail")
    assert SNAPSHOT_TABLE not in tables(incompatible)

    target = directory / "rollback.db"
    create_legacy_database(target)
    original_rows = patient_rows(target)
    backup = migrate_database(target, directory / "rollback-backup.db")
    assert SNAPSHOT_TABLE in tables(target)
    restore_backup(target, backup)
    assert SNAPSHOT_TABLE not in tables(target)
    assert patient_rows(target) == original_rows


def test_existing_incompatible_snapshot_schema(directory: Path) -> None:
    target = directory / "bad-snapshot.db"
    create_legacy_database(target)
    connection = sqlite3.connect(str(target))
    try:
        connection.execute("CREATE TABLE patient_clinical_snapshots (snapshot_id INTEGER PRIMARY KEY)")
        connection.commit()
    finally:
        connection.close()
    try:
        migrate_database(target, directory / "bad-snapshot-backup.db")
    except MigrationError as error:
        assert "incompatible" in str(error)
    else:
        raise AssertionError("Existing incompatible snapshot table should fail")


def test_payload_validation() -> None:
    valid = snapshot_values()
    assert valid["catalogue_version"] == "v3-proposed"
    try:
        validate_snapshot_payload(
            catalogue_version="v3-proposed",
            triage_rule_version=None,
            selected_presentation_ids=["duplicate", "duplicate"],
            presentation_snapshot=[{
                "presentation_id": "duplicate",
                "display_name": "duplicate",
            }],
            context_answers={},
            routing_status="REVIEW_REQUIRED",
        )
    except SnapshotValidationError:
        pass
    else:
        raise AssertionError("Duplicate presentation IDs should fail validation")


def test_canonical_paths_rejected() -> None:
    for path in (SYNTHETIC_DATABASE, REAL_DEMO_DATABASE):
        try:
            migrate_database(path)
        except MigrationError as error:
            assert "canonical operational database" in str(error)
        else:
            raise AssertionError(f"Canonical database was accepted: {path}")


def test_import_has_no_side_effect(directory: Path) -> None:
    target = directory / "import-only.db"
    create_legacy_database(target)
    before = patient_rows(target)
    environment = os.environ.copy()
    environment["MEDICONNECT_DB_PATH"] = str(target)
    result = subprocess.run(
        [sys.executable, "-c", "import scripts.migrate_phase4_patient_metadata"],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert SNAPSHOT_TABLE not in tables(target)
    assert patient_rows(target) == before


def main() -> None:
    before_hashes = {path: sha256(path) for path in protected_files()}
    with tempfile.TemporaryDirectory() as temporary_directory:
        directory = Path(temporary_directory)
        test_migration_and_idempotence(directory)
        test_snapshot_constraints(directory)
        test_invalid_schema_and_rollback(directory)
        test_existing_incompatible_snapshot_schema(directory)
        test_payload_validation()
        test_canonical_paths_rejected()
        test_import_has_no_side_effect(directory)
    after_hashes = {path: sha256(path) for path in before_hashes}
    assert after_hashes == before_hashes, "Operational DB, model, or research artefact changed"
    print("Phase 4 patient metadata migration tests passed.")
    print("Temporary migration, idempotence, constraints, rollback, rejection, import-safety, and protected-hash checks passed.")


if __name__ == "__main__":
    main()

