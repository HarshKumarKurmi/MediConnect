"""Explicit additive migration for Phase 5C pending clinical intakes.

The script never runs on import, never imports the application/database
modules, refuses both canonical operational databases unless the CLI receives
an exact role/path match, an explicit backup path, and the deliberate
``--authorize-operational-migration`` flag, creates no historical rows, and
keeps a SQLite backup that can be restored with ``--restore-backup``.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import sqlite3
import uuid

ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC = (ROOT / "data/mediconnect.db").resolve()
REAL_DEMO = (ROOT / "data/mediconnect_real_demo.db").resolve()
TABLE = "pending_clinical_intakes"
REQUIRED_COLUMNS = {
    "pending_intake_id", "review_submission_id", "patient_account_id",
    "full_name", "address", "age", "selected_presentation_ids_json",
    "presentation_snapshot_json", "context_dependencies_json",
    "context_answers_json", "catalogue_version", "triage_evaluation_status",
    "routing_status", "los_compatibility_status", "review_lifecycle_status",
    "submitted_at",
}


class MigrationError(RuntimeError):
    pass


def target_path(
    value: str | Path,
    *,
    database_role: str | None = None,
    authorize_operational: bool = False,
) -> Path:
    raw = Path(value).expanduser()
    if raw.is_symlink():
        raise MigrationError(f"Refusing symlink database target: {raw}")
    target = raw.resolve(strict=False)
    canonical_roles = {"synthetic": SYNTHETIC, "real_demo": REAL_DEMO}
    if target in canonical_roles.values():
        if not authorize_operational:
            raise MigrationError(f"Refusing canonical operational database: {target}")
        if database_role not in canonical_roles:
            raise MigrationError(
                "Operational migration requires --database-role synthetic or real_demo."
            )
        if target != canonical_roles[database_role]:
            raise MigrationError(
                "Database path does not exactly match the declared operational role: "
                f"{database_role} -> {canonical_roles[database_role]}"
            )
    elif authorize_operational:
        raise MigrationError(
            "Operational authorization may target only an exact canonical database path."
        )
    if not target.is_file():
        raise MigrationError(f"Database target does not exist: {target}")
    return target


def backup_path(value: str | Path | None, target: Path) -> Path:
    if value is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        value = target.with_name(f"{target.name}.phase5c-backup-{stamp}-{uuid.uuid4().hex[:8]}.db")
    raw = Path(value).expanduser()
    if raw.is_symlink():
        raise MigrationError(f"Refusing symlink backup path: {raw}")
    backup = raw.resolve(strict=False)
    if backup == target or backup in {SYNTHETIC, REAL_DEMO} or backup.exists():
        raise MigrationError(f"Invalid or existing backup path: {backup}")
    backup.parent.mkdir(parents=True, exist_ok=True)
    return backup


def sqlite_backup(source: Path, destination: Path) -> None:
    src = sqlite3.connect(f"file:{source.as_posix()}?mode=ro", uri=True)
    dst = sqlite3.connect(str(destination))
    try:
        src.backup(dst)
        dst.commit()
    except Exception:
        if destination.exists():
            destination.unlink()
        raise
    finally:
        src.close(); dst.close()


def table_names(connection: sqlite3.Connection) -> set[str]:
    return {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def validate_existing(connection: sqlite3.Connection) -> None:
    if "patients" not in table_names(connection):
        raise MigrationError("Target must contain the existing patients table.")
    if "patient_accounts" not in table_names(connection):
        raise MigrationError("Target must contain the existing patient_accounts table.")
    if TABLE not in table_names(connection):
        return
    columns = {row[1] for row in connection.execute(f"PRAGMA table_info({TABLE})")}
    if columns != REQUIRED_COLUMNS:
        raise MigrationError(f"Existing {TABLE} schema is incompatible.")


def create_table(connection: sqlite3.Connection) -> None:
    connection.execute(f"""
        CREATE TABLE {TABLE} (
            pending_intake_id INTEGER PRIMARY KEY AUTOINCREMENT,
            review_submission_id VARCHAR(64) NOT NULL UNIQUE,
            patient_account_id INTEGER REFERENCES patient_accounts(patient_account_id),
            full_name VARCHAR(200) NOT NULL CHECK(length(trim(full_name)) BETWEEN 1 AND 200),
            address VARCHAR(500) NOT NULL CHECK(length(trim(address)) BETWEEN 1 AND 500),
            age INTEGER NOT NULL CHECK(age BETWEEN 1 AND 120),
            selected_presentation_ids_json TEXT NOT NULL CHECK(json_valid(selected_presentation_ids_json) AND json_type(selected_presentation_ids_json)='array'),
            presentation_snapshot_json TEXT NOT NULL CHECK(json_valid(presentation_snapshot_json) AND json_type(presentation_snapshot_json)='array'),
            context_dependencies_json TEXT NOT NULL CHECK(json_valid(context_dependencies_json) AND json_type(context_dependencies_json)='array'),
            context_answers_json TEXT NOT NULL CHECK(json_valid(context_answers_json) AND json_type(context_answers_json)='object'),
            catalogue_version VARCHAR(64) NOT NULL,
            triage_evaluation_status VARCHAR(64) NOT NULL,
            routing_status VARCHAR(64) NOT NULL,
            los_compatibility_status VARCHAR(64) NOT NULL,
            review_lifecycle_status VARCHAR(64) NOT NULL,
            submitted_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)
    connection.execute(f"CREATE INDEX ix_pending_clinical_intakes_patient_account_id ON {TABLE}(patient_account_id)")


def migrate_database(
    db_path: str | Path,
    backup: str | Path | None = None,
    *,
    database_role: str | None = None,
    authorize_operational: bool = False,
) -> Path:
    if authorize_operational and backup is None:
        raise MigrationError(
            "Operational migration requires an explicitly supplied backup path."
        )
    target = target_path(
        db_path,
        database_role=database_role,
        authorize_operational=authorize_operational,
    )
    destination = backup_path(backup, target)
    sqlite_backup(target, destination)
    connection = sqlite3.connect(str(target), timeout=10)
    try:
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("SELECT json_valid('null')")
        validate_existing(connection)
        connection.execute("BEGIN IMMEDIATE")
        if TABLE not in table_names(connection):
            create_table(connection)
        else:
            validate_existing(connection)
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
    return destination


def restore_backup(
    db_path: str | Path,
    backup: str | Path,
    *,
    database_role: str | None = None,
    authorize_operational: bool = False,
) -> None:
    target = target_path(
        db_path,
        database_role=database_role,
        authorize_operational=authorize_operational,
    )
    source = Path(backup).expanduser().resolve(strict=False)
    if source in {SYNTHETIC, REAL_DEMO} or not source.is_file() or Path(backup).expanduser().is_symlink():
        raise MigrationError(f"Unsafe or missing backup: {source}")
    temporary = target.with_name(f"{target.name}.restore-{uuid.uuid4().hex}.db")
    try:
        sqlite_backup(source, temporary)
        os.replace(temporary, target)
    finally:
        if temporary.exists(): temporary.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", required=True)
    parser.add_argument("--backup-path")
    parser.add_argument("--restore-backup", action="store_true")
    parser.add_argument(
        "--database-role",
        choices=("synthetic", "real_demo"),
        help="Required with operational authorization; must match the exact canonical path.",
    )
    parser.add_argument(
        "--authorize-operational-migration",
        action="store_true",
        help="Explicitly authorize a migration of one canonical operational database.",
    )
    args = parser.parse_args()
    try:
        if args.restore_backup:
            if not args.backup_path: raise MigrationError("--restore-backup requires --backup-path")
            restore_backup(
                args.db_path,
                args.backup_path,
                database_role=args.database_role,
                authorize_operational=args.authorize_operational_migration,
            )
            print("Restored backup.")
        else:
            backup = migrate_database(
                args.db_path,
                args.backup_path,
                database_role=args.database_role,
                authorize_operational=args.authorize_operational_migration,
            )
            print(f"Migrated explicit target; backup: {backup}")
    except (MigrationError, OSError, sqlite3.DatabaseError) as error:
        raise SystemExit(f"ERROR: {error}") from error


if __name__ == "__main__":
    main()
