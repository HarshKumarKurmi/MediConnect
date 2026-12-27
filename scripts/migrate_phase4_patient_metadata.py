"""Explicit, additive migration for future patient clinical snapshots.

This script never runs on import, never imports the application/database
modules, and refuses both canonical operational databases unless the CLI
receives an exact role/path match, an explicit backup path, and the deliberate
``--authorize-operational-migration`` flag. It creates only the
``patient_clinical_snapshots`` table and never inserts historical rows.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
import uuid


ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_DATABASE = (ROOT / "data" / "mediconnect.db").resolve()
REAL_DEMO_DATABASE = (ROOT / "data" / "mediconnect_real_demo.db").resolve()
SNAPSHOT_TABLE = "patient_clinical_snapshots"
REQUIRED_SNAPSHOT_COLUMNS = {
    "snapshot_id", "patient_id", "catalogue_version", "triage_rule_version",
    "selected_presentation_ids_json", "presentation_snapshot_json",
    "context_answers_json", "routing_status", "snapshot_created_at",
}


class MigrationError(RuntimeError):
    """Raised when a Phase 4 migration target is unsafe or incompatible."""


def _normal_target(
    path: str | Path,
    *,
    database_role: str | None = None,
    authorize_operational: bool = False,
) -> Path:
    raw = Path(path).expanduser()
    if raw.is_symlink():
        raise MigrationError(f"Refusing a symlink database target: {raw}")
    candidate = raw.resolve(strict=False)
    canonical_roles = {
        "synthetic": SYNTHETIC_DATABASE,
        "real_demo": REAL_DEMO_DATABASE,
    }
    if candidate in canonical_roles.values():
        if not authorize_operational:
            raise MigrationError(
                "Refusing to operate on canonical operational database: "
                f"{candidate}"
            )
        if database_role not in canonical_roles:
            raise MigrationError(
                "Operational migration requires --database-role synthetic or real_demo."
            )
        if candidate != canonical_roles[database_role]:
            raise MigrationError(
                "Database path does not exactly match the declared operational role: "
                f"{database_role} -> {canonical_roles[database_role]}"
            )
    elif authorize_operational:
        raise MigrationError(
            "Operational authorization may target only an exact canonical database path."
        )
    if not candidate.is_file():
        raise MigrationError(f"Database target does not exist: {candidate}")
    return candidate


def _normal_backup(path: str | Path, target: Path) -> Path:
    raw = Path(path).expanduser()
    if raw.is_symlink():
        raise MigrationError(f"Refusing a symlink backup path: {raw}")
    backup = raw.resolve(strict=False)
    if backup == target or backup in {SYNTHETIC_DATABASE, REAL_DEMO_DATABASE}:
        raise MigrationError(f"Invalid backup path: {backup}")
    if backup.exists():
        raise MigrationError(f"Refusing to overwrite existing backup: {backup}")
    backup.parent.mkdir(parents=True, exist_ok=True)
    return backup


def _default_backup_path(target: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return target.with_name(
        f"{target.name}.phase4-backup-{stamp}-{uuid.uuid4().hex[:8]}.db"
    )


def _backup_database(target: Path, backup: Path) -> None:
    source = sqlite3.connect(f"file:{target.as_posix()}?mode=ro", uri=True)
    destination = sqlite3.connect(str(backup))
    try:
        source.backup(destination)
        destination.commit()
    except Exception:
        destination.close()
        if backup.exists():
            backup.unlink()
        raise
    finally:
        source.close()
        destination.close()


def _table_names(connection: sqlite3.Connection) -> set[str]:
    return {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }


def _require_patients_schema(connection: sqlite3.Connection) -> None:
    if "patients" not in _table_names(connection):
        raise MigrationError("Target must contain the existing patients table.")
    columns = connection.execute("PRAGMA table_info(patients)").fetchall()
    primary_keys = [row for row in columns if row[5] == 1]
    if len(primary_keys) != 1 or primary_keys[0][1] != "patient_id":
        raise MigrationError(
            "Incompatible patients table: expected a single patient_id primary key."
        )


def _validate_existing_snapshot_schema(connection: sqlite3.Connection) -> None:
    columns = {
        row[1]
        for row in connection.execute(f"PRAGMA table_info({SNAPSHOT_TABLE})")
    }
    if columns != REQUIRED_SNAPSHOT_COLUMNS:
        missing = sorted(REQUIRED_SNAPSHOT_COLUMNS - columns)
        extra = sorted(columns - REQUIRED_SNAPSHOT_COLUMNS)
        raise MigrationError(
            f"Existing {SNAPSHOT_TABLE} schema is incompatible; missing={missing}, extra={extra}."
        )
    foreign_keys = connection.execute(
        f"PRAGMA foreign_key_list({SNAPSHOT_TABLE})"
    ).fetchall()
    if not any(row[2] == "patients" and row[4] == "patient_id" for row in foreign_keys):
        raise MigrationError(
            f"Existing {SNAPSHOT_TABLE} table lacks the patient_id foreign key."
        )
    indexes = connection.execute(f"PRAGMA index_list({SNAPSHOT_TABLE})").fetchall()
    if not any(row[2] for row in indexes):
        raise MigrationError(
            f"Existing {SNAPSHOT_TABLE} table lacks a uniqueness index for patient_id."
        )


def _create_snapshot_table(connection: sqlite3.Connection) -> None:
    connection.execute(
        f"""
        CREATE TABLE {SNAPSHOT_TABLE} (
            snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER NOT NULL UNIQUE
                REFERENCES patients(patient_id) ON DELETE CASCADE,
            catalogue_version VARCHAR(64) NOT NULL
                CHECK (length(trim(catalogue_version)) BETWEEN 1 AND 64),
            triage_rule_version VARCHAR(64)
                CHECK (triage_rule_version IS NULL
                       OR length(trim(triage_rule_version)) BETWEEN 1 AND 64),
            selected_presentation_ids_json TEXT NOT NULL
                CHECK (length(selected_presentation_ids_json) <= 300000
                       AND json_valid(selected_presentation_ids_json)
                       AND json_type(selected_presentation_ids_json) = 'array'),
            presentation_snapshot_json TEXT NOT NULL
                CHECK (length(presentation_snapshot_json) <= 300000
                       AND json_valid(presentation_snapshot_json)
                       AND json_type(presentation_snapshot_json) = 'array'),
            context_answers_json TEXT NOT NULL
                CHECK (length(context_answers_json) <= 200000
                       AND json_valid(context_answers_json)
                       AND json_type(context_answers_json) = 'object'),
            routing_status VARCHAR(64) NOT NULL
                CHECK (length(trim(routing_status)) BETWEEN 1 AND 64),
            snapshot_created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )


def migrate_database(
    db_path: str | Path,
    backup_path: str | Path | None = None,
    *,
    database_role: str | None = None,
    authorize_operational: bool = False,
) -> Path:
    """Migrate one target and return its backup path.

    Canonical operational paths remain refused unless the caller supplies the
    exact role and an explicit authorization flag. Temporary-copy callers keep
    the original safe behavior.
    """
    if authorize_operational and backup_path is None:
        raise MigrationError(
            "Operational migration requires an explicitly supplied backup path."
        )
    target = _normal_target(
        db_path,
        database_role=database_role,
        authorize_operational=authorize_operational,
    )
    backup = _normal_backup(backup_path, target) if backup_path else _normal_backup(_default_backup_path(target), target)

    _backup_database(target, backup)
    connection = sqlite3.connect(str(target), timeout=10)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            connection.execute("SELECT json_valid('null')")
        except sqlite3.DatabaseError as error:
            raise MigrationError(
                "Target SQLite build lacks the JSON1 functions required by the snapshot schema."
            ) from error
        _require_patients_schema(connection)
        connection.execute("BEGIN IMMEDIATE")
        if SNAPSHOT_TABLE in _table_names(connection):
            _validate_existing_snapshot_schema(connection)
        else:
            _create_snapshot_table(connection)
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
    return backup


def restore_backup(
    db_path: str | Path,
    backup_path: str | Path,
    *,
    database_role: str | None = None,
    authorize_operational: bool = False,
) -> None:
    """Restore a previously generated backup atomically to an explicit target."""
    target = _normal_target(
        db_path,
        database_role=database_role,
        authorize_operational=authorize_operational,
    )
    backup = Path(backup_path).expanduser().resolve(strict=False)
    if backup in {SYNTHETIC_DATABASE, REAL_DEMO_DATABASE}:
        raise MigrationError(f"Refusing a canonical database as backup: {backup}")
    if not backup.is_file() or Path(backup_path).expanduser().is_symlink():
        raise MigrationError(f"Backup does not exist or is unsafe: {backup}")

    temporary = target.with_name(f"{target.name}.restore-{uuid.uuid4().hex}.db")
    try:
        _backup_database(backup, temporary)
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()
        for suffix in ("-wal", "-shm"):
            sidecar = Path(str(temporary) + suffix)
            if sidecar.exists():
                sidecar.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", required=True, help="Explicit non-canonical SQLite copy")
    parser.add_argument("--backup-path", help="Backup path; otherwise a timestamped path is generated")
    parser.add_argument("--restore-backup", action="store_true", help="Restore --backup-path instead of migrating")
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
            if not args.backup_path:
                raise MigrationError("--restore-backup requires --backup-path")
            restore_backup(
                args.db_path,
                args.backup_path,
                database_role=args.database_role,
                authorize_operational=args.authorize_operational_migration,
            )
            print(f"Restored backup {Path(args.backup_path).resolve()} to {Path(args.db_path).resolve()}")
        else:
            backup = migrate_database(
                args.db_path,
                args.backup_path,
                database_role=args.database_role,
                authorize_operational=args.authorize_operational_migration,
            )
            print(f"Migrated {Path(args.db_path).resolve()}")
            print(f"Backup: {backup}")
    except (MigrationError, OSError, sqlite3.DatabaseError) as error:
        raise SystemExit(f"ERROR: {error}") from error


if __name__ == "__main__":
    main()

