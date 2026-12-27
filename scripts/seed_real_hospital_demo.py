"""Build the isolated, synthetic-operational real-hospital demo database.

This command deliberately keeps all database imports in the worker process.  A
parent process validates the destination and approved CSV inputs first, then a
temporary SQLite file is built and atomically installed only after validation.
It can never silently fall back to ``data/mediconnect.db``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import uuid
from datetime import datetime


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PROFILE_PATH = DATA_DIR / "real_hospital_demo_resources_proposed_v2.csv"
MAPPING_PATH = DATA_DIR / "real_hospital_department_mapping_proposed_v1.csv"
MASTER_PATH = DATA_DIR / "real_hospitals_static_master_proposed_v1.csv"
FIELD_AUDIT_PATH = DATA_DIR / "real_hospitals_field_audit_v1.csv"
MAP_PATH = DATA_DIR / "real_hospitals_map_v2.csv"
EXPECTED_IDS = [f"REAL-{number:02d}" for number in range(1, 12)]
CANONICAL_DEPARTMENTS = {
    "Cardiology", "Pulmonology", "Neurology", "Gastroenterology",
    "General Medicine", "Ophthalmology", "ENT", "Orthopedics",
    "Dermatology", "Urology", "Endocrinology", "Mental Health",
    "Emergency Medicine", "Gynecology", "Pediatrics",
}


def _read_csv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _require_inputs():
    for path in (PROFILE_PATH, MAPPING_PATH, MASTER_PATH, FIELD_AUDIT_PATH, MAP_PATH):
        if not path.is_file():
            raise RuntimeError(f"Required approved input is missing: {path}")
    profile = _read_csv(PROFILE_PATH)
    mapping = _read_csv(MAPPING_PATH)
    master = _read_csv(MASTER_PATH)
    field_audit = _read_csv(FIELD_AUDIT_PATH)
    coordinate_map = _read_csv(MAP_PATH)
    by_id = {}
    for label, rows in (("profile", profile), ("master", master), ("map", coordinate_map)):
        ids = [row.get("hospital_id", "") for row in rows]
        if set(ids) != set(EXPECTED_IDS) or len(ids) != len(EXPECTED_IDS):
            raise RuntimeError(f"{label} must contain REAL-01 through REAL-11 exactly once")
        by_id[label] = {row["hospital_id"]: row for row in rows}
    if len(mapping) != 123:
        raise RuntimeError(f"Expected 123 department mappings, found {len(mapping)}")
    if {row["hospital_id"] for row in mapping} != set(EXPECTED_IDS):
        raise RuntimeError("Department mapping contains an unexpected hospital ID")
    if not field_audit:
        raise RuntimeError("Field audit is empty; provenance cannot be seeded")

    for hospital_id, row in by_id["profile"].items():
        map_row = by_id["map"][hospital_id]
        for field in ("latitude", "longitude"):
            if row[field] != map_row[field]:
                raise RuntimeError(f"{hospital_id}: profile/map mismatch for {field}")
        if row["coordinate_verification_status"] != map_row["verification_status"]:
            raise RuntimeError(f"{hospital_id}: profile/map mismatch for coordinate status")
        total = int(row["total_beds_simulation_baseline"])
        categories = [int(row[name]) for name in (
            "total_general_beds_sim", "total_icu_beds_sim", "total_emergency_beds_sim"
        )]
        if min(categories) <= 0 or int(row["allocator_category_sum"]) != sum(categories):
            raise RuntimeError(f"{hospital_id}: invalid allocator category capacities")
        hdu = int(row.get("unmodelled_hdu_beds") or 0)
        if sum(categories) > total or sum(categories) + hdu != total:
            raise RuntimeError(f"{hospital_id}: category/HDU accounting is invalid")
        for available, capacity in (
            ("available_general_beds_initial", "total_general_beds_sim"),
            ("available_icu_beds_initial", "total_icu_beds_sim"),
            ("available_emergency_beds_initial", "total_emergency_beds_sim"),
            ("ventilators_available_initial", "total_ventilators_sim"),
            ("oxygen_units_available_initial", "total_oxygen_units_sim"),
        ):
            value = int(row[available])
            if value < 0 or value > int(row[capacity]):
                raise RuntimeError(f"{hospital_id}: {available} is outside its capacity")
        departments = [item.strip() for item in row["departments_available_runtime"].split(";") if item.strip()]
        if not departments or not set(departments).issubset(CANONICAL_DEPARTMENTS):
            raise RuntimeError(f"{hospital_id}: invalid canonical department set")
        doctor_counts = json.loads(row["doctor_counts_sim"])
        if set(doctor_counts) != set(departments):
            raise RuntimeError(f"{hospital_id}: doctor keys do not match departments")

    mapping_by_id = {hospital_id: [] for hospital_id in EXPECTED_IDS}
    mapped_canonical = set()
    for row in mapping:
        if row["canonical_department"] not in CANONICAL_DEPARTMENTS:
            raise RuntimeError(f"Unknown canonical department: {row['canonical_department']}")
        if row["provision_runtime"].upper() == "YES":
            mapping_by_id[row["hospital_id"]].append(row["canonical_department"])
            mapped_canonical.add(row["canonical_department"])
    if mapped_canonical != CANONICAL_DEPARTMENTS:
        raise RuntimeError("Department mapping does not cover all 15 canonical triage keys")
    for hospital_id, row in by_id["profile"].items():
        expected = set(item.strip() for item in row["departments_available_runtime"].split(";") if item.strip())
        if set(mapping_by_id[hospital_id]) != expected:
            raise RuntimeError(f"{hospital_id}: mapping/profile department mismatch")
    return profile, mapping, master, field_audit, coordinate_map, by_id


def _target_path(raw: str) -> Path:
    if not raw:
        raise RuntimeError("An explicit --target path is required")
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    candidate = candidate.resolve(strict=False)
    data_root = DATA_DIR.resolve()
    if candidate == (DATA_DIR / "mediconnect.db").resolve():
        raise RuntimeError("Refusing to target the live synthetic database")
    if candidate.parent != data_root:
        raise RuntimeError(f"Demo target must be directly under {data_root}")
    if candidate.suffix.lower() != ".db" or not candidate.name.startswith("mediconnect_real_demo"):
        raise RuntimeError("Demo target must be a mediconnect_real_demo*.db file")
    if candidate.is_symlink():
        raise RuntimeError("Refusing a symlink demo target")
    return candidate


def _as_int(value, default=None):
    return default if value in (None, "") else int(float(value))


def _as_float(value):
    return None if value in (None, "") else float(value)


def _as_datetime(value):
    return None if value in (None, "") else datetime.strptime(value, "%Y-%m-%d")


def _provenance(session, HospitalFieldProvenance, hospital_id, field_name,
                value_origin, source_url=None, source_type=None,
                verified_at=None, notes=None):
    record = session.query(HospitalFieldProvenance).filter_by(
        hospital_id=hospital_id, field_name=field_name
    ).first()
    if record is None:
        record = HospitalFieldProvenance(hospital_id=hospital_id, field_name=field_name)
        session.add(record)
    record.value_origin = value_origin
    record.source_url = source_url
    record.source_type = source_type
    record.verified_at = verified_at
    record.notes = notes


def _worker(database_path: Path, password: str):
    # The environment is set before importing utils.database, whose module
    # initialization resolves and migrates the selected SQLite path.
    os.environ["MEDICONNECT_DB_PATH"] = str(database_path)
    database_path.touch(exist_ok=True)
    from werkzeug.security import generate_password_hash
    from utils.database import (
        Base, Hospital, HospitalAccount, HospitalDepartment, HospitalDoctor,
        HospitalFieldProvenance, HospitalResource, Patient, PatientAccount,
        SessionLocal, engine, migrate_real_hospital_schema,
    )

    profile, mapping, master, field_audit, coordinate_map, by_id = _require_inputs()
    Base.metadata.create_all(bind=engine)
    migrate_real_hospital_schema(engine)
    session = SessionLocal()
    try:
        if session.query(Hospital).count() or session.query(Patient).count() or session.query(PatientAccount).count():
            raise RuntimeError("Worker target is not empty; use a fresh target or --rebuild")
        mapping_by_id = {hospital_id: [] for hospital_id in EXPECTED_IDS}
        for row in mapping:
            if row["provision_runtime"].upper() == "YES":
                mapping_by_id[row["hospital_id"]].append(row)
        audit_by_field = {}
        for row in field_audit:
            audit_by_field.setdefault((row["hospital_id"], row["field_name"]), row)
        master_by_id = {row["hospital_id"]: row for row in master}

        for profile_row in profile:
            external_id = profile_row["hospital_id"]
            master_row = master_by_id[external_id]
            map_row = by_id["map"][external_id]
            hospital = Hospital(
                hospital_name=master_row["hospital_name"],
                latitude=_as_float(map_row["latitude"]),
                longitude=_as_float(map_row["longitude"]),
                total_beds=int(profile_row["total_beds_simulation_baseline"]),
                external_branch_id=external_id,
                branch_name=master_row["branch_name"],
                address=master_row["address"],
                emergency_service=master_row["emergency_service"],
                total_beds_qualifier=profile_row["total_beds_qualifier"],
                source_url=master_row["source_url"],
                source_type="REAL_REFERENCE_LAYER",
                verified_at=_as_datetime(master_row.get("verified_at")),
                notes=master_row.get("notes"),
                research_status=(
                    f"identity={master_row.get('identity_verification_status') or 'UNKNOWN'}; "
                    f"capacity={master_row.get('capacity_verification_status') or 'UNKNOWN'}; "
                    f"coordinates={map_row.get('verification_status') or 'UNKNOWN'}"
                ),
                coordinate_verification_status=map_row["verification_status"],
            )
            session.add(hospital)
            session.flush()

            resource = HospitalResource(
                hospital_id=hospital.hospital_id,
                available_general_beds=int(profile_row["available_general_beds_initial"]),
                available_icu_beds=int(profile_row["available_icu_beds_initial"]),
                available_emergency_beds=int(profile_row["available_emergency_beds_initial"]),
                total_general_beds=int(profile_row["total_general_beds_sim"]),
                total_icu_beds=int(profile_row["total_icu_beds_sim"]),
                total_emergency_beds=int(profile_row["total_emergency_beds_sim"]),
                ventilators_available=int(profile_row["ventilators_available_initial"]),
                oxygen_units=int(profile_row["oxygen_units_available_initial"]),
                total_ventilators=int(profile_row["total_ventilators_sim"]),
                total_oxygen_units=int(profile_row["total_oxygen_units_sim"]),
                operation_theatres=_as_int(profile_row.get("operation_theatres_runtime_initial")),
                hospital_load=0.0,
                avg_waiting_time_minutes=0,
                patient_queue_length=0,
            )
            session.add(resource)

            departments = mapping_by_id[external_id]
            doctor_counts = json.loads(profile_row["doctor_counts_sim"])
            for department_row in departments:
                canonical = department_row["canonical_department"]
                session.add(HospitalDepartment(
                    hospital_id=hospital.hospital_id,
                    department_name=canonical,
                    source_department_name=department_row["raw_source_wording"],
                ))
                session.add(HospitalDoctor(
                    hospital_id=hospital.hospital_id,
                    specialization=canonical,
                    doctor_count=int(doctor_counts[canonical]),
                ))

            account = HospitalAccount(
                hospital_id=hospital.hospital_id,
                password_hash=generate_password_hash(password),
            )
            session.add(account)

            verified_at = _as_datetime(master_row.get("verified_at"))
            base_source = master_row.get("source_url")
            base_type = master_row.get("identity_verification_status") or "REFERENCE"
            for field_name, value_origin, source_url, notes in (
                ("hospital_name", "VERIFIED_OFFICIAL", base_source, "Static identity reference."),
                ("branch_name", "VERIFIED_OFFICIAL", base_source, "Static branch identity reference."),
                ("address", "VERIFIED_OFFICIAL", base_source, "Static address reference."),
                ("total_beds", master_row.get("capacity_verification_status") or "REFERENCE", base_source, profile_row["total_beds_basis"]),
                ("total_beds_qualifier", "QUALIFIED_OR_LOWER_BOUND", base_source, profile_row["total_beds_qualifier"]),
                ("latitude", "VERIFIED_SECONDARY", map_row.get("source_url"), "Approved map coordinate; not an operational measurement."),
                ("longitude", "VERIFIED_SECONDARY", map_row.get("source_url"), "Approved map coordinate; not an operational measurement."),
                ("coordinate_verification_status", map_row["verification_status"], map_row.get("source_url"), "Coordinate audit status preserved."),
                ("departments", "DERIVED_FROM_SOURCE", base_source, "Canonical department keys are mapped from the approved evidence matrix."),
                ("resources", "SYNTHETIC", None, profile_row["provenance_notes"]),
                ("equipment", "SYNTHETIC", None, "Synthetic demonstration capacity and availability."),
            ):
                audit = audit_by_field.get((external_id, field_name))
                _provenance(
                    session, HospitalFieldProvenance, hospital.hospital_id,
                    field_name, value_origin,
                    source_url=source_url or (audit or {}).get("source_url"),
                    source_type=(
                        "SECONDARY_GEOGRAPHIC"
                        if field_name in {"latitude", "longitude", "coordinate_verification_status"}
                        else base_type
                    ),
                    verified_at=verified_at,
                    notes=notes,
                )
            for department_row in departments:
                _provenance(
                    session, HospitalFieldProvenance, hospital.hospital_id,
                    f"department:{department_row['canonical_department']}",
                    department_row["evidence_status"],
                    source_url=department_row.get("source_url"),
                    source_type=department_row.get("source_type"),
                    verified_at=verified_at,
                    notes=department_row.get("mapping_rationale"),
                )
            source_fact_fields = (
                ("source_general_beds", "source_general_value", "source_general_evidence", "source_general_derivation"),
                ("source_icu_beds", "source_icu_value", "source_icu_evidence", "source_icu_derivation"),
                ("source_emergency_beds", "source_emergency_value", "source_emergency_evidence", "source_emergency_derivation"),
                ("source_hdu_beds", "source_hdu_value", "source_hdu_evidence", "source_hdu_derivation"),
                ("source_operation_theatres", "operation_theatres_source_value", None, "operation_theatres_source_value"),
            )
            for field_name, value_field, evidence_field, derivation_field in source_fact_fields:
                if profile_row.get(value_field) not in (None, ""):
                    _provenance(
                        session, HospitalFieldProvenance, hospital.hospital_id,
                        field_name,
                        (profile_row.get(evidence_field) if evidence_field else None) or "VERIFIED_OFFICIAL",
                        source_url=base_source,
                        source_type=base_type,
                        verified_at=verified_at,
                        notes=(
                            f"value={profile_row.get(value_field)}; "
                            f"{profile_row.get(derivation_field) or 'Source-backed fact preserved separately.'}"
                        ),
                    )

        session.commit()
        if session.query(Hospital).count() != 11:
            raise RuntimeError("Seeding did not create exactly 11 hospitals")
        if session.query(Patient).count() or session.query(PatientAccount).count():
            raise RuntimeError("Demo seed unexpectedly created patient data")
        for hospital in session.query(Hospital).all():
            if hospital.resources is None or not hospital.departments:
                raise RuntimeError(f"Incomplete seeded record for {hospital.external_branch_id}")
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
        engine.dispose()


def _remove_sqlite_sidecars(path: Path):
    for suffix in ("-wal", "-shm"):
        sidecar = Path(str(path) + suffix)
        if sidecar.exists():
            sidecar.unlink()


def _checkpoint_sqlite(path: Path):
    connection = sqlite3.connect(str(path), timeout=5)
    try:
        connection.execute("PRAGMA wal_checkpoint(FULL)")
    finally:
        connection.close()


def _run_parent(target: Path, password: str, rebuild: bool):
    _require_inputs()
    if target.exists() and not rebuild:
        raise RuntimeError("Target exists; pass --rebuild to replace it safely")
    if target.exists() and target.is_symlink():
        raise RuntimeError("Refusing to replace a symlink target")

    temp_path = DATA_DIR / f"mediconnect_real_demo_build_{uuid.uuid4().hex}.db"
    backup_path = None
    try:
        temp_path.touch()
        command = [
            sys.executable, str(Path(__file__).resolve()), "--worker",
            "--database", str(temp_path), "--hospital-password", password,
        ]
        env = os.environ.copy()
        env["MEDICONNECT_DB_PATH"] = str(temp_path)
        env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        completed = subprocess.run(command, cwd=PROJECT_ROOT, env=env, text=True)
        if completed.returncode:
            raise RuntimeError(f"Demo worker failed with exit code {completed.returncode}")
        _remove_sqlite_sidecars(temp_path)
        if target.exists():
            _checkpoint_sqlite(target)
            backup_path = target.with_name(
                target.name
                + f".backup-{datetime.now().strftime('%Y%m%d%H%M%S')}-"
                + uuid.uuid4().hex[:8]
            )
            if backup_path.exists() or backup_path.is_symlink():
                raise RuntimeError("Refusing to overwrite an existing backup path")
            shutil.copy2(target, backup_path)
            _remove_sqlite_sidecars(target)
        os.replace(temp_path, target)
        print(f"Installed isolated real-hospital demo database: {target}")
        if backup_path:
            print(f"Previous target backed up to: {backup_path}")
    finally:
        if temp_path.exists():
            temp_path.unlink()
        _remove_sqlite_sidecars(temp_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", help="Explicit demo SQLite target under data/")
    parser.add_argument("--hospital-password", help="Local demo password (never stored in plaintext)")
    parser.add_argument("--rebuild", action="store_true", help="Back up and replace an existing demo target")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--database", help=argparse.SUPPRESS)
    args = parser.parse_args()
    password = args.hospital_password or os.environ.get("MEDICONNECT_DEMO_HOSPITAL_PASSWORD", "")
    if not password:
        raise SystemExit("Provide --hospital-password or MEDICONNECT_DEMO_HOSPITAL_PASSWORD")
    try:
        if args.worker:
            if not args.database:
                raise RuntimeError("Worker database path is missing")
            database = _target_path(args.database)
            _worker(database, password)
        else:
            target = _target_path(args.target)
            _run_parent(target, password, args.rebuild)
    except Exception as error:
        raise SystemExit(f"ERROR: {error}") from error


if __name__ == "__main__":
    main()
