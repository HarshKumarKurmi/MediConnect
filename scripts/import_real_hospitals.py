"""Import the approved real-hospital manifest into an explicit target DB.

The importer never targets the live synthetic database by default and never
copies its operational state. Missing real category capacities are represented
by explicit synthetic development capacities, with field-level provenance
recorded so they cannot be mistaken for sourced hospital facts.
"""

from datetime import datetime
import argparse
import math
from pathlib import Path
import sys
from urllib.parse import urlparse

import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.database import (
    Base,
    SYNTHETIC_DATABASE_PATH,
    Hospital,
    HospitalDepartment,
    HospitalFieldProvenance,
    HospitalResource,
    migrate_real_hospital_schema,
)


MANIFEST_PATH = PROJECT_ROOT / "data" / "real_hospitals_manifest_v2.csv"

EXPECTED_HOSPITALS = {
    "REAL-01": "Apollo Hospitals Bannerghatta Road",
    "REAL-02": "Apollo Speciality Hospital Jayanagar",
    "REAL-03": "Apollo Hospitals Sheshadripuram",
    "REAL-04": "Aster CMI Hospital",
    "REAL-05": "Fortis Hospital Bannerghatta Road",
    "REAL-06": "Fortis Hospital Cunningham Road",
    "REAL-07": "Ramaiah Memorial Hospital",
    "REAL-08": "BGS Gleneagles Global Hospital Kengeri",
    "REAL-09": "Sakra World Hospital",
    "REAL-10": "Mazumdar Shaw Medical Centre",
    "REAL-11": "Manipal Hospital Old Airport Road",
}

# Explicit development-only capacity fallbacks. These are not claims about
# the real facilities. Sourced category values in the manifest take priority.
SYNTHETIC_CATEGORY_CAPACITIES = {
    "REAL-01": (260, 60, 30),
    "REAL-02": (110, 25, 15),
    "REAL-03": (150, 40, 10),
    "REAL-04": (370, 90, 40),
    "REAL-05": (210, 50, 24),
    "REAL-06": (70, 36, 13),
    "REAL-07": (305, 150, 45),
    "REAL-08": (340, 80, 30),
    "REAL-09": (260, 60, 30),
    "REAL-10": (300, 70, 30),
    "REAL-11": (450, 100, 50),
}

# Explicit development-only equipment and availability state. Values are
# keyed by the manifest identity, never by row position or old hospital ID.
SYNTHETIC_OPERATIONAL_STATE = {
    "REAL-01": {"general": 220, "icu": 48, "emergency": 22, "ventilators": 8, "oxygen": 24},
    "REAL-02": {"general": 92, "icu": 20, "emergency": 11, "ventilators": 5, "oxygen": 14},
    "REAL-03": {"general": 128, "icu": 28, "emergency": 7, "ventilators": 6, "oxygen": 18},
    "REAL-04": {"general": 315, "icu": 70, "emergency": 28, "ventilators": 12, "oxygen": 36},
    "REAL-05": {"general": 176, "icu": 38, "emergency": 17, "ventilators": 8, "oxygen": 26},
    "REAL-06": {"general": 58, "icu": 27, "emergency": 9, "ventilators": 5, "oxygen": 14},
    "REAL-07": {"general": 260, "icu": 120, "emergency": 32, "ventilators": 14, "oxygen": 42},
    "REAL-08": {"general": 285, "icu": 64, "emergency": 24, "ventilators": 13, "oxygen": 38},
    "REAL-09": {"general": 218, "icu": 46, "emergency": 24, "ventilators": 10, "oxygen": 30},
    "REAL-10": {"general": 252, "icu": 56, "emergency": 24, "ventilators": 11, "oxygen": 34},
    "REAL-11": {"general": 365, "icu": 82, "emergency": 40, "ventilators": 16, "oxygen": 48},
}

DEPARTMENT_MAPPINGS = {
    "Internal Medicine": "General Medicine",
    "Cardiac Sciences": "Cardiology",
    "Neurology & Neurosurgery": "Neurology",
    "Accident & Emergency": "Emergency",
    "Pulmonology": "Pulmonology",
    "Gastroenterology": "Gastroenterology",
}

REQUIRED_COLUMNS = {
    "hospital_id", "hospital_name", "branch_name", "address", "latitude",
    "longitude", "total_beds", "total_general_beds", "total_icu_beds",
    "total_emergency_beds", "operation_theatres", "departments",
    "emergency_service", "total_beds_qualifier", "source_url", "source_type",
    "verified_at", "notes", "research_status",
}


def _missing(value):
    return value is None or (isinstance(value, float) and math.isnan(value))


def _integer(value, field_name, *, required=False):
    if _missing(value):
        if required:
            raise ValueError(f"{field_name} is required.")
        return None
    numeric_value = float(value)
    if not math.isfinite(numeric_value) or not numeric_value.is_integer():
        raise ValueError(f"{field_name} must be an integer.")
    return int(numeric_value)


def _coordinate(value, field_name, minimum, maximum):
    if _missing(value):
        return None
    numeric_value = float(value)
    if not math.isfinite(numeric_value) or not minimum <= numeric_value <= maximum:
        raise ValueError(f"{field_name} must be between {minimum} and {maximum}.")
    return numeric_value


def _required_text(value, field_name):
    if _missing(value) or not str(value).strip():
        raise ValueError(f"{field_name} is required.")
    return str(value).strip()


def normalize_departments(source_value):
    """Normalize only the explicitly approved department mappings."""
    if _missing(source_value) or not str(source_value).strip():
        raise ValueError("departments is required.")

    normalized = []
    for source_name in str(source_value).split(";"):
        source_name = source_name.strip()
        if not source_name:
            continue
        department_name = DEPARTMENT_MAPPINGS.get(source_name, source_name)
        if department_name not in [item[1] for item in normalized]:
            normalized.append((source_name, department_name))
    if not normalized:
        raise ValueError("departments must contain at least one value.")
    return normalized


def validate_manifest(manifest_path=MANIFEST_PATH):
    manifest_path = Path(manifest_path)
    dataframe = pd.read_csv(manifest_path, dtype={"hospital_id": str})
    missing_columns = REQUIRED_COLUMNS - set(dataframe.columns)
    if missing_columns:
        raise ValueError(f"Manifest is missing columns: {sorted(missing_columns)}")
    if len(dataframe) != len(EXPECTED_HOSPITALS):
        raise ValueError("Manifest must contain exactly 11 hospitals.")
    if dataframe["hospital_id"].duplicated().any():
        raise ValueError("Manifest contains duplicate hospital IDs.")
    if dataframe["hospital_name"].duplicated().any():
        raise ValueError("Manifest contains duplicate hospital names.")

    actual = dict(zip(dataframe["hospital_id"], dataframe["hospital_name"]))
    if actual != EXPECTED_HOSPITALS:
        raise ValueError("Manifest hospital IDs/names do not match the approved set.")

    for _, row in dataframe.iterrows():
        external_id = row["hospital_id"]
        _required_text(row["branch_name"], f"{external_id} branch_name")
        _required_text(row["address"], f"{external_id} address")
        source_url = _required_text(row["source_url"], f"{external_id} source_url")
        _required_text(row["source_type"], f"{external_id} source_type")
        if urlparse(source_url).scheme not in {"http", "https"}:
            raise ValueError(f"{external_id} has an invalid source URL.")
        try:
            verified_at = datetime.fromisoformat(str(row["verified_at"]))
        except ValueError as error:
            raise ValueError(f"{external_id} has an invalid verified_at date.") from error
        if not verified_at:
            raise ValueError(f"{external_id} requires verified_at.")

        latitude = _coordinate(row["latitude"], f"{external_id} latitude", -90, 90)
        longitude = _coordinate(row["longitude"], f"{external_id} longitude", -180, 180)
        if (latitude is None) != (longitude is None):
            raise ValueError(f"{external_id} must provide both coordinates or neither.")

        total_beds = _integer(row["total_beds"], f"{external_id} total_beds", required=True)
        if total_beds <= 0:
            raise ValueError(f"{external_id} total_beds must be positive.")
        qualifier = str(row["total_beds_qualifier"]).strip()
        if qualifier not in {"exact", "lower_bound"}:
            raise ValueError(f"{external_id} has an unsupported total_beds_qualifier.")

        supplied_categories = []
        for field_name in ("total_general_beds", "total_icu_beds", "total_emergency_beds"):
            value = _integer(row[field_name], f"{external_id} {field_name}")
            if value is not None:
                if value <= 0 or value > total_beds:
                    raise ValueError(f"{external_id} {field_name} is outside valid bounds.")
                supplied_categories.append(value)
        if all(not _missing(row[field]) for field in (
            "total_general_beds", "total_icu_beds", "total_emergency_beds"
        )) and sum(supplied_categories) != total_beds:
            raise ValueError(f"{external_id} supplied category capacities do not sum to total_beds.")

        operation_theatres = _integer(row["operation_theatres"], f"{external_id} operation_theatres")
        if operation_theatres is not None and operation_theatres < 0:
            raise ValueError(f"{external_id} operation_theatres cannot be negative.")
        normalize_departments(row["departments"])

    return dataframe


def _capacity_values(row):
    external_id = row["hospital_id"]
    fallback = SYNTHETIC_CATEGORY_CAPACITIES[external_id]
    values = []
    origins = []
    for index, field_name in enumerate((
        "total_general_beds", "total_icu_beds", "total_emergency_beds"
    )):
        value = _integer(row[field_name], f"{external_id} {field_name}")
        if value is None:
            value = fallback[index]
            origins.append("SYNTHETIC_DEVELOPMENT")
        else:
            origins.append("SOURCE_BACKED")
        values.append(value)
    if sum(values) != _integer(row["total_beds"], f"{external_id} total_beds", required=True):
        raise ValueError(
            f"{external_id} capacity representation must sum to its numeric total_beds bound."
        )
    return values, origins


def _upsert_provenance(session, hospital, field_name, value_origin, row, notes):
    record = session.query(HospitalFieldProvenance).filter_by(
        hospital_id=hospital.hospital_id,
        field_name=field_name,
    ).first()
    if record is None:
        record = HospitalFieldProvenance(
            hospital_id=hospital.hospital_id,
            field_name=field_name,
        )
        session.add(record)
    record.value_origin = value_origin
    record.source_url = str(row["source_url"]) if value_origin == "SOURCE_BACKED" else None
    if value_origin == "SOURCE_BACKED":
        record.source_type = str(row["source_type"])
        record.verified_at = datetime.fromisoformat(str(row["verified_at"]))
    elif value_origin == "SYNTHETIC_DEVELOPMENT":
        record.source_type = "synthetic development initialization"
        record.verified_at = None
    else:
        record.source_type = "not available in manifest"
        record.verified_at = None
    record.notes = notes


def _resource_state(external_id):
    try:
        state = SYNTHETIC_OPERATIONAL_STATE[external_id]
    except KeyError as error:
        raise ValueError(f"No synthetic operational mapping exists for {external_id}.") from error
    return state


def import_real_hospitals(manifest_path=MANIFEST_PATH, database_path=None):
    """Import the approved manifest into a fresh or previously imported target."""
    if database_path is None:
        raise ValueError("A target --database path is required; the live database is never a default target.")

    target_path = Path(database_path).resolve()
    if target_path == SYNTHETIC_DATABASE_PATH.resolve():
        raise ValueError("Refusing to import into data/mediconnect.db.")
    target_path.parent.mkdir(parents=True, exist_ok=True)

    dataframe = validate_manifest(manifest_path)
    target_engine = create_engine(
        f"sqlite:///{target_path}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=target_engine)
    migrate_real_hospital_schema(target_engine)
    Base.metadata.create_all(bind=target_engine)
    TargetSession = sessionmaker(bind=target_engine, autoflush=False, autocommit=False)
    session = TargetSession()

    try:
        existing = session.query(Hospital).all()
        existing_external_ids = {hospital.external_branch_id for hospital in existing}
        if None in existing_external_ids:
            raise ValueError("Target contains hospitals without external branch IDs.")
        unexpected = existing_external_ids - set(EXPECTED_HOSPITALS)
        if unexpected:
            raise ValueError(f"Target contains unapproved hospital IDs: {sorted(unexpected)}")

        for _, row in dataframe.iterrows():
            external_id = row["hospital_id"]
            hospital = session.query(Hospital).filter(
                Hospital.external_branch_id == external_id
            ).first()
            if hospital is None:
                hospital = Hospital(external_branch_id=external_id)
                session.add(hospital)

            hospital.hospital_name = row["hospital_name"]
            hospital.branch_name = row["branch_name"]
            hospital.address = row["address"]
            hospital.latitude = _coordinate(row["latitude"], f"{external_id} latitude", -90, 90)
            hospital.longitude = _coordinate(row["longitude"], f"{external_id} longitude", -180, 180)
            hospital.total_beds = _integer(row["total_beds"], f"{external_id} total_beds", required=True)
            hospital.emergency_service = None if _missing(row["emergency_service"]) else row["emergency_service"]
            hospital.total_beds_qualifier = row["total_beds_qualifier"]
            hospital.source_url = row["source_url"]
            hospital.source_type = row["source_type"]
            hospital.verified_at = datetime.fromisoformat(str(row["verified_at"]))
            hospital.notes = row["notes"]
            hospital.research_status = row["research_status"]
            session.flush()

            capacities, capacity_origins = _capacity_values(row)
            operational = _resource_state(external_id)
            resources = hospital.resources
            if resources is None:
                resources = HospitalResource(hospital_id=hospital.hospital_id)
                session.add(resources)
                resources.available_general_beds = operational["general"]
                resources.available_icu_beds = operational["icu"]
                resources.available_emergency_beds = operational["emergency"]
                resources.ventilators_available = operational["ventilators"]
                resources.oxygen_units = operational["oxygen"]
            resources.total_general_beds = capacities[0]
            resources.total_icu_beds = capacities[1]
            resources.total_emergency_beds = capacities[2]
            resources.total_ventilators = operational["ventilators"]
            resources.total_oxygen_units = operational["oxygen"]
            if _missing(row["operation_theatres"]):
                if resources.operation_theatres is None:
                    resources.operation_theatres = None
            else:
                resources.operation_theatres = _integer(
                    row["operation_theatres"], f"{external_id} operation_theatres"
                )

            if not (
                0 <= resources.available_general_beds <= resources.total_general_beds
                and 0 <= resources.available_icu_beds <= resources.total_icu_beds
                and 0 <= resources.available_emergency_beds <= resources.total_emergency_beds
                and 0 <= resources.ventilators_available <= resources.total_ventilators
                and 0 <= resources.oxygen_units <= resources.total_oxygen_units
            ):
                raise ValueError(f"Synthetic operational state for {external_id} violates capacity bounds.")

            session.query(HospitalDepartment).filter_by(
                hospital_id=hospital.hospital_id
            ).delete(synchronize_session=False)
            for source_name, normalized_name in normalize_departments(row["departments"]):
                session.add(HospitalDepartment(
                    hospital_id=hospital.hospital_id,
                    department_name=normalized_name,
                    source_department_name=source_name,
                ))

            for field_name in ("hospital_name", "branch_name", "address", "departments", "total_beds"):
                _upsert_provenance(session, hospital, field_name, "SOURCE_BACKED", row, "Manifest source-backed static field.")
            for field_name, origin in zip(
                ("total_general_beds", "total_icu_beds", "total_emergency_beds"),
                capacity_origins,
            ):
                note = (
                    "Explicitly supplied by the manifest."
                    if origin == "SOURCE_BACKED"
                    else "Missing in manifest; explicit synthetic development capacity, not a hospital claim."
                )
                _upsert_provenance(session, hospital, field_name, origin, row, note)
            ot_origin = "SOURCE_BACKED" if not _missing(row["operation_theatres"]) else "UNAVAILABLE"
            ot_note = (
                "Manifest operation-theatre value."
                if ot_origin == "SOURCE_BACKED"
                else "Operation-theatre count is not available in the manifest; no value was inferred."
            )
            _upsert_provenance(session, hospital, "operation_theatres", ot_origin, row, ot_note)
            if not _missing(row["latitude"]):
                _upsert_provenance(session, hospital, "latitude", "SOURCE_BACKED", row, "Manifest coordinate pair.")
                _upsert_provenance(session, hospital, "longitude", "SOURCE_BACKED", row, "Manifest coordinate pair.")

        session.commit()
        return target_path
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
        target_engine.dispose()


def main():
    parser = argparse.ArgumentParser(description="Import approved real hospital data into a target SQLite database.")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--database", type=Path, required=True)
    args = parser.parse_args()
    target = import_real_hospitals(args.manifest, args.database)
    print(f"Imported {len(EXPECTED_HOSPITALS)} real hospitals into {target}")


if __name__ == "__main__":
    main()
