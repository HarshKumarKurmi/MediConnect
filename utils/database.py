from pathlib import Path
from datetime import datetime
import os
import sqlite3

from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    Float,
    String,
    ForeignKey,
    DateTime,
    Index,
    inspect,
    text,
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker
from sqlalchemy.orm import deferred


# --------------------------------------------------
# DATABASE LOCATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SYNTHETIC_DATABASE_PATH = PROJECT_ROOT / "data" / "mediconnect.db"
REAL_DEMO_DATABASE_PATH = PROJECT_ROOT / "data" / "mediconnect_real_demo.db"
DATABASE_SELECTION_SOURCE = (
    "explicit override"
    if os.environ.get("MEDICONNECT_DB_PATH", "").strip()
    else "default"
)


def _has_real_schema(database_path):
    """Inspect a selected SQLite file without opening it through SQLAlchemy."""
    try:
        uri = f"file:{database_path.as_posix()}?mode=ro"
        connection = sqlite3.connect(uri, uri=True)
        try:
            tables = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            columns = {
                row[1]
                for row in connection.execute("PRAGMA table_info(hospitals)")
            }
            return "hospitals" in tables and "external_branch_id" in columns
        finally:
            connection.close()
    except sqlite3.Error:
        return False


def _resolve_database_path():
    """Resolve the process-start database selection safely.

    The isolated real-hospital demonstration database is the default. An
    explicitly selected database must already exist; database creation remains
    the responsibility of the approved seeder/import workflow.
    """
    configured_path = os.environ.get("MEDICONNECT_DB_PATH", "").strip()
    if not configured_path:
        selected_path = REAL_DEMO_DATABASE_PATH.resolve()
    else:
        selected_path = Path(configured_path).expanduser()
        if not selected_path.is_absolute():
            selected_path = PROJECT_ROOT / selected_path
        selected_path = selected_path.resolve()

    if not selected_path.is_file():
        selection_label = (
            "default real-hospital demonstration database"
            if not configured_path
            else "MEDICONNECT_DB_PATH target"
        )
        raise RuntimeError(
            f"The {selection_label} does not exist: {selected_path}. "
            "Create/prepare the database before starting MediConnect; "
            "the application will not fall back to data/mediconnect.db."
        )

    return selected_path


DATABASE_PATH = _resolve_database_path()
if DATABASE_PATH.resolve() == SYNTHETIC_DATABASE_PATH.resolve():
    DATABASE_MODE = "synthetic"
elif _has_real_schema(DATABASE_PATH):
    DATABASE_MODE = "real_demo"
else:
    DATABASE_MODE = "external"
IS_EXTERNAL_DATABASE = DATABASE_MODE != "synthetic"

DATABASE_URL = f"sqlite:///{DATABASE_PATH}"


# --------------------------------------------------
# DATABASE SETUP
# --------------------------------------------------

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False}
)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False
)

Base = declarative_base()

print(
    "[MediConnect] Database mode: "
    f"{DATABASE_MODE}; path: {DATABASE_PATH}; "
    f"selection: {DATABASE_SELECTION_SOURCE}"
)


# --------------------------------------------------
# HOSPITAL TABLE
# --------------------------------------------------

class Hospital(Base):
    __tablename__ = "hospitals"

    hospital_id = Column(Integer, primary_key=True)
    hospital_name = Column(String, nullable=False)

    # Coordinates are optional for sourced records whose research is still
    # incomplete. Existing synthetic records continue to have coordinates.
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)

    total_beds = Column(Integer, nullable=False)

    # Real-data identity/provenance fields. They are deferred so the existing
    # synthetic database remains readable until the real-data migration is
    # explicitly applied to a target database.
    external_branch_id = deferred(Column(String, nullable=True, unique=True))
    branch_name = deferred(Column(String, nullable=True))
    address = deferred(Column(String, nullable=True))
    emergency_service = deferred(Column(String, nullable=True))
    total_beds_qualifier = deferred(Column(String, nullable=True))
    source_url = deferred(Column(String, nullable=True))
    source_type = deferred(Column(String, nullable=True))
    verified_at = deferred(Column(DateTime, nullable=True))
    notes = deferred(Column(String, nullable=True))
    research_status = deferred(Column(String, nullable=True))
    coordinate_verification_status = deferred(Column(String, nullable=True))

    # Relationships
    resources = relationship(
        "HospitalResource",
        back_populates="hospital",
        uselist=False,
        cascade="all, delete-orphan"
    )

    departments = relationship(
        "HospitalDepartment",
        back_populates="hospital",
        cascade="all, delete-orphan"
    )

    doctors = relationship(
        "HospitalDoctor",
        back_populates="hospital",
        cascade="all, delete-orphan"
    )

    provenance = relationship(
        "HospitalFieldProvenance",
        back_populates="hospital",
        cascade="all, delete-orphan",
    )


# --------------------------------------------------
# HOSPITAL RESOURCE TABLE
# --------------------------------------------------

class HospitalResource(Base):
    __tablename__ = "hospital_resources"

    resource_id = Column(Integer, primary_key=True)

    hospital_id = Column(
        Integer,
        ForeignKey("hospitals.hospital_id"),
        nullable=False,
        unique=True
    )

    available_general_beds = Column(Integer, nullable=False, default=0)
    available_icu_beds = Column(Integer, nullable=False, default=0)
    available_emergency_beds = Column(Integer, nullable=False, default=0)

    total_general_beds = Column(Integer, nullable=False)
    total_icu_beds = Column(Integer, nullable=False)
    total_emergency_beds = Column(Integer, nullable=False)

    ventilators_available = Column(Integer, nullable=False, default=0)
    oxygen_units = Column(Integer, nullable=False, default=0)
    total_ventilators = Column(Integer, nullable=False)
    total_oxygen_units = Column(Integer, nullable=False)
    # Some real manifests do not publish theatre counts. New real-data target
    # databases can preserve that unknown value as NULL; existing synthetic
    # rows remain unchanged.
    operation_theatres = Column(Integer, nullable=True, default=None)

    # Legacy fields retained for compatibility with existing SQLite data.
    # Runtime code derives these values from current resources and patients.
    hospital_load = Column(Float, nullable=False, default=0.0)
    avg_waiting_time_minutes = Column(Integer, nullable=False, default=0)
    patient_queue_length = Column(Integer, nullable=False, default=0)

    hospital = relationship(
        "Hospital",
        back_populates="resources"
    )


# --------------------------------------------------
# HOSPITAL DEPARTMENT TABLE
# --------------------------------------------------

class HospitalDepartment(Base):
    __tablename__ = "hospital_departments"

    department_id = Column(Integer, primary_key=True)

    hospital_id = Column(
        Integer,
        ForeignKey("hospitals.hospital_id"),
        nullable=False
    )

    department_name = Column(String, nullable=False)
    source_department_name = deferred(Column(String, nullable=True))

    hospital = relationship(
        "Hospital",
        back_populates="departments"
    )


# --------------------------------------------------
# HOSPITAL DOCTOR TABLE
# --------------------------------------------------

class HospitalDoctor(Base):
    __tablename__ = "hospital_doctors"

    doctor_id = Column(Integer, primary_key=True)

    hospital_id = Column(
        Integer,
        ForeignKey("hospitals.hospital_id"),
        nullable=False
    )

    specialization = Column(String, nullable=False)
    doctor_count = Column(Integer, nullable=False, default=0)

    hospital = relationship(
        "Hospital",
        back_populates="doctors"
    )


class HospitalFieldProvenance(Base):
    """Small field-level provenance record for sourced hospital attributes."""

    __tablename__ = "hospital_field_provenance"
    __table_args__ = (
        Index(
            "ix_hospital_field_provenance_hospital_field",
            "hospital_id",
            "field_name",
            unique=True,
        ),
    )

    provenance_id = Column(Integer, primary_key=True, autoincrement=True)
    hospital_id = Column(
        Integer,
        ForeignKey("hospitals.hospital_id"),
        nullable=False,
    )
    field_name = Column(String, nullable=False)
    value_origin = Column(String, nullable=False)
    source_url = Column(String, nullable=True)
    source_type = Column(String, nullable=True)
    verified_at = Column(DateTime, nullable=True)
    notes = Column(String, nullable=True)

    hospital = relationship("Hospital", back_populates="provenance")


# --------------------------------------------------
# PATIENT ACCOUNT TABLE
# --------------------------------------------------

class PatientAccount(Base):
    __tablename__ = "patient_accounts"
    __table_args__ = (
        Index("ix_patient_accounts_email", "email", unique=True),
    )

    patient_account_id = Column(Integer, primary_key=True, autoincrement=True)
    # Optional for legacy accounts created before profile fields existed.
    full_name = Column(String, nullable=True)
    address = Column(String, nullable=True)
    email = Column(String, nullable=False)
    password_hash = Column(String, nullable=False)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)

    patients = relationship(
        "Patient",
        back_populates="patient_account",
    )


class HospitalAccount(Base):
    """Demo/operator credential record, separate from the hospital entity."""

    __tablename__ = "hospital_accounts"
    __table_args__ = (
        Index("ix_hospital_accounts_hospital_id", "hospital_id", unique=True),
    )

    hospital_account_id = Column(Integer, primary_key=True, autoincrement=True)
    hospital_id = Column(
        Integer,
        ForeignKey("hospitals.hospital_id"),
        nullable=False,
        unique=True,
    )
    password_hash = Column(String, nullable=False)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)

# --------------------------------------------------
# PATIENT TABLE
# --------------------------------------------------

class Patient(Base):
    __tablename__ = "patients"

    patient_id = Column(Integer, primary_key=True, autoincrement=True)

    age = Column(Integer, nullable=False)
    symptoms = Column(String, nullable=False)

    severity_score = Column(Integer, nullable=False)
    priority = Column(String, nullable=False)

    department = Column(String, nullable=False)
    care_level = Column(String, nullable=False)

    predicted_los = Column(Float, nullable=False)

    requires_ventilator = Column(Integer, nullable=False, default=0)
    requires_oxygen = Column(Integer, nullable=False, default=0)

    status = Column(String, nullable=False, default="ALLOCATED")
    allocated_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    admitted_at = Column(DateTime, nullable=True)
    discharged_at = Column(DateTime, nullable=True)
    cancelled_at = Column(DateTime, nullable=True)

    # Optional hospital-entered clinical record details. These are not used
    # by triage, prediction, allocation, or lifecycle transitions.
    clinical_tests = Column(String, nullable=True)
    clinical_notes = Column(String, nullable=True)

    allocated_hospital_id = Column(
        Integer,
        ForeignKey("hospitals.hospital_id"),
        nullable=True
    )

    patient_account_id = Column(
        Integer,
        ForeignKey("patient_accounts.patient_account_id"),
        nullable=True,
        index=True,
    )

    hospital = relationship("Hospital")
    patient_account = relationship(
        "PatientAccount",
        back_populates="patients",
    )
    clinical_snapshot = relationship(
        "PatientClinicalSnapshot",
        back_populates="patient",
        uselist=False,
        cascade="all, delete-orphan",
    )


class PatientClinicalSnapshot(Base):
    """Optional Phase 4 intake metadata; migration is explicit and external."""

    __tablename__ = "patient_clinical_snapshots"
    __table_args__ = (
        Index("ix_patient_clinical_snapshots_patient_id", "patient_id", unique=True),
    )

    snapshot_id = Column(Integer, primary_key=True, autoincrement=True)
    patient_id = Column(
        Integer,
        ForeignKey("patients.patient_id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    catalogue_version = Column(String(64), nullable=False)
    triage_rule_version = Column(String(64), nullable=True)
    selected_presentation_ids_json = Column(String, nullable=False)
    presentation_snapshot_json = Column(String, nullable=False)
    context_answers_json = Column(String, nullable=False)
    routing_status = Column(String(64), nullable=False)
    snapshot_created_at = Column(DateTime, nullable=False, default=datetime.utcnow)

    patient = relationship("Patient", back_populates="clinical_snapshot")


class PendingClinicalIntake(Base):
    """Unallocated intake submitted for explicit clinical review.

    This table is deliberately outside the allocated Patient/snapshot model.
    Its migration is explicit and is never run from application startup.
    """

    __tablename__ = "pending_clinical_intakes"
    __table_args__ = (
        Index("ix_pending_clinical_intakes_review_submission_id", "review_submission_id", unique=True),
        Index("ix_pending_clinical_intakes_patient_account_id", "patient_account_id"),
    )

    pending_intake_id = Column(Integer, primary_key=True, autoincrement=True)
    review_submission_id = Column(String(64), nullable=False)
    patient_account_id = Column(
        Integer,
        ForeignKey("patient_accounts.patient_account_id"),
        nullable=True,
    )
    full_name = Column(String(200), nullable=False)
    address = Column(String(500), nullable=False)
    age = Column(Integer, nullable=False)
    selected_presentation_ids_json = Column(String, nullable=False)
    presentation_snapshot_json = Column(String, nullable=False)
    context_dependencies_json = Column(String, nullable=False)
    context_answers_json = Column(String, nullable=False)
    catalogue_version = Column(String(64), nullable=False)
    triage_evaluation_status = Column(String(64), nullable=False)
    routing_status = Column(String(64), nullable=False)
    los_compatibility_status = Column(String(64), nullable=False)
    review_lifecycle_status = Column(String(64), nullable=False)
    submitted_at = Column(DateTime, nullable=False, default=datetime.utcnow)

# --------------------------------------------------
# CREATE TABLES
# --------------------------------------------------

def create_database():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Clinical snapshots and pending-review intakes are deliberately excluded:
    # their explicit, backed-up migrations are controlled activation boundaries.
    application_tables = [
        table
        for table in Base.metadata.sorted_tables
        if table.name not in {
            PatientClinicalSnapshot.__tablename__,
            PendingClinicalIntake.__tablename__,
        }
    ]
    Base.metadata.create_all(bind=engine, tables=application_tables)
    migrate_patient_lifecycle_schema()
    if DATABASE_MODE == "synthetic":
        migrate_hospital_capacity_schema()
        migrate_hospital_equipment_capacity_schema()
    migrate_patient_auth_schema()
    migrate_patient_profile_schema()
    migrate_patient_clinical_record_schema()


def migrate_patient_lifecycle_schema():
    """Add lifecycle columns to an existing SQLite patient table safely."""
    inspector = inspect(engine)

    if "patients" not in inspector.get_table_names():
        return

    existing_columns = {
        column["name"]
        for column in inspector.get_columns("patients")
    }

    migrations = {
        "status": "ALTER TABLE patients ADD COLUMN status VARCHAR NOT NULL DEFAULT 'ALLOCATED'",
        "allocated_at": "ALTER TABLE patients ADD COLUMN allocated_at DATETIME",
        "admitted_at": "ALTER TABLE patients ADD COLUMN admitted_at DATETIME",
        "discharged_at": "ALTER TABLE patients ADD COLUMN discharged_at DATETIME",
        "cancelled_at": "ALTER TABLE patients ADD COLUMN cancelled_at DATETIME",
    }

    with engine.begin() as connection:
        for column_name, statement in migrations.items():
            if column_name not in existing_columns:
                connection.execute(text(statement))


def migrate_patient_auth_schema():
    """Create patient accounts and add an optional patient ownership link."""
    inspector = inspect(engine)

    if "patient_accounts" not in inspector.get_table_names():
        PatientAccount.__table__.create(bind=engine, checkfirst=True)
    # IF NOT EXISTS also covers databases created before this index was added,
    # without attaching a second Index object to the declarative metadata.
    with engine.begin() as connection:
        connection.execute(text(
            "CREATE UNIQUE INDEX IF NOT EXISTS ix_patient_accounts_email "
            "ON patient_accounts (email)"
        ))

    inspector = inspect(engine)
    if "patients" not in inspector.get_table_names():
        return

    existing_columns = {
        column["name"]
        for column in inspector.get_columns("patients")
    }

    if "patient_account_id" not in existing_columns:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "ALTER TABLE patients ADD COLUMN patient_account_id INTEGER "
                    "REFERENCES patient_accounts(patient_account_id)"
                )
            )

    with engine.begin() as connection:
        connection.execute(text(
            "CREATE INDEX IF NOT EXISTS ix_patients_patient_account_id "
            "ON patients (patient_account_id)"
        ))


def migrate_patient_profile_schema():
    """Add optional profile fields to existing patient accounts idempotently."""
    inspector = inspect(engine)
    if "patient_accounts" not in inspector.get_table_names():
        return

    existing_columns = {
        column["name"]
        for column in inspector.get_columns("patient_accounts")
    }
    migrations = {
        "full_name": "ALTER TABLE patient_accounts ADD COLUMN full_name VARCHAR",
        "address": "ALTER TABLE patient_accounts ADD COLUMN address VARCHAR",
    }
    with engine.begin() as connection:
        for column_name, statement in migrations.items():
            if column_name not in existing_columns:
                connection.execute(text(statement))


def migrate_patient_clinical_record_schema():
    """Add optional hospital-entered clinical record fields idempotently."""
    inspector = inspect(engine)
    if "patients" not in inspector.get_table_names():
        return

    existing_columns = {
        column["name"]
        for column in inspector.get_columns("patients")
    }
    migrations = {
        "clinical_tests": (
            "ALTER TABLE patients ADD COLUMN clinical_tests VARCHAR"
        ),
        "clinical_notes": (
            "ALTER TABLE patients ADD COLUMN clinical_notes VARCHAR"
        ),
    }
    with engine.begin() as connection:
        for column_name, statement in migrations.items():
            if column_name not in existing_columns:
                connection.execute(text(statement))


def has_patient_clinical_snapshot_schema(target_engine=None):
    """Return whether the explicit Phase 4 snapshot migration has run."""
    target_engine = target_engine or engine
    inspector = inspect(target_engine)
    if "patient_clinical_snapshots" not in inspector.get_table_names():
        return False
    columns = {
        column["name"]
        for column in inspector.get_columns("patient_clinical_snapshots")
    }
    return {
        "snapshot_id", "patient_id", "catalogue_version", "triage_rule_version",
        "selected_presentation_ids_json", "presentation_snapshot_json",
        "context_answers_json", "routing_status", "snapshot_created_at",
    } == columns


def has_pending_clinical_intake_schema(target_engine=None):
    """Return whether the explicit Phase 5C pending-intake migration ran."""
    target_engine = target_engine or engine
    inspector = inspect(target_engine)
    if PendingClinicalIntake.__tablename__ not in inspector.get_table_names():
        return False
    columns = {
        column["name"]
        for column in inspector.get_columns(PendingClinicalIntake.__tablename__)
    }
    return {
        "pending_intake_id", "review_submission_id", "patient_account_id",
        "full_name", "address", "age", "selected_presentation_ids_json",
        "presentation_snapshot_json", "context_dependencies_json",
        "context_answers_json", "catalogue_version",
        "triage_evaluation_status", "routing_status",
        "los_compatibility_status", "review_lifecycle_status", "submitted_at",
    } == columns


def migrate_real_hospital_schema(target_engine=None):
    """Add real-hospital identity/provenance columns to an explicit target.

    This migration is intentionally not invoked by the legacy application
    startup path. The real-data importer calls it only for its target database,
    keeping the current synthetic/demo database untouched during the initial
    import phase.
    """
    target_engine = target_engine or engine
    inspector = inspect(target_engine)

    if "hospitals" not in inspector.get_table_names():
        return

    existing_columns = {
        column["name"]
        for column in inspector.get_columns("hospitals")
    }
    migrations = {
        "external_branch_id": (
            "ALTER TABLE hospitals ADD COLUMN external_branch_id VARCHAR"
        ),
        "branch_name": "ALTER TABLE hospitals ADD COLUMN branch_name VARCHAR",
        "address": "ALTER TABLE hospitals ADD COLUMN address VARCHAR",
        "emergency_service": (
            "ALTER TABLE hospitals ADD COLUMN emergency_service VARCHAR"
        ),
        "total_beds_qualifier": (
            "ALTER TABLE hospitals ADD COLUMN total_beds_qualifier VARCHAR"
        ),
        "source_url": "ALTER TABLE hospitals ADD COLUMN source_url VARCHAR",
        "source_type": "ALTER TABLE hospitals ADD COLUMN source_type VARCHAR",
        "verified_at": "ALTER TABLE hospitals ADD COLUMN verified_at DATETIME",
        "notes": "ALTER TABLE hospitals ADD COLUMN notes VARCHAR",
        "research_status": (
            "ALTER TABLE hospitals ADD COLUMN research_status VARCHAR"
        ),
        "coordinate_verification_status": (
            "ALTER TABLE hospitals ADD COLUMN coordinate_verification_status VARCHAR"
        ),
    }

    with target_engine.begin() as connection:
        for column_name, statement in migrations.items():
            if column_name not in existing_columns:
                connection.execute(text(statement))
        connection.execute(text(
            "CREATE UNIQUE INDEX IF NOT EXISTS "
            "ix_hospitals_external_branch_id "
            "ON hospitals (external_branch_id)"
        ))

    inspector = inspect(target_engine)
    if "hospital_departments" in inspector.get_table_names():
        department_columns = {
            column["name"]
            for column in inspector.get_columns("hospital_departments")
        }
        if "source_department_name" not in department_columns:
            with target_engine.begin() as connection:
                connection.execute(text(
                    "ALTER TABLE hospital_departments "
                    "ADD COLUMN source_department_name VARCHAR"
                ))

    HospitalFieldProvenance.__table__.create(
        bind=target_engine,
        checkfirst=True,
    )


def has_real_hospital_schema(target_engine=None):
    """Return whether an external target has the real-hospital extensions."""
    target_engine = target_engine or engine
    inspector = inspect(target_engine)
    if "hospitals" not in inspector.get_table_names():
        return False
    return "coordinate_verification_status" in {
        column["name"] for column in inspector.get_columns("hospitals")
    }


def has_hospital_account_schema(target_engine=None):
    target_engine = target_engine or engine
    return "hospital_accounts" in inspect(target_engine).get_table_names()


# Approved synthetic development capacities. These values are not real-world
# hospital inventory claims and are used only by the MediConnect test dataset.
SYNTHETIC_HOSPITAL_CAPACITIES = {
    1: (178, 65, 22),
    2: (123, 35, 28),
    3: (81, 17, 12),
    4: (214, 54, 20),
    5: (120, 24, 16),
    6: (154, 37, 29),
    7: (223, 41, 21),
    8: (247, 34, 13),
    9: (213, 59, 22),
    10: (143, 27, 20),
}

# Approved synthetic development/test equipment capacities. These are not
# real-world hospital inventory claims.
SYNTHETIC_HOSPITAL_EQUIPMENT_CAPACITIES = {
    1: (7, 23),
    2: (17, 28),
    3: (3, 15),
    4: (18, 18),
    5: (17, 30),
    6: (19, 33),
    7: (16, 14),
    8: (3, 47),
    9: (8, 11),
    10: (2, 32),
}


def migrate_hospital_capacity_schema():
    """Add and populate approved synthetic category capacities safely."""
    inspector = inspect(engine)

    if "hospital_resources" not in inspector.get_table_names():
        return

    existing_columns = {
        column["name"]
        for column in inspector.get_columns("hospital_resources")
    }
    migrations = {
        "total_general_beds": (
            "ALTER TABLE hospital_resources "
            "ADD COLUMN total_general_beds INTEGER NOT NULL DEFAULT 0"
        ),
        "total_icu_beds": (
            "ALTER TABLE hospital_resources "
            "ADD COLUMN total_icu_beds INTEGER NOT NULL DEFAULT 0"
        ),
        "total_emergency_beds": (
            "ALTER TABLE hospital_resources "
            "ADD COLUMN total_emergency_beds INTEGER NOT NULL DEFAULT 0"
        ),
    }

    with engine.begin() as connection:
        for column_name, statement in migrations.items():
            if column_name not in existing_columns:
                connection.execute(text(statement))

        for hospital_id, capacities in SYNTHETIC_HOSPITAL_CAPACITIES.items():
            connection.execute(
                text(
                    "UPDATE hospital_resources "
                    "SET total_general_beds = :general, "
                    "total_icu_beds = :icu, "
                    "total_emergency_beds = :emergency "
                    "WHERE hospital_id = :hospital_id "
                    "AND (total_general_beds = 0 "
                    "OR total_icu_beds = 0 "
                    "OR total_emergency_beds = 0)"
                ),
                {
                    "general": capacities[0],
                    "icu": capacities[1],
                    "emergency": capacities[2],
                    "hospital_id": hospital_id,
                },
            )


def migrate_hospital_equipment_capacity_schema():
    """Add and populate approved synthetic equipment capacities safely."""
    inspector = inspect(engine)

    if "hospital_resources" not in inspector.get_table_names():
        return

    existing_columns = {
        column["name"]
        for column in inspector.get_columns("hospital_resources")
    }
    migrations = {
        "total_ventilators": (
            "ALTER TABLE hospital_resources "
            "ADD COLUMN total_ventilators INTEGER NOT NULL DEFAULT 0"
        ),
        "total_oxygen_units": (
            "ALTER TABLE hospital_resources "
            "ADD COLUMN total_oxygen_units INTEGER NOT NULL DEFAULT 0"
        ),
    }

    with engine.begin() as connection:
        for column_name, statement in migrations.items():
            if column_name not in existing_columns:
                connection.execute(text(statement))

        for hospital_id, capacities in SYNTHETIC_HOSPITAL_EQUIPMENT_CAPACITIES.items():
            connection.execute(
                text(
                    "UPDATE hospital_resources "
                    "SET total_ventilators = :ventilators, "
                    "total_oxygen_units = :oxygen "
                    "WHERE hospital_id = :hospital_id "
                    "AND (total_ventilators != :ventilators "
                    "OR total_oxygen_units != :oxygen)"
                ),
                {
                    "ventilators": capacities[0],
                    "oxygen": capacities[1],
                    "hospital_id": hospital_id,
                },
            )

def get_hospitals_dataframe():
    """
    Retrieve the current hospital information from the database
    and return it in the same DataFrame format used by allocation.py.
    """

    import pandas as pd

    session = SessionLocal()

    try:
        hospitals = session.query(Hospital).all()

        hospital_rows = []

        for hospital in hospitals:

            resources = hospital.resources
            state = get_derived_hospital_state(session, hospital)

            departments = ", ".join(
                department.department_name
                for department in hospital.departments
            )

            doctors = {
                "General Medicine": 0,
                "Cardiology": 0,
                "Neurology": 0,
                "Pulmonology": 0,
            }

            for doctor in hospital.doctors:
                if doctor.specialization in doctors:
                    doctors[doctor.specialization] = doctor.doctor_count

            hospital_rows.append({
                "hospital_id": hospital.hospital_id,
                "hospital_name": hospital.hospital_name,
                "latitude": hospital.latitude,
                "longitude": hospital.longitude,
                "total_beds": hospital.total_beds,

                "available_general_beds":
                    resources.available_general_beds,

                "available_icu_beds":
                    resources.available_icu_beds,

                "available_emergency_beds":
                    resources.available_emergency_beds,

                "total_general_beds":
                    resources.total_general_beds,

                "total_icu_beds":
                    resources.total_icu_beds,

                "total_emergency_beds":
                    resources.total_emergency_beds,

                "doctors_general":
                    doctors["General Medicine"],

                "doctors_cardiology":
                    doctors["Cardiology"],

                "doctors_neurology":
                    doctors["Neurology"],

                "doctors_pulmonology":
                    doctors["Pulmonology"],

                "departments_available":
                    departments,

                "ventilators_available":
                    resources.ventilators_available,

                "oxygen_units":
                    resources.oxygen_units,

                "operation_theatres":
                    resources.operation_theatres,

                "total_ventilators":
                    resources.total_ventilators,

                "total_oxygen_units":
                    resources.total_oxygen_units,

                "hospital_load":
                    state["hospital_load"],

                "avg_waiting_time_minutes":
                    state["avg_waiting_time_minutes"],

                "patient_queue_length":
                    state["patient_queue_length"],
            })

        return pd.DataFrame(hospital_rows)

    finally:
        session.close()


def get_derived_hospital_state(session, hospital, now=None):
    """Return current status derived from resources and tracked lifecycle data."""
    resources = hospital.resources
    total_beds = (
        resources.total_general_beds
        + resources.total_icu_beds
        + resources.total_emergency_beds
    )
    occupied_beds = (
        resources.total_general_beds - resources.available_general_beds
        + resources.total_icu_beds - resources.available_icu_beds
        + resources.total_emergency_beds - resources.available_emergency_beds
    )
    hospital_load = occupied_beds / total_beds if total_beds else 0.0

    queued_patients = session.query(Patient.allocated_at).filter(
        Patient.allocated_hospital_id == hospital.hospital_id,
        Patient.status == "ALLOCATED",
        Patient.allocated_at.is_not(None),
    ).all()
    patient_queue_length = len(queued_patients)

    if not queued_patients:
        avg_waiting_time_minutes = 0
    else:
        current_time = now or datetime.utcnow()
        waiting_minutes = [
            max(0, (current_time - allocated_at).total_seconds() / 60)
            for (allocated_at,) in queued_patients
        ]
        avg_waiting_time_minutes = round(
            sum(waiting_minutes) / patient_queue_length
        )

    return {
        "hospital_load": round(hospital_load, 4),
        "avg_waiting_time_minutes": avg_waiting_time_minutes,
        "patient_queue_length": patient_queue_length,
    }

def _reserve_resources(resources, care_level, requires_ventilator, requires_oxygen):
    if care_level == "ICU":
        if resources.available_icu_beds <= 0:
            raise ValueError("No ICU beds are available.")
        resources.available_icu_beds -= 1
    elif care_level == "Emergency":
        if resources.available_emergency_beds <= 0:
            raise ValueError("No emergency beds are available.")
        resources.available_emergency_beds -= 1
    else:
        if resources.available_general_beds <= 0:
            raise ValueError("No general beds are available.")
        resources.available_general_beds -= 1

    if requires_ventilator:
        if resources.ventilators_available <= 0:
            raise ValueError("No ventilators are available.")
        resources.ventilators_available -= 1

    if requires_oxygen:
        if resources.oxygen_units <= 0:
            raise ValueError("No oxygen units are available.")
        resources.oxygen_units -= 1


def _release_resources(resources, patient):
    if patient.care_level == "ICU":
        if resources.available_icu_beds >= resources.total_icu_beds:
            raise ValueError("ICU bed availability is already at capacity.")
        resources.available_icu_beds += 1
    elif patient.care_level == "Emergency":
        if resources.available_emergency_beds >= resources.total_emergency_beds:
            raise ValueError("Emergency bed availability is already at capacity.")
        resources.available_emergency_beds += 1
    else:
        if resources.available_general_beds >= resources.total_general_beds:
            raise ValueError("General bed availability is already at capacity.")
        resources.available_general_beds += 1

    if patient.requires_ventilator:
        if resources.ventilators_available >= resources.total_ventilators:
            raise ValueError("Ventilator availability is already at capacity.")
        resources.ventilators_available += 1

    if patient.requires_oxygen:
        if resources.oxygen_units >= resources.total_oxygen_units:
            raise ValueError("Oxygen availability is already at capacity.")
        resources.oxygen_units += 1


def allocate_patient_atomically(
    hospital_id,
    age,
    symptoms,
    severity_score,
    priority,
    department,
    care_level,
    predicted_los,
    requires_ventilator,
    requires_oxygen,
    patient_account_id=None,
    clinical_snapshot_payload=None,
):
    """Reserve resources and create one allocated patient in one transaction."""
    session = SessionLocal()

    try:
        # SQLite has no row-level locks. This prevents competing writers from
        # both reserving the same final resource.
        session.execute(text("BEGIN IMMEDIATE"))

        hospital = session.get(Hospital, hospital_id)
        if hospital is None or hospital.resources is None:
            raise ValueError("Hospital resources are unavailable.")

        if patient_account_id is not None and session.get(
            PatientAccount, patient_account_id
        ) is None:
            raise ValueError("Patient account is unavailable.")

        if clinical_snapshot_payload is not None and not has_patient_clinical_snapshot_schema():
            raise ValueError(
                "Patient clinical snapshot migration is required before this intake path can be used."
            )

        _reserve_resources(
            hospital.resources,
            care_level,
            requires_ventilator,
            requires_oxygen,
        )

        patient = Patient(
            age=age,
            symptoms=", ".join(symptoms),
            severity_score=severity_score,
            priority=priority,
            department=department,
            care_level=care_level,
            predicted_los=predicted_los,
            requires_ventilator=requires_ventilator,
            requires_oxygen=requires_oxygen,
            status="ALLOCATED",
            allocated_at=datetime.utcnow(),
            allocated_hospital_id=hospital_id,
            patient_account_id=patient_account_id,
        )
        session.add(patient)
        session.flush()

        if clinical_snapshot_payload is not None:
            snapshot = PatientClinicalSnapshot(
                patient_id=patient.patient_id,
                **clinical_snapshot_payload,
            )
            session.add(snapshot)
            session.flush()
        session.commit()

        return patient.patient_id

    except Exception:
        session.rollback()
        return None

    finally:
        session.close()


def transition_patient_lifecycle(hospital_id, patient_id, action):
    """Apply an authorized patient lifecycle transition atomically."""
    session = SessionLocal()

    try:
        session.execute(text("BEGIN IMMEDIATE"))

        patient = session.query(Patient).filter(
            Patient.patient_id == patient_id,
            Patient.allocated_hospital_id == hospital_id,
        ).first()
        if patient is None:
            raise ValueError("Patient is not allocated to this hospital.")

        hospital = session.get(Hospital, hospital_id)
        if hospital is None or hospital.resources is None:
            raise ValueError("Hospital resources are unavailable.")

        now = datetime.utcnow()
        if action == "admit":
            if patient.status != "ALLOCATED":
                raise ValueError("Only allocated patients can be admitted.")
            patient.status = "ADMITTED"
            patient.admitted_at = now
        elif action == "discharge":
            if patient.status != "ADMITTED":
                raise ValueError("Only admitted patients can be discharged.")
            _release_resources(hospital.resources, patient)
            patient.status = "DISCHARGED"
            patient.discharged_at = now
        elif action == "cancel":
            if patient.status != "ALLOCATED":
                raise ValueError("Only allocated patients can be cancelled.")
            _release_resources(hospital.resources, patient)
            patient.status = "CANCELLED"
            patient.cancelled_at = now
        else:
            raise ValueError("Unsupported patient lifecycle action.")

        session.commit()
        return True, None

    except ValueError as error:
        session.rollback()
        return False, str(error)
    except Exception:
        session.rollback()
        return False, "Unable to update the patient lifecycle."
    finally:
        session.close()

migrate_patient_lifecycle_schema()
if DATABASE_MODE == "synthetic":
    migrate_hospital_capacity_schema()
    migrate_hospital_equipment_capacity_schema()
migrate_patient_auth_schema()
migrate_patient_profile_schema()
migrate_patient_clinical_record_schema()


if __name__ == "__main__":
    create_database()
    print(f"Database created at: {DATABASE_PATH}")
