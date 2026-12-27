import sys
import os
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

synthetic_database_path = (PROJECT_ROOT / "data" / "mediconnect.db").resolve()
configured_path = os.environ.get("MEDICONNECT_DB_PATH", "").strip()
if not configured_path:
    raise SystemExit(
        "migrate_hospitals.py is synthetic-only and requires an explicit "
        "MEDICONNECT_DB_PATH pointing to data/mediconnect.db."
    )

selected_database_path = Path(configured_path).expanduser()
if not selected_database_path.is_absolute():
    selected_database_path = PROJECT_ROOT / selected_database_path
selected_database_path = selected_database_path.resolve()

if selected_database_path != synthetic_database_path:
    raise SystemExit(
        "migrate_hospitals.py is synthetic-only and requires "
        "an explicit MEDICONNECT_DB_PATH pointing to data/mediconnect.db."
    )

from utils.database import (
    create_database,
    SessionLocal,
    Hospital,
    HospitalResource,
    HospitalDepartment,
    HospitalDoctor,
)


# --------------------------------------------------
# CREATE DATABASE
# --------------------------------------------------

create_database()

session = SessionLocal()


# --------------------------------------------------
# LOAD CURRENT HOSPITAL CSV
# --------------------------------------------------

csv_path = PROJECT_ROOT / "data" / "hospitals.csv"

hospitals_df = pd.read_csv(csv_path)


# --------------------------------------------------
# DOCTOR COLUMN MAPPING
# --------------------------------------------------

doctor_columns = {
    "doctors_general": "General Medicine",
    "doctors_cardiology": "Cardiology",
    "doctors_neurology": "Neurology",
    "doctors_pulmonology": "Pulmonology",
}


# --------------------------------------------------
# MIGRATE HOSPITALS
# --------------------------------------------------

for _, row in hospitals_df.iterrows():

    hospital_id = int(row["hospital_id"])

    # Check whether this hospital already exists
    existing = session.get(Hospital, hospital_id)

    if existing:
        print(
            f"Hospital {row['hospital_name']} "
            f"already exists. Skipping."
        )
        continue

    # ----------------------------------------------
    # Hospital basic information
    # ----------------------------------------------

    hospital = Hospital(
        hospital_id=hospital_id,
        hospital_name=row["hospital_name"],
        latitude=float(row["latitude"]),
        longitude=float(row["longitude"]),
        total_beds=int(row["total_beds"]),
    )

    session.add(hospital)

    # ----------------------------------------------
    # Hospital resources
    # ----------------------------------------------

    resources = HospitalResource(
        hospital_id=hospital_id,

        available_general_beds=int(
            row["available_general_beds"]
        ),

        available_icu_beds=int(
            row["available_icu_beds"]
        ),

        available_emergency_beds=int(
            row["available_emergency_beds"]
        ),

        total_general_beds=int(
            row["total_general_beds"]
        ),

        total_icu_beds=int(
            row["total_icu_beds"]
        ),

        total_emergency_beds=int(
            row["total_emergency_beds"]
        ),

        ventilators_available=int(
            row["ventilators_available"]
        ),

        oxygen_units=int(
            row["oxygen_units"]
        ),

        total_ventilators=int(
            row["total_ventilators"]
        ),

        total_oxygen_units=int(
            row["total_oxygen_units"]
        ),

        operation_theatres=int(
            row["operation_theatres"]
        ),

        hospital_load=float(
            row["hospital_load"]
        ),

        avg_waiting_time_minutes=int(
            row["avg_waiting_time_minutes"]
        ),

        patient_queue_length=int(
            row["patient_queue_length"]
        ),
    )

    session.add(resources)

    # ----------------------------------------------
    # Departments
    # ----------------------------------------------

    departments = [
        department.strip()
        for department in str(
            row["departments_available"]
        ).split(",")
    ]

    for department in departments:

        if not department:
            continue

        hospital_department = HospitalDepartment(
            hospital_id=hospital_id,
            department_name=department
        )

        session.add(hospital_department)

    # ----------------------------------------------
    # Doctors
    # ----------------------------------------------

    for column, specialization in doctor_columns.items():

        doctor_count = int(row[column])

        doctor = HospitalDoctor(
            hospital_id=hospital_id,
            specialization=specialization,
            doctor_count=doctor_count
        )

        session.add(doctor)


# --------------------------------------------------
# SAVE
# --------------------------------------------------

session.commit()

session.close()

print()
print("Hospital migration completed successfully.")
print(f"Total hospitals in CSV: {len(hospitals_df)}")
