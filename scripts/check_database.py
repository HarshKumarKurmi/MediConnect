import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.database import (
    SessionLocal,
    Hospital,
    HospitalResource,
    HospitalDepartment,
    HospitalDoctor,
    get_hospitals_dataframe,
)


session = SessionLocal()

hospitals = session.query(Hospital).all()

print()
print("======================================")
print("       MEDICONNECT DATABASE")
print("======================================")
print()

for hospital in hospitals:

    print(f"Hospital: {hospital.hospital_name}")
    print(f"ID: {hospital.hospital_id}")

    print(
        f"Location: "
        f"{hospital.latitude}, "
        f"{hospital.longitude}"
    )

    print(
        f"Total beds: "
        f"{hospital.total_beds}"
    )

    resources = hospital.resources

    print(
        f"Beds: "
        f"General={resources.available_general_beds}/"
        f"{resources.total_general_beds}, "
        f"ICU={resources.available_icu_beds}/"
        f"{resources.total_icu_beds}, "
        f"Emergency={resources.available_emergency_beds}/"
        f"{resources.total_emergency_beds}"
    )

    print(
        f"Ventilators: "
        f"{resources.ventilators_available}/"
        f"{resources.total_ventilators}"
    )

    print(
        f"Oxygen: "
        f"{resources.oxygen_units}/"
        f"{resources.total_oxygen_units}"
    )

    departments = [
        d.department_name
        for d in hospital.departments
    ]

    print(
        "Departments: "
        + ", ".join(departments)
    )

    print("--------------------------------------")


# --------------------------------------------------
# DATABASE → DATAFRAME TEST
# --------------------------------------------------

print()
print("======================================")
print("   DATABASE -> DATAFRAME TEST")
print("======================================")

hospital_df = get_hospitals_dataframe()

print()
print("Number of hospitals:", len(hospital_df))
print()

print(
    hospital_df[
        [
            "hospital_name",
            "available_general_beds",
            "available_icu_beds",
            "available_emergency_beds",
            "total_general_beds",
            "total_icu_beds",
            "total_emergency_beds",
            "ventilators_available",
            "oxygen_units",
            "total_ventilators",
            "total_oxygen_units"
        ]
    ].to_string(index=False)
)


session.close()
