import sys
from pathlib import Path

# Allow imports from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.database import SessionLocal, Patient


print("\n======================================")
print("       MEDICONNECT PATIENT DATABASE")
print("======================================\n")

session = SessionLocal()

try:
    patients = session.query(Patient).all()

    print(f"Number of patients: {len(patients)}\n")

    if not patients:
        print("No patients found in the database.")

    for patient in patients:

        print(f"Patient ID: {patient.patient_id}")

        if patient.hospital:
            print(f"Hospital ID: {patient.hospital.hospital_id}")
            print(f"Hospital: {patient.hospital.hospital_name}")
        else:
            print("Hospital ID: Not assigned")
            print("Hospital: Not assigned")

        print(f"Status: {patient.status}")
        print(f"Allocated At: {patient.allocated_at or 'Not recorded'}")
        print(f"Admitted At: {patient.admitted_at or 'Not recorded'}")
        print(f"Discharged At: {patient.discharged_at or 'Not recorded'}")
        print(f"Cancelled At: {patient.cancelled_at or 'Not recorded'}")
        print(f"Age: {patient.age}")
        print(f"Symptoms: {patient.symptoms}")
        print(f"Severity Score: {patient.severity_score}")
        print(f"Priority: {patient.priority}")
        print(f"Department: {patient.department}")
        print(f"Care Level: {patient.care_level}")
        print(f"Predicted LOS: {patient.predicted_los}")
        print(f"Ventilator Required: {patient.requires_ventilator}")
        print(f"Oxygen Required: {patient.requires_oxygen}")

        print("--------------------------------------")

finally:
    session.close()
