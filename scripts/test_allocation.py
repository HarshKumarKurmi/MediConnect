import pandas as pd
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.allocation import assign_hospital

patients = pd.read_csv(PROJECT_ROOT / "data" / "patients.csv")
hospitals = pd.read_csv(PROJECT_ROOT / "data" / "hospitals.csv")

# Test with one patient
patient = patients.iloc[0]

result = assign_hospital(patient, hospitals)

print("\nPatient Info:")
print(patient[[
    "required_department",
    "required_care_level",
    "requires_ventilator",
    "requires_oxygen"
]])

print("Assigned Hospital:", result)

print("\nAssigned Hospital Details:")
print(hospitals[hospitals["hospital_name"] == result][[
    "available_general_beds",
    "hospital_load",
    "avg_waiting_time_minutes",
    "departments_available"
]])
