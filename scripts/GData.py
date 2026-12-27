import pandas as pd
import random
from pathlib import Path

# -------------------------------
# 1. SYMPTOMS
# -------------------------------
critical_symptoms = [
    "chest pain", "shortness of breath", "unconscious",
    "severe bleeding", "seizures", "stroke symptoms"
]

moderate_symptoms = [
    "high fever", "vomiting", "severe headache",
    "abdominal pain", "dizziness", "palpitations",
    "moderate breathing difficulty"
]

mild_symptoms = [
    "cough", "cold", "mild fever", "fatigue",
    "body pain", "sore throat", "mild headache"
]

all_symptoms = critical_symptoms + moderate_symptoms + mild_symptoms

# -------------------------------
# 2. WEIGHTS
# -------------------------------
def get_weight(symptom):
    if symptom in critical_symptoms:
        return 5
    elif symptom in moderate_symptoms:
        return 3
    else:
        return 1

# -------------------------------
# 3. EMERGENCY
# -------------------------------
def get_emergency(symptoms):
    return 1 if any(s in critical_symptoms for s in symptoms) else 0

# -------------------------------
# 4. SEVERITY
# -------------------------------
def calculate_severity(symptoms, age, emergency):
    score = sum(get_weight(s) for s in symptoms)

    if age > 60:
        score += 2
    if emergency:
        score += 3
    if len(symptoms) > 3:
        score += 2

    return score

# -------------------------------
# 5. PRIORITY
# -------------------------------
def get_priority(score):
    if score <= 3:
        return "Low"
    elif score <= 7:
        return "Medium"
    elif score <= 12:
        return "High"
    else:
        return "Critical"

# -------------------------------
# 6. DEPARTMENT
# -------------------------------
def get_department(symptoms):
    if any(s in symptoms for s in ["chest pain", "palpitations"]):
        return "Cardiology"
    elif any(s in symptoms for s in ["shortness of breath", "moderate breathing difficulty"]):
        return "Pulmonology"
    elif any(s in symptoms for s in ["seizures", "stroke symptoms", "severe headache"]):
        return "Neurology"
    elif any(s in symptoms for s in ["abdominal pain", "vomiting"]):
        return "Gastroenterology"
    else:
        return "General Medicine"

# -------------------------------
# 7. CARE LEVEL
# -------------------------------
def get_care_level(severity, emergency):
    if severity >= 13 or emergency:
        return "ICU"
    elif severity >= 8:
        return "Emergency"
    else:
        return "General"

# -------------------------------
# 8. REQUIREMENTS
# -------------------------------
def requires_ventilator(symptoms, severity):
    return int(("shortness of breath" in symptoms or "unconscious" in symptoms) and severity >= 12)

def requires_oxygen(symptoms):
    return int("shortness of breath" in symptoms or "moderate breathing difficulty" in symptoms)

# -------------------------------
# 9. LOS (IN DAYS)
# -------------------------------
def calculate_los(severity):
    if severity <= 3:
        return random.randint(1, 2)
    elif severity <= 7:
        return random.randint(2, 5)
    elif severity <= 12:
        return random.randint(5, 10)
    else:
        return random.randint(10, 20)

# -------------------------------
# 10. PATIENT DATA
# -------------------------------
num_patients = 1000
patients = []

for i in range(num_patients):
    age = random.randint(1, 90)
    num_symptoms = random.randint(1, 4)
    symptoms = random.sample(all_symptoms, num_symptoms)

    emergency = get_emergency(symptoms)
    severity = calculate_severity(symptoms, age, emergency)
    priority = get_priority(severity)
    department = get_department(symptoms)
    care_level = get_care_level(severity, emergency)

    ventilator = requires_ventilator(symptoms, severity)
    oxygen = requires_oxygen(symptoms)

    los = calculate_los(severity)  # in DAYS

    patients.append({
        "patient_id": i + 1,
        "age": age,
        "symptoms": ", ".join(symptoms),
        "num_symptoms": num_symptoms,
        "emergency_flag": emergency,
        "severity_score": severity,
        "priority_level": priority,
        "required_department": department,
        "required_care_level": care_level,
        "requires_ventilator": ventilator,
        "requires_oxygen": oxygen,
        "expected_los_days": los
    })

df_patients = pd.DataFrame(patients)

# -------------------------------
# 11. HOSPITAL DATA
# -------------------------------
# This script creates synthetic development/test data only. Hospital names are
# labels; generated capacities and operational values are not real inventories.
num_hospitals = 10

bangalore_hospitals = [
    "Apollo Hospital", "Manipal Hospital", "Fortis Hospital",
    "Narayana Health", "Sakra World Hospital",
    "Aster CMI Hospital", "Columbia Asia Hospital",
    "BGS Gleneagles Hospital", "Cloudnine Hospital",
    "Ramaiah Memorial Hospital"
]

departments = [
    "Cardiology", "Neurology", "Pulmonology",
    "Orthopedics", "General Medicine", "Emergency", "Gastroenterology"
]

hospitals = []

for i in range(num_hospitals):
    total_beds = random.randint(80, 300)

    total_general_beds = round(total_beds * (622 / 840))
    total_icu_beds = round(total_beds * (144 / 840))
    total_emergency_beds = total_beds - total_general_beds - total_icu_beds

    available_general = random.randint(5, total_general_beds)
    available_icu = random.randint(2, total_icu_beds)
    available_emergency = random.randint(1, total_emergency_beds)

    load = round((total_beds - (available_general + available_icu + available_emergency)) / total_beds, 2)

    hospital_departments = list(set(
        ["General Medicine"] +
        random.sample(departments, random.randint(2, 5))
    ))

    # New synthetic records have no prior reservations, so available equipment
    # establishes the initial synthetic equipment capacity.
    available_ventilators = random.randint(2, 20)
    available_oxygen_units = random.randint(10, 50)

    hospitals.append({
        "hospital_id": i+1,
        "hospital_name": bangalore_hospitals[i],

        "latitude": round(random.uniform(12.85, 13.15), 6),
        "longitude": round(random.uniform(77.45, 77.75), 6),

        "total_beds": total_beds,
        "available_general_beds": available_general,
        "available_icu_beds": available_icu,
        "available_emergency_beds": available_emergency,
        "total_general_beds": total_general_beds,
        "total_icu_beds": total_icu_beds,
        "total_emergency_beds": total_emergency_beds,

        "doctors_general": random.randint(5, 20),
        "doctors_cardiology": random.randint(2, 10),
        "doctors_neurology": random.randint(2, 8),
        "doctors_pulmonology": random.randint(2, 8),

        "departments_available": ", ".join(hospital_departments),

        "ventilators_available": available_ventilators,
        "oxygen_units": available_oxygen_units,
        "total_ventilators": available_ventilators,
        "total_oxygen_units": available_oxygen_units,
        "operation_theatres": random.randint(1, 10),

        "hospital_load": load,
        "avg_waiting_time_minutes": random.randint(5, 60),  # in MINUTES
        "patient_queue_length": random.randint(5, 100)
    })

df_hospitals = pd.DataFrame(hospitals)

# -------------------------------
# 12. SAVE
# -------------------------------
data_dir = Path(__file__).resolve().parent.parent / "data"
data_dir.mkdir(exist_ok=True)

df_patients.to_csv(data_dir / "patients.csv", index=False)
df_hospitals.to_csv(data_dir / "hospitals.csv", index=False)

print("FINAL CLEAN DATASET GENERATED")
