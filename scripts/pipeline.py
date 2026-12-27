import pandas as pd
import joblib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.allocation import assign_hospital

# Load model
model = joblib.load(PROJECT_ROOT / "models" / "model.pkl")

# Load data
patients = pd.read_csv(PROJECT_ROOT / "data" / "patients.csv")
hospitals = pd.read_csv(PROJECT_ROOT / "data" / "hospitals.csv")

# Preprocess (same as training)
def preprocess(df):
    df = df.drop(columns=["symptoms"])
    df = pd.get_dummies(df)
    return df

# Prepare features
X = preprocess(patients.copy())

# Align columns with training (IMPORTANT)
model_features = model.feature_names_in_
X = X.reindex(columns=model_features, fill_value=0)

# Predict LOS
patients["predicted_los_days"] = model.predict(X)

# Pick one patient (or loop later)
patient = patients.iloc[0]

# Assign hospital
assigned = assign_hospital(patient, hospitals)

print("\n--- FINAL OUTPUT ---")
print("Predicted LOS (days):", round(patient["predicted_los_days"], 2))
print("Assigned Hospital:", assigned)
