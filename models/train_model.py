import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# -------------------------------
# 1. LOAD DATA
# -------------------------------
df = pd.read_csv("data/patients.csv")

# -------------------------------
# 2. PREPROCESSING
# -------------------------------

# Drop text column (not usable directly)
df = df.drop(columns=["symptoms"])

# Convert categorical → numerical
df = pd.get_dummies(df)

# -------------------------------
# 3. FEATURES & TARGET
# -------------------------------
X = df.drop("expected_los_days", axis=1)
y = df["expected_los_days"]

# -------------------------------
# 4. TRAIN-TEST SPLIT
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# 5. TRAIN MODEL
# -------------------------------
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# -------------------------------
# 6. EVALUATION
# -------------------------------
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Model Performance:")
print(f"MAE: {mae:.2f}")
print(f"R2 Score: {r2:.2f}")

# -------------------------------
# 7. SAVE MODEL
# -------------------------------
joblib.dump(model, "models/model.pkl")

print("✅ Model saved as models/model.pkl")