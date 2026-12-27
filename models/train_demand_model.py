"""Train deterministic hospital-level synthetic demand models."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "demand_history.csv"
PATIENT_MODEL_PATH = PROJECT_ROOT / "models" / "demand_model.pkl"
BED_MODEL_PATH = PROJECT_ROOT / "models" / "bed_demand_model.pkl"
METRICS_PATH = PROJECT_ROOT / "models" / "demand_metrics.json"


TARGET_COLUMNS = ("patient_demand", "bed_demand")


def build_training_frame(dataframe):
    """Build one-step-ahead features without using future observations."""
    dataframe = dataframe.copy()
    dataframe["date"] = pd.to_datetime(dataframe["date"])
    dataframe = dataframe.sort_values(["hospital_id", "date"])
    grouped = dataframe.groupby("hospital_id", group_keys=False)

    for column in (
        "patient_demand", "bed_demand", "general_bed_demand",
        "icu_bed_demand", "emergency_bed_demand", "average_severity",
    ):
        dataframe[f"{column}_lag_1"] = grouped[column].shift(1)
        dataframe[f"{column}_rolling_7"] = grouped[column].transform(
            lambda values: values.shift(1).rolling(7, min_periods=1).mean()
        )

    for target in TARGET_COLUMNS:
        dataframe[f"target_{target}"] = grouped[target].shift(-1)

    # The first row per hospital has no previous-day values; the final row has
    # no next-day target. Dropping them makes the no-future-leakage contract
    # explicit and keeps the model input simple.
    dataframe = dataframe.dropna(subset=[
        "patient_demand_lag_1", "bed_demand_lag_1",
        "target_patient_demand", "target_bed_demand",
    ]).reset_index(drop=True)
    return dataframe


def feature_columns(frame):
    return [
        "day_of_week",
        "hospital_id",
        "patient_demand_lag_1",
        "bed_demand_lag_1",
        "general_bed_demand_lag_1",
        "icu_bed_demand_lag_1",
        "emergency_bed_demand_lag_1",
        "average_severity_lag_1",
        "patient_demand_rolling_7",
        "bed_demand_rolling_7",
        "general_bed_demand_rolling_7",
        "icu_bed_demand_rolling_7",
        "emergency_bed_demand_rolling_7",
        "average_severity_rolling_7",
    ]


def prepare_features(frame, columns=None):
    selected = frame[feature_columns(frame)].copy()
    # Treat hospital identity as categorical rather than as a continuous
    # numeric scale. Day-of-week remains a compact cyclical proxy for weekly
    # variation and is available at prediction time.
    selected["hospital_id"] = selected["hospital_id"].astype(str)
    encoded = pd.get_dummies(selected, columns=["hospital_id"], dtype=float)
    if columns is not None:
        encoded = encoded.reindex(columns=columns, fill_value=0.0)
    return encoded


def _metrics(actual, predicted):
    return {
        "mae": round(float(mean_absolute_error(actual, predicted)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(actual, predicted))), 4),
        "r2": round(float(r2_score(actual, predicted)), 4),
    }


def train_models(data_path=DATA_PATH):
    dataframe = pd.read_csv(data_path)
    frame = build_training_frame(dataframe)
    cutoff = pd.Timestamp(dataframe["date"].max()) - pd.Timedelta(days=36)
    train = frame[frame["date"] < cutoff]
    test = frame[frame["date"] >= cutoff]
    if train.empty or test.empty:
        raise ValueError("Demand history does not contain a usable chronological split.")

    train_features = prepare_features(train)
    feature_names = list(train_features.columns)
    test_features = prepare_features(test, feature_names)
    models = {}
    metrics = {
        "dataset": {
            "observations": int(len(dataframe)),
            "feature_rows": int(len(frame)),
            "train_dates_through": train["date"].max().date().isoformat(),
            "test_dates_from": test["date"].min().date().isoformat(),
            "split": "chronological; final 20% of dates held out",
            "synthetic": True,
        },
        "models": {},
    }

    for target in TARGET_COLUMNS:
        estimator = RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=1,
        )
        estimator.fit(train_features, train[f"target_{target}"])
        prediction = estimator.predict(test_features)
        models[target] = estimator
        metrics["models"][target] = _metrics(test[f"target_{target}"], prediction)
        metrics["models"][target]["features"] = feature_names

    joblib.dump(models["patient_demand"], PATIENT_MODEL_PATH)
    joblib.dump(models["bed_demand"], BED_MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    result = train_models()
    print(json.dumps(result, indent=2))
