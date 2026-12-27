"""Regression tests for the V2-to-RL priority compatibility boundary."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_rl.environment.state import PRIORITIES, build_observation, normalize_priority, observation_dimension


def main() -> None:
    assert normalize_priority("Medium") == "Moderate"
    for priority in ("Critical", "High", "Medium", "Moderate", "Low"):
        canonical = normalize_priority(priority)
        assert canonical in PRIORITIES

    # Build a complete one-hospital-shaped observation to verify that Medium
    # and Moderate activate the same one-hot slot and no valid category is all
    # zero encoded.
    state = {
        "real_hospital_id": "REAL-01",
        "total_general_beds": 100,
        "total_icu_beds": 20,
        "total_emergency_beds": 10,
        "total_beds": 130,
        "available_general_beds": 90,
        "available_icu_beds": 18,
        "available_emergency_beds": 9,
        "ventilators_available": 5,
        "total_ventilators": 10,
        "oxygen_units": 8,
        "total_oxygen_units": 20,
        "departments_available": "Cardiology",
        "active": [],
    }
    states = []
    distances = {}
    pressure = {}
    for index in range(1, 12):
        item = dict(state)
        item["real_hospital_id"] = f"REAL-{index:02d}"
        states.append(item)
        distances[item["real_hospital_id"]] = 1.0
        pressure[item["real_hospital_id"]] = 0.0
    patient_base = {
        "age": 40,
        "severity_score": 8,
        "required_department": "Cardiology",
        "required_care_level": "General",
        "requires_ventilator": 0,
        "requires_oxygen": 0,
        "predicted_los": 3,
    }
    observations = {}
    for priority in ("Critical", "High", "Medium", "Moderate", "Low"):
        patient = {**patient_base, "priority": priority}
        obs = build_observation(patient, states, distances, 0, pressure)
        assert obs.shape == (observation_dimension(),)
        priority_slice = obs[2:6]
        assert np.isclose(float(priority_slice.sum()), 1.0)
        observations[priority] = priority_slice
    np.testing.assert_array_equal(observations["Medium"], observations["Moderate"])
    print("RL priority compatibility tests passed")


if __name__ == "__main__":
    main()
