"""Fixed-size, explicitly normalized RL-1 observations.

Priority normalisation
----------------------
The frozen V2 patient profiles use ``priority_level = "Medium"`` for the
intermediate category.  The RL state encoder and evaluation code use
``"Moderate"`` for the same category.  ``normalize_priority`` maps "Medium"
→ "Moderate" at the boundary between the V2 data layer and the RL layer so
that the frozen dataset is never modified and the encoding is always correct.

PRIORITIES tuple
----------------
The four canonical RL priority labels are ``("Critical", "High", "Moderate",
"Low")``.  "Medium" is not a separate category — it is a V2 data-layer alias
for "Moderate" and is resolved before any observation or metric is built.
"""

from __future__ import annotations

import numpy as np


HOSPITAL_IDS = tuple(f"REAL-{index:02d}" for index in range(1, 12))
DEPARTMENTS = (
    "Cardiology", "Dermatology", "Emergency Medicine", "ENT",
    "Endocrinology", "Gastroenterology", "General Medicine", "Gynecology",
    "Mental Health", "Neurology", "Ophthalmology", "Orthopedics",
    "Pediatrics", "Pulmonology", "Urology",
)
PRIORITIES = ("Critical", "High", "Moderate", "Low")

# Mapping from V2 patient-profile priority labels to canonical RL labels.
# "Medium" in patient_profiles.csv corresponds to "Moderate" in the RL
# priority scale.  Any unknown label is left unchanged so callers can detect
# and log unexpected values.
_PRIORITY_ALIASES: dict[str, str] = {
    "Medium": "Moderate",
}


def normalize_priority(raw: str) -> str:
    """Return the canonical RL priority label for a V2 patient priority string.

    Maps "Medium" (the V2 label) to "Moderate" (the RL canonical label).
    All other values are returned unchanged.  Call this function at every
    point where a V2 patient dict's ``priority`` field enters RL code.
    """
    return _PRIORITY_ALIASES.get(str(raw), str(raw))
CARE_LEVELS = ("General", "ICU", "Emergency")


def _clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return float(np.clip(float(value), low, high))


def observation_dimension() -> int:
    # Patient: age, severity, priority, department, care, equipment, LOS,
    # distance-to-each-hospital = 1+1+4+15+3+2+1+11 = 38.
    # Hospital block: department flag, three bed ratios, load, queue, wait,
    # equipment ratios, pressure, expected discharge, distance = 12 * 11.
    # Time: normalized day plus weekday one-hot = 8.
    return 38 + (12 * len(HOSPITAL_IDS)) + 8


def _hospital_metrics(state: dict, patient: dict, distance_km: float, expected_pressure: float, day: int) -> list[float]:
    total_general = max(1, int(state["total_general_beds"]))
    total_icu = max(1, int(state["total_icu_beds"]))
    total_emergency = max(1, int(state["total_emergency_beds"]))
    total_beds = max(1, int(state["total_beds"]))
    occupied = (
        total_general - int(state["available_general_beds"])
        + total_icu - int(state["available_icu_beds"])
        + total_emergency - int(state["available_emergency_beds"])
    )
    active = list(state.get("active", []))
    waits = [max(0, day - int(item["arrival_day"])) * 5.0 for item in active]
    departments = {x.strip() for x in str(state.get("departments_available", "")).split(",") if x.strip()}
    expected_discharge_next = sum(
        1 for item in active
        if int(item.get("discharge_day", day + 99)) - day <= 1
    )
    return [
        float(patient["required_department"] in departments),
        _clip(int(state["available_general_beds"]) / total_general),
        _clip(int(state["available_icu_beds"]) / total_icu),
        _clip(int(state["available_emergency_beds"]) / total_emergency),
        _clip(occupied / total_beds),
        _clip(len(active) / total_beds),
        _clip((sum(waits) / len(waits) if waits else 0.0) / 60.0),
        _clip(int(state["ventilators_available"]) / max(1, int(state["total_ventilators"]))),
        _clip(int(state["oxygen_units"]) / max(1, int(state["total_oxygen_units"]))),
        _clip(expected_pressure),
        _clip(expected_discharge_next / total_beds),
        _clip(distance_km / 50.0),
    ]


def build_observation(patient: dict, states: list[dict], distances: dict[str, float], day: int, pressure: dict[str, float]) -> np.ndarray:
    """Build an observation with no raw symptoms or patient identity."""
    result: list[float] = []
    result.extend([
        _clip(int(patient["age"]) / 120.0),
        _clip(int(patient["severity_score"]) / 20.0),
    ])
    canonical_priority = normalize_priority(str(patient["priority"]))
    result.extend(float(canonical_priority == value) for value in PRIORITIES)
    result.extend(float(patient["required_department"] == value) for value in DEPARTMENTS)
    result.extend(float(patient["required_care_level"] == value) for value in CARE_LEVELS)
    result.extend([float(bool(patient["requires_ventilator"])), float(bool(patient["requires_oxygen"]))])
    result.append(_clip(int(patient["predicted_los"]) / 30.0))
    result.extend(_clip(distances[hid] / 50.0) for hid in HOSPITAL_IDS)
    for state in states:
        hid = str(state["real_hospital_id"])
        result.extend(_hospital_metrics(state, patient, distances[hid], pressure.get(hid, 0.0), day))
    result.append(_clip(day / 180.0))
    weekday = int(patient.get("_weekday", day % 7))
    result.extend(float(weekday == value) for value in range(7))
    output = np.asarray(result, dtype=np.float32)
    if output.shape != (observation_dimension(),):
        raise RuntimeError(f"Unexpected RL observation shape: {output.shape}")
    return output
