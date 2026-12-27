"""Eligibility and action-mask helpers for the RL-1 environment."""

from __future__ import annotations

import numpy as np


NO_ALLOCATION_ACTION = 11
ACTION_COUNT = 12


def hospital_is_eligible(patient: dict, state: dict) -> bool:
    """Mirror the frozen V2 eligibility predicate exactly."""
    departments = {
        value.strip()
        for value in str(state.get("departments_available", "")).split(",")
        if value.strip()
    }
    if patient["required_department"] not in departments:
        return False
    care = patient["required_care_level"]
    if care == "ICU":
        bed_available = int(state["available_icu_beds"]) > 0
    elif care == "Emergency":
        bed_available = int(state["available_emergency_beds"]) > 0
    else:
        bed_available = int(state["available_general_beds"]) > 0
    if not bed_available:
        return False
    if int(patient["requires_ventilator"]) and int(state["ventilators_available"]) <= 0:
        return False
    if int(patient["requires_oxygen"]) and int(state["oxygen_units"]) <= 0:
        return False
    return True


def build_action_mask(patient: dict, states: list[dict]) -> np.ndarray:
    """Return 11 hospital actions plus the explicit no-allocation sentinel."""
    mask = np.zeros(ACTION_COUNT, dtype=np.bool_)
    for index, state in enumerate(states):
        mask[index] = hospital_is_eligible(patient, state)
    if not bool(mask[:NO_ALLOCATION_ACTION].any()):
        mask[NO_ALLOCATION_ACTION] = True
    return mask


def validate_action(action: int, mask: np.ndarray) -> tuple[bool, str]:
    """Validate an agent action without silently substituting another action."""
    try:
        value = int(action)
    except (TypeError, ValueError):
        return False, "invalid_action"
    if value < 0 or value >= ACTION_COUNT:
        return False, "invalid_action"
    if not bool(mask[value]):
        return False, "masked_action"
    return True, "valid"
