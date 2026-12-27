"""Small transition helpers kept separate for unit-testability."""

from __future__ import annotations


def occupied_beds(state: dict) -> int:
    return (
        int(state["total_general_beds"]) - int(state["available_general_beds"])
        + int(state["total_icu_beds"]) - int(state["available_icu_beds"])
        + int(state["total_emergency_beds"]) - int(state["available_emergency_beds"])
    )


def release_due(state: dict, day: int) -> int:
    """Release completed V2 active records and return the count released."""
    remaining = []
    released = 0
    for active in state.get("active", []):
        if int(active["discharge_day"]) <= day:
            patient = active["patient"]
            if patient["required_care_level"] == "ICU":
                bed, total = "available_icu_beds", "total_icu_beds"
            elif patient["required_care_level"] == "Emergency":
                bed, total = "available_emergency_beds", "total_emergency_beds"
            else:
                bed, total = "available_general_beds", "total_general_beds"
            state[bed] = min(int(state[bed]) + 1, int(state[total]))
            if int(patient["requires_ventilator"]):
                state["ventilators_available"] = min(int(state["ventilators_available"]) + 1, int(state["total_ventilators"]))
            if int(patient["requires_oxygen"]):
                state["oxygen_units"] = min(int(state["oxygen_units"]) + 1, int(state["total_oxygen_units"]))
            released += 1
        else:
            remaining.append(active)
    state["active"] = remaining
    return released
