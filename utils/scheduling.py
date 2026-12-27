"""Deterministic, hospital-scoped patient admission scheduling."""

from datetime import datetime


PRIORITY_RANK = {
    "Critical": 0,
    "High": 1,
    "Medium": 2,
    "Low": 3,
}


def waiting_minutes(patient, now=None):
    """Return established wait in minutes, or ``None`` when unavailable."""
    allocated_at = getattr(patient, "allocated_at", None)
    if allocated_at is None:
        return None
    current_time = now or datetime.utcnow()
    return max(0.0, (current_time - allocated_at).total_seconds() / 60)


def schedule_patients(patients, hospital_id=None, now=None):
    """Return allocated patients in deterministic recommended admission order.

    Timestamp-less legacy allocations remain eligible for display but are
    placed after timestamped patients of the same priority because their true
    waiting time cannot be established. The input records are never mutated.
    """
    current_time = now or datetime.utcnow()
    scoped = [
        patient for patient in patients
        if getattr(patient, "status", None) == "ALLOCATED"
        and (
            hospital_id is None
            or getattr(patient, "allocated_hospital_id", None) == hospital_id
        )
    ]

    def sort_key(patient):
        allocated_at = getattr(patient, "allocated_at", None)
        wait = waiting_minutes(patient, current_time)
        priority_rank = PRIORITY_RANK.get(getattr(patient, "priority", None), 99)
        # Timestamp-less legacy records follow timestamped records at the same
        # priority; no synthetic waiting time is assigned to them.
        missing_timestamp = 1 if allocated_at is None else 0
        return (
            priority_rank,
            missing_timestamp,
            -(wait or 0.0),
            allocated_at or datetime.max,
            getattr(patient, "patient_id", 0),
        )

    return sorted(scoped, key=sort_key)

