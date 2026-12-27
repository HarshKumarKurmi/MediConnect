import pandas as pd
from utils.distance import calculate_distance_km


SCORE_TIE_EPSILON = 1e-9

def check_beds(patient, hospital):
    if patient["required_care_level"] == "ICU":
        return hospital["available_icu_beds"] > 0
    elif patient["required_care_level"] == "Emergency":
        return hospital["available_emergency_beds"] > 0
    else:
        return hospital["available_general_beds"] > 0


def check_equipment(patient, hospital):
    if patient["requires_ventilator"] and hospital["ventilators_available"] <= 0:
        return False
    if patient["requires_oxygen"] and hospital["oxygen_units"] <= 0:
        return False
    return True


def check_department(patient, hospital):
    depts = [d.strip() for d in hospital["departments_available"].split(",")]
    return patient["required_department"] in depts


def calculate_score(hospital):
    return (
        hospital["hospital_load"] * 0.5
        + hospital["avg_waiting_time_minutes"] * 0.3
        + hospital["patient_queue_length"] * 0.2
    )


def _eligibility_checks(patient, hospital):
    """Return the same eligibility conditions used by allocation."""
    department_available = check_department(patient, hospital)
    bed_available = check_beds(patient, hospital)
    ventilator_available = (
        not patient["requires_ventilator"]
        or hospital["ventilators_available"] > 0
    )
    oxygen_available = (
        not patient["requires_oxygen"]
        or hospital["oxygen_units"] > 0
    )

    return {
        "department_available": department_available,
        "bed_available": bed_available,
        "ventilator_available": ventilator_available,
        "oxygen_available": oxygen_available,
    }


def _eligibility_check_labels(patient, checks):
    """Build user-facing labels only for checks relevant to this patient."""
    labels = [
        {
            "key": "department_available",
            "label": "Required department available",
        },
        {
            "key": "bed_available",
            "label": f"{patient['required_care_level']} bed available",
        },
    ]

    if patient["requires_ventilator"]:
        labels.append({
            "key": "ventilator_available",
            "label": "Ventilator available",
        })
    if patient["requires_oxygen"]:
        labels.append({
            "key": "oxygen_available",
            "label": "Oxygen available",
        })

    return [
        {"label": item["label"], "passed": bool(checks[item["key"]])}
        for item in labels
    ]


def evaluate_hospitals(
    patient,
    hospitals_df,
    patient_latitude=None,
    patient_longitude=None,
):
    """Evaluate hospitals and retain the exact pre-reservation ranking snapshot.

    The returned metadata is derived from the same checks and score used by
    ``assign_hospital``.  Eligible hospitals remain in dataframe iteration
    order; the separate ``comparison`` list is only for display.
    """
    eligible_hospitals = []
    location_available = (
        patient_latitude is not None and patient_longitude is not None
    )

    for _, hospital in hospitals_df.iterrows():

        checks = _eligibility_checks(patient, hospital)
        if not all(checks.values()):
            continue

        score = calculate_score(hospital)

        distance_km = None
        if location_available:
            try:
                distance_km = calculate_distance_km(
                    patient_latitude,
                    patient_longitude,
                    hospital.get("latitude"),
                    hospital.get("longitude"),
                )
            except ValueError:
                # A malformed hospital coordinate must not make the entire
                # allocation fail. It simply cannot participate in a distance
                # tie-break.
                distance_km = None

        hospital_id = hospital.get("hospital_id")
        eligible_hospitals.append({
            "hospital_id": (
                int(hospital_id)
                if hospital_id is not None and not pd.isna(hospital_id)
                else None
            ),
            "hospital_name": hospital["hospital_name"],
            "score": float(score),
            "hospital_load": float(hospital["hospital_load"]),
            # Preserve the exact numeric snapshot used in calculate_score.
            "avg_waiting_time_minutes": float(
                hospital["avg_waiting_time_minutes"]
            ),
            "patient_queue_length": int(hospital["patient_queue_length"]),
            "latitude": hospital.get("latitude"),
            "longitude": hospital.get("longitude"),
            "distance_km": distance_km,
            "eligibility_checks": _eligibility_check_labels(patient, checks),
        })

    if not eligible_hospitals:
        return {
            "selected_hospital_id": None,
            "selected_hospital_name": (
                "No Hospital Available (no beds/equipment match)"
            ),
            "selected_score": None,
            "selected_hospital_load": None,
            "selected_avg_waiting_time_minutes": None,
            "selected_patient_queue_length": None,
            "selected_distance_km": None,
            "selected_hospital_latitude": None,
            "selected_hospital_longitude": None,
            "patient_location_available": location_available,
            "distance_tiebreak_used": False,
            "best_operational_score": None,
            "operational_tolerance": None,
            "operational_tolerance_is_heuristic": False,
            "operational_tolerance_note": None,
            "raw_score_winner_hospital_id": None,
            "raw_score_winner_hospital_name": None,
            "selected_is_raw_score_winner": False,
            "proximity_influenced_selection": False,
            "selection_reason": None,
            "selected_eligibility_checks": [],
            "eligible_hospitals": [],
            "comparison": [],
        }

    # First determine the score winner using the original deterministic
    # dataframe-order behavior. Proximity is applied only after this snapshot
    # has been established, and only for candidates within the approved
    # operational tolerance.
    raw_score_winner = eligible_hospitals[0]
    for candidate in eligible_hospitals[1:]:
        if candidate["score"] < raw_score_winner["score"] - SCORE_TIE_EPSILON:
            raw_score_winner = candidate

    best_operational_score = min(item["score"] for item in eligible_hospitals)
    operational_tolerance = (
        max(1.0, best_operational_score * 0.10)
        if location_available
        else None
    )

    for candidate in eligible_hospitals:
        candidate["operationally_acceptable"] = (
            candidate["score"] <= best_operational_score + operational_tolerance
            if operational_tolerance is not None
            else None
        )
        candidate["distance_available"] = candidate["distance_km"] is not None

    best = raw_score_winner
    distance_tiebreak_used = False
    proximity_influenced_selection = False
    proximity_candidates_available = False
    if location_available and operational_tolerance is not None:
        nearby_acceptable = [
            candidate
            for candidate in eligible_hospitals
            if candidate["operationally_acceptable"]
            and candidate["distance_km"] is not None
        ]
        if nearby_acceptable:
            proximity_candidates_available = True
            # min() is stable, so equal distances retain dataframe order.
            nearest = min(candidate["distance_km"] for candidate in nearby_acceptable)
            best = next(
                candidate
                for candidate in nearby_acceptable
                if candidate["distance_km"] == nearest
            )
            proximity_influenced_selection = best is not raw_score_winner
            distance_tiebreak_used = (
                proximity_influenced_selection
                and abs(best["score"] - raw_score_winner["score"])
                <= SCORE_TIE_EPSILON
            )

    if not location_available:
        selection_reason = (
            "Selected because it had the lowest allocation score among hospitals "
            "that satisfied the required department, bed, and equipment checks. "
            "Patient location was not provided, so proximity was not considered."
        )
    elif proximity_influenced_selection:
        selection_reason = (
            "The selected hospital was within the acceptable operational range "
            "and was closer to the patient's provided location."
        )
    elif not proximity_candidates_available:
        selection_reason = (
            "Proximity could not be used because acceptable candidates did not "
            "have valid hospital coordinates."
        )
    else:
        selection_reason = (
            "The hospital had the lowest allocation score among eligible "
            "hospitals within the acceptable operational range."
        )

    # Python's sort is stable, preserving dataframe order for equal scores in
    # the display comparison. Always include the selected hospital, plus at
    # most two other eligible hospitals. The comparison itself never changes
    # selection.
    comparison = [best] + [
        candidate for candidate in sorted(
            eligible_hospitals,
            key=lambda item: item["score"],
        )
        if candidate is not best
    ][:2]
    comparison.sort(key=lambda item: item["score"])

    return {
        "selected_hospital_id": best["hospital_id"],
        "selected_hospital_name": best["hospital_name"],
        "selected_score": best["score"],
        "selected_hospital_load": best["hospital_load"],
        "selected_avg_waiting_time_minutes": (
            best["avg_waiting_time_minutes"]
        ),
        "selected_patient_queue_length": best["patient_queue_length"],
        "selected_distance_km": best["distance_km"],
        "selected_hospital_latitude": best["latitude"],
        "selected_hospital_longitude": best["longitude"],
        "patient_location_available": location_available,
        "distance_tiebreak_used": distance_tiebreak_used,
        "best_operational_score": best_operational_score,
        "operational_tolerance": operational_tolerance,
        "operational_tolerance_is_heuristic": location_available,
        "operational_tolerance_note": (
            "Product/design heuristic; not clinically validated."
            if location_available
            else None
        ),
        "raw_score_winner_hospital_id": raw_score_winner["hospital_id"],
        "raw_score_winner_hospital_name": raw_score_winner["hospital_name"],
        "selected_is_raw_score_winner": best is raw_score_winner,
        "proximity_influenced_selection": proximity_influenced_selection,
        "selection_reason": selection_reason,
        "selected_eligibility_checks": best["eligibility_checks"],
        "eligible_hospitals": eligible_hospitals,
        "comparison": comparison,
    }


def assign_hospital(patient, hospitals_df):
    """Return only the selected hospital name for compatibility."""
    evaluation = evaluate_hospitals(patient, hospitals_df)
    return evaluation["selected_hospital_name"]
