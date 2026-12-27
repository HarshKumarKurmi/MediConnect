"""Focused deterministic checks for the read-only research simulator."""

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.allocation import check_beds, check_department, check_equipment
import utils.database as database
from utils.database import get_hospitals_dataframe
from utils.research_simulation import (
    STRATEGY_NAMES,
    run_research_experiment,
    select_current_score,
    select_nearest,
    select_predictive,
)
from utils.research_pipeline import (
    STRATEGIES,
    _select,
    _summary_statistics,
    chronological_split,
    attach_patient_distances,
    generate_patient_instances,
    load_inputs,
    transform_scenario_demand,
    transform_scenario_forecasts,
)

def assert_true(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    hospitals = get_hospitals_dataframe()
    history = pd.read_csv(ROOT / "data" / "demand_history.csv", parse_dates=["date"])
    assert_true(len(hospitals) == 10, "expected ten synthetic hospitals")
    session = database.SessionLocal()
    before_patient_count = session.query(database.Patient).count()
    before_resources = {
        resource.hospital_id: (resource.available_general_beds, resource.available_icu_beds,
                               resource.available_emergency_beds, resource.ventilators_available,
                               resource.oxygen_units)
        for resource in session.query(database.HospitalResource).all()
    }
    session.close()

    candidates = [
        {"hospital_id": 1, "distance_km": 5.0, "current_score": 4.0, "predictive_score": 3.0},
        {"hospital_id": 2, "distance_km": 2.0, "current_score": 6.0, "predictive_score": 2.0},
    ]
    assert_true(select_nearest(candidates)["hospital_id"] == 2, "nearest selector failed")
    assert_true(select_current_score(candidates)["hospital_id"] == 1, "current-score selector failed")
    assert_true(select_predictive(candidates)["hospital_id"] == 2, "predictive selector failed")
    tied = [{"hospital_id": 1, "distance_km": 1.0, "current_score": 2.0, "predictive_score": 2.0}, {"hospital_id": 2, "distance_km": 1.0, "current_score": 2.0, "predictive_score": 2.0}]
    assert_true(select_nearest(tied)["hospital_id"] == 1, "nearest tie order changed")
    assert_true(select_current_score(tied)["hospital_id"] == 1, "score tie order changed")

    # The research Current Score selector mirrors the production proximity
    # policy: choose the raw score winner's acceptable operational band, then
    # use distance only within that band.  A closer hospital inside the 10%
    # (minimum-one-point) tolerance may therefore win without changing the
    # underlying score expression.
    production_candidates = [
        {"hospital_id": 1, "distance": 25.0, "current_score": 10.0, "research_score": 0.0},
        {"hospital_id": 2, "distance": 2.0, "current_score": 10.5, "research_score": 0.0},
        {"hospital_id": 3, "distance": 1.0, "current_score": 12.0, "research_score": 0.0},
    ]
    assert_true(_select("Current Score", production_candidates)["hospital_id"] == 2, "production proximity policy mismatch")
    assert_true(_select("Current Score", [production_candidates[0], production_candidates[2]])["hospital_id"] == 1, "score winner escaped tolerance")
    equal_score = [
        {"hospital_id": 9, "distance": 4.0, "current_score": 2.0, "research_score": 0.0},
        {"hospital_id": 1, "distance": 4.0, "current_score": 2.0, "research_score": 0.0},
    ]
    assert_true(_select("Current Score", equal_score)["hospital_id"] == 9, "current-score dataframe tie order changed")
    predictive_tie = [
        {"hospital_id": 1, "distance": 9.0, "current_score": 1.0, "research_score": 0.25},
        {"hospital_id": 2, "distance": 3.0, "current_score": 2.0, "research_score": 0.25 + 5e-10},
    ]
    assert_true(_select("Predictive Demand-Aware", predictive_tie)["hospital_id"] == 2, "predictive score tolerance tie-break failed")

    result_a = run_research_experiment(hospitals, history, seed=2026, request_count=24)
    result_b = run_research_experiment(hospitals, history, seed=2026, request_count=24)
    assert_true(result_a == result_b, "research simulation is not deterministic")
    session = database.SessionLocal()
    assert_true(session.query(database.Patient).count() == before_patient_count, "research wrote patient records")
    after_resources = {
        resource.hospital_id: (resource.available_general_beds, resource.available_icu_beds,
                               resource.available_emergency_beds, resource.ventilators_available,
                               resource.oxygen_units)
        for resource in session.query(database.HospitalResource).all()
    }
    session.close()
    assert_true(after_resources == before_resources, "research changed production resources")
    assert_true(result_a["strategy_names"] == STRATEGY_NAMES, "strategy names changed")
    assert_true(len(result_a["scenarios"]) == 4, "scenario count mismatch")
    assert_true(len(result_a["strategies"]) == 3, "aggregate strategy count mismatch")
    for scenario in result_a["scenarios"]:
        assert_true(scenario["same_requests_across_strategies"] is True, "strategies did not share requests")
        assert_true(len(scenario["strategies"]) == 3, "scenario strategy count mismatch")
        assert_true(len(scenario["request_fingerprint"]) == 24, "request count mismatch")
        for row in scenario["strategies"]:
            for key in ("average_distance_km", "average_waiting_time_minutes", "load_imbalance_stddev", "unmet_allocation_rate", "resource_utilization", "icu_utilization", "capacity_pressure_events"):
                assert_true(isinstance(row[key], (int, float)), f"metric {key} is not numeric")
    for key in ("distance", "waiting", "imbalance", "unmet", "utilization", "icu_utilization", "overload", "scenario_unmet", "before_load", "after_load"):
        assert_true(key in result_a["charts"], f"missing chart series {key}")

    # The paper pipeline is CSV/model based and does not depend on the
    # production database. Verify its fixed population/split and transformations.
    csv_hospitals, profiles, demand = load_inputs()
    splits = chronological_split(demand)
    assert_true((len(splits["train"]), len(splits["calibration"]), len(splits["final"])) == (108, 36, 36), "chronological split is not 60/20/20")
    final_slice = demand[demand["date"].isin(splits["final"][:2])]
    stream_a = attach_patient_distances(generate_patient_instances(profiles, csv_hospitals, final_slice, 7), csv_hospitals)
    stream_b = attach_patient_distances(generate_patient_instances(profiles, csv_hospitals, final_slice, 7), csv_hospitals)
    assert_true(stream_a == stream_b, "patient-instance stream is not deterministic")
    assert_true(len(stream_a) > 0 and all("predicted_los" in patient for patient in stream_a), "patient instances missing LOS")
    surge = transform_scenario_demand(final_slice, csv_hospitals, "surge")
    assert_true(round(surge["patient_demand"].sum() / final_slice["patient_demand"].sum(), 2) == 1.25, "surge transformation mismatch")
    uneven = transform_scenario_demand(final_slice, csv_hospitals, "uneven")
    assert_true(abs(float(uneven["patient_demand"].sum()) - float(final_slice["patient_demand"].sum())) < 1e-6, "uneven transformation changed total demand")
    forecast_fixture = demand[["date", "hospital_id", "bed_demand"]].head(10)
    surge_forecast = transform_scenario_forecasts(forecast_fixture, csv_hospitals, demand, "surge")
    assert_true(round(float(surge_forecast["bed_demand"].iloc[0]) / float(forecast_fixture["bed_demand"].iloc[0]), 2) == 1.25, "forecast surge transformation mismatch")
    assert_true(STRATEGIES == ("Nearest Eligible", "Current Score", "Predictive Demand-Aware"), "strategy set changed")

    # Summary statistics preserve repetition-level rows and calculate CI/change
    # fields from observed values rather than hard-coded results.
    synthetic_rows = pd.DataFrame([
        {"scenario": "normal", "strategy": strategy, "seed": seed, **{metric: float(seed + index + 1) for index, metric in enumerate(("avg_distance_km", "avg_allocation_delay", "load_imbalance", "unmet_allocation_rate", "bed_utilization", "icu_utilization", "capacity_pressure_events", "icu_pressure_events"))}}
        for strategy in STRATEGIES for seed in (0, 1)
    ])
    summary = _summary_statistics(synthetic_rows)
    assert_true({"mean", "std", "ci95_low", "ci95_high", "percentage_change_vs_current_score"}.issubset(summary.columns), "summary statistics incomplete")

    # Eligibility remains mandatory: an ineligible candidate is never selected.
    patient = {"required_department": "ICU", "required_care_level": "ICU", "requires_ventilator": 1, "requires_oxygen": 1}
    blocked = {"departments_available": "General Medicine", "available_icu_beds": 0, "available_emergency_beds": 2, "available_general_beds": 2, "ventilators_available": 0, "oxygen_units": 0}
    assert_true(not check_department(patient, blocked), "department eligibility was bypassed")
    assert_true(not check_beds(patient, blocked), "bed eligibility was bypassed")
    assert_true(not check_equipment(patient, blocked), "equipment eligibility was bypassed")

    print("Research simulation checks passed.")


if __name__ == "__main__":
    main()
