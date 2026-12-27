"""Read-only validation for the isolated V2 research input layer.

The validator never imports the application database and never writes files.
It validates provenance, source/derived separation, synthetic simulation
constraints, and the explicit coordinate/capacity decisions approved for V2.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "research_v2"
sys.path.insert(0, str(ROOT))
from scripts.build_research_dataset_v2 import (  # noqa: E402
    EXPECTED,
    FALLBACK_PROPORTIONS,
    KNOWN_CATEGORY_CAPACITIES,
    LOWER_BOUND_IDS,
    _simulation_capacities,
)


ORIGINS = {
    "REAL_SOURCE_OFFICIAL", "REAL_SOURCE_SECONDARY", "DERIVED_FROM_SOURCE",
    "SYNTHETIC", "UNKNOWN",
}
REQUIRED_FILES = {
    "hospital_reference.csv", "hospital_field_provenance.csv",
    "hospital_derived_fields.csv", "simulation_hospital_config.csv",
    "patient_profiles.csv", "demand_history.csv", "scenarios.json",
    "dataset_manifest.json",
}


def _require_columns(frame, columns, name):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise AssertionError(f"{name} is missing columns: {sorted(missing)}")


def _number(value, field):
    if value is None or (isinstance(value, float) and math.isnan(value)) or str(value).strip() == "":
        raise AssertionError(f"Missing numeric value for {field}")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise AssertionError(f"Non-finite numeric value for {field}")
    return numeric


def validate_dataset(data_dir=DATA_DIR):
    data_dir = Path(data_dir)
    missing_files = REQUIRED_FILES - {path.name for path in data_dir.iterdir()} if data_dir.exists() else REQUIRED_FILES
    if missing_files:
        raise AssertionError(f"V2 dataset is missing files: {sorted(missing_files)}")

    reference = pd.read_csv(data_dir / "hospital_reference.csv", dtype=str).fillna("")
    provenance = pd.read_csv(data_dir / "hospital_field_provenance.csv", dtype=str).fillna("")
    derived = pd.read_csv(data_dir / "hospital_derived_fields.csv", dtype=str).fillna("")
    simulation = pd.read_csv(data_dir / "simulation_hospital_config.csv", dtype=str).fillna("")
    patients = pd.read_csv(data_dir / "patient_profiles.csv", dtype=str).fillna("")
    demand = pd.read_csv(data_dir / "demand_history.csv", dtype=str).fillna("")
    scenarios = json.loads((data_dir / "scenarios.json").read_text(encoding="utf-8"))
    manifest = json.loads((data_dir / "dataset_manifest.json").read_text(encoding="utf-8"))

    ids = list(EXPECTED)
    _require_columns(reference, [
        "real_hospital_id", "hospital_name", "total_beds", "total_beds_qualifier",
        "published_general_beds", "published_icu_beds", "published_emergency_beds",
        "published_operation_theatres", "hdu_beds", "latitude", "longitude",
        "coordinate_status", "notes",
    ], "hospital_reference")
    _require_columns(provenance, [
        "entity_type", "entity_id", "field_name", "value", "value_origin",
        "source_type", "record_version", "is_primary_reference",
    ], "hospital_field_provenance")
    _require_columns(derived, [
        "real_hospital_id", "field_name", "value", "value_origin",
        "derivation_rule", "source_dependencies",
    ], "hospital_derived_fields")
    _require_columns(simulation, [
        "real_hospital_id", "simulation_total_beds", "simulation_total_general_beds",
        "simulation_total_icu_beds", "simulation_total_emergency_beds",
        "simulation_total_ventilators", "simulation_total_oxygen_units",
        "initial_available_general_beds", "initial_available_icu_beds",
        "initial_available_emergency_beds", "initial_ventilators_available",
        "initial_oxygen_units", "capacity_basis", "lower_bound_sensitivity_group",
        "value_origin",
    ], "simulation_hospital_config")
    _require_columns(patients, ["profile_id", "value_origin"], "patient_profiles")
    _require_columns(demand, [
        "date", "real_hospital_id", "patient_demand", "general_bed_demand",
        "icu_bed_demand", "emergency_bed_demand", "bed_demand", "value_origin",
    ], "demand_history")

    if len(reference) != 11 or reference["real_hospital_id"].tolist() != ids:
        raise AssertionError("hospital_reference must contain REAL-01..REAL-11 in order")
    if reference["real_hospital_id"].duplicated().any():
        raise AssertionError("hospital_reference has duplicate IDs")
    for row in reference.to_dict("records"):
        hid = row["real_hospital_id"]
        expected_name, total, qualifier = EXPECTED[hid]
        if row["hospital_name"] != expected_name or int(row["total_beds"]) != total:
            raise AssertionError(f"Approved total/name mismatch for {hid}")
        if row["total_beds_qualifier"] != qualifier:
            raise AssertionError(f"Approved qualifier mismatch for {hid}")
        if hid == "REAL-03":
            if row["published_general_beds"]:
                raise AssertionError("REAL-03 General must remain derived, not source-promoted")
            if row["latitude"] != "12.988302" or row["longitude"] != "77.572688":
                raise AssertionError("REAL-03 approved coordinate mismatch")
        if not row["latitude"] or not row["longitude"]:
            raise AssertionError(f"Missing approved coordinate for {hid}")
        if row["coordinate_status"] != "APPROVED_V2_COORDINATE":
            raise AssertionError(f"Unexpected coordinate status for {hid}")
        for field in ("published_general_beds", "published_icu_beds", "published_emergency_beds", "published_operation_theatres", "hdu_beds"):
            if row[field]:
                value = int(row[field])
                if value <= 0 or value > total:
                    raise AssertionError(f"Invalid {field} for {hid}")
        if hid == "REAL-06" and int(row["hdu_beds"]) != 8:
            raise AssertionError("Fortis Cunningham HDU must remain 8")
        if hid == "REAL-03" and (int(row["published_icu_beds"]) != 40 or int(row["published_emergency_beds"]) != 10):
            raise AssertionError("REAL-03 official ICU/emergency values changed")

    if set(provenance["value_origin"]) - ORIGINS:
        raise AssertionError("Unknown provenance value_origin present")
    if set(provenance["entity_type"]) - {"hospital", "simulation_hospital"}:
        raise AssertionError("Unknown provenance entity type present")
    if set(provenance["entity_id"]) != set(ids):
        raise AssertionError("Provenance does not cover all hospitals")
    if not (provenance["value_origin"] == "SYNTHETIC").any():
        raise AssertionError("Synthetic simulation fields are missing from provenance")
    provenance_text = "\n".join(provenance.astype(str).agg("|".join, axis=1))
    for required_text in ("502", "400+", "650-bed flagship hospital", "candidate"):
        if required_text.lower() not in provenance_text.lower():
            raise AssertionError(f"Required conflict/candidate provenance missing: {required_text}")
    if not ((provenance["entity_id"] == "REAL-03") & (provenance["field_name"] == "latitude_candidate")).any():
        raise AssertionError("REAL-03 coordinate candidate was not preserved")
    recommendation_rows = provenance[provenance["record_version"] == "COORDINATE_RECOMMENDATIONS_V2"]
    if len(recommendation_rows[(recommendation_rows["field_name"].isin(["latitude", "longitude"]))]["entity_id"].unique()) != 11:
        raise AssertionError("Approved coordinate provenance does not cover all 11 hospitals")
    recommendation_text = "\n".join(recommendation_rows.astype(str).agg("|".join, axis=1))
    for required_coordinate in ("12.9899334", "77.5723336", "13.028545", "77.569479", "12.959561", "77.648835"):
        if required_coordinate not in recommendation_text:
            raise AssertionError(f"Required alternate coordinate missing: {required_coordinate}")
    if "Not an official Apollo-published coordinate" not in recommendation_text:
        raise AssertionError("REAL-03 official-publication note is missing")

    if len(derived) != 1 or derived.iloc[0]["real_hospital_id"] != "REAL-03":
        raise AssertionError("Expected exactly one REAL-03 derived field")
    drow = derived.iloc[0]
    if drow["field_name"] != "derived_general_beds" or int(drow["value"]) != 150 or drow["value_origin"] != "DERIVED_FROM_SOURCE":
        raise AssertionError("REAL-03 General derivation is incorrect")
    if "200" not in drow["derivation_rule"] or "40" not in drow["derivation_rule"] or "10" not in drow["derivation_rule"]:
        raise AssertionError("REAL-03 derivation rule is incomplete")

    if simulation["real_hospital_id"].tolist() != ids or len(simulation) != 11:
        raise AssertionError("simulation_hospital_config must contain all 11 IDs")
    for row in simulation.to_dict("records"):
        hid = row["real_hospital_id"]
        total = int(row["simulation_total_beds"])
        expected = _simulation_capacities(hid, total)
        categories = {key: int(row[f"simulation_total_{key}_beds"]) for key in ("general", "icu", "emergency")}
        if categories != expected or sum(categories.values()) != total:
            raise AssertionError(f"Simulation categories are not deterministic/consistent for {hid}")
        if row["value_origin"] != "SYNTHETIC":
            raise AssertionError(f"Simulation state must be synthetic for {hid}")
        for category, value in categories.items():
            available = int(row[f"initial_available_{category}_beds"])
            if value <= 0 or available < 0 or available > value:
                raise AssertionError(f"Invalid {category} availability for {hid}")
        for field in ("simulation_total_ventilators", "simulation_total_oxygen_units"):
            total_equipment = int(row[field])
            available_field = "initial_ventilators_available" if "ventilator" in field else "initial_oxygen_units"
            if total_equipment <= 0 or int(row[available_field]) < 0 or int(row[available_field]) > total_equipment:
                raise AssertionError(f"Invalid equipment availability for {hid}")
        expected_group = str(hid in LOWER_BOUND_IDS).lower()
        if row["lower_bound_sensitivity_group"] != expected_group:
            raise AssertionError(f"Lower-bound sensitivity group mismatch for {hid}")

    if len(patients) != 1000 or patients["profile_id"].duplicated().any() or set(patients["value_origin"]) != {"SYNTHETIC"}:
        raise AssertionError("Patient profiles are not the preserved synthetic 1,000-row input")
    if len(demand) != 1980 or set(demand["real_hospital_id"]) != set(ids):
        raise AssertionError("Demand history must be 180 days x 11 hospitals")
    if demand["date"].nunique() != 180 or set(demand["value_origin"]) != {"SYNTHETIC"}:
        raise AssertionError("Demand history date/origin constraints failed")
    for row in demand.to_dict("records"):
        if int(row["general_bed_demand"]) + int(row["icu_bed_demand"]) + int(row["emergency_bed_demand"]) != int(row["bed_demand"]):
            raise AssertionError("Demand category values do not sum to bed_demand")

    if scenarios.get("dataset_version") != "research_v2":
        raise AssertionError("Scenario dataset version mismatch")
    lower = scenarios.get("lower_bound_capacity_sensitivity", {})
    if lower.get("primary_multiplier") != 1.0 or lower.get("sensitivity_multipliers") != [1.0, 1.2]:
        raise AssertionError("Lower-bound sensitivity design changed")
    if scenarios.get("coordinate_policy", {}).get("distance_comparable_ids") != ids:
        raise AssertionError("All 11 approved coordinates must be distance-comparable")
    if scenarios.get("coordinate_policy", {}).get("REAL-03") != "approved V2 secondary coordinate; not an official Apollo-published coordinate":
        raise AssertionError("REAL-03 coordinate policy is missing or incorrect")
    if scenarios.get("fallback_category_proportions", {}).get("general") != FALLBACK_PROPORTIONS["general"]:
        raise AssertionError("Synthetic category fallback changed")
    if manifest.get("experiment_status") != "NOT RUN":
        raise AssertionError("A final V2 experiment appears to have been run")
    if manifest.get("row_counts", {}).get("demand_history") != 1980:
        raise AssertionError("Dataset manifest row count mismatch")

    origin_counts = provenance["value_origin"].value_counts().to_dict()
    report = {
        "row_counts": {
            "hospital_reference": len(reference), "hospital_field_provenance": len(provenance),
            "hospital_derived_fields": len(derived), "simulation_hospital_config": len(simulation),
            "patient_profiles": len(patients), "demand_history": len(demand),
        },
        "provenance_counts": origin_counts,
        "distance_comparable_hospitals": len(scenarios["coordinate_policy"]["distance_comparable_ids"]),
        "experiment_status": manifest["experiment_status"],
    }
    return report


def main():
    report = validate_dataset()
    print(json.dumps(report, indent=2))
    print("V2 dataset validation passed.")


if __name__ == "__main__":
    main()
