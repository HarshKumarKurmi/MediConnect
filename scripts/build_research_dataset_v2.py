"""Build the isolated V2 real-hospital research input layer.

This builder is deliberately separate from the application importer and from
the V1 research files.  It reads the frozen V2 manifest and the dated
verification addendum, then writes only ``data/research_v2``.  Every capacity
and operational value created here is labelled as a synthetic simulation
value unless it is explicitly source-backed in the reference layer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from datetime import date
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "real_hospitals_manifest_v2.csv"
DEFAULT_ADDENDUM = Path.home() / "Downloads" / (
    "MediConnect_real_hospital_verification_addendum_2026-10-05.csv"
)
DEFAULT_COORDINATES = Path.home() / "Downloads" / (
    "MediConnect_V2_final_coordinate_recommendations.csv"
)
OUTPUT_DIR = ROOT / "data" / "research_v2"
DATASET_VERSION = "research_v2"
DEMAND_SEED = 20260828
DEMAND_DAYS = 180

EXPECTED = {
    "REAL-01": ("Apollo Hospitals Bannerghatta Road", 350, "exact"),
    "REAL-02": ("Apollo Speciality Hospital Jayanagar", 150, "exact"),
    "REAL-03": ("Apollo Hospitals Sheshadripuram", 200, "exact"),
    "REAL-04": ("Aster CMI Hospital", 500, "exact"),
    "REAL-05": ("Fortis Hospital Bannerghatta Road", 284, "exact"),
    "REAL-06": ("Fortis Hospital Cunningham Road", 119, "exact"),
    "REAL-07": ("Ramaiah Memorial Hospital", 500, "lower_bound"),
    "REAL-08": ("BGS Gleneagles Global Hospital Kengeri", 450, "lower_bound"),
    "REAL-09": ("Sakra World Hospital", 350, "exact"),
    "REAL-10": ("Mazumdar Shaw Medical Centre", 400, "lower_bound"),
    "REAL-11": ("Manipal Hospital Old Airport Road", 600, "exact"),
}

KNOWN_CATEGORY_CAPACITIES = {
    "REAL-03": {"general": 150, "icu": 40, "emergency": 10},
    "REAL-06": {"icu": 36},
    "REAL-07": {"icu": 150},
    "REAL-09": {"icu": 80},
}

FALLBACK_PROPORTIONS = {"general": 622, "icu": 144, "emergency": 74}
LOWER_BOUND_IDS = {"REAL-07", "REAL-08", "REAL-10"}

REFERENCE_COLUMNS = [
    "real_hospital_id", "hospital_name", "branch_name", "address",
    "total_beds", "total_beds_qualifier", "published_general_beds",
    "published_icu_beds", "published_emergency_beds",
    "published_operation_theatres", "hdu_beds", "departments_services_raw",
    "emergency_service_raw", "latitude", "longitude", "coordinate_status",
    "source_url", "source_type", "verified_at", "notes", "research_status",
]

PROVENANCE_COLUMNS = [
    "entity_type", "entity_id", "field_name", "value", "value_origin",
    "source_type", "source_date", "source_url", "record_version",
    "derivation_rule", "notes", "is_primary_reference",
]

DERIVED_COLUMNS = [
    "real_hospital_id", "field_name", "value", "value_origin",
    "derivation_rule", "source_dependencies", "notes",
]

SIMULATION_COLUMNS = [
    "real_hospital_id", "simulation_total_beds",
    "simulation_total_general_beds", "simulation_total_icu_beds",
    "simulation_total_emergency_beds", "simulation_total_ventilators",
    "simulation_total_oxygen_units", "initial_available_general_beds",
    "initial_available_icu_beds", "initial_available_emergency_beds",
    "initial_ventilators_available", "initial_oxygen_units", "capacity_basis",
    "category_capacity_method", "operational_state_method",
    "lower_bound_sensitivity_group", "value_origin", "notes",
]


def _clean(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def _int_or_none(value):
    text = _clean(value)
    if not text:
        return None
    return int(float(text))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _addendum_map(addendum: pd.DataFrame) -> dict[str, dict[str, list[dict]]]:
    mapped: dict[str, dict[str, list[dict]]] = {}
    for row in addendum.to_dict("records"):
        mapped.setdefault(_clean(row["real_hospital_id"]), {}).setdefault(
            _clean(row["field_name"]), []
        ).append(row)
    return mapped


def _first_addendum_value(mapped, hospital_id, field_name):
    rows = mapped.get(hospital_id, {}).get(field_name, [])
    return _clean(rows[0]["value"]) if rows else ""


def _first_addendum_row(mapped, hospital_id, field_name):
    rows = mapped.get(hospital_id, {}).get(field_name, [])
    return rows[0] if rows else None


def _coordinate_map(coordinates: pd.DataFrame) -> dict[str, dict]:
    required = {
        "real_hospital_id", "hospital_name", "latitude", "longitude",
        "recommended_coordinate_source", "confidence", "notes",
    }
    missing = required - set(coordinates.columns)
    if missing:
        raise ValueError(f"Coordinate recommendations are missing columns: {sorted(missing)}")
    mapped = {}
    for row in coordinates.to_dict("records"):
        hid = _clean(row["real_hospital_id"])
        if hid in mapped or hid not in EXPECTED:
            raise ValueError(f"Invalid or duplicate coordinate recommendation: {hid}")
        if _clean(row["hospital_name"]) != EXPECTED[hid][0]:
            raise ValueError(f"Coordinate hospital name mismatch for {hid}")
        latitude = float(row["latitude"])
        longitude = float(row["longitude"])
        if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
            raise ValueError(f"Coordinate out of range for {hid}")
        mapped[hid] = {
            "latitude": _clean(row["latitude"]),
            "longitude": _clean(row["longitude"]),
            "source": _clean(row["recommended_coordinate_source"]),
            "confidence": _clean(row["confidence"]),
            "notes": _clean(row["notes"]),
        }
    if set(mapped) != set(EXPECTED):
        raise ValueError("Coordinate recommendations must contain exactly REAL-01..REAL-11")
    return mapped


def _source_origin(source_value: str) -> str:
    value = _clean(source_value).upper()
    if value == "DERIVED_FROM_SOURCE":
        return "DERIVED_FROM_SOURCE"
    if "SECONDARY" in value:
        return "REAL_SOURCE_SECONDARY"
    if value in {"REAL_SOURCE", "OFFICIAL", "REAL_SOURCE_OFFICIAL"}:
        return "REAL_SOURCE_OFFICIAL"
    return "UNKNOWN"


def _source_type_for_manifest(row, field_name: str) -> str:
    source_type = _clean(row.get("source_type"))
    if field_name in {"latitude", "longitude"}:
        return "Secondary coordinate source (manifest V2)"
    return source_type or "Manifest V2 source"


def _make_reference(manifest: pd.DataFrame, addendum_map: dict, coordinates: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for source in manifest.to_dict("records"):
        hid = _clean(source["hospital_id"])
        if hid not in EXPECTED:
            raise ValueError(f"Unexpected hospital ID in manifest: {hid}")
        name, total, qualifier = EXPECTED[hid]
        if _clean(source["hospital_name"]) != name:
            raise ValueError(f"Hospital name mismatch for {hid}")

        # The approved coordinate recommendations are promoted only in this
        # isolated V2 layer. Original coordinate versions remain in provenance.
        latitude = coordinates[hid]["latitude"]
        longitude = coordinates[hid]["longitude"]
        coordinate_status = "APPROVED_V2_COORDINATE"

        departments = _first_addendum_value(addendum_map, hid, "departments_services")
        if not departments:
            departments = _clean(source.get("departments"))
        emergency = _first_addendum_value(addendum_map, hid, "emergency_service")
        if not emergency:
            emergency = _clean(source.get("emergency_service"))

        published_general = ""  # REAL-03's 150 is derived, never source-reported.
        published_icu = ""
        if hid in {"REAL-03", "REAL-06", "REAL-07", "REAL-09"}:
            published_icu = str(KNOWN_CATEGORY_CAPACITIES[hid]["icu"])
        published_emergency = "10" if hid == "REAL-03" else ""

        operation_theatres = ""
        if hid in {"REAL-04", "REAL-06", "REAL-08", "REAL-09"}:
            operation_theatres = _first_addendum_value(
                addendum_map, hid, "published_operation_theatres"
            )
            if not operation_theatres:
                operation_theatres = _clean(source.get("operation_theatres"))

        hdu = _first_addendum_value(addendum_map, hid, "hdu_beds")
        if hid == "REAL-06" and not hdu:
            hdu = "8"

        if hid == "REAL-11":
            notes = (
                "Primary total is 600 licensed beds from the dated corporate filing; "
                "the separate 650-bed website description remains a provenance conflict. "
                "Secondary ICU/OT values are reference-only."
            )
        elif hid in LOWER_BOUND_IDS:
            notes = (
                f"Primary simulation uses the conservative {total}-bed lower-bound floor; "
                "this is not an exact real capacity. "
                + _clean(source.get("notes"))
            )
        else:
            notes = _clean(source.get("notes"))
        if hid == "REAL-03":
            notes = notes.replace(
                "No coordinate pair added because a sufficiently direct coordinate source was not established in this pass.",
                "The original manifest omitted a coordinate; the approved V2 coordinate is retained from the separate recommendation layer.",
            )
            notes += " General=150 is derived only from total minus official ICU and emergency values."
        if hid == "REAL-06":
            notes += " HDU=8 is a separate field and is never converted to another bed category."

        rows.append({
            "real_hospital_id": hid,
            "hospital_name": name,
            "branch_name": _clean(source.get("branch_name")),
            # Promote a newly researched official address when available;
            # the original manifest address remains preserved in provenance.
            "address": _first_addendum_value(addendum_map, hid, "address") or _clean(source.get("address")),
            "total_beds": total,
            "total_beds_qualifier": qualifier,
            "published_general_beds": published_general,
            "published_icu_beds": published_icu,
            "published_emergency_beds": published_emergency,
            "published_operation_theatres": operation_theatres,
            "hdu_beds": hdu,
            "departments_services_raw": departments,
            "emergency_service_raw": emergency,
            "latitude": latitude,
            "longitude": longitude,
            "coordinate_status": coordinate_status,
            "source_url": _clean(source.get("source_url")),
            "source_type": _clean(source.get("source_type")),
            "verified_at": _clean(source.get("verified_at")),
            "notes": notes,
            "research_status": _clean(source.get("research_status")),
        })
    return pd.DataFrame(rows, columns=REFERENCE_COLUMNS)


def _provenance_row(entity_id, field_name, value, origin, source_type, source_date,
                    source_url, record_version, notes, *, derivation_rule="",
                    primary=False, entity_type="hospital"):
    return {
        "entity_type": entity_type,
        "entity_id": entity_id,
        "field_name": field_name,
        "value": value,
        "value_origin": origin,
        "source_type": source_type,
        "source_date": source_date,
        "source_url": source_url,
        "record_version": record_version,
        "derivation_rule": derivation_rule,
        "notes": notes,
        "is_primary_reference": str(bool(primary)).lower(),
    }


def _make_provenance(manifest: pd.DataFrame, addendum: pd.DataFrame,
                     reference: pd.DataFrame, coordinates: dict[str, dict]):
    rows = []
    ref_by_id = reference.set_index("real_hospital_id").to_dict("index")
    manifest_fields = {
        "hospital_name": "hospital_name", "branch_name": "branch_name",
        "address": "address", "total_beds": "total_beds",
        "total_beds_qualifier": "total_beds_qualifier", "latitude": "latitude",
        "longitude": "longitude", "total_general_beds": "published_general_beds",
        "total_icu_beds": "published_icu_beds",
        "total_emergency_beds": "published_emergency_beds",
        "operation_theatres": "published_operation_theatres",
        "departments": "departments_services_raw",
        "emergency_service": "emergency_service_raw", "source_url": "source_url",
        "source_type": "source_type", "verified_at": "verified_at",
        "notes": "notes", "research_status": "research_status",
    }
    for source in manifest.to_dict("records"):
        hid = _clean(source["hospital_id"])
        for source_field, reference_field in manifest_fields.items():
            value = _clean(source.get(source_field))
            origin = "REAL_SOURCE_SECONDARY" if source_field in {"latitude", "longitude"} else "REAL_SOURCE_OFFICIAL"
            note = "Original frozen manifest V2 observation; retained for versioned provenance."
            primary = False
            if hid == "REAL-03" and source_field == "total_general_beds":
                origin = "DERIVED_FROM_SOURCE"
                note = "The historical manifest value is reconciled as derived; it is not independently source-reported."
            # The frozen manifest coordinate versions remain historical
            # provenance; the approved recommendation rows below are primary
            # for the isolated V2 reference layer.
            if source_field in {"latitude", "longitude"}:
                primary = False
            if source_field == "total_beds":
                primary = True
            if source_field == "address":
                primary = True
            if value:
                rows.append(_provenance_row(
                    hid, reference_field, value, origin,
                    _source_type_for_manifest(source, source_field),
                    _clean(source.get("verified_at")), _clean(source.get("source_url")),
                    "MANIFEST_V2_2026-08-28", note, primary=primary,
                ))
        # Explicit UNKNOWN rows make missing real category capacities visible.
        for field in ("published_general_beds", "published_icu_beds", "published_emergency_beds",
                      "published_operation_theatres", "hdu_beds"):
            if not _clean(ref_by_id[hid].get(field)) and not any(
                r["entity_id"] == hid and r["field_name"] == field for r in rows
            ):
                rows.append(_provenance_row(
                    hid, field, "", "UNKNOWN", "Not found in approved source set",
                    "", "", "MANIFEST_V2_2026-08-28",
                    "No source-backed value promoted to the real reference layer.",
                ))

    for record in addendum.to_dict("records"):
        hid = _clean(record["real_hospital_id"])
        field = _clean(record["field_name"])
        origin = _source_origin(record.get("value_origin"))
        value = _clean(record.get("value"))
        notes = _clean(record.get("notes"))
        primary = False
        rows.append(_provenance_row(
            hid, field, value, origin, _clean(record.get("source_type")),
            _clean(record.get("source_date")), _clean(record.get("source_url")),
            "ADDENDUM_2026-10-05", notes, primary=primary,
        ))

    # Conflicts explicitly named in the approved reconciliation decision.
    conflicts = [
        ("REAL-04", "total_beds_conflict", "502", "REAL_SOURCE_OFFICIAL",
         "Aster Feb-2026 investor presentation", "2026-02", "Dated conflict; 500 remains primary."),
        ("REAL-05", "total_beds_conflict", "400+", "REAL_SOURCE_OFFICIAL",
         "Fortis marketing page section", "", "Unresolved conflict; 284 remains primary."),
        ("REAL-08", "total_beds_conflict", "450 (qualifier unresolved)", "REAL_SOURCE_OFFICIAL",
         "BGS current public page", "2026", "Retain lower_bound until the qualifier is revalidated."),
        ("REAL-11", "total_beds_conflict", "650-bed flagship hospital", "REAL_SOURCE_OFFICIAL",
         "Manipal official website", "", "Website description conflicts with 600 licensed beds."),
        ("REAL-11", "published_icu_beds_secondary", "144", "REAL_SOURCE_SECONDARY",
         "Hospital-directory sources", "", "Reference-only; not promoted to primary simulation capacity."),
        ("REAL-11", "published_operation_theatres_secondary", "20", "REAL_SOURCE_SECONDARY",
         "Hospital-directory sources", "", "Reference-only; not promoted to primary simulation capacity."),
    ]
    for hid, field, value, origin, source_type, source_date, notes in conflicts:
        rows.append(_provenance_row(
            hid, field, value, origin, source_type, source_date, "",
            "ADDENDUM_2026-10-05", notes,
        ))

    # The previous REAL-03 candidate remains in historical provenance; the
    # approved coordinate recommendation below is now the V2 primary value.
    for field, value in (("latitude", "12.988302"), ("longitude", "77.572688")):
        rows.append(_provenance_row(
            "REAL-03", f"{field}_candidate", value, "REAL_SOURCE_SECONDARY",
            "Secondary geographic listing", "", "", "ADDENDUM_2026-10-05",
            "Candidate only; do not use for distance experiments until independently verified.",
        ))

    # Approved V2 coordinate recommendations. These are not presented as
    # hospital-published coordinates; source type and confidence are retained
    # exactly as supplied by the recommendation file.
    for hid in EXPECTED:
        coordinate = coordinates[hid]
        note = (
            f"Approved V2 coordinate recommendation; confidence={coordinate['confidence']}. "
            f"{coordinate['notes']}"
        )
        if hid == "REAL-03":
            note += " Not an official Apollo-published coordinate."
        for field in ("latitude", "longitude"):
            rows.append(_provenance_row(
                hid, field, coordinate[field], "REAL_SOURCE_SECONDARY",
                coordinate["source"], "", "", "COORDINATE_RECOMMENDATIONS_V2",
                note, primary=True,
            ))

    # Explicit alternate coordinates named by the approved recommendations.
    alternates = {
        "REAL-03": (("latitude", "12.9899334"), ("longitude", "77.5723336"), "Secondary network source; alternate to approved coordinate."),
        "REAL-07": (("latitude", "13.028545"), ("longitude", "77.569479"), "Wikidata; nearby alternate to approved coordinate."),
        "REAL-11": (("latitude", "12.959561"), ("longitude", "77.648835"), "VIDAL network list; nearby alternate to approved coordinate."),
    }
    for hid, ((lat_field, lat), (lon_field, lon), note) in alternates.items():
        rows.append(_provenance_row(
            hid, f"{lat_field}_alternate", lat, "REAL_SOURCE_SECONDARY",
            note.split(";")[0], "", "", "COORDINATE_RECOMMENDATIONS_V2", note,
        ))
        rows.append(_provenance_row(
            hid, f"{lon_field}_alternate", lon, "REAL_SOURCE_SECONDARY",
            note.split(";")[0], "", "", "COORDINATE_RECOMMENDATIONS_V2", note,
        ))
    # REAL-10's recommendation names an alternate conflict but does not give
    # its numeric pair; preserve the note without inventing coordinates.
    rows.append(_provenance_row(
        "REAL-10", "coordinate_alternate_note", "Unrelated network-list coordinate (numeric value not supplied)",
        "UNKNOWN", "Unspecified network listing", "", "", "COORDINATE_RECOMMENDATIONS_V2",
        "Alternate/conflict noted in the approved CSV; no coordinate was fabricated.",
    ))

    # Simulation fields are explicitly synthetic and are kept in the same
    # sidecar so a downstream consumer can classify every hospital-related
    # field without inferring provenance from column names.
    for source in reference.to_dict("records"):
        hid = source["real_hospital_id"]
        total = int(source["total_beds"])
        capacities = _simulation_capacities(hid, total)
        equipment = {
            "simulation_total_ventilators": max(1, round(capacities["icu"] * 0.20)),
            "simulation_total_oxygen_units": max(1, round(capacities["icu"] * 0.75)),
        }
        synthetic_values = {
            "simulation_total_beds": total,
            "simulation_total_general_beds": capacities["general"],
            "simulation_total_icu_beds": capacities["icu"],
            "simulation_total_emergency_beds": capacities["emergency"],
            **equipment,
            "initial_available_general_beds": math.floor(capacities["general"] * 0.75),
            "initial_available_icu_beds": math.floor(capacities["icu"] * 0.75),
            "initial_available_emergency_beds": math.floor(capacities["emergency"] * 0.75),
            "initial_ventilators_available": equipment["simulation_total_ventilators"],
            "initial_oxygen_units": equipment["simulation_total_oxygen_units"],
        }
        for field, value in synthetic_values.items():
            rows.append(_provenance_row(
                hid, field, str(value), "SYNTHETIC", "Synthetic simulation convention",
                "2026-10-06", "", "V2_SIMULATION_2026-10-06",
                "Development/test value only; never a real hospital inventory claim.",
                primary=False, entity_type="simulation_hospital",
            ))
    return pd.DataFrame(rows, columns=PROVENANCE_COLUMNS)


def _largest_remainder(total: int, weights: dict[str, float]) -> dict[str, int]:
    raw = {key: total * value / sum(weights.values()) for key, value in weights.items()}
    result = {key: int(math.floor(value)) for key, value in raw.items()}
    remaining = total - sum(result.values())
    order = sorted(raw, key=lambda key: (raw[key] - result[key], key), reverse=True)
    for key in order[:remaining]:
        result[key] += 1
    return result


def _simulation_capacities(hid: str, total: int) -> dict[str, int]:
    known = KNOWN_CATEGORY_CAPACITIES.get(hid, {})
    result = dict(known)
    missing = [key for key in ("general", "icu", "emergency") if key not in result]
    remainder = total - sum(result.values())
    if remainder <= 0 or not missing:
        if remainder != 0:
            raise ValueError(f"Known capacities exceed total for {hid}")
        return result
    weights = {key: FALLBACK_PROPORTIONS[key] for key in missing}
    result.update(_largest_remainder(remainder, weights))
    return result


def _make_simulation(reference: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for source in reference.to_dict("records"):
        hid = source["real_hospital_id"]
        total = int(source["total_beds"])
        capacities = _simulation_capacities(hid, total)
        ventilators = max(1, round(capacities["icu"] * 0.20))
        oxygen = max(1, round(capacities["icu"] * 0.75))
        available = {key: math.floor(capacities[key] * 0.75) for key in capacities}
        rows.append({
            "real_hospital_id": hid,
            "simulation_total_beds": total,
            "simulation_total_general_beds": capacities["general"],
            "simulation_total_icu_beds": capacities["icu"],
            "simulation_total_emergency_beds": capacities["emergency"],
            "simulation_total_ventilators": ventilators,
            "simulation_total_oxygen_units": oxygen,
            "initial_available_general_beds": available["general"],
            "initial_available_icu_beds": available["icu"],
            "initial_available_emergency_beds": available["emergency"],
            "initial_ventilators_available": ventilators,
            "initial_oxygen_units": oxygen,
            "capacity_basis": "CONSERVATIVE_LOWER_BOUND_FLOOR" if hid in LOWER_BOUND_IDS else "APPROVED_PRIMARY_TOTAL",
            "category_capacity_method": "SOURCE_BACKED_FIRST; missing categories use synthetic 622/144/74 fallback with largest remainder",
            "operational_state_method": "Synthetic initial availability is floor(75% of category capacity); equipment availability starts at synthetic totals.",
            "lower_bound_sensitivity_group": str(hid in LOWER_BOUND_IDS).lower(),
            "value_origin": "SYNTHETIC",
            "notes": "Development/test simulation input only; no value is a live or real inventory measurement.",
        })
    return pd.DataFrame(rows, columns=SIMULATION_COLUMNS)


def _make_derived():
    return pd.DataFrame([
        {
            "real_hospital_id": "REAL-03",
            "field_name": "derived_general_beds",
            "value": 150,
            "value_origin": "DERIVED_FROM_SOURCE",
            "derivation_rule": "200 total beds - 40 official ICU beds - 10 official emergency beds",
            "source_dependencies": "total_beds=200; published_icu_beds=40; published_emergency_beds=10",
            "notes": "Derived remainder only; not independently source-reported as General beds.",
        }
    ], columns=DERIVED_COLUMNS)


def _make_patients() -> pd.DataFrame:
    source = pd.read_csv(ROOT / "data" / "patients.csv")
    source = source.rename(columns={"patient_id": "profile_id"})
    source["value_origin"] = "SYNTHETIC"
    return source


def _make_demand() -> pd.DataFrame:
    rng = random.Random(DEMAND_SEED)
    baselines = {
        "REAL-01": 34, "REAL-02": 42, "REAL-03": 25, "REAL-04": 48,
        "REAL-05": 31, "REAL-06": 39, "REAL-07": 45, "REAL-08": 28,
        "REAL-09": 36, "REAL-10": 30, "REAL-11": 36,
    }
    persistence = {hid: 0.72 + (index % 5) * 0.025 for index, hid in enumerate(baselines, 1)}
    utilization = {hid: 0.90 + (index % 4) * 0.05 for index, hid in enumerate(baselines, 1)}
    dates = pd.date_range("2025-01-01", periods=DEMAND_DAYS, freq="D")
    rows = []
    for index, (hid, baseline) in enumerate(baselines.items(), 1):
        previous_bed = 0
        for current in dates:
            weekday = current.weekday()
            patient_demand = max(1, baseline + (-4 if weekday >= 5 else 2)
                                 + round(2 * ((current.dayofyear % 30) / 30))
                                 + rng.randint(-4, 4))
            severity = round(max(1.0, min(15.0, 6.0 + rng.uniform(-1.4, 1.4))), 2)
            carry = max(0.60, min(0.90, persistence[hid] + rng.uniform(-0.04, 0.04)))
            new_load = max(0, round(patient_demand * (0.55 + 0.05 * utilization[hid]) + rng.uniform(-1, 1)))
            bed_demand = max(0, round(previous_bed * carry + new_load))
            previous_bed = bed_demand
            icu_fraction = max(0.08, min(0.18, 0.10 + severity / 200 + (index % 3) * 0.01))
            emergency_fraction = 0.16 + (index % 4) * 0.01
            icu = min(bed_demand, max(0, round(bed_demand * icu_fraction)))
            emergency = min(max(0, bed_demand - icu), max(0, round(bed_demand * emergency_fraction)))
            rows.append({
                "date": current.date().isoformat(), "real_hospital_id": hid,
                "day_of_week": weekday, "patient_demand": patient_demand,
                "general_bed_demand": bed_demand - icu - emergency,
                "icu_bed_demand": icu, "emergency_bed_demand": emergency,
                "bed_demand": bed_demand, "average_severity": severity,
                "value_origin": "SYNTHETIC",
            })
    return pd.DataFrame(rows)


def _make_scenarios():
    return {
        "dataset_version": DATASET_VERSION,
        "strategies": ["Nearest Eligible", "Current Score", "Predictive Demand-Aware"],
        "alpha_candidates": [0.25, 0.5, 0.75],
        "lower_bound_capacity_sensitivity": {
            "primary_multiplier": 1.0,
            "sensitivity_multipliers": [1.0, 1.2],
            "applies_to": sorted(LOWER_BOUND_IDS),
            "note": "Multipliers are synthetic sensitivity scenarios only; they are not claims of real capacity.",
        },
        "coordinate_policy": {
            "distance_comparable_ids": sorted(set(EXPECTED)),
            "REAL-03": "approved V2 secondary coordinate; not an official Apollo-published coordinate",
        },
        "fallback_category_proportions": {
            **FALLBACK_PROPORTIONS,
            "note": "Synthetic convention for missing categories only; explicit source-backed categories take priority.",
        },
        "scenario_parameters": {
            "normal": {"demand_multiplier": 1.0},
            "surge": {"demand_multiplier": 1.25},
            "icu_pressure": {"icu_multiplier": 1.25},
            "uneven_demand": {"selected_hospital_multiplier": 1.35},
        },
    }


def build(addendum_path: Path = DEFAULT_ADDENDUM,
          coordinate_path: Path = DEFAULT_COORDINATES,
          output_dir: Path = OUTPUT_DIR):
    manifest = pd.read_csv(MANIFEST_PATH, dtype=str).fillna("")
    addendum = pd.read_csv(addendum_path, dtype=str).fillna("")
    coordinate_recommendations = pd.read_csv(coordinate_path, dtype=str).fillna("")
    if set(manifest["hospital_id"]) != set(EXPECTED):
        raise ValueError("Manifest does not contain exactly the approved REAL-01..REAL-11 set")
    if set(addendum["real_hospital_id"]) != set(EXPECTED):
        raise ValueError("Addendum does not contain exactly the approved REAL-01..REAL-11 set")
    coordinates = _coordinate_map(coordinate_recommendations)
    mapped = _addendum_map(addendum)
    reference = _make_reference(manifest, mapped, coordinates)
    provenance = _make_provenance(manifest, addendum, reference, coordinates)
    derived = _make_derived()
    simulation = _make_simulation(reference)
    patients = _make_patients()
    demand = _make_demand()
    scenarios = _make_scenarios()
    output_dir.mkdir(parents=True, exist_ok=True)
    reference.to_csv(output_dir / "hospital_reference.csv", index=False)
    provenance.to_csv(output_dir / "hospital_field_provenance.csv", index=False)
    derived.to_csv(output_dir / "hospital_derived_fields.csv", index=False)
    simulation.to_csv(output_dir / "simulation_hospital_config.csv", index=False)
    patients.to_csv(output_dir / "patient_profiles.csv", index=False)
    demand.to_csv(output_dir / "demand_history.csv", index=False)
    (output_dir / "scenarios.json").write_text(json.dumps(scenarios, indent=2) + "\n", encoding="utf-8")

    manifest_payload = {
        "dataset_version": DATASET_VERSION,
        "constructed_at": date.today().isoformat(),
        "purpose": "Isolated V2 real-hospital reference and synthetic simulation inputs; no experiment results.",
        "source_files": {
            "manifest": {"path": "data/real_hospitals_manifest_v2.csv", "sha256": _sha256(MANIFEST_PATH)},
            "verification_addendum": {"path": addendum_path.name, "sha256": _sha256(addendum_path)},
            "coordinate_recommendations": {"path": coordinate_path.name, "sha256": _sha256(coordinate_path)},
            "synthetic_patient_profiles": {"path": "data/patients.csv", "sha256": _sha256(ROOT / "data" / "patients.csv")},
        },
        "row_counts": {
            "hospital_reference": len(reference), "hospital_field_provenance": len(provenance),
            "hospital_derived_fields": len(derived), "simulation_hospital_config": len(simulation),
            "patient_profiles": len(patients), "demand_history": len(demand),
        },
        "provenance_value_origins": provenance["value_origin"].value_counts().to_dict(),
        "rules": {
            "primary_totals": "Approved values; lower_bound rows use conservative numeric floors, never exact real capacity claims.",
            "category_capacities": "Explicit source-backed values first; missing categories use synthetic 622/144/74 proportions with largest remainder.",
            "operational_state": "Synthetic initial availability is floor(75% of category capacity); ventilators=max(1, round(ICU*0.20)); oxygen=max(1, round(ICU*0.75)); availability starts at those totals.",
            "demand_generation": {"seed": DEMAND_SEED, "days": DEMAND_DAYS, "method": "Independent synthetic arrivals plus persistent synthetic bed occupancy; category demand sums to bed_demand."},
            "lower_bound_sensitivity": scenarios["lower_bound_capacity_sensitivity"],
        },
        "coordinate_policy": scenarios["coordinate_policy"],
        "preservation": [
            "V1 files, original manifest, application code, database, and V1 research results are not modified.",
            "Original coordinate versions and all approved alternates are preserved in provenance; REAL-03 is not presented as official-published.",
            "Fortis Cunningham HDU remains separate; no conversion into General/ICU/Emergency.",
        ],
        "experiment_status": "NOT RUN",
    }
    (output_dir / "dataset_manifest.json").write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
    return manifest_payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--addendum", type=Path, default=DEFAULT_ADDENDUM)
    parser.add_argument("--coordinates", type=Path, default=DEFAULT_COORDINATES)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    payload = build(args.addendum, args.coordinates, args.output_dir)
    print(json.dumps(payload["row_counts"], indent=2))
    print(f"Built isolated V2 dataset at {args.output_dir}")


if __name__ == "__main__":
    main()
