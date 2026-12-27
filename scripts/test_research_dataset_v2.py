"""Focused, read-only regression tests for the V2 dataset construction layer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.validate_research_dataset_v2 import validate_dataset  # noqa: E402


APPROVED_COORDINATES = {
    "REAL-01": ("12.896715", "77.598217"),
    "REAL-02": ("12.932946", "77.58387"),
    "REAL-03": ("12.988302", "77.572688"),
    "REAL-04": ("13.05453", "77.59187"),
    "REAL-05": ("12.8948", "77.5987"),
    "REAL-06": ("12.9882", "77.5943"),
    "REAL-07": ("13.02822", "77.56978"),
    "REAL-08": ("12.902136", "77.497872"),
    "REAL-09": ("12.93222", "77.68533"),
    "REAL-10": ("12.806129", "77.694626"),
    "REAL-11": ("12.959703", "77.649219"),
}


def _digest(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    protected = [
        ROOT / "data" / "real_hospitals_manifest_v2.csv",
        ROOT / "data" / "demand_history.csv",
        ROOT / "data" / "patients.csv",
        ROOT / "data" / "mediconnect.db",
    ]
    before = {path: (_digest(path), path.stat().st_mtime_ns) for path in protected}
    report = validate_dataset()

    data_dir = ROOT / "data" / "research_v2"
    reference = pd.read_csv(data_dir / "hospital_reference.csv", dtype=str).fillna("")
    simulation = pd.read_csv(data_dir / "simulation_hospital_config.csv", dtype=str).fillna("")
    provenance = pd.read_csv(data_dir / "hospital_field_provenance.csv", dtype=str).fillna("")
    derived = pd.read_csv(data_dir / "hospital_derived_fields.csv", dtype=str).fillna("")
    scenarios = json.loads((data_dir / "scenarios.json").read_text(encoding="utf-8"))

    for row in reference.to_dict("records"):
        assert (row["latitude"], row["longitude"]) == APPROVED_COORDINATES[row["real_hospital_id"]], (
            f"Coordinate changed or was rounded for {row['real_hospital_id']}"
        )

    real03 = reference.loc[reference["real_hospital_id"] == "REAL-03"].iloc[0]
    assert real03["published_general_beds"] == "", "REAL-03 General must not be source-promoted"
    assert real03["latitude"] == "12.988302" and real03["longitude"] == "77.572688"
    assert int(derived.iloc[0]["value"]) == 150 and derived.iloc[0]["value_origin"] == "DERIVED_FROM_SOURCE"
    fortis = reference.loc[reference["real_hospital_id"] == "REAL-06"].iloc[0]
    assert fortis["hdu_beds"] == "8" and fortis["published_icu_beds"] == "36"
    assert "502" in "\n".join(provenance["value"].tolist())
    assert "400+" in "\n".join(provenance["value"].tolist())
    assert "650-bed flagship hospital" in "\n".join(provenance["value"].tolist())
    assert any((provenance["entity_id"] == "REAL-03") & (provenance["field_name"] == "latitude_candidate"))
    coordinate_rows = provenance[provenance["record_version"] == "COORDINATE_RECOMMENDATIONS_V2"]
    assert set(coordinate_rows.loc[coordinate_rows["field_name"].isin(["latitude", "longitude"]), "entity_id"]) == set(reference["real_hospital_id"])
    assert "12.9899334" in "\n".join(coordinate_rows["value"].tolist())
    assert "77.5723336" in "\n".join(coordinate_rows["value"].tolist())
    assert set(simulation["lower_bound_sensitivity_group"]) == {"true", "false"}
    assert scenarios["lower_bound_capacity_sensitivity"]["primary_multiplier"] == 1.0
    assert scenarios["coordinate_policy"]["distance_comparable_ids"] == reference["real_hospital_id"].tolist()
    assert scenarios["coordinate_policy"]["REAL-03"] == "approved V2 secondary coordinate; not an official Apollo-published coordinate"

    after = {path: (_digest(path), path.stat().st_mtime_ns) for path in protected}
    assert before == after, "V2 validation changed a protected V1/database file"
    print(json.dumps(report, indent=2))
    print("V2 dataset tests passed (read-only).")


if __name__ == "__main__":
    main()
