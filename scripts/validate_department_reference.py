"""Validate the Phase 4 department vocabulary and capability evidence."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.department_catalog import load_department_catalogue


CAPABILITY_PATH = ROOT / "data" / "hospital_department_capability_review_v3.csv"


def validate(capability_path: str | Path = CAPABILITY_PATH) -> dict[str, int]:
    catalogue = load_department_catalogue()
    rows = list(csv.DictReader(Path(capability_path).open(encoding="utf-8", newline="")))
    names = {item.canonical_name for item in catalogue.departments}
    hospital_ids = {row.get("hospital_id", "") for row in rows}
    combinations = {(row.get("hospital_id", ""), row.get("canonical_department", "")) for row in rows}
    if len(rows) != 220:
        raise ValueError(f"Expected 220 capability rows, found {len(rows)}")
    if len(hospital_ids) != 11:
        raise ValueError(f"Expected 11 hospitals, found {len(hospital_ids)}")
    if any(row.get("canonical_department") not in names for row in rows):
        raise ValueError("Capability file contains an unknown canonical department")
    if len(combinations) != 220:
        raise ValueError("Capability file contains duplicate hospital/department combinations")
    if any(row.get("runtime_provisioning_recommendation") in {"PROVISION_RUNTIME", "YES"} for row in rows):
        raise ValueError("Capability evidence contains a direct runtime-provisioning instruction")
    if any(not row.get("proposed_capability_status") for row in rows):
        raise ValueError("Capability evidence status must be preserved for every row")
    if any("source_scope" not in row for row in rows):
        raise ValueError("Capability rows must preserve source_scope")
    if combinations != {(hospital_id, department.canonical_name) for hospital_id in hospital_ids for department in catalogue.departments}:
        raise ValueError("Capability file does not cover every hospital × department pair")
    return {"rows": len(rows), "hospitals": len(hospital_ids), "departments": len(names)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capability-path", default=str(CAPABILITY_PATH))
    args = parser.parse_args()
    result = validate(args.capability_path)
    print(f"Department reference validation passed: {result['rows']} rows, {result['hospitals']} hospitals, {result['departments']} departments.")


if __name__ == "__main__":
    main()

