"""Pure tests for the department vocabulary/reference evidence layer."""

from __future__ import annotations

import hashlib
from dataclasses import FrozenInstanceError
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.department_catalog import APPROVED_DEPARTMENT_NAMES, load_department_catalogue
from scripts.validate_department_reference import validate


CATALOGUE_PATH = ROOT / "data" / "department_catalog_v1.json"
CAPABILITY_PATH = ROOT / "data" / "hospital_department_capability_review_v3.csv"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    before = sha(CAPABILITY_PATH)
    catalogue = load_department_catalogue(CATALOGUE_PATH)
    assert catalogue.schema_version == "v1"
    assert catalogue.catalogue_status == "REFERENCE_ONLY"
    assert tuple(item.canonical_name for item in catalogue.departments) == APPROVED_DEPARTMENT_NAMES
    assert len(catalogue.departments) == 20
    assert len({item.department_id for item in catalogue.departments}) == 20
    assert len(catalogue.legacy_runtime_departments()) == 15
    assert len(catalogue.reference_only_departments()) == 5
    assert {item.canonical_name for item in catalogue.reference_only_departments()} == {"Nephrology", "Rheumatology", "Oncology", "Dentistry", "Obstetrics"}
    assert catalogue.get_by_name("  Cardiology ").canonical_name == "Cardiology"
    assert catalogue.get_by_name("cardiology") is None
    assert catalogue.get_by_id("department-dentistry").canonical_name == "Dentistry"
    assert catalogue.get_by_name("Unknown Department") is None
    try:
        catalogue._departments = ()  # type: ignore[attr-defined]
    except AttributeError:
        pass
    else:
        raise AssertionError("DepartmentCatalogue must be immutable")
    try:
        catalogue.get_by_id("department-cardiology").canonical_name = "changed"  # type: ignore[misc]
    except FrozenInstanceError:
        pass
    else:
        raise AssertionError("Department objects must be immutable")

    result = validate(CAPABILITY_PATH)
    assert result == {"rows": 220, "hospitals": 11, "departments": 20}
    rows = __import__("csv").DictReader(CAPABILITY_PATH.open(encoding="utf-8", newline=""))
    rows = list(rows)
    assert any(row["proposed_capability_status"] == "NO_REVIEWED_EVIDENCE" for row in rows)
    assert any(row["proposed_capability_status"] == "BASELINE_SOURCE_BACKED_CANDIDATE" for row in rows)
    assert all(row["runtime_provisioning_recommendation"] not in {"PROVISION_RUNTIME", "YES"} for row in rows)
    assert sha(CAPABILITY_PATH) == before
    print("Phase 4 department reference tests passed.")


if __name__ == "__main__":
    main()

