"""Read-only validation for the Phase 5B LOS/capability package."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PATIENTS = ROOT / "data/patients.csv"
MODEL = ROOT / "models/model.pkl"
CAPABILITY = ROOT / "data/hospital_department_capability_review_v3.csv"
MANIFEST = ROOT / "data/real_hospitals_manifest_v2.csv"
QUEUE = ROOT / "data/phase5_hospital_capability_verification_queue_v1.csv"
DEPARTMENTS = ROOT / "data/department_catalog_v1.json"
CONTEXT = ROOT / "data/context_question_definitions_v1.json"
TRIAGE = ROOT / "data/triage_rules_v1.json"


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protected_files() -> list[Path]:
    paths = [PATIENTS, MODEL, CAPABILITY, MANIFEST, CONTEXT, TRIAGE]
    models = ROOT / "models"
    if models.is_dir():
        paths.extend(p for p in models.rglob("*") if p.is_file())
    for directory in (ROOT / "data/research_results", ROOT / "data/research_results_v2"):
        if directory.is_dir():
            paths.extend(p for p in directory.rglob("*") if p.is_file())
    for name in ("mediconnect.db", "mediconnect_real_demo.db"):
        path = ROOT / "data" / name
        if path.is_file():
            paths.append(path)
    return sorted(set(paths))


def check() -> tuple[Counter[str], tuple[str, ...]]:
    from utils.department_catalog import APPROVED_DEPARTMENT_NAMES

    canonical = tuple(APPROVED_DEPARTMENT_NAMES)
    assert len(canonical) == 20 and len(set(canonical)) == 20
    catalogue_json = json.loads(DEPARTMENTS.read_text(encoding="utf-8"))
    assert [d["canonical_name"] for d in catalogue_json["departments"]] == list(canonical)

    patient_rows = rows(PATIENTS)
    counts = Counter(row["required_department"].strip() for row in patient_rows)
    assert len(patient_rows) == 1000
    expected_supported = {d for d, n in counts.items() if n > 0}
    assert expected_supported == {"Cardiology", "Gastroenterology", "General Medicine", "Neurology", "Pulmonology"}

    # Read the actual fitted feature contract; this emits any serialization
    # warnings instead of hiding them.
    import joblib
    fitted = joblib.load(MODEL)
    features = {str(x) for x in fitted.feature_names_in_}
    department_features = {x.removeprefix("required_department_") for x in features if x.startswith("required_department_")}
    assert len(features) == 19
    assert department_features == expected_supported

    from utils.los_compatibility import build_model_contract
    contract = build_model_contract(tuple(features), dict(counts))
    for department in canonical:
        result = contract.evaluate(department)
        if department in expected_supported:
            assert result.status == "SUPPORTED" and result.training_sample_count == counts[department]
        else:
            assert result.status == "UNSUPPORTED" and result.training_sample_count == 0

    capability = rows(CAPABILITY)
    queue = rows(QUEUE)
    assert len(capability) == 220 and len(queue) == 220
    cap_keys = {(r["hospital_id"], r["canonical_department"]) for r in capability}
    queue_keys = {(r["hospital_id"], r["canonical_department"]) for r in queue}
    assert len(cap_keys) == 220 and queue_keys == cap_keys
    assert len({r["hospital_id"] for r in queue}) == 11
    assert {r["canonical_department"] for r in queue} == set(canonical)
    assert all(r["reviewer_decision"] == "UNREVIEWED" for r in queue)

    source_by_key = {(r["hospital_id"], r["canonical_department"]): r for r in capability}
    for item in queue:
        source = source_by_key[(item["hospital_id"], item["canonical_department"])]
        assert item["existing_evidence_status"] == source["proposed_capability_status"]
        assert item["source_scope"] == source["source_scope"]
        assert item["verification_date"] == source["verification_date"]
        assert item["reviewer_decision"] == "UNREVIEWED"
        assert "REQUIRED" in item["operational_confirmation_requirement"]
    assert all("PROVISION" not in r["reviewer_decision"] for r in queue)
    assert len({(r["hospital_id"], r["canonical_department"]) for r in queue}) == 220
    assert json.loads(CONTEXT.read_text(encoding="utf-8"))["registry_status"] == "DISABLED_DRAFT"
    assert json.loads(TRIAGE.read_text(encoding="utf-8"))["rule_set_status"] == "DISABLED_DRAFT"
    return counts, tuple(sorted(expected_supported))


def main() -> None:
    required = [PATIENTS, MODEL, CAPABILITY, MANIFEST, QUEUE, DEPARTMENTS, CONTEXT, TRIAGE]
    assert all(path.is_file() for path in required), "A required Phase 5B file is missing"
    before = {path: sha256(path) for path in protected_files()}
    counts, supported = check()
    after = {path: sha256(path) for path in before}
    assert before == after, "A protected patient/model/research/database file changed during validation"
    print("Phase 5B readiness checks passed.")
    print(f"20 departments validated; supported LOS departments: {', '.join(supported)}")
    print(f"Training counts: {dict(sorted(counts.items()))}")
    print("220 capability combinations and 220 verification-queue rows validated; all reviewer decisions remain UNREVIEWED.")
    print(f"Protected hashes unchanged for {len(before)} files.")


if __name__ == "__main__":
    main()
