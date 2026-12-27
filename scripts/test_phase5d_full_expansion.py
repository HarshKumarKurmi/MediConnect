"""Database-independent Phase 5D expansion and approval-boundary checks."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CATALOGUE = ROOT / "data/symptom_catalog_v3_proposed.json"
MATRIX = ROOT / "data/phase5_clinical_review_matrix_v1.csv"
DEPENDENCIES = ROOT / "data/phase5_context_dependency_review_v1.csv"
QUEUE = ROOT / "data/phase5_hospital_capability_verification_queue_v1.csv"
CAPABILITY = ROOT / "data/hospital_department_capability_review_v3.csv"
ROUTING = ROOT / "data/phase5d_routing_config_v1.json"
TRIAGE = ROOT / "data/phase5d_triage_rules_v1.json"
CONTEXT = ROOT / "data/phase5d_context_question_definitions_v1.json"
PATIENTS = ROOT / "data/patients.csv"
MODEL = ROOT / "models/model.pkl"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protected_files() -> list[Path]:
    paths = [CATALOGUE, MATRIX, DEPENDENCIES, CAPABILITY, PATIENTS, MODEL]
    for directory in (ROOT / "data/research_results", ROOT / "data/research_results_v2"):
        if directory.is_dir(): paths.extend(p for p in directory.rglob("*") if p.is_file())
    for name in ("mediconnect.db", "mediconnect_real_demo.db"):
        path = ROOT / "data" / name
        if path.is_file(): paths.append(path)
    return sorted(set(paths))


def main() -> None:
    before = {p: sha256(p) for p in protected_files()}
    catalogue = json.loads(CATALOGUE.read_text(encoding="utf-8"))
    presentations = catalogue["presentations"]
    ids = {p["presentation_id"] for p in presentations}
    assert len(presentations) == 1154 and len(ids) == 1154

    matrix = read_csv(MATRIX)
    assert {r["presentation_id"] for r in matrix} == ids
    assert all(r["reviewer_decision"] == "UNREVIEWED" for r in matrix)
    assert len([r for r in matrix if r["legacy_canonical_name"]]) == 286

    routing = json.loads(ROUTING.read_text(encoding="utf-8"))
    assert routing["routing_set_status"] == "DISABLED_DRAFT"
    assert routing["activation"]["enabled"] is False and routing["activation"]["approved"] is False
    route_rows = routing["presentations"]
    assert len(route_rows) == 1154 and {r["presentation_id"] for r in route_rows} == ids
    assert all(r["approved_primary_department"] is None and not r["approved_secondary_departments"] for r in route_rows)
    assert all(
        r["approval_status"] == "UNAPPROVED"
        and r["reviewer_decision"] == "UNREVIEWED"
        and r["reviewer_identity"] is None
        and r["reviewer_qualification"] is None
        and r["approval_date"] is None
        for r in route_rows
    )
    assert {r["handling_status"] for r in route_rows} >= {"REVIEW_REQUIRED", "UNRESOLVED", "NO_DIRECT_ROUTE_PROPOSED"}
    assert {r["presentation_id"] for r in route_rows if r["handling_status"] == "UNRESOLVED"} == {"ref-rectal-prolapse-concern", "ref-substance-related-concern", "ref-withdrawal-related-concern"}
    assert {r["presentation_id"] for r in route_rows if r["handling_status"] == "NO_DIRECT_ROUTE_PROPOSED"} == {"feeling-unwell", "general-discomfort", "symptom-not-listed"}

    triage = json.loads(TRIAGE.read_text(encoding="utf-8"))
    context = json.loads(CONTEXT.read_text(encoding="utf-8"))
    assert triage["rule_set_status"] == "DISABLED_DRAFT" and not triage["rules"]
    assert context["registry_status"] == "DISABLED_DRAFT" and not context["definitions"]
    from utils.triage_rules import RuleSetVersionError, load_rule_set
    try:
        load_rule_set(TRIAGE, expected_version="phase5d-triage-other")
        raise AssertionError("version mismatch was accepted")
    except RuleSetVersionError:
        pass
    evaluation = load_rule_set(TRIAGE).evaluate([next(iter(ids))], supported_presentation_ids=ids, routing_status="REVIEW_REQUIRED")
    assert evaluation.status == "UNRESOLVED_ROUTING"
    disabled = load_rule_set(TRIAGE).evaluate([next(iter(ids))], supported_presentation_ids=ids)
    assert disabled.status == "NOT_EVALUATED"
    unsupported = load_rule_set(TRIAGE).evaluate(["not-a-v3-presentation"], supported_presentation_ids=ids)
    assert unsupported.status == "UNSUPPORTED_PRESENTATION"

    dependencies = read_csv(DEPENDENCIES)
    assert len(dependencies) == len({r["dependency_token"] for r in dependencies})
    assert all(r["question_approval_status"] == "NOT_APPROVED" for r in dependencies)

    from utils.department_catalog import APPROVED_DEPARTMENT_NAMES
    capability = read_csv(CAPABILITY)
    queue = read_csv(QUEUE)
    assert len(APPROVED_DEPARTMENT_NAMES) == 20
    assert len(capability) == len(queue) == 220
    capability_keys = {(r["hospital_id"], r["canonical_department"]) for r in capability}
    assert {(r["hospital_id"], r["canonical_department"]) for r in queue} == capability_keys
    assert all(r["reviewer_decision"] == "UNREVIEWED" for r in queue)
    assert all("PROVISION" not in r["reviewer_decision"] for r in queue)

    from utils.los_compatibility import build_model_contract, read_training_department_counts
    import joblib
    model = joblib.load(MODEL)
    contract = build_model_contract(model, read_training_department_counts())
    statuses = {d: contract.evaluate(d).status for d in APPROVED_DEPARTMENT_NAMES}
    assert sum(value == "SUPPORTED" for value in statuses.values()) == 5
    assert sum(value == "UNSUPPORTED" for value in statuses.values()) == 15
    assert all(contract.evaluate(d).training_sample_count == 0 for d, status in statuses.items() if status == "UNSUPPORTED")

    # The allocator's public scoring contract remains unchanged.
    from utils.allocation import calculate_score
    assert calculate_score({"hospital_load": 0.2, "avg_waiting_time_minutes": 10, "patient_queue_length": 5}) == 0.5 * 0.2 + 0.3 * 10 + 0.2 * 5

    after = {p: sha256(p) for p in before}
    assert before == after, "A protected Phase 3/4/research/model/database file changed during validation"
    print("Phase 5D full-expansion boundary checks passed.")
    print("1,154 presentations covered; 286 legacy rows preserved; routing remains disabled and review-required.")
    print(f"Triage/context configurations disabled; {len(dependencies)} dependencies unapproved; 220 capability rows preserved.")
    print(f"LOS status counts: {Counter(statuses.values())}; protected hashes unchanged for {len(before)} files.")


if __name__ == "__main__":
    main()
