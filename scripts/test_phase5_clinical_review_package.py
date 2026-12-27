"""Database-independent validation for the Phase 5A review package.

This script reads proposal/reference files and hashes protected artefacts.  It
does not import Flask/SQLAlchemy, open SQLite, migrate, seed, or write data.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CATALOGUE = ROOT / "data/symptom_catalog_v3_proposed.json"
ROUTING = ROOT / "data/presentation_department_routing_proposal_v5.csv"
CAPABILITY = ROOT / "data/hospital_department_capability_review_v3.csv"
MATRIX = ROOT / "data/phase5_clinical_review_matrix_v1.csv"
DEPENDENCIES = ROOT / "data/phase5_context_dependency_review_v1.csv"
CONTEXT_CONFIG = ROOT / "data/context_question_definitions_v1.json"
TRIAGE_CONFIG = ROOT / "data/triage_rules_v1.json"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protected_paths() -> list[Path]:
    # Frozen Phase 3/4 inputs are included so an accidental write during this
    # validation is detected alongside research, model and operational files.
    paths: list[Path] = [CATALOGUE, ROUTING, CAPABILITY, CONTEXT_CONFIG, TRIAGE_CONFIG]
    for directory in (ROOT / "data/research_results", ROOT / "data/research_results_v2"):
        if directory.is_dir():
            paths.extend(p for p in directory.rglob("*") if p.is_file())
    for pattern in ("*.pkl", "*.joblib", "*.h5"):
        paths.extend((ROOT / "models").glob(pattern))
    for name in ("mediconnect.db", "mediconnect_real_demo.db"):
        path = ROOT / "data" / name
        if path.is_file():
            paths.append(path)
    return sorted(set(paths))


def check_package() -> None:
    catalogue = json.loads(CATALOGUE.read_text(encoding="utf-8"))
    presentations = catalogue["presentations"]
    v3_ids = {p["presentation_id"] for p in presentations}
    assert len(presentations) == 1154 and len(v3_ids) == 1154
    assert catalogue["compatibility"]["legacy_canonical_count"] == 286

    routing = read_csv(ROUTING)
    matrix = read_csv(MATRIX)
    assert len(matrix) == 1154
    assert {r["presentation_id"] for r in matrix} == v3_ids
    assert len({r["presentation_id"] for r in matrix}) == 1154

    # Matrix routing fields must be a lossless copy of v5, not a second proposal.
    route_by_id = {r["presentation_id"]: r for r in routing}
    matrix_by_id = {r["presentation_id"]: r for r in matrix}
    for pid, source in route_by_id.items():
        row = matrix_by_id[pid]
        assert row["original_routing_review_status"] == source["review_status"]
        assert row["original_clinical_review_flag"] == source["clinical_review_required"]
        assert row["proposed_primary_department"] == source["proposed_primary_department"]
        assert row["proposed_secondary_departments"] == source["proposed_secondary_departments"]
        assert row["routing_rationale"] == source["routing_rationale"]
        assert row["context_dependencies"] == source["context_dependencies"]
        assert row["reviewer_decision"] == "UNREVIEWED"
        assert not row["reviewer_identity_qualification"] and not row["approval_date"]

    unresolved = {r["presentation_id"] for r in routing if r["review_status"] == "UNRESOLVED"}
    no_direct = {r["presentation_id"] for r in routing if r["review_status"] == "NO_DIRECT_ROUTE_PROPOSED"}
    assert unresolved == {"ref-rectal-prolapse-concern", "ref-substance-related-concern", "ref-withdrawal-related-concern"}
    assert no_direct == {"feeling-unwell", "general-discomfort", "symptom-not-listed"}
    assert unresolved.isdisjoint(no_direct)

    # Exactly the 286 stable legacy names are retained on canonical rows.
    legacy_rows = [r for r in matrix if r["legacy_canonical_name"]]
    assert len(legacy_rows) == 286
    assert len({r["legacy_canonical_name"] for r in legacy_rows}) == 286
    assert all(r["reviewer_decision"] == "UNREVIEWED" for r in matrix)
    # Confirm the live legacy aliases still resolve without duplicating the
    # alias dataset in this package.
    from utils.symptoms import ALIASES, CATALOGUE as LIVE_CATALOGUE, canonicalize_symptoms
    canonical_names = {item.name for item in LIVE_CATALOGUE}
    assert len(canonical_names) == 286
    assert len(ALIASES) == 30
    for alias, canonical in ALIASES.items():
        assert canonical in canonical_names and canonicalize_symptoms([alias]) == [canonical]

    deps = read_csv(DEPENDENCIES)
    expected_tokens = set()
    for p in presentations:
        expected_tokens.update(p.get("context_tags") or [])
    for r in routing:
        expected_tokens.update(x.strip() for x in r["context_dependencies"].split(";") if x.strip())
    assert {r["dependency_token"] for r in deps} == expected_tokens
    assert len({r["dependency_token"] for r in deps}) == len(deps)
    assert all(r["question_definition_exists"] == "NO" for r in deps)
    assert all(r["current_registry_status"] == "DISABLED_DRAFT" for r in deps)
    assert all(r["question_approval_status"] == "NOT_APPROVED" and r["reviewer_decision"] == "UNREVIEWED" for r in deps)

    context = json.loads(CONTEXT_CONFIG.read_text(encoding="utf-8"))
    triage = json.loads(TRIAGE_CONFIG.read_text(encoding="utf-8"))
    assert context["registry_status"] == "DISABLED_DRAFT" and context["definitions"] == []
    assert triage["rule_set_status"] == "DISABLED_DRAFT" and triage["rules"] == []

    from utils.department_catalog import APPROVED_DEPARTMENT_NAMES
    capability = read_csv(CAPABILITY)
    assert len(capability) == 220
    assert {(r["hospital_id"], r["canonical_department"]) for r in capability}.__len__() == 220
    assert {r["canonical_department"] for r in capability} == set(APPROVED_DEPARTMENT_NAMES)
    # Proposal/reference evidence never provisions operational departments.
    assert all(r["runtime_provisioning_recommendation"] != "PROVISION_RUNTIME" for r in capability)


def main() -> None:
    required = [CATALOGUE, ROUTING, CAPABILITY, MATRIX, DEPENDENCIES, CONTEXT_CONFIG, TRIAGE_CONFIG]
    missing = [str(p) for p in required if not p.is_file()]
    assert not missing, f"Missing Phase 5A artefacts: {missing}"
    before = {p: digest(p) for p in protected_paths()}
    check_package()
    after = {p: digest(p) for p in before}
    assert after == before, "Protected research/model/database artefacts changed during validation"
    print("Phase 5A clinical review package checks passed.")
    print("Validated 1,154 presentations, 286 legacy names, routing preservation, unresolved/no-direct separation,")
    print(f"{len(read_csv(DEPENDENCIES))} context dependencies, disabled registries, 20 departments and 220 capability rows.")
    print(f"Protected hashes unchanged for {len(before)} research/model/database files.")


if __name__ == "__main__":
    main()
