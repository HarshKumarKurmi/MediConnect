"""Database-independent contract checks for the Phase 4A freeze.

This test reads only the frozen Phase 3/reference artefacts and the
side-effect-free legacy symptom catalogue. It deliberately does not import
``app.app`` or ``utils.database`` and does not create, migrate, seed, or open a
SQLite database.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CATALOGUE_PATH = ROOT / "data" / "symptom_catalog_v3_proposed.json"
ROUTING_PATH = ROOT / "data" / "presentation_department_routing_proposal_v5.csv"
CAPABILITY_PATH = ROOT / "data" / "hospital_department_capability_review_v3.csv"
REFERENCE_PATH = ROOT / "data" / "reference" / "hospital_symptom_categories_34.py"
COMPARISON_PATH = ROOT / "data" / "symptom_catalog_comparison_v1.csv"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def protected_files() -> list[Path]:
    files = []
    for directory in (ROOT / "data" / "research_results", ROOT / "data" / "research_results_v2"):
        files.extend(path for path in directory.rglob("*") if path.is_file())
    files.extend((ROOT / "models").glob("*.pkl"))
    return sorted(files)


def assert_exists() -> None:
    for path in (CATALOGUE_PATH, ROUTING_PATH, CAPABILITY_PATH, REFERENCE_PATH, COMPARISON_PATH):
        assert path.is_file(), f"Required Phase 3/reference file is missing: {path}"


def assert_catalogue_contract() -> None:
    catalogue = json.loads(CATALOGUE_PATH.read_text(encoding="utf-8"))
    assert catalogue["schema_name"] == "mediconnect_symptom_catalogue"
    assert catalogue["schema_version"] == "v3-proposed"
    assert catalogue["catalogue_status"] == "PROPOSAL_NOT_CLINICALLY_VALIDATED"
    assert catalogue["compatibility"]["legacy_canonical_count"] == 286
    assert catalogue["compatibility"]["legacy_ids_preserved"] is True
    assert catalogue["compatibility"]["legacy_aliases_preserved"] is True
    assert catalogue["compatibility"]["historical_patient_strings_unchanged"] is True
    assert catalogue["compatibility"]["triage_rule_refs_intentionally_empty"] is True

    concepts = catalogue["concepts"]
    assert len(concepts) == 1101
    presentation_ids = [presentation_id for concept in concepts for presentation_id in concept["presentation_ids"]]
    assert len(presentation_ids) == 1154
    assert len(set(presentation_ids)) == 1154
    assert all(isinstance(presentation_id, str) and presentation_id for presentation_id in presentation_ids)
    assert all(not concept.get("triage_rule_refs") for concept in concepts)

    # Importing the symptom catalogue is side-effect-free; it does not import
    # Flask or SQLAlchemy/database initialization.
    from utils.symptoms import ALIASES, CATALOGUE, canonicalize_symptoms

    current_by_name = {item.name: item.symptom_id for item in CATALOGUE}
    assert len(current_by_name) == 286
    legacy_concepts = [concept for concept in concepts if concept.get("legacy_name")]
    assert len(legacy_concepts) == 286
    assert {concept["legacy_name"] for concept in legacy_concepts} == set(current_by_name)

    for concept in legacy_concepts:
        legacy_name = concept["legacy_name"]
        provenance = [item for item in concept.get("provenance", []) if item.get("legacy_id")]
        assert provenance, f"No legacy ID provenance for {legacy_name}"
        legacy_id = provenance[0]["legacy_id"]
        assert current_by_name[legacy_name] == legacy_id
        assert legacy_id in concept["presentation_ids"]

    # Validate every current alias against the current canonical target rather
    # than embedding a second alias dataset in this test.
    assert len(ALIASES) == 30
    for alias, canonical in ALIASES.items():
        assert canonical in current_by_name
        assert canonicalize_symptoms([alias]) == [canonical]
        assert canonicalize_symptoms([canonical]) == [canonical]


def assert_routing_contract() -> None:
    rows = read_csv(ROUTING_PATH)
    required = {
        "presentation_id",
        "proposed_primary_department",
        "proposed_secondary_departments",
        "routing_mode",
        "review_status",
        "clinical_review_required",
    }
    assert required <= set(rows[0]), "Routing proposal schema is incomplete"
    ids = [row["presentation_id"] for row in rows]
    assert len(rows) == 1154
    assert len(set(ids)) == 1154
    assert all(ids)

    capability_rows = read_csv(CAPABILITY_PATH)
    approved_departments = {
        row["canonical_department"]
        for row in capability_rows
        if row["canonical_department"]
    }
    routing_departments = set()
    for row in rows:
        if row["proposed_primary_department"]:
            routing_departments.add(row["proposed_primary_department"])
        routing_departments.update(
            department.strip()
            for department in row["proposed_secondary_departments"].split(";")
            if department.strip()
        )
    assert len(approved_departments) == 20
    assert routing_departments == approved_departments

    unresolved = [row for row in rows if row["review_status"] == "UNRESOLVED"]
    unresolved_ids = {row["presentation_id"] for row in unresolved}
    assert unresolved_ids == {
        "ref-rectal-prolapse-concern",
        "ref-substance-related-concern",
        "ref-withdrawal-related-concern",
    }
    assert len(unresolved) == 3
    for row in unresolved:
        assert row["routing_mode"] == "UNRESOLVED"
        assert not row["proposed_primary_department"]
        assert not row["proposed_secondary_departments"]
        assert row["clinical_review_required"] == "YES"


def assert_capability_contract() -> None:
    rows = read_csv(CAPABILITY_PATH)
    assert len(rows) == 220
    hospital_ids = {row["hospital_id"] for row in rows}
    departments = {row["canonical_department"] for row in rows}
    assert len(hospital_ids) == 11
    assert len(departments) == 20
    assert len(rows) == len(hospital_ids) * len(departments)
    assert len({(row["hospital_id"], row["canonical_department"]) for row in rows}) == 220
    assert all(row["runtime_provisioning_recommendation"] != "PROVISION_RUNTIME" for row in rows)


def assert_reference_boundary() -> None:
    catalogue = json.loads(CATALOGUE_PATH.read_text(encoding="utf-8"))
    assert catalogue["catalogue_status"].startswith("PROPOSAL")
    assert "triage_rule_refs_intentionally_empty" in catalogue["compatibility"]

    # Production runtime modules must not load these proposal/reference files.
    runtime_sources = [
        ROOT / "app" / "app.py",
        ROOT / "utils" / "symptoms.py",
        ROOT / "utils" / "allocation.py",
        ROOT / "utils" / "database.py",
    ]
    forbidden_runtime_paths = (
        "symptom_catalog_v3_proposed",
        "presentation_department_routing_proposal_v5",
        "hospital_department_capability_review_v3",
    )
    for path in runtime_sources:
        source = path.read_text(encoding="utf-8")
        for forbidden in forbidden_runtime_paths:
            assert forbidden not in source, f"Proposal unexpectedly loaded by runtime source: {path}"

    # Stage 1 is the one deliberate exception: the isolated adapter may load
    # the v3 JSON as non-clinical catalogue metadata. It must not load the
    # routing proposal or hospital capability review.
    adapter_path = ROOT / "utils" / "symptom_catalogue.py"
    adapter_source = adapter_path.read_text(encoding="utf-8")
    assert "symptom_catalog_v3_proposed.json" in adapter_source
    assert "presentation_department_routing_proposal_v5" not in adapter_source
    assert "hospital_department_capability_review_v3" not in adapter_source


def assert_protected_files_unchanged(before: dict[Path, str]) -> None:
    after = {path: sha256(path) for path in before}
    assert after == before, "A research result or model artefact changed during this test"


def main() -> None:
    assert_exists()
    before = {path: sha256(path) for path in protected_files()}
    assert_catalogue_contract()
    assert_routing_contract()
    assert_capability_contract()
    assert_reference_boundary()
    assert_protected_files_unchanged(before)
    print("Phase 4 contract checks passed.")
    print("Validated: v3 catalogue/legacy compatibility, v5 routing, 20 departments, unresolved rows, capability coverage, runtime boundary, and protected research/model hashes.")


if __name__ == "__main__":
    main()

