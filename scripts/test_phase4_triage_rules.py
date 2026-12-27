"""Pure tests for disabled/fail-closed triage-rule infrastructure."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.triage_rules import (
    RuleDefinitionError,
    RuleSetVersionError,
    load_rule_set,
)


PATH = ROOT / "data" / "triage_rules_v1.json"


def active_fixture(path: Path) -> None:
    path.write_text(json.dumps({
        "schema_name": "mediconnect_triage_rules",
        "schema_version": "test-approved-v1",
        "rule_set_status": "ACTIVE_APPROVED",
        "activation": {"enabled": True, "approved": True, "approved_by": "isolated-test", "approved_at": "2026-10-30"},
        "rules": [{"rule_id": "test-review-rule", "rule_type": "review", "presentation_ids": ["abdominal-pain"], "expression": {}, "enabled": True, "approved": True, "review_status": "TEST_ONLY", "metadata": {}}],
    }), encoding="utf-8")


def main() -> None:
    rules = load_rule_set(PATH)
    assert rules.schema_version == "v1"
    assert rules.rule_set_status == "DISABLED_DRAFT"
    assert not rules.is_active
    assert rules.rules == ()
    result = rules.evaluate(["abdominal-pain"])
    assert result.status == "NOT_EVALUATED"
    assert result.emergency is None
    assert result.urgency is None
    assert result.severity is None
    assert result.priority is None
    assert result.care_level is None
    assert result.departments == ()
    assert result.equipment_requirements is None
    assert rules.evaluate(["abdominal-pain"], supported_presentation_ids=["other"]).status == "UNSUPPORTED_PRESENTATION"
    assert rules.evaluate(["abdominal-pain"], rule_refs=["missing-rule"]).status == "UNKNOWN_RULE_REFERENCE"
    assert rules.evaluate(["abdominal-pain"], routing_status="UNRESOLVED").status == "UNRESOLVED_ROUTING"
    assert rules.evaluate(["abdominal-pain"], routing_status="NO_DIRECT_ROUTE_PROPOSED").status == "UNRESOLVED_ROUTING"
    assert json.loads(PATH.read_text(encoding="utf-8"))["rules"] == []

    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        fixture = directory / "approved-test.json"
        active_fixture(fixture)
        active = load_rule_set(fixture, expected_version="test-approved-v1")
        assert active.is_active
        assert active.evaluate(["abdominal-pain"], supported_presentation_ids=["abdominal-pain"]).status == "READY_NOT_EVALUATED"
        assert active.evaluate(["abdominal-pain"], rule_refs=["test-review-rule"]).rule_ids == ("test-review-rule",)
        assert active.evaluate(["abdominal-pain"], routing_status="REVIEW_REQUIRED").status == "UNRESOLVED_ROUTING"
        try:
            load_rule_set(fixture, expected_version="wrong-version")
        except RuleSetVersionError:
            pass
        else:
            raise AssertionError("Version mismatch should fail")

        malformed = json.loads(fixture.read_text(encoding="utf-8"))
        malformed["rules"][0]["rule_type"] = "clinical_magic"
        invalid = directory / "invalid.json"
        invalid.write_text(json.dumps(malformed), encoding="utf-8")
        try:
            load_rule_set(invalid)
        except RuleDefinitionError as error:
            assert "rule_type" in str(error)
        else:
            raise AssertionError("Invalid rule type should fail")

        malformed = json.loads(fixture.read_text(encoding="utf-8"))
        malformed["rules"][0]["enabled"] = False
        invalid.write_text(json.dumps(malformed), encoding="utf-8")
        inactive = load_rule_set(invalid)
        assert inactive.evaluate(["abdominal-pain"], rule_refs=["test-review-rule"]).status == "NOT_EVALUATED"

    # The catalogue and routing proposals remain untouched and are not loaded
    # as rule definitions.
    catalogue_before = (ROOT / "data" / "symptom_catalog_v3_proposed.json").read_bytes()
    routing_before = (ROOT / "data" / "presentation_department_routing_proposal_v5.csv").read_bytes()
    load_rule_set(PATH).evaluate(["abdominal-pain"])
    assert (ROOT / "data" / "symptom_catalog_v3_proposed.json").read_bytes() == catalogue_before
    assert (ROOT / "data" / "presentation_department_routing_proposal_v5.csv").read_bytes() == routing_before
    print("Phase 4 triage-rule tests passed.")


if __name__ == "__main__":
    main()

