"""Pure tests for disabled/versioned context-question infrastructure."""

from __future__ import annotations

import copy
import json
from dataclasses import FrozenInstanceError
from pathlib import Path
import tempfile
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.context_questions import (
    ContextDefinitionError,
    load_question_registry,
)


PATH = ROOT / "data" / "context_question_definitions_v1.json"


def active_fixture(path: Path) -> None:
    path.write_text(json.dumps({
        "schema_name": "mediconnect_context_question_definitions",
        "schema_version": "test-approved-v1",
        "registry_status": "ACTIVE_APPROVED",
        "activation": {"enabled": True, "approved": True, "approved_by": "isolated-test", "approved_at": "2026-10-30"},
        "definitions": [
            {"question_id": "injury-site", "dependency_tokens": ["injury_details"], "prompt": "Test site", "input_type": "single_choice", "allowed_values": ["arm", "leg"], "required": True, "enabled": True, "review_status": "TEST_ONLY", "metadata": {}},
            {"question_id": "optional-note", "dependency_tokens": ["injury_details"], "prompt": "Optional test note", "input_type": "text", "allowed_values": [], "required": False, "enabled": True, "review_status": "TEST_ONLY", "metadata": {}},
        ],
    }), encoding="utf-8")


def main() -> None:
    registry = load_question_registry(PATH)
    assert registry.schema_version == "v1"
    assert registry.registry_status == "DISABLED_DRAFT"
    assert not registry.is_active
    assert registry.definitions == ()
    assert registry.evaluate_applicability("injury_details").status == "UNCONFIGURED"
    assert registry.evaluate_applicability("unknown_dependency").status == "UNCONFIGURED"
    assert registry.evaluate_applicability("").status == "UNCONFIGURED"
    assert registry.validate_answers({}).status == "DISABLED"

    try:
        registry._definitions = ()  # type: ignore[attr-defined]
    except AttributeError:
        pass
    else:
        raise AssertionError("QuestionRegistry must be immutable")

    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        fixture = directory / "approved-test.json"
        active_fixture(fixture)
        active = load_question_registry(fixture)
        assert active.is_active
        assert active.evaluate_applicability("injury_details").status == "APPLICABLE"
        assert active.evaluate_applicability("missing_dependency").status == "UNCONFIGURED"
        assert active.validate_answers({}).status == "MISSING_REQUIRED"
        assert active.validate_answers({"injury-site": "invalid"}).status == "INVALID_ANSWERS"
        assert active.validate_answers({"injury-site": "arm"}).status == "VALID"
        assert active.validate_answers({"injury-site": "arm", "optional-note": "ok"}).valid
        definition = active.get_definition("injury-site")
        assert definition is not None
        try:
            definition.prompt = "changed"  # type: ignore[misc]
        except FrozenInstanceError:
            pass
        else:
            raise AssertionError("QuestionDefinition must be immutable")

        malformed = json.loads(fixture.read_text(encoding="utf-8"))
        malformed["definitions"][0]["input_type"] = "invented"
        invalid = directory / "invalid.json"
        invalid.write_text(json.dumps(malformed), encoding="utf-8")
        try:
            load_question_registry(invalid)
        except ContextDefinitionError as error:
            assert "input_type" in str(error)
        else:
            raise AssertionError("Invalid input type should fail")

        malformed = json.loads(fixture.read_text(encoding="utf-8"))
        malformed["definitions"][0]["allowed_values"] = ["arm", "arm"]
        invalid.write_text(json.dumps(malformed), encoding="utf-8")
        try:
            load_question_registry(invalid)
        except ContextDefinitionError:
            pass
        else:
            raise AssertionError("Duplicate answer values should fail")

    # No definitions are generated from v3 context tags or v5 dependencies.
    catalogue = json.loads((ROOT / "data" / "symptom_catalog_v3_proposed.json").read_text(encoding="utf-8"))
    assert any(item.get("context_tags") for item in catalogue["presentations"])
    assert load_question_registry(PATH).definitions == ()
    assert json.loads(PATH.read_text(encoding="utf-8"))["definitions"] == []
    print("Phase 4 context-question tests passed.")


if __name__ == "__main__":
    main()

