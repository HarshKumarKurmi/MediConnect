"""Pure tests for the read-only Phase 4 v3 catalogue adapter.

The test uses the repository's JSON and legacy catalogue as its source of
truth. It does not import Flask/application/database modules and never opens
or modifies SQLite.
"""

from __future__ import annotations

import copy
import json
from dataclasses import FrozenInstanceError
from pathlib import Path
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.symptom_catalogue import CatalogueError, load_catalogue
from utils.symptoms import ALIASES, CATALOGUE


CATALOGUE_PATH = ROOT / "data" / "symptom_catalog_v3_proposed.json"


def test_catalogue_shape_and_relationships():
    catalogue = load_catalogue(CATALOGUE_PATH)
    assert catalogue.schema_name == "mediconnect_symptom_catalogue"
    assert catalogue.catalogue_version == "v3-proposed"
    assert catalogue.catalogue_status == "PROPOSAL_NOT_CLINICALLY_VALIDATED"
    assert len(catalogue.concepts) == 1101
    assert len(catalogue.presentations) == 1154
    assert len({item.presentation_id for item in catalogue.presentations}) == 1154

    for concept in catalogue.concepts:
        assert catalogue.get_concept(concept.concept_id) is concept
        related = catalogue.presentations_for_concept(concept.concept_id)
        assert tuple(item.presentation_id for item in related) == concept.presentation_ids
        assert all(item.concept_id == concept.concept_id for item in related)


def test_retrieval_and_search():
    catalogue = load_catalogue()
    abdominal = catalogue.get_presentation("abdominal-pain")
    assert abdominal is not None
    assert abdominal.display_name == "abdominal pain"
    assert abdominal.concept_id == "concept-abdominal-pain"
    assert catalogue.get_presentation("does-not-exist") is None
    assert catalogue.get_concept("does-not-exist") is None

    exact = catalogue.search_presentations("abdominal pain")
    assert exact and exact[0].presentation_id == "abdominal-pain"
    assert catalogue.search_presentations("UPPER ABDOMINAL")[0].display_name == "upper abdominal pain"
    assert catalogue.search_presentations("stomach ache")[0].presentation_id == "abdominal-pain"
    assert catalogue.search_presentations("not a catalogue entry") == ()
    assert catalogue.search_presentations("pain", limit=3) and len(catalogue.search_presentations("pain", limit=3)) == 3
    assert catalogue.search_presentations("pain", limit=0) == ()


def test_metadata_and_legacy_compatibility():
    catalogue = load_catalogue()
    assert len(catalogue.legacy_canonical_names) == 286
    assert set(catalogue.legacy_canonical_names) == {item.name for item in CATALOGUE}
    assert len(catalogue.legacy_aliases) == 30
    assert dict(catalogue.legacy_aliases) == dict(ALIASES)

    for item in CATALOGUE:
        presentation = catalogue.legacy_presentation_for(item.name)
        assert presentation is not None
        assert presentation.presentation_id == item.symptom_id
        assert catalogue.is_legacy_canonical(item.symptom_id)
        assert presentation.match_status == "LEGACY_PRESERVED"
        assert presentation.review_status == "LEGACY_PRESERVED"

    for alias, canonical in ALIASES.items():
        assert catalogue.resolve_legacy_alias(alias) == canonical
        assert catalogue.legacy_presentation_for(alias).display_name == canonical

    alias, canonical = next(iter(ALIASES.items()))
    selected = catalogue.resolve_legacy_selections([alias, canonical, alias])
    assert len(selected) == 1
    assert selected[0].display_name == canonical


def test_context_and_review_metadata_are_preserved():
    catalogue = load_catalogue()
    contextual = next(item for item in catalogue.presentations if item.context_tags)
    assert isinstance(contextual.context_tags, tuple)
    assert contextual.context_tag_rationale
    assert contextual.presentation_type
    assert contextual.review_status is not None
    assert isinstance(contextual.provenance, tuple)
    assert all(isinstance(record, dict) or hasattr(record, "keys") for record in contextual.provenance)
    assert all(not item.triage_rule_refs for item in catalogue.presentations)


def test_objects_are_immutable():
    catalogue = load_catalogue()
    try:
        catalogue._presentations = ()  # type: ignore[attr-defined]
    except AttributeError:
        pass
    else:
        raise AssertionError("SymptomCatalogue must be read-only")

    presentation = catalogue.get_presentation("abdominal-pain")
    assert presentation is not None
    try:
        presentation.display_name = "changed"  # type: ignore[misc]
    except FrozenInstanceError:
        pass
    else:
        raise AssertionError("Presentation metadata must be immutable")

    try:
        presentation.context_tag_rationale["new"] = "changed"  # type: ignore[index]
    except TypeError:
        pass
    else:
        raise AssertionError("Nested presentation metadata must be immutable")

    try:
        catalogue.legacy_aliases["new alias"] = "fever"  # type: ignore[index]
    except TypeError:
        pass
    else:
        raise AssertionError("Legacy aliases must be immutable")

    fresh = load_catalogue()
    assert fresh.get_presentation("abdominal-pain").display_name == "abdominal pain"


def test_invalid_catalogue_errors_are_clear():
    original = json.loads(CATALOGUE_PATH.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        missing = directory / "missing.json"
        try:
            load_catalogue(missing)
        except CatalogueError as error:
            assert "does not exist" in str(error)
        else:
            raise AssertionError("Missing catalogue should raise CatalogueError")

        malformed = directory / "malformed.json"
        malformed.write_text("{not valid json", encoding="utf-8")
        try:
            load_catalogue(malformed)
        except CatalogueError as error:
            assert "Unable to load catalogue" in str(error)
        else:
            raise AssertionError("Malformed JSON should raise CatalogueError")

        structurally_invalid = copy.deepcopy(original)
        structurally_invalid["presentations"][0]["triage_rule_refs"] = ["unapproved-rule"]
        invalid_path = directory / "invalid.json"
        invalid_path.write_text(json.dumps(structurally_invalid), encoding="utf-8")
        try:
            load_catalogue(invalid_path)
        except CatalogueError as error:
            assert "triage_rule_refs" in str(error)
        else:
            raise AssertionError("Catalogue with active triage refs should fail validation")


def main():
    test_catalogue_shape_and_relationships()
    test_retrieval_and_search()
    test_metadata_and_legacy_compatibility()
    test_context_and_review_metadata_are_preserved()
    test_objects_are_immutable()
    test_invalid_catalogue_errors_are_clear()
    print("Phase 4 catalogue adapter tests passed.")


if __name__ == "__main__":
    main()

