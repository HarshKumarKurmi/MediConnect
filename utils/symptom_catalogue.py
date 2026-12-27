"""Read-only adapter for the proposed v3 symptom catalogue.

This module is deliberately catalogue-only.  It does not evaluate clinical
rules, route departments, predict LOS, inspect hospitals, or touch SQLite.
The legacy aliases and canonicalisation behavior remain owned by
``utils.symptoms`` and are exposed here only as a compatibility bridge.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CATALOGUE_PATH = PROJECT_ROOT / "data" / "symptom_catalog_v3_proposed.json"


class CatalogueError(ValueError):
    """Raised when a catalogue file is missing, malformed, or inconsistent."""


def _immutable(value: Any) -> Any:
    """Recursively convert JSON containers into immutable representations."""
    if isinstance(value, dict):
        return MappingProxyType({key: _immutable(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_immutable(item) for item in value)
    return value


def _normalise(value: str) -> str:
    return " ".join((value or "").strip().lower().split())


@dataclass(frozen=True)
class Presentation:
    """Immutable presentation metadata from the v3 JSON schema."""

    presentation_id: str
    display_name: str
    concept_id: str
    presentation_type: str
    primary_browse_category: str
    secondary_browse_categories: tuple[str, ...]
    browse_categories: tuple[str, ...]
    searchable_aliases: tuple[str, ...]
    context_tags: tuple[str, ...]
    original_source_categories: tuple[str, ...]
    source_phrase: str | None
    source_provenance: tuple[Mapping[str, Any], ...]
    match_status: str | None
    review_status: str | None
    triage_rule_refs: tuple[str, ...]
    context_tag_rationale: Mapping[str, Any]
    presentation_type_rationale: str | None

    @property
    def provenance(self) -> tuple[Mapping[str, Any], ...]:
        """Alias exposing the source provenance in a concise form."""
        return self.source_provenance

    @property
    def parent_concept_id(self) -> str:
        """Compatibility name matching the JSON presentation field."""
        return self.concept_id


@dataclass(frozen=True)
class Concept:
    """Immutable concept metadata and its stable presentation IDs."""

    concept_id: str
    preferred_name: str
    legacy_name: str | None
    parent_concept_id: str | None
    related_concept_ids: tuple[str, ...]
    presentation_ids: tuple[str, ...]
    provenance: tuple[Mapping[str, Any], ...]


class SymptomCatalogue:
    """Validated, immutable view of a v3 catalogue document."""

    __slots__ = (
        "_metadata", "_concepts", "_presentations", "_concept_by_id",
        "_presentation_by_id", "_presentations_by_concept", "_legacy_names",
        "_legacy_name_set", "_legacy_aliases", "_legacy_id_by_name", "_frozen",
    )

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_frozen", False):
            raise AttributeError("SymptomCatalogue is read-only.")
        object.__setattr__(self, name, value)

    def __init__(
        self,
        *,
        metadata: Mapping[str, Any],
        concepts: tuple[Concept, ...],
        presentations: tuple[Presentation, ...],
        legacy_names: tuple[str, ...],
        legacy_aliases: Mapping[str, str],
    ) -> None:
        object.__setattr__(self, "_frozen", False)
        self._metadata = MappingProxyType(dict(metadata))
        self._concepts = concepts
        self._presentations = presentations
        self._concept_by_id = MappingProxyType({item.concept_id: item for item in concepts})
        self._presentation_by_id = MappingProxyType({item.presentation_id: item for item in presentations})
        self._presentations_by_concept = MappingProxyType({
            concept.concept_id: tuple(
                self._presentation_by_id[presentation_id]
                for presentation_id in concept.presentation_ids
            )
            for concept in concepts
        })
        self._legacy_names = tuple(legacy_names)
        self._legacy_name_set = frozenset(legacy_names)
        self._legacy_aliases = MappingProxyType(dict(legacy_aliases))
        self._legacy_id_by_name = MappingProxyType({
            item.display_name: item.presentation_id
            for item in presentations
            if item.display_name in self._legacy_name_set
        })
        object.__setattr__(self, "_frozen", True)

    @property
    def schema_name(self) -> str:
        return self._metadata["schema_name"]

    @property
    def catalogue_version(self) -> str:
        return self._metadata["schema_version"]

    @property
    def schema_version(self) -> str:
        return self.catalogue_version

    @property
    def catalogue_status(self) -> str:
        return self._metadata["catalogue_status"]

    @property
    def concepts(self) -> tuple[Concept, ...]:
        return self._concepts

    @property
    def presentations(self) -> tuple[Presentation, ...]:
        return self._presentations

    @property
    def legacy_canonical_names(self) -> tuple[str, ...]:
        return self._legacy_names

    @property
    def legacy_aliases(self) -> Mapping[str, str]:
        return self._legacy_aliases

    def get_presentation(self, presentation_id: str) -> Presentation | None:
        """Return a presentation by exact stable ID, or ``None`` if absent."""
        return self._presentation_by_id.get(presentation_id)

    def get_concept(self, concept_id: str) -> Concept | None:
        """Return a concept by exact stable ID, or ``None`` if absent."""
        return self._concept_by_id.get(concept_id)

    def presentations_for_concept(self, concept_id: str) -> tuple[Presentation, ...]:
        """Return presentations in the source order for a concept ID."""
        return self._presentations_by_concept.get(concept_id, ())

    def search_presentations(
        self,
        query: str,
        *,
        limit: int | None = None,
    ) -> tuple[Presentation, ...]:
        """Search display names and v3 searchable aliases.

        Results are ranked exact display-name matches, display-name prefixes,
        display-name substrings, alias prefixes, then alias substrings. Source
        order is the stable tie-break. Results are deduplicated by presentation
        ID because a display name and alias can match the same presentation.
        """
        if limit is not None and limit < 0:
            raise ValueError("Search limit cannot be negative.")
        normalised_query = _normalise(query)
        if not normalised_query:
            return ()

        ranked: list[tuple[int, int, Presentation]] = []
        for index, presentation in enumerate(self._presentations):
            name = _normalise(presentation.display_name)
            aliases = tuple(_normalise(alias) for alias in presentation.searchable_aliases)
            rank = None
            if name == normalised_query:
                rank = 0
            elif name.startswith(normalised_query):
                rank = 1
            elif normalised_query in name:
                rank = 2
            elif any(alias.startswith(normalised_query) for alias in aliases):
                rank = 3
            elif any(normalised_query in alias for alias in aliases):
                rank = 4
            if rank is not None:
                ranked.append((rank, index, presentation))

        ranked.sort(key=lambda item: (item[0], item[1]))
        results = tuple(item[2] for item in ranked)
        return results if limit is None else results[:limit]

    def resolve_legacy_alias(self, value: str) -> str | None:
        """Resolve one value through the existing legacy catalogue only."""
        from utils.symptoms import canonicalize_symptoms

        canonical = canonicalize_symptoms([value])
        return canonical[0] if canonical else None

    def legacy_presentation_for(self, value: str) -> Presentation | None:
        """Resolve a canonical name or existing alias to its legacy presentation."""
        canonical = self.resolve_legacy_alias(value)
        if canonical is None or canonical not in self._legacy_name_set:
            return None
        presentation_id = self._legacy_id_by_name.get(canonical)
        return self.get_presentation(presentation_id) if presentation_id else None

    def resolve_legacy_selections(self, values: list[str] | tuple[str, ...]) -> tuple[Presentation, ...]:
        """Canonicalise legacy values and return unique presentations in order."""
        from utils.symptoms import canonicalize_symptoms

        presentations = []
        seen_ids = set()
        for canonical in canonicalize_symptoms(values):
            presentation = self.legacy_presentation_for(canonical)
            if presentation is not None and presentation.presentation_id not in seen_ids:
                seen_ids.add(presentation.presentation_id)
                presentations.append(presentation)
        return tuple(presentations)

    def is_legacy_canonical(self, presentation_id: str) -> bool:
        presentation = self.get_presentation(presentation_id)
        return bool(presentation and presentation.display_name in self._legacy_name_set)


def _required_text(record: Mapping[str, Any], field: str, location: str) -> str:
    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        raise CatalogueError(f"{location}.{field} must be a non-empty string.")
    return value


def _tuple_text(record: Mapping[str, Any], field: str, location: str) -> tuple[str, ...]:
    value = record.get(field, [])
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise CatalogueError(f"{location}.{field} must be a list of strings.")
    return tuple(value)


def _mapping_tuple(record: Mapping[str, Any], field: str, location: str) -> tuple[Mapping[str, Any], ...]:
    value = record.get(field, [])
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise CatalogueError(f"{location}.{field} must be a list of objects.")
    return tuple(_immutable(item) for item in value)


def _mapping(record: Mapping[str, Any], field: str, location: str) -> Mapping[str, Any]:
    value = record.get(field, {})
    if not isinstance(value, dict):
        raise CatalogueError(f"{location}.{field} must be an object.")
    return _immutable(value)


def _build_catalogue(path: Path) -> SymptomCatalogue:
    if not path.is_file():
        raise CatalogueError(f"Catalogue file does not exist: {path}")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise CatalogueError(f"Unable to load catalogue {path}: {error}") from error
    if not isinstance(document, dict):
        raise CatalogueError("Catalogue root must be a JSON object.")

    for field in ("schema_name", "schema_version", "catalogue_status", "compatibility", "concepts", "presentations"):
        if field not in document:
            raise CatalogueError(f"Catalogue is missing required top-level field: {field}")
    if document["schema_name"] != "mediconnect_symptom_catalogue":
        raise CatalogueError("Unexpected catalogue schema_name.")
    if not isinstance(document["concepts"], list) or not isinstance(document["presentations"], list):
        raise CatalogueError("Catalogue concepts and presentations must be lists.")

    concepts: list[Concept] = []
    concept_ids: set[str] = set()
    concept_records: dict[str, Mapping[str, Any]] = {}
    for index, record in enumerate(document["concepts"]):
        location = f"concepts[{index}]"
        if not isinstance(record, dict):
            raise CatalogueError(f"{location} must be an object.")
        concept_id = _required_text(record, "concept_id", location)
        if concept_id in concept_ids:
            raise CatalogueError(f"Duplicate concept_id: {concept_id}")
        concept_ids.add(concept_id)
        presentation_ids = _tuple_text(record, "presentation_ids", location)
        concepts.append(Concept(
            concept_id=concept_id,
            preferred_name=_required_text(record, "preferred_name", location),
            legacy_name=record.get("legacy_name"),
            parent_concept_id=record.get("parent_concept_id"),
            related_concept_ids=_tuple_text(record, "related_concept_ids", location),
            presentation_ids=presentation_ids,
            provenance=_mapping_tuple(record, "provenance", location),
        ))
        concept_records[concept_id] = record

    presentations: list[Presentation] = []
    presentation_ids: set[str] = set()
    presentation_records: dict[str, Mapping[str, Any]] = {}
    for index, record in enumerate(document["presentations"]):
        location = f"presentations[{index}]"
        if not isinstance(record, dict):
            raise CatalogueError(f"{location} must be an object.")
        presentation_id = _required_text(record, "presentation_id", location)
        if presentation_id in presentation_ids:
            raise CatalogueError(f"Duplicate presentation_id: {presentation_id}")
        presentation_ids.add(presentation_id)
        concept_id = _required_text(record, "parent_concept_id", location)
        if concept_id not in concept_ids:
            raise CatalogueError(f"{presentation_id} references unknown concept {concept_id}")
        triage_rule_refs = _tuple_text(record, "triage_rule_refs", location)
        if triage_rule_refs:
            raise CatalogueError(
                f"{presentation_id} contains triage_rule_refs; the v3 catalogue is catalogue-only."
            )
        presentations.append(Presentation(
            presentation_id=presentation_id,
            display_name=_required_text(record, "display_name", location),
            concept_id=concept_id,
            presentation_type=_required_text(record, "presentation_type", location),
            primary_browse_category=_required_text(record, "primary_browse_category", location),
            secondary_browse_categories=_tuple_text(record, "secondary_browse_categories", location),
            browse_categories=_tuple_text(record, "browse_categories", location),
            searchable_aliases=_tuple_text(record, "searchable_aliases", location),
            context_tags=_tuple_text(record, "context_tags", location),
            original_source_categories=_tuple_text(record, "original_source_categories", location),
            source_phrase=record.get("source_phrase"),
            source_provenance=_mapping_tuple(record, "source_provenance", location),
            match_status=record.get("match_status"),
            review_status=record.get("review_status"),
            triage_rule_refs=triage_rule_refs,
            context_tag_rationale=_mapping(record, "context_tag_rationale", location),
            presentation_type_rationale=record.get("presentation_type_rationale"),
        ))
        presentation_records[presentation_id] = record

    referenced_ids = [
        presentation_id
        for concept in concepts
        for presentation_id in concept.presentation_ids
    ]
    if len(referenced_ids) != len(set(referenced_ids)):
        raise CatalogueError("A presentation ID is referenced by more than one concept.")
    if set(referenced_ids) != presentation_ids:
        raise CatalogueError("Concept presentation_ids do not match the presentations array.")

    from utils.symptoms import ALIASES, CATALOGUE

    legacy_names = tuple(item.name for item in CATALOGUE)
    if len(legacy_names) != 286 or len(set(legacy_names)) != 286:
        raise CatalogueError("The legacy catalogue must contain exactly 286 unique names.")
    if len(ALIASES) != 30:
        raise CatalogueError("The legacy catalogue must contain exactly 30 effective aliases.")

    legacy_concepts = [concept for concept in concepts if concept.legacy_name]
    if {concept.legacy_name for concept in legacy_concepts} != set(legacy_names):
        raise CatalogueError("The v3 catalogue does not preserve all legacy canonical names.")
    current_ids = {item.name: item.symptom_id for item in CATALOGUE}
    for concept in legacy_concepts:
        provenance_ids = [item.get("legacy_id") for item in concept.provenance if item.get("legacy_id")]
        if not provenance_ids or current_ids[concept.legacy_name] not in provenance_ids:
            raise CatalogueError(f"Legacy ID provenance mismatch for {concept.legacy_name}.")

    metadata = {
        key: _immutable(document[key])
        for key in (
            "schema_name", "schema_version", "catalogue_status", "generated_from",
            "compatibility", "patient_facing_categories", "context_tag_definitions",
            "presentation_type_definitions", "quality_control_revision",
            "category_taxonomy_notes", "quality_control",
        )
        if key in document
    }
    return SymptomCatalogue(
        metadata=metadata,
        concepts=tuple(concepts),
        presentations=tuple(presentations),
        legacy_names=legacy_names,
        legacy_aliases=ALIASES,
    )


def load_catalogue(path: str | Path = DEFAULT_CATALOGUE_PATH) -> SymptomCatalogue:
    """Load and validate a v3 catalogue from an explicit or default path."""
    return _build_catalogue(Path(path).expanduser().resolve())


@lru_cache(maxsize=1)
def get_catalogue() -> SymptomCatalogue:
    """Return the cached validated default catalogue."""
    return load_catalogue()


__all__ = [
    "CatalogueError",
    "Concept",
    "DEFAULT_CATALOGUE_PATH",
    "Presentation",
    "SymptomCatalogue",
    "get_catalogue",
    "load_catalogue",
]

