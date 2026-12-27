"""Versioned triage-rule infrastructure with fail-closed evaluation.

The shipped v1 rule set is disabled and empty. This module validates future
approved rule metadata and reports explicit non-evaluated/review states; it
does not implement clinical decision logic and is not imported by the Flask
application.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RULE_SET_PATH = ROOT / "data" / "triage_rules_v1.json"
RULE_TYPES = frozenset({
    "emergency", "urgency", "severity", "priority", "care_level",
    "equipment", "department_routing", "review",
})
RULE_SET_STATUSES = frozenset({"DISABLED_DRAFT", "ACTIVE_APPROVED"})


class RuleDefinitionError(ValueError):
    """Raised when a rule-set file is invalid or incompatible."""


class RuleSetVersionError(RuleDefinitionError):
    """Raised when a caller requests an incompatible rule-set version."""


def _immutable(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _immutable(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_immutable(item) for item in value)
    return value


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RuleDefinitionError(f"{field} must be a non-empty string.")
    return value.strip()


@dataclass(frozen=True)
class RuleDefinition:
    rule_id: str
    rule_type: str
    presentation_ids: tuple[str, ...]
    expression: Mapping[str, Any]
    enabled: bool
    approved: bool
    review_status: str
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class TriageEvaluation:
    status: str
    rule_set_version: str
    rule_ids: tuple[str, ...]
    unsupported_presentation_ids: tuple[str, ...]
    unknown_rule_refs: tuple[str, ...]
    routing_status: str | None
    reason: str
    emergency: bool | None = None
    urgency: str | None = None
    severity: int | float | None = None
    priority: str | None = None
    care_level: str | None = None
    equipment_requirements: Mapping[str, Any] | None = None
    departments: tuple[str, ...] = ()


class RuleSet:
    """Immutable, validated rule-set metadata and fail-closed evaluator."""

    __slots__ = ("_metadata", "_rules", "_by_id", "_frozen")

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_frozen", False):
            raise AttributeError("RuleSet is read-only.")
        object.__setattr__(self, name, value)

    def __init__(self, metadata: Mapping[str, Any], rules: tuple[RuleDefinition, ...]) -> None:
        object.__setattr__(self, "_frozen", False)
        self._metadata = MappingProxyType(dict(metadata))
        self._rules = rules
        self._by_id = MappingProxyType({rule.rule_id: rule for rule in rules})
        object.__setattr__(self, "_frozen", True)

    @property
    def schema_version(self) -> str:
        return self._metadata["schema_version"]

    @property
    def rule_set_status(self) -> str:
        return self._metadata["rule_set_status"]

    @property
    def activation(self) -> Mapping[str, Any]:
        return self._metadata["activation"]

    @property
    def is_active(self) -> bool:
        return (
            self.rule_set_status == "ACTIVE_APPROVED"
            and self.activation.get("enabled") is True
            and self.activation.get("approved") is True
        )

    @property
    def rules(self) -> tuple[RuleDefinition, ...]:
        return self._rules

    def get_rule(self, rule_id: str) -> RuleDefinition | None:
        return self._by_id.get(rule_id)

    def evaluate(
        self,
        presentation_ids: Iterable[str],
        *,
        rule_refs: Iterable[str] | None = None,
        supported_presentation_ids: Iterable[str] | None = None,
        routing_status: str | None = None,
    ) -> TriageEvaluation:
        """Return a structured status without making clinical decisions.

        ``supported_presentation_ids`` is supplied by a future catalogue
        adapter; the rule engine intentionally does not load catalogue data.
        No output is inferred when the set is inactive or no executable
        clinical evaluator has been approved.
        """
        presentations = tuple(presentation_ids)
        if any(not isinstance(item, str) or not item.strip() for item in presentations):
            return self._result("INVALID_INPUT", (), (), routing_status, "Presentation IDs must be non-empty strings.")
        supported = set(supported_presentation_ids) if supported_presentation_ids is not None else None
        unsupported = tuple(item for item in presentations if supported is not None and item not in supported)
        if unsupported:
            return self._result("UNSUPPORTED_PRESENTATION", (), unsupported, routing_status, "One or more presentation IDs are unsupported.")

        refs = tuple(rule_refs or ())
        unknown_refs = tuple(ref for ref in refs if ref not in self._by_id)
        if unknown_refs:
            return self._result("UNKNOWN_RULE_REFERENCE", (), (), routing_status, "A rule reference is not present in this rule set.", unknown_refs=unknown_refs)
        if routing_status and routing_status.upper() in {"UNRESOLVED", "REVIEW_REQUIRED", "NO_DIRECT_ROUTE_PROPOSED"}:
            return self._result("UNRESOLVED_ROUTING", refs, (), routing_status, "Routing remains unresolved or review-only.")
        if not self.is_active or not self._rules:
            return self._result("NOT_EVALUATED", refs, (), routing_status, "No active approved triage rules are available.")

        selected = tuple(refs) if refs else tuple(
            rule.rule_id
            for rule in self._rules
            if any(presentation in rule.presentation_ids for presentation in presentations)
        )
        if not selected:
            return self._result("MISSING_RULE_DEFINITION", (), (), routing_status, "No rule definition applies to the supplied presentations.")
        if any(not self._by_id[rule_id].enabled or not self._by_id[rule_id].approved for rule_id in selected):
            return self._result("NOT_EVALUATED", selected, (), routing_status, "Selected rules are not all active and approved.")
        # The infrastructure deliberately has no clinical interpreter yet.
        return self._result("READY_NOT_EVALUATED", selected, (), routing_status, "Active metadata is present, but no clinical evaluator is installed.")

    def _result(
        self,
        status: str,
        rule_ids: Iterable[str],
        unsupported: Iterable[str],
        routing_status: str | None,
        reason: str,
        *,
        unknown_refs: Iterable[str] = (),
    ) -> TriageEvaluation:
        return TriageEvaluation(
            status=status,
            rule_set_version=self.schema_version,
            rule_ids=tuple(rule_ids),
            unsupported_presentation_ids=tuple(unsupported),
            unknown_rule_refs=tuple(unknown_refs),
            routing_status=routing_status,
            reason=reason,
        )


def _load(path: Path, expected_version: str | None = None) -> RuleSet:
    if not path.is_file():
        raise RuleDefinitionError(f"Rule-set file does not exist: {path}")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RuleDefinitionError(f"Unable to load rule set: {error}") from error
    if not isinstance(document, dict):
        raise RuleDefinitionError("Rule-set root must be an object.")
    for field in ("schema_name", "schema_version", "rule_set_status", "activation", "rules"):
        if field not in document:
            raise RuleDefinitionError(f"Missing rule-set field: {field}")
    if document["schema_name"] != "mediconnect_triage_rules":
        raise RuleDefinitionError("Unexpected rule-set schema_name.")
    if expected_version is not None and document["schema_version"] != expected_version:
        raise RuleSetVersionError(
            f"Expected rule-set version {expected_version}, found {document['schema_version']}."
        )
    if document["rule_set_status"] not in RULE_SET_STATUSES:
        raise RuleDefinitionError("Unsupported rule-set status.")
    activation = document["activation"]
    if not isinstance(activation, dict) or not isinstance(activation.get("enabled"), bool) or not isinstance(activation.get("approved"), bool):
        raise RuleDefinitionError("Rule-set activation must define boolean enabled and approved fields.")
    if not isinstance(document["rules"], list):
        raise RuleDefinitionError("Rule definitions must be a list.")
    rules = []
    seen = set()
    for index, record in enumerate(document["rules"]):
        location = f"rules[{index}]"
        if not isinstance(record, dict):
            raise RuleDefinitionError(f"{location} must be an object.")
        rule_id = _text(record.get("rule_id"), f"{location}.rule_id")
        if rule_id in seen:
            raise RuleDefinitionError(f"Duplicate rule_id: {rule_id}")
        seen.add(rule_id)
        rule_type = _text(record.get("rule_type"), f"{location}.rule_type")
        if rule_type not in RULE_TYPES:
            raise RuleDefinitionError(f"Unsupported rule_type: {rule_type}")
        presentation_ids = record.get("presentation_ids")
        if not isinstance(presentation_ids, list) or not presentation_ids or not all(isinstance(item, str) and item.strip() for item in presentation_ids):
            raise RuleDefinitionError(f"{location}.presentation_ids must contain non-empty strings.")
        expression = record.get("expression")
        if not isinstance(expression, dict):
            raise RuleDefinitionError(f"{location}.expression must be an object.")
        if not isinstance(record.get("enabled"), bool) or not isinstance(record.get("approved"), bool):
            raise RuleDefinitionError(f"{location}.enabled and approved must be booleans.")
        rules.append(RuleDefinition(
            rule_id=rule_id,
            rule_type=rule_type,
            presentation_ids=tuple(item.strip() for item in presentation_ids),
            expression=_immutable(expression),
            enabled=record["enabled"],
            approved=record["approved"],
            review_status=_text(record.get("review_status", "UNREVIEWED"), f"{location}.review_status"),
            metadata=_immutable(record.get("metadata", {})),
        ))
    return RuleSet(
        {
            "schema_version": document["schema_version"],
            "rule_set_status": document["rule_set_status"],
            "activation": _immutable(activation),
        },
        tuple(rules),
    )


def load_rule_set(path: str | Path = DEFAULT_RULE_SET_PATH, *, expected_version: str | None = None) -> RuleSet:
    return _load(Path(path).expanduser().resolve(), expected_version)


@lru_cache(maxsize=1)
def get_rule_set() -> RuleSet:
    return load_rule_set()


__all__ = [
    "DEFAULT_RULE_SET_PATH",
    "RuleDefinition",
    "RuleDefinitionError",
    "RuleSet",
    "RuleSetVersionError",
    "TriageEvaluation",
    "get_rule_set",
    "load_rule_set",
]

