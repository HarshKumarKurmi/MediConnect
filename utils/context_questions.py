"""Versioned, non-clinical context-question registry infrastructure.

The shipped registry is intentionally disabled and empty. This module defines
validation and status handling for future explicitly approved definitions; it
does not infer questions from catalogue tags and does not interpret answers as
clinical evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEFINITIONS_PATH = ROOT / "data" / "context_question_definitions_v1.json"
SUPPORTED_INPUT_TYPES = frozenset({"text", "single_choice", "multi_choice", "boolean", "integer", "number"})
REGISTRY_STATUSES = frozenset({"DISABLED_DRAFT", "ACTIVE_APPROVED"})
APPLICABILITY_STATUSES = frozenset({"APPLICABLE", "UNCONFIGURED", "DISABLED"})


class ContextDefinitionError(ValueError):
    """Raised when a context-question registry is invalid."""


def _immutable(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _immutable(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_immutable(item) for item in value)
    return value


def _required_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContextDefinitionError(f"{field} must be a non-empty string.")
    return value.strip()


@dataclass(frozen=True)
class QuestionDefinition:
    question_id: str
    dependency_tokens: tuple[str, ...]
    prompt: str
    input_type: str
    allowed_values: tuple[str, ...]
    required: bool
    enabled: bool
    review_status: str
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class ApplicabilityResult:
    status: str
    dependency_token: str
    question_ids: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class AnswerValidationResult:
    status: str
    valid: bool
    normalized_answers: Mapping[str, Any]
    missing_required: tuple[str, ...]
    invalid_fields: tuple[str, ...]
    reason: str


class QuestionRegistry:
    """Immutable validated question-definition registry."""

    __slots__ = ("_metadata", "_definitions", "_by_id", "_frozen")

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_frozen", False):
            raise AttributeError("QuestionRegistry is read-only.")
        object.__setattr__(self, name, value)

    def __init__(self, metadata: Mapping[str, Any], definitions: tuple[QuestionDefinition, ...]) -> None:
        object.__setattr__(self, "_frozen", False)
        self._metadata = MappingProxyType(dict(metadata))
        self._definitions = definitions
        self._by_id = MappingProxyType({definition.question_id: definition for definition in definitions})
        object.__setattr__(self, "_frozen", True)

    @property
    def schema_version(self) -> str:
        return self._metadata["schema_version"]

    @property
    def registry_status(self) -> str:
        return self._metadata["registry_status"]

    @property
    def activation(self) -> Mapping[str, Any]:
        return self._metadata["activation"]

    @property
    def is_active(self) -> bool:
        return (
            self.registry_status == "ACTIVE_APPROVED"
            and self.activation.get("enabled") is True
            and self.activation.get("approved") is True
        )

    @property
    def definitions(self) -> tuple[QuestionDefinition, ...]:
        return self._definitions

    def get_definition(self, question_id: str) -> QuestionDefinition | None:
        return self._by_id.get(question_id)

    def definitions_for_dependency(self, dependency_token: str) -> tuple[QuestionDefinition, ...]:
        token = dependency_token.strip()
        return tuple(
            definition
            for definition in self._definitions
            if token in definition.dependency_tokens
        )

    def evaluate_applicability(self, dependency_token: str) -> ApplicabilityResult:
        token = dependency_token.strip() if isinstance(dependency_token, str) else ""
        if not token:
            return ApplicabilityResult("UNCONFIGURED", token, (), "Dependency token is empty or invalid.")
        definitions = self.definitions_for_dependency(token)
        if not definitions:
            return ApplicabilityResult(
                "UNCONFIGURED", token, (),
                "No approved question definition is configured for this dependency.",
            )
        if not self.is_active:
            return ApplicabilityResult(
                "DISABLED", token, tuple(item.question_id for item in definitions),
                "Question definitions exist but the registry is not active and approved.",
            )
        enabled = tuple(item.question_id for item in definitions if item.enabled)
        if not enabled:
            return ApplicabilityResult(
                "UNCONFIGURED", token, (),
                "Dependency definitions are present but none are enabled.",
            )
        return ApplicabilityResult("APPLICABLE", token, enabled, "An approved definition is configured.")

    def validate_answers(self, answers: Mapping[str, Any]) -> AnswerValidationResult:
        if not isinstance(answers, Mapping):
            return AnswerValidationResult("INVALID_ANSWERS", False, MappingProxyType({}), (), ("answers",), "Answers must be an object.")
        if not self.is_active:
            return AnswerValidationResult(
                "DISABLED", False, MappingProxyType({}), (), (),
                "Question registry is not active and approved; answers are not evaluated.",
            )
        normalized = {}
        missing = []
        invalid = []
        known_ids = set(self._by_id)
        for key in answers:
            if key not in known_ids:
                invalid.append(str(key))
        for definition in self._definitions:
            if not definition.enabled:
                continue
            if definition.question_id not in answers:
                if definition.required:
                    missing.append(definition.question_id)
                continue
            value = answers[definition.question_id]
            if not _valid_answer(definition, value):
                invalid.append(definition.question_id)
            else:
                normalized[definition.question_id] = value
        if invalid:
            return AnswerValidationResult("INVALID_ANSWERS", False, MappingProxyType(normalized), tuple(missing), tuple(sorted(set(invalid))), "One or more answers are invalid.")
        if missing:
            return AnswerValidationResult("MISSING_REQUIRED", False, MappingProxyType(normalized), tuple(missing), (), "Required answers are missing; missing is not treated as negative.")
        return AnswerValidationResult("VALID", True, MappingProxyType(normalized), (), (), "Answers are structurally valid.")


def _valid_answer(definition: QuestionDefinition, value: Any) -> bool:
    if definition.input_type == "text":
        return isinstance(value, str)
    if definition.input_type == "single_choice":
        return isinstance(value, str) and value in definition.allowed_values
    if definition.input_type == "multi_choice":
        return isinstance(value, list) and len(set(value)) == len(value) and all(
            isinstance(item, str) and item in definition.allowed_values for item in value
        )
    if definition.input_type == "boolean":
        return isinstance(value, bool)
    if definition.input_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if definition.input_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return False


def _load(path: Path) -> QuestionRegistry:
    if not path.is_file():
        raise ContextDefinitionError(f"Question definition file does not exist: {path}")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ContextDefinitionError(f"Unable to load question definitions: {error}") from error
    if not isinstance(document, dict):
        raise ContextDefinitionError("Question definition root must be an object.")
    for field in ("schema_name", "schema_version", "registry_status", "activation", "definitions"):
        if field not in document:
            raise ContextDefinitionError(f"Missing question registry field: {field}")
    if document["schema_name"] != "mediconnect_context_question_definitions":
        raise ContextDefinitionError("Unexpected question registry schema_name.")
    if document["registry_status"] not in REGISTRY_STATUSES:
        raise ContextDefinitionError("Unsupported question registry status.")
    activation = document["activation"]
    if not isinstance(activation, dict) or not isinstance(activation.get("enabled"), bool) or not isinstance(activation.get("approved"), bool):
        raise ContextDefinitionError("Question registry activation must define boolean enabled and approved fields.")
    if not isinstance(document["definitions"], list):
        raise ContextDefinitionError("Question definitions must be a list.")
    definitions = []
    seen = set()
    for index, record in enumerate(document["definitions"]):
        location = f"definitions[{index}]"
        if not isinstance(record, dict):
            raise ContextDefinitionError(f"{location} must be an object.")
        question_id = _required_text(record.get("question_id"), f"{location}.question_id")
        if question_id in seen:
            raise ContextDefinitionError(f"Duplicate question_id: {question_id}")
        seen.add(question_id)
        dependencies = record.get("dependency_tokens")
        if not isinstance(dependencies, list) or not dependencies or not all(isinstance(item, str) and item.strip() for item in dependencies):
            raise ContextDefinitionError(f"{location}.dependency_tokens must contain non-empty strings.")
        input_type = _required_text(record.get("input_type"), f"{location}.input_type")
        if input_type not in SUPPORTED_INPUT_TYPES:
            raise ContextDefinitionError(f"Unsupported input_type: {input_type}")
        allowed_values = record.get("allowed_values", [])
        if not isinstance(allowed_values, list) or not all(isinstance(item, str) for item in allowed_values) or len(set(allowed_values)) != len(allowed_values):
            raise ContextDefinitionError(f"{location}.allowed_values must be unique strings.")
        if input_type in {"single_choice", "multi_choice"} and not allowed_values:
            raise ContextDefinitionError(f"{location}.allowed_values is required for choice inputs.")
        if not isinstance(record.get("required"), bool) or not isinstance(record.get("enabled"), bool):
            raise ContextDefinitionError(f"{location}.required and enabled must be booleans.")
        definitions.append(QuestionDefinition(
            question_id=question_id,
            dependency_tokens=tuple(item.strip() for item in dependencies),
            prompt=_required_text(record.get("prompt"), f"{location}.prompt"),
            input_type=input_type,
            allowed_values=tuple(allowed_values),
            required=record["required"],
            enabled=record["enabled"],
            review_status=_required_text(record.get("review_status", "UNREVIEWED"), f"{location}.review_status"),
            metadata=_immutable(record.get("metadata", {})),
        ))
    metadata = {
        "schema_version": document["schema_version"],
        "registry_status": document["registry_status"],
        "activation": _immutable(activation),
    }
    return QuestionRegistry(metadata, tuple(definitions))


def load_question_registry(path: str | Path = DEFAULT_DEFINITIONS_PATH) -> QuestionRegistry:
    return _load(Path(path).expanduser().resolve())


@lru_cache(maxsize=1)
def get_question_registry() -> QuestionRegistry:
    return load_question_registry()


__all__ = [
    "AnswerValidationResult",
    "ApplicabilityResult",
    "ContextDefinitionError",
    "DEFAULT_DEFINITIONS_PATH",
    "QuestionDefinition",
    "QuestionRegistry",
    "get_question_registry",
    "load_question_registry",
]

