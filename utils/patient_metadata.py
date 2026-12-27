"""Validation helpers for future versioned patient clinical snapshots.

This module is intentionally independent of Flask, SQLAlchemy, and SQLite.
Stage 2 creates storage only; the application does not call these helpers yet.
"""

from __future__ import annotations

import json
from typing import Any, Mapping


MAX_CATALOGUE_VERSION_LENGTH = 64
MAX_TRIAGE_RULE_VERSION_LENGTH = 64
MAX_ROUTING_STATUS_LENGTH = 64
MAX_PRESENTATIONS = 128
MAX_CONTEXT_ANSWERS = 128
MAX_PRESENTATION_SNAPSHOT_BYTES = 300_000
MAX_CONTEXT_ANSWERS_BYTES = 200_000


class SnapshotValidationError(ValueError):
    """Raised when a future clinical snapshot payload is invalid."""


def _text(value: Any, field: str, maximum: int, *, nullable: bool = False) -> str | None:
    if value is None and nullable:
        return None
    if not isinstance(value, str) or not value.strip():
        raise SnapshotValidationError(f"{field} must be a non-empty string.")
    if len(value) > maximum:
        raise SnapshotValidationError(f"{field} exceeds its {maximum}-character limit.")
    return value.strip()


def _json_bytes(value: Any, field: str, maximum: int) -> tuple[Any, str]:
    try:
        encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError) as error:
        raise SnapshotValidationError(f"{field} is not JSON serializable: {error}") from error
    if len(encoded.encode("utf-8")) > maximum:
        raise SnapshotValidationError(f"{field} exceeds its {maximum}-byte limit.")
    return value, encoded


def validate_snapshot_payload(
    *,
    catalogue_version: str,
    triage_rule_version: str | None,
    selected_presentation_ids: Any,
    presentation_snapshot: Any,
    context_answers: Any,
    routing_status: str,
) -> dict[str, Any]:
    """Validate and normalize fields intended for one future snapshot.

    The function validates structure and size but does not interpret clinical
    meaning or approve routing decisions.
    """
    catalogue_version = _text(
        catalogue_version, "catalogue_version", MAX_CATALOGUE_VERSION_LENGTH
    )
    triage_rule_version = _text(
        triage_rule_version,
        "triage_rule_version",
        MAX_TRIAGE_RULE_VERSION_LENGTH,
        nullable=True,
    )
    routing_status = _text(
        routing_status, "routing_status", MAX_ROUTING_STATUS_LENGTH
    )

    if not isinstance(selected_presentation_ids, list):
        raise SnapshotValidationError("selected_presentation_ids must be a list.")
    if len(selected_presentation_ids) > MAX_PRESENTATIONS:
        raise SnapshotValidationError("Too many selected presentation IDs.")
    if any(
        not isinstance(item, str) or not item.strip()
        for item in selected_presentation_ids
    ):
        raise SnapshotValidationError(
            "selected_presentation_ids must contain non-empty strings."
        )
    if len(set(selected_presentation_ids)) != len(selected_presentation_ids):
        raise SnapshotValidationError("selected_presentation_ids must be unique.")

    if not isinstance(presentation_snapshot, list):
        raise SnapshotValidationError("presentation_snapshot must be a list.")
    if len(presentation_snapshot) > MAX_PRESENTATIONS:
        raise SnapshotValidationError("Too many presentation snapshot entries.")
    for index, item in enumerate(presentation_snapshot):
        if not isinstance(item, Mapping):
            raise SnapshotValidationError(
                f"presentation_snapshot[{index}] must be an object."
            )
        if not isinstance(item.get("presentation_id"), str) or not item["presentation_id"].strip():
            raise SnapshotValidationError(
                f"presentation_snapshot[{index}].presentation_id is required."
            )
        if not isinstance(item.get("display_name"), str) or not item["display_name"].strip():
            raise SnapshotValidationError(
                f"presentation_snapshot[{index}].display_name is required."
            )
    if not isinstance(context_answers, Mapping):
        raise SnapshotValidationError("context_answers must be an object.")
    if len(context_answers) > MAX_CONTEXT_ANSWERS:
        raise SnapshotValidationError("Too many context answer fields.")

    _, presentation_snapshot_json = _json_bytes(
        presentation_snapshot,
        "presentation_snapshot",
        MAX_PRESENTATION_SNAPSHOT_BYTES,
    )
    _, context_answers_json = _json_bytes(
        context_answers,
        "context_answers",
        MAX_CONTEXT_ANSWERS_BYTES,
    )
    _, selected_ids_json = _json_bytes(
        selected_presentation_ids,
        "selected_presentation_ids",
        MAX_PRESENTATION_SNAPSHOT_BYTES,
    )
    return {
        "catalogue_version": catalogue_version,
        "triage_rule_version": triage_rule_version,
        "selected_presentation_ids_json": selected_ids_json,
        "presentation_snapshot_json": presentation_snapshot_json,
        "context_answers_json": context_answers_json,
        "routing_status": routing_status,
    }


__all__ = [
    "MAX_CATALOGUE_VERSION_LENGTH",
    "MAX_CONTEXT_ANSWERS_BYTES",
    "MAX_PRESENTATIONS",
    "MAX_PRESENTATION_SNAPSHOT_BYTES",
    "MAX_ROUTING_STATUS_LENGTH",
    "MAX_TRIAGE_RULE_VERSION_LENGTH",
    "SnapshotValidationError",
    "validate_snapshot_payload",
]

