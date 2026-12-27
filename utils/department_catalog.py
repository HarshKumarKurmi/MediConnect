"""Immutable canonical department vocabulary/reference layer.

This module is deliberately separate from triage, allocation, hospital ORM
records, and capability evidence. It does not answer whether a hospital can
currently accept a patient.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CATALOGUE_PATH = ROOT / "data" / "department_catalog_v1.json"
APPROVED_DEPARTMENT_NAMES = (
    "Cardiology", "Pulmonology", "Neurology", "Gastroenterology",
    "General Medicine", "Ophthalmology", "ENT", "Orthopedics",
    "Dermatology", "Urology", "Endocrinology", "Mental Health",
    "Emergency Medicine", "Gynecology", "Pediatrics", "Nephrology",
    "Rheumatology", "Oncology", "Dentistry", "Obstetrics",
)


class DepartmentCatalogueError(ValueError):
    """Raised when the department reference catalogue is invalid."""


@dataclass(frozen=True)
class Department:
    department_id: str
    canonical_name: str
    vocabulary_status: str
    runtime_status: str
    metadata: Mapping[str, Any]


class DepartmentCatalogue:
    __slots__ = ("_metadata", "_departments", "_by_id", "_by_name", "_frozen")

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_frozen", False):
            raise AttributeError("DepartmentCatalogue is read-only.")
        object.__setattr__(self, name, value)

    def __init__(self, metadata: Mapping[str, Any], departments: tuple[Department, ...]) -> None:
        object.__setattr__(self, "_frozen", False)
        self._metadata = MappingProxyType(dict(metadata))
        self._departments = departments
        self._by_id = MappingProxyType({item.department_id: item for item in departments})
        self._by_name = MappingProxyType({item.canonical_name: item for item in departments})
        object.__setattr__(self, "_frozen", True)

    @property
    def schema_version(self) -> str:
        return self._metadata["schema_version"]

    @property
    def catalogue_status(self) -> str:
        return self._metadata["catalogue_status"]

    @property
    def departments(self) -> tuple[Department, ...]:
        return self._departments

    def list_departments(self) -> tuple[Department, ...]:
        return self._departments

    def get_by_id(self, department_id: str) -> Department | None:
        return self._by_id.get(department_id)

    def get_by_name(self, canonical_name: str) -> Department | None:
        if not isinstance(canonical_name, str):
            return None
        return self._by_name.get(canonical_name.strip())

    def legacy_runtime_departments(self) -> tuple[Department, ...]:
        return tuple(item for item in self._departments if item.vocabulary_status == "LEGACY_RUNTIME_SUPPORTED")

    def reference_only_departments(self) -> tuple[Department, ...]:
        return tuple(item for item in self._departments if item.vocabulary_status == "REFERENCE_ONLY")


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DepartmentCatalogueError(f"{field} must be a non-empty string.")
    return value.strip()


def _load(path: Path) -> DepartmentCatalogue:
    if not path.is_file():
        raise DepartmentCatalogueError(f"Department catalogue does not exist: {path}")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise DepartmentCatalogueError(f"Unable to load department catalogue: {error}") from error
    if not isinstance(document, dict):
        raise DepartmentCatalogueError("Department catalogue root must be an object.")
    if document.get("schema_name") != "mediconnect_department_catalog":
        raise DepartmentCatalogueError("Unexpected department catalogue schema_name.")
    if document.get("catalogue_status") != "REFERENCE_ONLY":
        raise DepartmentCatalogueError("Department catalogue must remain REFERENCE_ONLY.")
    records = document.get("departments")
    if not isinstance(records, list):
        raise DepartmentCatalogueError("departments must be a list.")
    departments = []
    ids = set()
    names = set()
    for index, record in enumerate(records):
        location = f"departments[{index}]"
        if not isinstance(record, dict):
            raise DepartmentCatalogueError(f"{location} must be an object.")
        department_id = _text(record.get("department_id"), f"{location}.department_id")
        name = _text(record.get("canonical_name"), f"{location}.canonical_name")
        if department_id in ids or name in names:
            raise DepartmentCatalogueError(f"Duplicate department ID or name at {location}.")
        ids.add(department_id)
        names.add(name)
        vocabulary_status = _text(record.get("vocabulary_status"), f"{location}.vocabulary_status")
        runtime_status = _text(record.get("runtime_status"), f"{location}.runtime_status")
        departments.append(Department(
            department_id, name, vocabulary_status, runtime_status,
            MappingProxyType({key: value for key, value in record.items() if key not in {"department_id", "canonical_name", "vocabulary_status", "runtime_status"}}),
        ))
    if tuple(item.canonical_name for item in departments) != APPROVED_DEPARTMENT_NAMES:
        raise DepartmentCatalogueError("Department names/order do not match the approved vocabulary.")
    if len(departments) != 20:
        raise DepartmentCatalogueError("Exactly 20 departments are required.")
    if sum(item.vocabulary_status == "LEGACY_RUNTIME_SUPPORTED" for item in departments) != 15:
        raise DepartmentCatalogueError("Exactly 15 departments must be legacy-runtime supported.")
    if sum(item.vocabulary_status == "REFERENCE_ONLY" for item in departments) != 5:
        raise DepartmentCatalogueError("Exactly 5 departments must be reference-only.")
    return DepartmentCatalogue({
        "schema_version": _text(document.get("schema_version"), "schema_version"),
        "catalogue_status": document["catalogue_status"],
    }, tuple(departments))


def load_department_catalogue(path: str | Path = DEFAULT_CATALOGUE_PATH) -> DepartmentCatalogue:
    return _load(Path(path).expanduser().resolve())


@lru_cache(maxsize=1)
def get_department_catalogue() -> DepartmentCatalogue:
    return load_department_catalogue()


__all__ = [
    "APPROVED_DEPARTMENT_NAMES", "DEFAULT_CATALOGUE_PATH", "Department",
    "DepartmentCatalogue", "DepartmentCatalogueError",
    "get_department_catalogue", "load_department_catalogue",
]

