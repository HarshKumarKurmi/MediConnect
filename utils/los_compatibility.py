"""Read-only compatibility checks for the existing LOS model contract.

This module deliberately does not predict LOS, alter the fitted estimator, or
provide a fallback department mapping.  It reports whether a requested
department is represented by the *actual* training data and fitted model
feature schema so a later runtime integration can fail closed.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import csv
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = ROOT / "models" / "model.pkl"
DEFAULT_TRAINING_DATA_PATH = ROOT / "data" / "patients.csv"
DEPARTMENT_FEATURE_PREFIX = "required_department_"
STATUS_SUPPORTED = "SUPPORTED"
STATUS_UNSUPPORTED = "UNSUPPORTED"
STATUS_UNVERIFIABLE = "UNVERIFIABLE"


@dataclass(frozen=True)
class DepartmentCompatibility:
    """Immutable compatibility result for one requested department."""

    department: str
    status: str
    training_data_present: bool | None
    training_sample_count: int | None
    model_feature: str | None
    reason: str
    contract_version: str


@dataclass(frozen=True)
class LOSModelContract:
    """Evidence extracted from training data and a fitted model artifact."""

    feature_names: tuple[str, ...] | None
    training_department_counts: Mapping[str, int] | None
    encoding_strategy: str
    department_feature_prefix: str = DEPARTMENT_FEATURE_PREFIX
    contract_version: str = "los-model-contract-v1"
    model_source: str | None = None
    training_source: str | None = None

    def __post_init__(self) -> None:
        if self.feature_names is not None:
            object.__setattr__(self, "feature_names", tuple(self.feature_names))
        if self.training_department_counts is not None:
            object.__setattr__(
                self,
                "training_department_counts",
                MappingProxyType(dict(self.training_department_counts)),
            )

    @property
    def department_features(self) -> tuple[str, ...] | None:
        if self.feature_names is None:
            return None
        return tuple(
            name for name in self.feature_names
            if name.startswith(self.department_feature_prefix)
        )

    def evaluate(self, department: str) -> DepartmentCompatibility:
        """Evaluate a department without encoding it or making a prediction.

        The current training pipeline uses ``pd.get_dummies`` with its default
        ``drop_first=False`` behavior.  Consequently, a trained department is
        considered represented only when its own one-hot feature exists.  A
        future pipeline using a declared reference category must provide a
        different, explicit contract rather than relying on this guard.
        """

        if not isinstance(department, str) or not department.strip():
            return DepartmentCompatibility(
                department=str(department), status=STATUS_UNVERIFIABLE,
                training_data_present=None, training_sample_count=None,
                model_feature=None,
                reason="Department input is not a non-empty string.",
                contract_version=self.contract_version,
            )
        requested = department.strip()
        counts = self.training_department_counts
        features = self.department_features
        if counts is None or features is None:
            return DepartmentCompatibility(
                department=requested, status=STATUS_UNVERIFIABLE,
                training_data_present=None,
                training_sample_count=None,
                model_feature=None,
                reason="Training data or fitted model feature metadata is unavailable.",
                contract_version=self.contract_version,
            )

        sample_count = counts.get(requested, 0)
        training_present = sample_count > 0
        feature_name = f"{self.department_feature_prefix}{requested}"
        feature_present = feature_name in features
        if training_present and feature_present:
            return DepartmentCompatibility(
                department=requested, status=STATUS_SUPPORTED,
                training_data_present=True, training_sample_count=sample_count,
                model_feature=feature_name,
                reason="Department appears in training data and has an explicit fitted one-hot feature.",
                contract_version=self.contract_version,
            )
        if not training_present:
            reason = "Department is absent from the LOS training data."
        elif not feature_present:
            reason = "Department appears in training data but its explicit fitted one-hot feature is missing."
        else:
            reason = "Department compatibility evidence is incomplete."
        return DepartmentCompatibility(
            department=requested, status=STATUS_UNSUPPORTED,
            training_data_present=training_present,
            training_sample_count=sample_count if training_present else 0,
            model_feature=feature_name if feature_present else None,
            reason=reason,
            contract_version=self.contract_version,
        )


def _feature_names_from_model(model: Any) -> tuple[str, ...] | None:
    """Read ``feature_names_in_`` without modifying or predicting with model."""
    names = getattr(model, "feature_names_in_", None)
    if names is None:
        return None
    try:
        values = tuple(str(name) for name in names)
    except TypeError:
        return None
    return values if values and all(values) else None


def read_training_department_counts(path: str | Path = DEFAULT_TRAINING_DATA_PATH) -> dict[str, int] | None:
    """Return exact counts from ``required_department`` or ``None`` if unverifiable."""
    try:
        with Path(path).expanduser().resolve().open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "required_department" not in reader.fieldnames:
                return None
            counts: Counter[str] = Counter()
            for row in reader:
                value = row.get("required_department")
                if not isinstance(value, str) or not value.strip():
                    return None
                counts[value.strip()] += 1
            return dict(sorted(counts.items()))
    except (OSError, csv.Error):
        return None


def build_model_contract(
    model_or_feature_names: Any,
    training_department_counts: Mapping[str, int] | None,
    *,
    model_source: str | None = None,
    training_source: str | None = None,
    encoding_strategy: str = "pandas.get_dummies(drop_first=False)",
) -> LOSModelContract:
    """Build a contract from a fitted model or an explicit feature sequence."""
    if isinstance(model_or_feature_names, (list, tuple)):
        values = tuple(str(name) for name in model_or_feature_names)
        feature_names = values if values and all(values) else None
    else:
        feature_names = _feature_names_from_model(model_or_feature_names)
    return LOSModelContract(
        feature_names=feature_names,
        training_department_counts=training_department_counts,
        encoding_strategy=encoding_strategy,
        model_source=model_source,
        training_source=training_source,
    )


def load_model_contract(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    training_data_path: str | Path = DEFAULT_TRAINING_DATA_PATH,
) -> LOSModelContract:
    """Load the fitted artifact and CSV strictly for read-only inspection."""
    try:
        import joblib
        model = joblib.load(Path(model_path).expanduser().resolve())
    except Exception as error:  # pragma: no cover - exercised by failure tests
        return LOSModelContract(
            feature_names=None,
            training_department_counts=None,
            encoding_strategy="pandas.get_dummies(drop_first=False)",
            model_source=str(Path(model_path).expanduser().resolve()),
            training_source=str(Path(training_data_path).expanduser().resolve()),
            contract_version=f"los-model-contract-v1; load error: {type(error).__name__}",
        )
    counts = read_training_department_counts(training_data_path)
    return build_model_contract(
        model, counts,
        model_source=str(Path(model_path).expanduser().resolve()),
        training_source=str(Path(training_data_path).expanduser().resolve()),
    )


def evaluate_department(department: str, contract: LOSModelContract) -> DepartmentCompatibility:
    """Convenience wrapper that never performs an LOS prediction."""
    return contract.evaluate(department)


__all__ = [
    "DEFAULT_MODEL_PATH", "DEFAULT_TRAINING_DATA_PATH", "DEPARTMENT_FEATURE_PREFIX",
    "STATUS_SUPPORTED", "STATUS_UNSUPPORTED", "STATUS_UNVERIFIABLE",
    "DepartmentCompatibility", "LOSModelContract", "build_model_contract",
    "evaluate_department", "load_model_contract", "read_training_department_counts",
]
