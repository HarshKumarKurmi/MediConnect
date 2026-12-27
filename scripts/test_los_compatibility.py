"""Isolated tests for the Phase 4 LOS model compatibility guard."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import hashlib
from pathlib import Path
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.department_catalog import load_department_catalogue
from utils.los_compatibility import (
    LOSModelContract,
    STATUS_SUPPORTED,
    STATUS_UNSUPPORTED,
    STATUS_UNVERIFIABLE,
    build_model_contract,
    load_model_contract,
    read_training_department_counts,
)


MODEL_PATH = ROOT / "models" / "model.pkl"
TRAINING_PATH = ROOT / "data" / "patients.csv"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    model_hash = sha(MODEL_PATH)
    training_hash = sha(TRAINING_PATH)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        contract = load_model_contract(MODEL_PATH, TRAINING_PATH)
    assert contract.feature_names is not None
    assert contract.training_department_counts == {
        "Cardiology": 223,
        "Gastroenterology": 114,
        "General Medicine": 285,
        "Neurology": 192,
        "Pulmonology": 186,
    }
    assert contract.encoding_strategy == "pandas.get_dummies(drop_first=False)"
    assert contract.department_features == (
        "required_department_Cardiology",
        "required_department_Gastroenterology",
        "required_department_General Medicine",
        "required_department_Neurology",
        "required_department_Pulmonology",
    )
    if captured:
        warning_types = sorted({type(item.message).__name__ for item in captured})
        print(f"Model inspection warnings: {', '.join(warning_types)}")

    catalogue = load_department_catalogue()
    results = [contract.evaluate(item.canonical_name) for item in catalogue.departments]
    assert len(results) == 20
    assert {item.status for item in results} == {STATUS_SUPPORTED, STATUS_UNSUPPORTED}
    assert {item.department for item in results if item.status == STATUS_SUPPORTED} == set(contract.training_department_counts)
    assert {item.department for item in results if item.status == STATUS_UNSUPPORTED} == {
        "Ophthalmology", "ENT", "Orthopedics", "Dermatology", "Urology",
        "Endocrinology", "Mental Health", "Emergency Medicine", "Gynecology",
        "Pediatrics", "Nephrology", "Rheumatology", "Oncology", "Dentistry", "Obstetrics",
    }
    assert contract.evaluate("  Cardiology ").status == STATUS_SUPPORTED
    assert contract.evaluate("cardiology").status == STATUS_UNSUPPORTED
    assert contract.evaluate("unknown department").status == STATUS_UNSUPPORTED
    assert contract.evaluate("").status == STATUS_UNVERIFIABLE
    assert contract.evaluate(None).status == STATUS_UNVERIFIABLE  # type: ignore[arg-type]
    assert contract.evaluate("ENT").model_feature is None
    assert "fallback" not in contract.evaluate("ENT").reason.lower()

    # A missing model contract fails closed, while a known drop-first reference
    # category is not guessed by this no-reference-category contract.
    unverifiable = build_model_contract([], None)
    assert unverifiable.evaluate("Cardiology").status == STATUS_UNVERIFIABLE
    missing_feature = build_model_contract(
        ["required_department_Cardiology"], {"Cardiology": 1, "Pulmonology": 1}
    )
    assert missing_feature.evaluate("Pulmonology").status == STATUS_UNSUPPORTED
    unknown_features = build_model_contract(
        ["required_department_Cardiology"], {"Other": 1}
    )
    assert unknown_features.evaluate("Other").status == STATUS_UNSUPPORTED
    try:
        contract.feature_names = ()  # type: ignore[misc]
    except FrozenInstanceError:
        pass
    else:
        raise AssertionError("LOSModelContract must be immutable")

    assert sha(MODEL_PATH) == model_hash
    assert sha(TRAINING_PATH) == training_hash
    assert read_training_department_counts(TRAINING_PATH) == dict(contract.training_department_counts)
    assert not hasattr(contract, "predict")
    print("Phase 4 LOS compatibility tests passed.")


if __name__ == "__main__":
    main()
