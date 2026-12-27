"""Isolated tests for the Phase 4 allocation safety boundary."""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils import allocation_workflow as workflow
from utils.allocation import evaluate_hospitals as legacy_evaluate_hospitals
from utils.department_catalog import get_department_catalogue
from utils.los_compatibility import (
    DepartmentCompatibility,
    STATUS_SUPPORTED,
    STATUS_UNSUPPORTED,
    STATUS_UNVERIFIABLE,
)
from utils.triage_rules import TriageEvaluation


PROTECTED = (
    ROOT / "data" / "triage_rules_v1.json",
    ROOT / "data" / "context_question_definitions_v1.json",
    ROOT / "data" / "department_catalog_v1.json",
    ROOT / "data" / "presentation_department_routing_proposal_v5.csv",
    ROOT / "data" / "hospital_department_capability_review_v3.csv",
    ROOT / "models" / "model.pkl",
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def patient(department: str = "Cardiology", care_level: str = "General") -> dict:
    return {
        "required_department": department,
        "required_care_level": care_level,
        "requires_ventilator": 0,
        "requires_oxygen": 0,
    }


def hospitals(departments: str = "Cardiology") -> pd.DataFrame:
    return pd.DataFrame([
        {
            "hospital_id": 1,
            "hospital_name": "Alpha",
            "departments_available": departments,
            "available_general_beds": 10,
            "available_icu_beds": 2,
            "available_emergency_beds": 2,
            "ventilators_available": 2,
            "oxygen_units": 2,
            "hospital_load": 0.2,
            "avg_waiting_time_minutes": 5,
            "patient_queue_length": 1,
            "latitude": 12.9,
            "longitude": 77.6,
        },
        {
            "hospital_id": 2,
            "hospital_name": "Beta",
            "departments_available": departments,
            "available_general_beds": 10,
            "available_icu_beds": 2,
            "available_emergency_beds": 2,
            "ventilators_available": 2,
            "oxygen_units": 2,
            "hospital_load": 0.8,
            "avg_waiting_time_minutes": 20,
            "patient_queue_length": 5,
            "latitude": 12.95,
            "longitude": 77.65,
        },
    ])


def triage(
    *,
    status: str = "EVALUATED",
    routing_status: str | None = "APPROVED",
    departments: tuple[str, ...] = ("Cardiology",),
    unsupported: tuple[str, ...] = (),
) -> TriageEvaluation:
    return TriageEvaluation(
        status=status,
        rule_set_version="v1",
        rule_ids=("hypothetical-approved-rule",),
        unsupported_presentation_ids=unsupported,
        unknown_rule_refs=(),
        routing_status=routing_status,
        reason="isolated test fixture",
        departments=departments,
    )


def decision(evaluation: TriageEvaluation, **overrides) -> workflow.AllocationWorkflowDecision:
    values = {
        "triage_evaluation": evaluation,
        "rule_set_status": workflow.RULE_SET_ACTIVE_APPROVED,
        "rule_set_enabled": True,
        "rule_set_approved": True,
        "routing_approved": True,
    }
    values.update(overrides)
    return workflow.AllocationWorkflowDecision(**values)


def los(department: str = "Cardiology", status: str = STATUS_SUPPORTED) -> DepartmentCompatibility:
    return DepartmentCompatibility(
        department=department,
        status=status,
        training_data_present=status == STATUS_SUPPORTED,
        training_sample_count=223 if status == STATUS_SUPPORTED else 0,
        model_feature=f"required_department_{department}" if status == STATUS_SUPPORTED else None,
        reason="isolated test fixture",
        contract_version="fixture-v1",
    )


def blocked(evaluation: TriageEvaluation, *, los_result=los(), **kwargs):
    return workflow.evaluate_allocation_workflow(
        decision(evaluation, **kwargs), patient(), hospitals(), los_result
    )


def main() -> None:
    before = {path: sha(path) for path in PROTECTED}
    catalogue = get_department_catalogue()

    result = workflow.evaluate_allocation_workflow(
        decision(triage()), patient(), hospitals(), los(), catalogue=catalogue
    )
    assert result.status == workflow.STATUS_ELIGIBLE
    assert result.reason_code == workflow.STATUS_ELIGIBLE
    assert result.selected_hospital_name == "Alpha"
    assert result.los_status == STATUS_SUPPORTED
    assert result.allocator_evaluation is not None

    # Disabled, draft, and not-evaluated states fail before allocator access.
    disabled = blocked(
        triage(status="NOT_EVALUATED"),
        rule_set_status=workflow.RULE_SET_DISABLED_DRAFT,
        rule_set_enabled=False,
    )
    assert disabled.reason_code == workflow.REASON_RULE_SET_DISABLED
    not_evaluated = blocked(triage(status="NOT_EVALUATED"))
    assert not_evaluated.reason_code == workflow.REASON_TRIAGE_NOT_EVALUATED
    unapproved_rules = blocked(triage(), rule_set_approved=False)
    assert unapproved_rules.reason_code == workflow.REASON_RULE_SET_UNAPPROVED
    unapproved_route = blocked(triage(), routing_approved=False)
    assert unapproved_route.reason_code == workflow.REASON_ROUTE_UNAPPROVED

    unresolved = blocked(triage(routing_status="UNRESOLVED"))
    no_direct = blocked(triage(routing_status="NO_DIRECT_ROUTE_PROPOSED"))
    assert unresolved.reason_code == workflow.REASON_UNRESOLVED_ROUTING
    assert no_direct.reason_code == workflow.REASON_NO_DIRECT_ROUTE_PROPOSED
    assert unresolved.reason_code != no_direct.reason_code
    assert blocked(triage(routing_status="REVIEW_REQUIRED")).reason_code == workflow.REASON_MANUAL_REVIEW
    assert blocked(triage(status="UNSUPPORTED_PRESENTATION", unsupported=("p-1",))).reason_code == workflow.REASON_UNSUPPORTED_PRESENTATION

    assert blocked(triage(departments=("Unknown",))).reason_code == workflow.REASON_UNKNOWN_DEPARTMENT
    assert blocked(triage(departments=("Cardiology", "Neurology"))).reason_code == workflow.REASON_MULTIPLE_DEPARTMENTS
    selected = blocked(
        triage(departments=("Cardiology", "Neurology")),
        selected_department="Neurology",
        selection_policy="EXPLICIT_APPROVED_SELECTION",
    )
    assert selected.reason_code == workflow.REASON_LOS_UNVERIFIABLE
    assert blocked(triage(departments=("Nephrology",))).reason_code == workflow.REASON_UNSUPPORTED_DEPARTMENT

    assert blocked(triage(), los_result=los(status=STATUS_UNSUPPORTED)).reason_code == workflow.REASON_LOS_UNSUPPORTED
    assert blocked(triage(), los_result=los(status=STATUS_UNVERIFIABLE)).reason_code == workflow.REASON_LOS_UNVERIFIABLE
    assert blocked(triage(), los_result=los("Neurology")).reason_code == workflow.REASON_LOS_UNVERIFIABLE

    missing_dept = workflow.evaluate_allocation_workflow(
        decision(triage()), patient(), hospitals("Pulmonology"), los()
    )
    assert missing_dept.reason_code == workflow.REASON_NO_OPERATIONAL_DEPARTMENT

    # Failed gates never call the allocator.
    original_evaluator = workflow.evaluate_hospitals
    calls = []

    def forbidden(*args, **kwargs):
        calls.append(True)
        raise AssertionError("allocator must not run after a failed safety gate")

    workflow.evaluate_hospitals = forbidden
    try:
        assert blocked(triage(status="NOT_EVALUATED")).reason_code == workflow.REASON_TRIAGE_NOT_EVALUATED
        assert calls == []
    finally:
        workflow.evaluate_hospitals = original_evaluator

    # Delegation is additive: the selected hospital and score are exactly the
    # existing evaluator's result, including its eligibility behavior.
    direct = legacy_evaluate_hospitals(patient(), hospitals())
    delegated = workflow.evaluate_allocation_workflow(
        decision(triage()), patient(), hospitals(), los()
    )
    assert delegated.allocator_evaluation["selected_hospital_name"] == direct["selected_hospital_name"]
    assert delegated.allocator_evaluation["selected_score"] == direct["selected_score"]
    delegated_candidates = delegated.allocator_evaluation["eligible_hospitals"]
    assert len(delegated_candidates) == len(direct["eligible_hospitals"])
    for actual, expected in zip(delegated_candidates, direct["eligible_hospitals"]):
        assert actual["hospital_id"] == expected["hospital_id"]
        assert actual["score"] == expected["score"]
    unavailable = hospitals()
    unavailable.loc[:, "available_general_beds"] = 0
    direct_unavailable = legacy_evaluate_hospitals(patient(), unavailable)
    workflow_unavailable = workflow.evaluate_allocation_workflow(
        decision(triage()), patient(), unavailable, los()
    )
    assert direct_unavailable["selected_hospital_id"] is None
    assert workflow_unavailable.reason_code == "NO_ELIGIBLE_HOSPITAL"
    assert workflow_unavailable.allocator_evaluation["selected_hospital_id"] is None
    frame = hospitals()
    frame_before = frame.copy(deep=True)
    workflow.evaluate_allocation_workflow(decision(triage()), patient(), frame, los())
    assert frame.equals(frame_before)

    # Static capability evidence is not an input and cannot override an empty
    # operational department list.
    assert "hospital_department_capability_review_v3.csv" not in inspect.getsource(workflow)
    assert "allocate_patient_atomically" not in inspect.getsource(workflow)
    assert "Patient(" not in inspect.getsource(workflow)
    assert "utils.database" not in sys.modules

    # Verify the guard itself is immutable and does not alter its result.
    try:
        result.status = "changed"  # type: ignore[misc]
    except AttributeError:
        pass
    else:
        raise AssertionError("AllocationWorkflowResult must be immutable")

    after = {path: sha(path) for path in PROTECTED}
    assert after == before, "Workflow evaluation changed a protected file"
    print("Phase 4 allocation workflow tests passed.")


if __name__ == "__main__":
    main()
