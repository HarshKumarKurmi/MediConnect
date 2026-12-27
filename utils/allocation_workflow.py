"""Evaluation-only boundary between approved triage and the legacy allocator.

Stage 6 deliberately does not connect this module to Flask, the database, or
the patient workflow.  It accepts an explicit, approved decision object and
delegates only the final operational eligibility evaluation to
``utils.allocation.evaluate_hospitals``.  No clinical decision is calculated
here and no reservation function is imported or called.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

from utils.allocation import check_department, evaluate_hospitals
from utils.department_catalog import DepartmentCatalogue, get_department_catalogue
from utils.los_compatibility import (
    STATUS_SUPPORTED,
    STATUS_UNSUPPORTED,
    STATUS_UNVERIFIABLE,
    DepartmentCompatibility,
)
from utils.triage_rules import TriageEvaluation


ROUTING_APPROVED = "APPROVED"
RULE_SET_ACTIVE_APPROVED = "ACTIVE_APPROVED"
RULE_SET_DISABLED_DRAFT = "DISABLED_DRAFT"

STATUS_ELIGIBLE = "ELIGIBLE"
STATUS_NO_ELIGIBLE_HOSPITAL = "NO_ELIGIBLE_HOSPITAL"

REASON_RULE_SET_DISABLED = "RULE_SET_DISABLED"
REASON_RULE_SET_UNAPPROVED = "RULE_SET_UNAPPROVED"
REASON_TRIAGE_NOT_EVALUATED = "TRIAGE_NOT_EVALUATED"
REASON_UNSUPPORTED_PRESENTATION = "UNSUPPORTED_PRESENTATION"
REASON_UNRESOLVED_ROUTING = "UNRESOLVED_ROUTING"
REASON_NO_DIRECT_ROUTE_PROPOSED = "NO_DIRECT_ROUTE_PROPOSED"
REASON_ROUTE_UNAPPROVED = "ROUTE_UNAPPROVED"
REASON_MANUAL_REVIEW = "MANUAL_REVIEW_REQUIRED"
REASON_UNKNOWN_DEPARTMENT = "UNKNOWN_DEPARTMENT"
REASON_UNSUPPORTED_DEPARTMENT = "DEPARTMENT_NOT_RUNTIME_SUPPORTED"
REASON_MULTIPLE_DEPARTMENTS = "MULTIPLE_DEPARTMENTS_REQUIRE_APPROVED_SELECTION"
REASON_DEPARTMENT_MISMATCH = "DEPARTMENT_INPUT_MISMATCH"
REASON_LOS_UNSUPPORTED = "LOS_UNSUPPORTED"
REASON_LOS_UNVERIFIABLE = "LOS_UNVERIFIABLE"
REASON_NO_OPERATIONAL_DEPARTMENT = "NO_OPERATIONAL_DEPARTMENT"
REASON_INVALID_INPUT = "INVALID_WORKFLOW_INPUT"


@dataclass(frozen=True)
class AllocationWorkflowDecision:
    """Explicit approval envelope supplied by a future triage integration.

    ``TriageEvaluation`` intentionally does not claim that a route is
    clinically approved.  The separate booleans and route selection policy
    make that approval explicit instead of inferring it from a proposal or a
    candidate list.
    """

    triage_evaluation: TriageEvaluation
    rule_set_status: str
    rule_set_enabled: bool
    rule_set_approved: bool
    routing_approved: bool
    selected_department: str | None = None
    selection_policy: str | None = None
    manual_review_required: bool = False


@dataclass(frozen=True)
class AllocationWorkflowResult:
    """Immutable evaluation result; no reservation or patient ID is returned."""

    status: str
    reason_code: str
    reason: str
    department: str | None
    los_status: str
    allocator_evaluation: Mapping[str, Any] | None

    @property
    def allocation_allowed(self) -> bool:
        return self.status == STATUS_ELIGIBLE

    @property
    def selected_hospital_name(self) -> str | None:
        if self.allocator_evaluation is None:
            return None
        return self.allocator_evaluation.get("selected_hospital_name")


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze(item) for item in value)
    return value


def _result(
    status: str,
    reason_code: str,
    reason: str,
    *,
    department: str | None = None,
    los_status: str = STATUS_UNVERIFIABLE,
    allocator_evaluation: Mapping[str, Any] | None = None,
) -> AllocationWorkflowResult:
    frozen = None if allocator_evaluation is None else _freeze(allocator_evaluation)
    return AllocationWorkflowResult(
        status=status,
        reason_code=reason_code,
        reason=reason,
        department=department,
        los_status=los_status,
        allocator_evaluation=frozen,
    )


def _los_fields(los_compatibility: Any) -> tuple[str | None, str]:
    if isinstance(los_compatibility, DepartmentCompatibility):
        return los_compatibility.department, los_compatibility.status
    if isinstance(los_compatibility, Mapping):
        department = los_compatibility.get("department")
        status = los_compatibility.get("status")
        return department if isinstance(department, str) else None, status if isinstance(status, str) else STATUS_UNVERIFIABLE
    department = getattr(los_compatibility, "department", None)
    status = getattr(los_compatibility, "status", None)
    return department if isinstance(department, str) else None, status if isinstance(status, str) else STATUS_UNVERIFIABLE


def _validate_department(
    decision: AllocationWorkflowDecision,
    catalogue: DepartmentCatalogue,
) -> tuple[str | None, AllocationWorkflowResult | None]:
    evaluation = decision.triage_evaluation
    candidates = tuple(evaluation.departments or ())
    selected = decision.selected_department.strip() if isinstance(decision.selected_department, str) else None

    if len(candidates) > 1:
        if decision.selection_policy != "EXPLICIT_APPROVED_SELECTION" or selected is None:
            return None, _result(
                STATUS_NO_ELIGIBLE_HOSPITAL,
                REASON_MULTIPLE_DEPARTMENTS,
                "Multiple department candidates require an explicitly approved selection policy.",
            )
        if selected not in candidates:
            return None, _result(
                STATUS_NO_ELIGIBLE_HOSPITAL,
                REASON_UNKNOWN_DEPARTMENT,
                "The explicitly selected department is not one of the approved candidates.",
            )
        department = selected
    elif len(candidates) == 1:
        department = candidates[0].strip() if isinstance(candidates[0], str) else ""
        if selected is not None and selected != department:
            return None, _result(
                STATUS_NO_ELIGIBLE_HOSPITAL,
                REASON_DEPARTMENT_MISMATCH,
                "The selected department does not match the single routed department.",
            )
    else:
        return None, _result(
            STATUS_NO_ELIGIBLE_HOSPITAL,
            REASON_UNKNOWN_DEPARTMENT,
            "No approved canonical department was supplied.",
        )

    record = catalogue.get_by_name(department)
    if record is None:
        return None, _result(
            STATUS_NO_ELIGIBLE_HOSPITAL,
            REASON_UNKNOWN_DEPARTMENT,
            "The routed department is not present in the canonical department catalogue.",
        )
    if record.vocabulary_status != "LEGACY_RUNTIME_SUPPORTED":
        return None, _result(
            STATUS_NO_ELIGIBLE_HOSPITAL,
            REASON_UNSUPPORTED_DEPARTMENT,
            "The department is reference-only and is not approved for runtime allocation.",
        )
    return department, None


def evaluate_allocation_workflow(
    decision: AllocationWorkflowDecision,
    patient: Mapping[str, Any],
    hospitals_df: Any,
    los_compatibility: DepartmentCompatibility | Mapping[str, Any] | Any,
    *,
    catalogue: DepartmentCatalogue | None = None,
    patient_latitude: float | None = None,
    patient_longitude: float | None = None,
) -> AllocationWorkflowResult:
    """Apply safety gates, then delegate evaluation to the existing allocator.

    This function is evaluation-only.  It never calls the atomic reservation
    function, creates a patient, predicts LOS, or changes any input object.
    """

    if not isinstance(decision, AllocationWorkflowDecision) or not isinstance(
        decision.triage_evaluation, TriageEvaluation
    ):
        return _result(STATUS_NO_ELIGIBLE_HOSPITAL, REASON_INVALID_INPUT, "A valid allocation decision is required.")
    if not isinstance(patient, Mapping) or hospitals_df is None:
        return _result(STATUS_NO_ELIGIBLE_HOSPITAL, REASON_INVALID_INPUT, "Patient and hospital evaluation inputs are required.")

    evaluation = decision.triage_evaluation
    if decision.rule_set_status != RULE_SET_ACTIVE_APPROVED or not decision.rule_set_enabled:
        reason = (
            "The triage rule set is disabled or draft; automatic allocation is blocked."
            if decision.rule_set_status == RULE_SET_DISABLED_DRAFT or not decision.rule_set_enabled
            else "The triage rule set is not an active approved rule set."
        )
        return _result(STATUS_NO_ELIGIBLE_HOSPITAL, REASON_RULE_SET_DISABLED if not decision.rule_set_enabled or decision.rule_set_status == RULE_SET_DISABLED_DRAFT else REASON_RULE_SET_UNAPPROVED, reason)
    if not decision.rule_set_approved:
        return _result(STATUS_NO_ELIGIBLE_HOSPITAL, REASON_RULE_SET_UNAPPROVED, "The triage rule set is not explicitly approved.")
    if evaluation.status == "NOT_EVALUATED":
        return _result(STATUS_NO_ELIGIBLE_HOSPITAL, REASON_TRIAGE_NOT_EVALUATED, "The triage result was not evaluated.")
    if evaluation.status == "UNSUPPORTED_PRESENTATION" or evaluation.unsupported_presentation_ids:
        return _result(STATUS_NO_ELIGIBLE_HOSPITAL, REASON_UNSUPPORTED_PRESENTATION, "The presentation is unsupported for automatic triage.")
    if evaluation.unknown_rule_refs:
        return _result(STATUS_NO_ELIGIBLE_HOSPITAL, REASON_TRIAGE_NOT_EVALUATED, "The triage result contains unknown rule references.")
    if not evaluation.rule_ids:
        return _result(STATUS_NO_ELIGIBLE_HOSPITAL, REASON_TRIAGE_NOT_EVALUATED, "The triage result does not identify an evaluated rule.")
    routing_status = evaluation.routing_status.strip().upper() if isinstance(evaluation.routing_status, str) else None
    if routing_status == "UNRESOLVED":
        return _result(STATUS_NO_ELIGIBLE_HOSPITAL, REASON_UNRESOLVED_ROUTING, "The route is unresolved and requires review.")
    if routing_status == "NO_DIRECT_ROUTE_PROPOSED":
        return _result(STATUS_NO_ELIGIBLE_HOSPITAL, REASON_NO_DIRECT_ROUTE_PROPOSED, "No direct approved route was proposed.")
    if routing_status in {"REVIEW_REQUIRED", "MANUAL_REVIEW", "MANUAL_REVIEW_REQUIRED"} or decision.manual_review_required:
        return _result(STATUS_NO_ELIGIBLE_HOSPITAL, REASON_MANUAL_REVIEW, "This case requires manual clinical review.")
    if not decision.routing_approved or routing_status != ROUTING_APPROVED:
        return _result(STATUS_NO_ELIGIBLE_HOSPITAL, REASON_ROUTE_UNAPPROVED, "The routed department is not explicitly approved.")
    if evaluation.status != "EVALUATED":
        return _result(STATUS_NO_ELIGIBLE_HOSPITAL, REASON_TRIAGE_NOT_EVALUATED, "The triage result does not have an approved evaluated status.")

    selected_catalogue = catalogue or get_department_catalogue()
    department, failure = _validate_department(decision, selected_catalogue)
    if failure is not None:
        return failure

    los_department, los_status = _los_fields(los_compatibility)
    if los_status != STATUS_SUPPORTED:
        reason_code = REASON_LOS_UNSUPPORTED if los_status == STATUS_UNSUPPORTED else REASON_LOS_UNVERIFIABLE
        return _result(
            STATUS_NO_ELIGIBLE_HOSPITAL,
            reason_code,
            "The existing LOS model does not have a verified compatible representation for this department.",
            department=department,
            los_status=los_status,
        )
    if los_department != department:
        return _result(
            STATUS_NO_ELIGIBLE_HOSPITAL,
            REASON_LOS_UNVERIFIABLE,
            "The LOS compatibility result does not match the approved department.",
            department=department,
            los_status=los_status,
        )

    required_keys = {
        "required_department", "required_care_level",
        "requires_ventilator", "requires_oxygen",
    }
    if not required_keys.issubset(patient):
        return _result(STATUS_NO_ELIGIBLE_HOSPITAL, REASON_INVALID_INPUT, "Patient allocation fields are incomplete.", department=department, los_status=los_status)
    if patient["required_department"] != department:
        return _result(STATUS_NO_ELIGIBLE_HOSPITAL, REASON_DEPARTMENT_MISMATCH, "Patient department does not match the approved route.", department=department, los_status=los_status)

    try:
        rows = hospitals_df.iterrows()
        has_operational_department = any(
            check_department(patient, hospital)
            for _, hospital in rows
        )
    except (AttributeError, KeyError, TypeError, ValueError):
        return _result(STATUS_NO_ELIGIBLE_HOSPITAL, REASON_INVALID_INPUT, "Hospital evaluation data is invalid.", department=department, los_status=los_status)
    if not has_operational_department:
        return _result(STATUS_NO_ELIGIBLE_HOSPITAL, REASON_NO_OPERATIONAL_DEPARTMENT, "No operational hospital department matches the approved department.", department=department, los_status=los_status)

    allocator_evaluation = evaluate_hospitals(
        patient,
        hospitals_df,
        patient_latitude=patient_latitude,
        patient_longitude=patient_longitude,
    )
    if allocator_evaluation.get("selected_hospital_id") is None:
        return _result(
            STATUS_NO_ELIGIBLE_HOSPITAL,
            "NO_ELIGIBLE_HOSPITAL",
            "Operational department exists, but no hospital satisfies the allocator's bed and equipment checks.",
            department=department,
            los_status=los_status,
            allocator_evaluation=allocator_evaluation,
        )
    return _result(
        STATUS_ELIGIBLE,
        STATUS_ELIGIBLE,
        "Approved triage and LOS compatibility gates passed; existing allocator evaluation completed.",
        department=department,
        los_status=los_status,
        allocator_evaluation=allocator_evaluation,
    )


__all__ = [
    "AllocationWorkflowDecision", "AllocationWorkflowResult",
    "ROUTING_APPROVED", "RULE_SET_ACTIVE_APPROVED", "RULE_SET_DISABLED_DRAFT",
    "STATUS_ELIGIBLE", "STATUS_NO_ELIGIBLE_HOSPITAL",
    "evaluate_allocation_workflow",
]
