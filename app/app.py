from flask import Flask, redirect, render_template, request, url_for, session
from functools import wraps
from datetime import datetime
import csv
import json
import os
import pandas as pd
import joblib
import sys
import uuid
from pathlib import Path
from sqlalchemy.exc import IntegrityError
from werkzeug.security import check_password_hash, generate_password_hash

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.allocation import evaluate_hospitals
from utils.distance import calculate_distance_km
from utils.navigation import build_directions_url
from utils.scheduling import schedule_patients, waiting_minutes
from utils.symptoms import (
    canonicalize_symptoms,
    common_symptoms_for_ui,
    department_for_symptom,
    get_weight as catalogue_weight,
    is_urgent,
    symptom_groups_for_ui,
)
from utils.demand_prediction import (
    forecast_next_7_days,
    planning_suggestion,
    projected_gap,
)
from utils.research_rl3 import load_research_lab
from utils.database import (
    Hospital,
    HospitalAccount,
    Patient,
    PatientAccount,
    PendingClinicalIntake,
    DATABASE_MODE,
    IS_EXTERNAL_DATABASE,
    SessionLocal,
    allocate_patient_atomically,
    get_derived_hospital_state,
    get_hospitals_dataframe,
    transition_patient_lifecycle,
    has_hospital_account_schema,
    has_real_hospital_schema,
    has_patient_clinical_snapshot_schema,
    has_pending_clinical_intake_schema,
)
from utils.symptom_catalogue import get_catalogue
from utils.context_questions import get_question_registry
from utils.los_compatibility import (
    STATUS_SUPPORTED as LOS_SUPPORTED,
    build_model_contract,
    read_training_department_counts,
)
from utils.patient_metadata import SnapshotValidationError, validate_snapshot_payload
app = Flask(__name__)

# Separate browser sessions by database mode so numeric IDs from the
# synthetic database cannot be reused accidentally against an external one.
app.config["SESSION_COOKIE_NAME"] = f"mediconnect_session_{DATABASE_MODE}"

app.secret_key = "mediconnect-development-key"


def _feature_flag(value):
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


# Explicitly off unless enabled before the process starts. Invalid values are
# treated as off so a typo cannot activate the new intake path.
V3_INTAKE_ENABLED = _feature_flag(os.environ.get("MEDICONNECT_V3_INTAKE_ENABLED"))

REAL_HOSPITAL_MAP_PATH = PROJECT_ROOT / "data" / "real_hospitals_map_v2.csv"
REAL_HOSPITAL_MASTER_PATH = PROJECT_ROOT / "data" / "real_hospitals_static_master_proposed_v1.csv"
REAL_HOSPITAL_FIELD_AUDIT_PATH = PROJECT_ROOT / "data" / "real_hospitals_field_audit_v1.csv"

# Load model
model = joblib.load(PROJECT_ROOT / "models" / "model.pkl")

# -------------------------------
# SAME LOGIC FUNCTIONS (copy from dataset)
# -------------------------------
def get_weight(symptom):
    return catalogue_weight(symptom)

def get_emergency(symptoms):
    return int(any(is_urgent(symptom) for symptom in canonicalize_symptoms(symptoms)))

def calculate_severity(symptoms, age, emergency):
    score = sum(get_weight(s) for s in symptoms)
    if age > 60: score += 2
    if emergency: score += 3
    if len(symptoms) > 3: score += 2
    return score

def get_priority(score):
    if score <= 3: return "Low"
    elif score <= 7: return "Medium"
    elif score <= 12: return "High"
    else: return "Critical"

def get_department(symptoms):
    symptoms = canonicalize_symptoms(symptoms)
    if "chest pain" in symptoms or "palpitations" in symptoms:
        return "Cardiology"
    elif "shortness of breath" in symptoms or "moderate breathing difficulty" in symptoms:
        return "Pulmonology"
    elif "seizures" in symptoms or "stroke symptoms" in symptoms or "severe headache" in symptoms:
        return "Neurology"
    elif "abdominal pain" in symptoms or "vomiting" in symptoms:
        return "Gastroenterology"
    else:
        # Preserve the legacy fallback for common mild symptoms used by the
        # existing intake/allocation flow.
        if any(symptom in {"cough", "cold", "mild fever", "fatigue", "body pain", "sore throat", "mild headache"} for symptom in symptoms):
            return "General Medicine"
        # New catalogue entries carry conservative department metadata. The
        # legacy trigger precedence above remains unchanged for existing cases.
        for department in (
            "Cardiology", "Pulmonology", "Neurology", "Gastroenterology",
            "General Medicine", "Ophthalmology", "ENT", "Orthopedics",
            "Dermatology", "Urology", "Endocrinology", "Mental Health",
            "Emergency Medicine", "Gynecology", "Pediatrics",
        ):
            if any(department_for_symptom(symptom) == department for symptom in symptoms):
                return department
        return "General Medicine"

def get_care_level(severity, emergency):
    if severity >= 13 or emergency:
        return "ICU"
    elif severity >= 8:
        return "Emergency"
    else:
        return "General"

def requires_ventilator(symptoms, severity):
    symptoms = canonicalize_symptoms(symptoms)
    return int(("shortness of breath" in symptoms or "unconscious" in symptoms) and severity >= 12)

def requires_oxygen(symptoms):
    symptoms = canonicalize_symptoms(symptoms)
    return int("shortness of breath" in symptoms or "moderate breathing difficulty" in symptoms)

# -------------------------------
# ROUTES
# -------------------------------
def get_symptom_groups():
    return symptom_groups_for_ui()


def get_v3_symptom_groups():
    """Return catalogue-only presentation groups for the guarded UI."""
    catalogue = get_catalogue()
    groups = []
    by_category = {}
    for presentation in catalogue.presentations:
        category = presentation.primary_browse_category
        if category not in by_category:
            by_category[category] = []
            groups.append((category, by_category[category]))
        by_category[category].append(presentation)
    return tuple((name, tuple(items)) for name, items in groups)


def get_v3_common_presentations():
    """Provide a stable, non-clinical browse subset for the guarded UI."""
    return get_catalogue().presentations[:12]


def _v3_catalogue_selection(raw_ids):
    """Validate submitted stable presentation IDs without clinical inference."""
    catalogue = get_catalogue()
    if not raw_ids:
        raise ValueError("Please select at least one catalogue presentation.")
    if len(raw_ids) != len(set(raw_ids)):
        raise ValueError("Duplicate catalogue presentations are not allowed.")
    presentations = []
    for presentation_id in raw_ids:
        presentation = catalogue.get_presentation(presentation_id)
        if presentation is None:
            raise ValueError("One or more submitted presentations are not in the current catalogue.")
        presentations.append(presentation)
    return catalogue, tuple(presentations)


def _legacy_compatible_v3_selection(catalogue, presentations):
    """Resolve only exact legacy-compatible presentations, never a subset."""
    legacy = []
    nonlegacy = []
    for presentation in presentations:
        if catalogue.is_legacy_canonical(presentation.presentation_id):
            resolved = catalogue.resolve_legacy_alias(presentation.display_name)
            if resolved is None:
                nonlegacy.append(presentation)
            else:
                legacy.append((presentation, resolved))
        else:
            nonlegacy.append(presentation)
    return tuple(legacy), tuple(nonlegacy)


def _v3_snapshot_payload(catalogue, presentations, context_answers, routing_status):
    """Build validated snapshot fields; no historical values are fabricated."""
    selected_ids = [item.presentation_id for item in presentations]
    presentation_snapshot = [
        {
            "presentation_id": item.presentation_id,
            "display_name": item.display_name,
        }
        for item in presentations
    ]
    return validate_snapshot_payload(
        catalogue_version=catalogue.catalogue_version,
        triage_rule_version=None,
        selected_presentation_ids=selected_ids,
        presentation_snapshot=presentation_snapshot,
        context_answers=context_answers,
        routing_status=routing_status,
    )


def _v3_context_dependencies(presentations):
    """Return catalogue-declared context tokens without interpreting them."""
    return tuple(sorted({
        token
        for presentation in presentations
        for token in presentation.context_tags
        if isinstance(token, str) and token.strip()
    }))


def _submitted_context_answers():
    """Parse optional context metadata without treating answers as clinical evidence."""
    raw = (request.form.get("context_answers_json") or "").strip()
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError("Context answers must be valid JSON.") from error
    if not isinstance(value, dict):
        raise ValueError("Context answers must be a JSON object.")
    return value


def _pending_review_status(*, nonlegacy_presentations, context_unconfigured):
    if context_unconfigured:
        return "CONTEXT_UNCONFIGURED"
    if nonlegacy_presentations:
        return "AWAITING_APPROVED_RULES"
    return "PENDING_CLINICAL_REVIEW"


def _create_pending_clinical_intake(
    *,
    catalogue,
    presentations,
    context_answers,
    full_name,
    address,
    age,
    patient_account_id,
    review_lifecycle_status,
    routing_status,
):
    """Persist one unevaluated submission atomically, without allocating it."""
    if not has_pending_clinical_intake_schema():
        raise RuntimeError(
            "Pending clinical-review intake is unavailable because its explicit migration has not been applied to this database."
        )
    selected_ids = [item.presentation_id for item in presentations]
    presentation_snapshot = [
        {
            "presentation_id": item.presentation_id,
            "display_name": item.display_name,
            "presentation_type": item.presentation_type,
            "context_tags": list(item.context_tags),
        }
        for item in presentations
    ]
    context_dependencies = list(_v3_context_dependencies(presentations))
    validated_metadata = validate_snapshot_payload(
        catalogue_version=catalogue.catalogue_version,
        triage_rule_version=None,
        selected_presentation_ids=selected_ids,
        presentation_snapshot=presentation_snapshot,
        context_answers=context_answers,
        routing_status=routing_status,
    )
    review_submission_id = f"review-{uuid.uuid4().hex}"
    record = PendingClinicalIntake(
        review_submission_id=review_submission_id,
        patient_account_id=patient_account_id,
        full_name=full_name,
        address=address,
        age=age,
        selected_presentation_ids_json=validated_metadata["selected_presentation_ids_json"],
        presentation_snapshot_json=validated_metadata["presentation_snapshot_json"],
        context_dependencies_json=json.dumps(context_dependencies, ensure_ascii=False),
        context_answers_json=validated_metadata["context_answers_json"],
        catalogue_version=catalogue.catalogue_version,
        triage_evaluation_status="NOT_EVALUATED",
        routing_status=routing_status,
        los_compatibility_status="NOT_EVALUATED",
        review_lifecycle_status=review_lifecycle_status,
        submitted_at=datetime.utcnow(),
    )
    pending_session = SessionLocal()
    try:
        if patient_account_id is not None and pending_session.get(PatientAccount, patient_account_id) is None:
            raise RuntimeError("Patient account is unavailable.")
        pending_session.add(record)
        pending_session.commit()
        return review_submission_id
    except Exception:
        pending_session.rollback()
        raise
    finally:
        pending_session.close()


def _guarded_los_compatibility(department):
    """Inspect the existing model contract without predicting or mutating it."""
    contract = build_model_contract(
        model,
        read_training_department_counts(),
        model_source="models/model.pkl",
        training_source="data/patients.csv",
    )
    return contract.evaluate(department)


def normalize_email(value):
    return (value or "").strip().lower()


def valid_email(email):
    if not email or len(email) > 254 or "@" not in email:
        return False
    local, domain = email.rsplit("@", 1)
    return bool(local and domain and "." in domain)


def parse_patient_coordinates(form):
    """Parse optional request-scoped patient coordinates safely."""
    raw_latitude = (form.get("latitude") or "").strip()
    raw_longitude = (form.get("longitude") or "").strip()

    if not raw_latitude and not raw_longitude:
        return None, None
    if not raw_latitude or not raw_longitude:
        raise ValueError("Please provide both latitude and longitude.")

    try:
        latitude = float(raw_latitude)
        longitude = float(raw_longitude)
    except (TypeError, ValueError):
        raise ValueError("Latitude and longitude must be numeric values.")

    # The distance helper performs the canonical range validation.
    calculate_distance_km(latitude, longitude, latitude, longitude)
    return latitude, longitude


def patient_login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        patient_account_id = session.get("patient_account_id")
        if not patient_account_id:
            return redirect(url_for("login"))

        session_db = SessionLocal()
        try:
            if session_db.get(PatientAccount, patient_account_id) is None:
                session.pop("patient_account_id", None)
                return redirect(url_for("login"))
        finally:
            session_db.close()

        return view(*args, **kwargs)

    return wrapped

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/services")
def services():
    return render_template("services.html")

@app.route("/contact")
def contact():
    return render_template("contact.html")

def hospital_display_label(identifier):
    """Return a user-facing hospital label without exposing internal IDs."""
    value = str(identifier or "")
    suffix = value.rsplit("-", 1)[-1]
    if suffix.isdigit():
        return f"Hospital {int(suffix):02d}"
    return "Hospital"


@app.route("/hospital-map")
def hospital_map():
    """Render the hospital directory map and source-backed static facts."""
    field_audit = {}
    with REAL_HOSPITAL_FIELD_AUDIT_PATH.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            field_audit.setdefault(row["hospital_id"], {})[row["field_name"]] = row

    def evidence(hospital_id, field_name):
        return field_audit.get(hospital_id, {}).get(field_name, {})

    def capacity_label(value, qualifier):
        if not value:
            return ""
        if qualifier == "lower_bound":
            return f"{value}+ beds"
        if qualifier == "exact (licensed-bed basis)":
            return f"{value} licensed beds"
        return f"{value} beds"

    displayable_statuses = {
        "VERIFIED_OFFICIAL", "VERIFIED_SECONDARY",
        "QUALIFIED_OR_LOWER_BOUND", "DERIVED_FROM_SOURCE",
    }
    hospitals = []
    with REAL_HOSPITAL_MASTER_PATH.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                row["latitude"] = float(row["latitude"])
                row["longitude"] = float(row["longitude"])
            except (TypeError, ValueError):
                continue

            row["field_evidence"] = {}
            for field_name in (
                "total_beds", "total_icu_beds", "total_emergency_beds",
                "total_general_beds", "operation_theatres", "departments",
                "emergency_service", "latitude", "longitude",
            ):
                record = evidence(row["hospital_id"], field_name)
                row["field_evidence"][field_name] = {
                    "status": record.get("evidence_status", "NOT_PUBLISHED"),
                    "source_url": record.get("source_url", ""),
                    "notes": record.get("evidence_notes", ""),
                    "conflict": record.get("conflict_or_limitation", ""),
                }

            total_record = row["field_evidence"]["total_beds"]
            row["total_beds_display"] = capacity_label(
                row.get("total_beds", ""), row.get("total_beds_qualifier", "")
            )
            row["total_beds_conflict"] = total_record["status"] == "CONFLICTING_SOURCES"
            row["capacity_facts"] = []
            for field_name, label in (
                ("total_icu_beds", "ICU beds"),
                ("total_emergency_beds", "Emergency beds"),
                ("total_general_beds", "General beds"),
                ("operation_theatres", "Operation theatres"),
            ):
                value = row.get(field_name, "")
                record = row["field_evidence"][field_name]
                if value and record["status"] in displayable_statuses:
                    suffix = " (derived)" if record["status"] == "DERIVED_FROM_SOURCE" else ""
                    row["capacity_facts"].append({
                        "label": label, "value": f"{value}{suffix}",
                        "status": record["status"], "source_url": record["source_url"],
                    })

            departments_record = row["field_evidence"]["departments"]
            row["specialties_display"] = row.get("departments", "")
            row["specialties_conflict"] = departments_record["status"] == "CONFLICTING_SOURCES"
            emergency_record = row["field_evidence"]["emergency_service"]
            row["emergency_display"] = row.get("emergency_service", "")
            row["emergency_conflict"] = emergency_record["status"] == "CONFLICTING_SOURCES"
            row["source_links"] = []
            for source_url in (row.get("source_url", ""), row.get("secondary_source_url", ""), row.get("coordinate_source_url", "")):
                if source_url and source_url not in row["source_links"]:
                    row["source_links"].append(source_url)
            row["display_label"] = hospital_display_label(row.get("hospital_id"))
            # Keep internal identifiers on the server for provenance lookup,
            # but do not expose REAL-* values in user-facing markup/JSON.
            public_row = dict(row)
            public_row.pop("hospital_id", None)
            hospitals.append(public_row)
    return render_template("hospital_map.html", hospitals=hospitals)

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = normalize_email(request.form.get("email"))
        password = request.form.get("password") or ""
        session_db = SessionLocal()
        try:
            account = session_db.query(PatientAccount).filter(
                PatientAccount.email == email
            ).first()
            if account is None or not check_password_hash(
                account.password_hash, password
            ):
                return render_template(
                    "login.html",
                    error="Invalid email or password.",
                )

            session["patient_account_id"] = account.patient_account_id
            return redirect(url_for("patient_input"))
        finally:
            session_db.close()
    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def patient_register():
    if request.method == "POST":
        full_name = (
            request.form.get("full_name")
            or request.form.get("name")
            or ""
        ).strip()
        address = (request.form.get("address") or "").strip()
        email = normalize_email(request.form.get("email"))
        password = request.form.get("password") or ""
        confirm_password = request.form.get("confirm_password") or ""

        if not full_name:
            return render_template(
                "register.html",
                error="Full name is required.",
                name=full_name,
                address=address,
                email=email,
            )
        if not address:
            return render_template(
                "register.html",
                error="Address is required.",
                name=full_name,
                address=address,
                email=email,
            )
        if not valid_email(email):
            return render_template(
                "register.html",
                error="Please enter a valid email address.",
                name=full_name,
                address=address,
                email=email,
            )
        if not password:
            return render_template(
                "register.html",
                error="Password is required.",
                name=full_name,
                address=address,
                email=email,
            )
        if password != confirm_password:
            return render_template(
                "register.html",
                error="Passwords do not match.",
                name=full_name,
                address=address,
                email=email,
            )

        session_db = SessionLocal()
        try:
            account = PatientAccount(
                full_name=full_name,
                address=address,
                email=email,
                password_hash=generate_password_hash(password),
            )
            session_db.add(account)
            session_db.commit()
            session["patient_account_id"] = account.patient_account_id
            return redirect(url_for("patient_input"))
        except IntegrityError:
            session_db.rollback()
            return render_template(
                "register.html",
                error="Unable to create an account with those details.",
                name=full_name,
                address=address,
                email=email,
            )
        finally:
            session_db.close()

    return render_template("register.html")

@app.route("/hospital/login", methods=["GET", "POST"])
def hospital_login():

    session_db = SessionLocal()

    try:

        if request.method == "POST":

            hospital_id = request.form.get("hospital_id")
            password = request.form.get("password")

            try:
                numeric_hospital_id = int(hospital_id)
            except (TypeError, ValueError):
                numeric_hospital_id = None

            hospital = (
                session_db.query(Hospital).filter(
                    Hospital.hospital_id == numeric_hospital_id
                ).first()
                if numeric_hospital_id is not None
                else None
            )

            authenticated = False
            if (
                hospital is not None
                and IS_EXTERNAL_DATABASE
                and has_hospital_account_schema()
            ):
                account = session_db.query(HospitalAccount).filter(
                    HospitalAccount.hospital_id == hospital.hospital_id
                ).first()
                authenticated = bool(
                    account is not None
                    and password
                    and check_password_hash(account.password_hash, password)
                )
            elif hospital is not None:
                # Preserve the existing synthetic development workflow.
                authenticated = password == "hospital123"

            if not authenticated:
                hospitals = session_db.query(Hospital).all()
                return render_template(
                    "hospital_login.html",
                    hospitals=hospitals,
                    error="Invalid hospital credentials."
                )

            if hospital is None:

                hospitals = session_db.query(Hospital).all()

                return render_template(
                    "hospital_login.html",
                    hospitals=hospitals,
                    error="Hospital not found."
                )

            session["hospital_id"] = hospital.hospital_id

            return redirect(url_for("hospital_dashboard"))

        hospitals = session_db.query(Hospital).all()

        return render_template(
            "hospital_login.html",
            hospitals=hospitals
        )

    finally:
        session_db.close()


def _hospital_data(session_db, hospital):
    """Build the shared, session-scoped hospital view model."""
    resources = hospital.resources
    state = get_derived_hospital_state(session_db, hospital)
    return {
        "hospital_id": hospital.hospital_id,
        "hospital_name": hospital.hospital_name,
        "total_beds": hospital.total_beds,
        "available_general_beds": resources.available_general_beds,
        "available_icu_beds": resources.available_icu_beds,
        "available_emergency_beds": resources.available_emergency_beds,
        "total_general_beds": resources.total_general_beds,
        "total_icu_beds": resources.total_icu_beds,
        "total_emergency_beds": resources.total_emergency_beds,
        "ventilators_available": resources.ventilators_available,
        "oxygen_units": resources.oxygen_units,
        "total_ventilators": resources.total_ventilators,
        "total_oxygen_units": resources.total_oxygen_units,
        "operation_theatres": resources.operation_theatres,
        "hospital_load": state["hospital_load"],
        "avg_waiting_time_minutes": state["avg_waiting_time_minutes"],
        "patient_queue_length": state["patient_queue_length"],
        "operational_data_is_simulated": (
            IS_EXTERNAL_DATABASE and has_real_hospital_schema()
        ),
        "operational_data_notice": (
            "Simulated demonstration resources; availability and operational metrics "
            "are not live hospital inventory."
            if IS_EXTERNAL_DATABASE and has_real_hospital_schema()
            else None
        ),
        "coordinate_verification_status": (
            hospital.coordinate_verification_status
            if IS_EXTERNAL_DATABASE and has_real_hospital_schema()
            else None
        ),
        "departments": [
            department.department_name
            for department in hospital.departments
        ],
    }


def _authenticated_hospital(session_db):
    hospital_id = session.get("hospital_id")
    if not hospital_id:
        return None
    hospital = session_db.query(Hospital).filter(
        Hospital.hospital_id == hospital_id
    ).first()
    if hospital is None:
        session.pop("hospital_id", None)
    return hospital


@app.route("/hospital/dashboard")
def hospital_dashboard():
    session_db = SessionLocal()
    try:
        hospital = _authenticated_hospital(session_db)
        if hospital is None:
            return redirect(url_for("hospital_login"))

        patient_count = session_db.query(Patient).filter(
            Patient.allocated_hospital_id == hospital.hospital_id
        ).count()
        return render_template(
            "hospital_dashboard.html",
            hospital=_hospital_data(session_db, hospital),
            patient_count=patient_count,
            active_page="overview",
            success=request.args.get("success"),
            error=request.args.get("error"),
        )
    finally:
        session_db.close()


@app.route("/hospital/patients")
def hospital_patients():
    session_db = SessionLocal()
    try:
        hospital = _authenticated_hospital(session_db)
        if hospital is None:
            return redirect(url_for("hospital_login"))

        hospital_id = hospital.hospital_id
        allocated = session_db.query(Patient).filter(
            Patient.allocated_hospital_id == hospital_id,
            Patient.status == "ALLOCATED",
        ).all()
        schedule_now = datetime.utcnow()
        queue = [
            {
                "patient": patient,
                "waiting_minutes": waiting_minutes(patient, schedule_now),
            }
            for patient in schedule_patients(
                allocated,
                hospital_id=hospital_id,
                now=schedule_now,
            )
        ]
        admitted = session_db.query(Patient).filter(
            Patient.allocated_hospital_id == hospital_id,
            Patient.status == "ADMITTED",
        ).order_by(Patient.admitted_at.desc(), Patient.patient_id.desc()).all()
        return render_template(
            "hospital_patients.html",
            hospital=_hospital_data(session_db, hospital),
            admission_queue=queue,
            admitted_patients=admitted,
            active_page="patients",
            success=request.args.get("success"),
            error=request.args.get("error"),
        )
    finally:
        session_db.close()


@app.route("/hospital/resources")
def hospital_resources():
    session_db = SessionLocal()
    try:
        hospital = _authenticated_hospital(session_db)
        if hospital is None:
            return redirect(url_for("hospital_login"))
        return render_template(
            "hospital_resources.html",
            hospital=_hospital_data(session_db, hospital),
            active_page="resources",
            success=request.args.get("success"),
            error=request.args.get("error"),
        )
    finally:
        session_db.close()


@app.route("/hospital/departments")
def hospital_departments():
    session_db = SessionLocal()
    try:
        hospital = _authenticated_hospital(session_db)
        if hospital is None:
            return redirect(url_for("hospital_login"))
        department_details = []
        for department in hospital.departments:
            doctor_count = sum(
                doctor.doctor_count
                for doctor in hospital.doctors
                if doctor.specialization == department.department_name
            )
            department_details.append({
                "name": department.department_name,
                "doctor_count": doctor_count,
            })
        return render_template(
            "hospital_departments.html",
            hospital=_hospital_data(session_db, hospital),
            departments=department_details,
            active_page="departments",
        )
    finally:
        session_db.close()


def _format_admission_duration(patient):
    if patient.admitted_at is None or patient.discharged_at is None:
        return "Not available"
    seconds = max(0, (patient.discharged_at - patient.admitted_at).total_seconds())
    minutes = int(round(seconds / 60))
    if minutes < 60:
        return f"{minutes} minutes"
    hours, remaining_minutes = divmod(minutes, 60)
    if hours < 24:
        return f"{hours}h {remaining_minutes}m"
    days, remaining_hours = divmod(hours, 24)
    return f"{days}d {remaining_hours}h"


@app.route("/hospital/history")
def hospital_history():
    session_db = SessionLocal()
    try:
        hospital = _authenticated_hospital(session_db)
        if hospital is None:
            return redirect(url_for("hospital_login"))
        patients = session_db.query(Patient).filter(
            Patient.allocated_hospital_id == hospital.hospital_id,
            Patient.status == "DISCHARGED",
        ).order_by(Patient.discharged_at.desc(), Patient.patient_id.desc()).all()
        history_rows = [
            {"patient": patient, "duration": _format_admission_duration(patient)}
            for patient in patients
        ]
        return render_template(
            "hospital_history.html",
            hospital=_hospital_data(session_db, hospital),
            patients=patients,
            history_rows=history_rows,
            active_page="history",
        )
    finally:
        session_db.close()


@app.route("/hospital/history/<int:patient_id>")
def hospital_history_detail(patient_id):
    session_db = SessionLocal()
    try:
        hospital = _authenticated_hospital(session_db)
        if hospital is None:
            return redirect(url_for("hospital_login"))
        patient = session_db.query(Patient).filter(
            Patient.patient_id == patient_id,
            Patient.allocated_hospital_id == hospital.hospital_id,
            Patient.status == "DISCHARGED",
        ).first()
        if patient is None:
            return "History record not found.", 404
        return render_template(
            "hospital_history_detail.html",
            hospital=_hospital_data(session_db, hospital),
            patient=patient,
            duration=_format_admission_duration(patient),
            active_page="history",
        )
    finally:
        session_db.close()

@app.route("/hospital/resources/update", methods=["POST"])
def update_hospital_resources():

    hospital_id = session.get("hospital_id")

    if not hospital_id:
        return redirect(url_for("hospital_login"))

    session_db = SessionLocal()

    try:

        hospital = session_db.query(Hospital).filter(
            Hospital.hospital_id == hospital_id
        ).first()

        if hospital is None:
            session.pop("hospital_id", None)
            return redirect(url_for("hospital_login"))

        resources = hospital.resources

        # Read submitted values
        general_beds = int(request.form["available_general_beds"])
        icu_beds = int(request.form["available_icu_beds"])
        emergency_beds = int(request.form["available_emergency_beds"])

        ventilators = int(request.form["ventilators_available"])
        oxygen = int(request.form["oxygen_units"])
        operation_theatres = int(request.form["operation_theatres"])

        # Basic validation
        if (
            general_beds < 0
            or icu_beds < 0
            or emergency_beds < 0
            or ventilators < 0
            or oxygen < 0
            or operation_theatres < 0
        ):
            raise ValueError("Resource values cannot be negative.")

        if (
            general_beds > resources.total_general_beds
            or icu_beds > resources.total_icu_beds
            or emergency_beds > resources.total_emergency_beds
        ):
            raise ValueError(
                "Available beds cannot exceed their configured category capacity."
            )

        if (
            ventilators > resources.total_ventilators
            or oxygen > resources.total_oxygen_units
        ):
            raise ValueError(
                "Available equipment cannot exceed its configured capacity."
            )

        # Update database
        resources.available_general_beds = general_beds
        resources.available_icu_beds = icu_beds
        resources.available_emergency_beds = emergency_beds

        resources.ventilators_available = ventilators
        resources.oxygen_units = oxygen
        resources.operation_theatres = operation_theatres

        session_db.commit()

        return redirect(
            url_for(
                "hospital_resources",
                success="Hospital resources updated successfully."
            )
        )

    except (ValueError, KeyError):

        session_db.rollback()

        return redirect(
            url_for(
                "hospital_resources",
                error="Invalid resource values. Please check your inputs."
            )
        )

    finally:
        session_db.close()


@app.route("/hospital/patients/<int:patient_id>/<action>", methods=["POST"])
def update_patient_lifecycle(patient_id, action):
    hospital_id = session.get("hospital_id")

    if not hospital_id:
        return redirect(url_for("hospital_login"))

    success, error = transition_patient_lifecycle(
        hospital_id,
        patient_id,
        action,
    )

    if success:
        return redirect(
            url_for(
                "hospital_patients",
                success="Patient lifecycle updated successfully.",
            )
        )

    return redirect(url_for("hospital_patients", error=error))


@app.route("/hospital/patients/<int:patient_id>/record", methods=["POST"])
def update_patient_clinical_record(patient_id):
    """Save optional hospital-entered notes for an admitted patient only."""
    session_db = SessionLocal()
    try:
        hospital = _authenticated_hospital(session_db)
        if hospital is None:
            return redirect(url_for("hospital_login"))
        patient = session_db.query(Patient).filter(
            Patient.patient_id == patient_id,
            Patient.allocated_hospital_id == hospital.hospital_id,
            Patient.status == "ADMITTED",
        ).first()
        if patient is None:
            return redirect(url_for(
                "hospital_patients",
                error="Only currently admitted patients can have their record updated.",
            ))

        clinical_tests = (request.form.get("clinical_tests") or "").strip()
        clinical_notes = (request.form.get("clinical_notes") or "").strip()
        if len(clinical_tests) > 5000 or len(clinical_notes) > 5000:
            return redirect(url_for(
                "hospital_patients",
                error="Clinical record fields must be 5,000 characters or fewer.",
            ))
        patient.clinical_tests = clinical_tests or None
        patient.clinical_notes = clinical_notes or None
        session_db.commit()
        return redirect(url_for(
            "hospital_patients",
            success="Clinical record updated successfully.",
        ))
    finally:
        session_db.close()


@app.route("/hospital/logout")
def hospital_logout():

    session.pop("hospital_id", None)

    return redirect(url_for("hospital_login"))


@app.route("/analytics")
@app.route("/hospital/analytics")
def analytics():
    """Render synthetic demand analytics for the authenticated hospital only."""
    hospital_id = session.get("hospital_id")
    if not hospital_id:
        return redirect(url_for("hospital_login"))

    session_db = SessionLocal()
    try:
        hospital = session_db.get(Hospital, hospital_id)
        if hospital is None or hospital.resources is None:
            session.pop("hospital_id", None)
            return redirect(url_for("hospital_login"))

        history_path = PROJECT_ROOT / "data" / "demand_history.csv"
        history = pd.read_csv(history_path, parse_dates=["date"])
        forecast = forecast_next_7_days(history_path)

        # Forecasting is trained across all hospitals, but an authenticated
        # hospital administrator may only see this hospital's rows.
        historical_hospital = history[history["hospital_id"] == hospital_id]
        hospital_forecast = forecast[forecast["hospital_id"] == hospital_id]
        if historical_hospital.empty or hospital_forecast.empty:
            return render_template(
                "analytics.html",
                error="No demand forecast is available for this hospital.",
                hospital_name=hospital.hospital_name,
                hospital=_hospital_data(session_db, hospital),
                active_page="analytics",
            ), 404

        daily_history = historical_hospital.groupby("date", as_index=False)[[
            "patient_demand", "bed_demand",
            "general_bed_demand", "icu_bed_demand", "emergency_bed_demand",
        ]].sum()
        daily_forecast = hospital_forecast.groupby("date", as_index=False)[[
            "patient_demand", "bed_demand",
        ]].sum()
        projected_bed_demand = float(hospital_forecast["bed_demand"].mean())
        projected_patient_demand = float(hospital_forecast["patient_demand"].mean())
        projected_general = float(hospital_forecast["general_bed_demand"].mean())
        projected_icu = float(hospital_forecast["icu_bed_demand"].mean())
        projected_emergency = float(hospital_forecast["emergency_bed_demand"].mean())
        resources = hospital.resources
        capacity_gap = projected_gap(projected_bed_demand, hospital.total_beds)
        icu_gap = projected_gap(projected_icu, resources.total_icu_beds)
        emergency_gap = projected_gap(projected_emergency, resources.total_emergency_beds)
        if capacity_gap > 0:
            suggestion = planning_suggestion(projected_bed_demand, hospital.total_beds)
        elif icu_gap > 0:
            suggestion = "Predicted ICU demand is high relative to configured ICU capacity. Consider preparing additional ICU capacity."
        elif emergency_gap > 0:
            suggestion = "Emergency demand is projected to be high. Consider preparing additional emergency-bed capacity."
        else:
            suggestion = planning_suggestion(
                projected_bed_demand,
                hospital.total_beds,
                historical_hospital["bed_demand"].tail(7).mean(),
            )

        metrics = {
            "historical_observations": int(len(historical_hospital)),
            "average_daily_patient_demand": round(float(daily_history["patient_demand"].mean()), 2),
            "average_daily_bed_demand": round(float(daily_history["bed_demand"].mean()), 2),
            "average_predicted_patient_demand": round(float(daily_forecast["patient_demand"].mean()), 2),
            "average_predicted_bed_demand": round(float(daily_forecast["bed_demand"].mean()), 2),
        }

        # The capacity comparison is a seven-day time series for this hospital,
        # rather than a cross-hospital pressure chart.
        pressure_dates = [str(value) for value in daily_forecast["date"]]
        pressure_demand = [round(float(value), 2) for value in daily_forecast["bed_demand"]]

        chart_data = {
            "history_dates": [item.date().isoformat() for item in daily_history["date"]],
            "history_patient": [round(float(value), 2) for value in daily_history["patient_demand"]],
            "forecast_dates": [str(value) for value in daily_forecast["date"]],
            "forecast_patient": [round(float(value), 2) for value in daily_forecast["patient_demand"]],
            "history_bed": [round(float(value), 2) for value in daily_history["bed_demand"]],
            "forecast_bed": [round(float(value), 2) for value in daily_forecast["bed_demand"]],
            "category_names": ["General", "ICU", "Emergency"],
            "category_values": [
                round(float(historical_hospital["general_bed_demand"].mean()), 2),
                round(float(historical_hospital["icu_bed_demand"].mean()), 2),
                round(float(historical_hospital["emergency_bed_demand"].mean()), 2),
            ],
            "pressure_names": pressure_dates,
            "pressure_demand": pressure_demand,
            "pressure_capacity": [round(float(hospital.total_beds), 2)] * len(pressure_dates),
        }
        hospital_view = {
            "name": hospital.hospital_name,
            "available_general": resources.available_general_beds,
            "total_general": resources.total_general_beds,
            "available_icu": resources.available_icu_beds,
            "total_icu": resources.total_icu_beds,
            "available_emergency": resources.available_emergency_beds,
            "total_emergency": resources.total_emergency_beds,
            "predicted_patient_demand": round(projected_patient_demand, 2),
            "predicted_bed_demand": round(projected_bed_demand, 2),
            "projected_bed_gap": round(capacity_gap, 2),
            "projected_icu_demand": round(projected_icu, 2),
            "projected_icu_gap": round(icu_gap, 2),
            "projected_emergency_demand": round(projected_emergency, 2),
            "projected_emergency_gap": round(emergency_gap, 2),
            "suggestion": suggestion,
        }
        return render_template(
            "analytics.html",
            metrics=metrics,
            chart_data=chart_data,
            hospital_view=hospital_view,
            hospital=_hospital_data(session_db, hospital),
            active_page="analytics",
        )
    finally:
        session_db.close()


def _research_scenario_key():
    scenario = request.args.get("scenario", "normal")
    return scenario if scenario in {"normal", "surge", "icu_reduction", "uneven"} else "normal"


@app.route("/research")
def research():
    """Render the public, read-only allocation research presentation."""
    return render_template(
        "research.html",
        lab=load_research_lab(),
        selected_scenario=_research_scenario_key(),
    )


@app.route("/hospital/research")
def hospital_research():
    """Preserve the old URL while moving the lab to its public destination."""
    return redirect(url_for("research", scenario=_research_scenario_key()))

@app.route("/input")
@patient_login_required
def patient_input():
    symptom_groups = get_symptom_groups()
    session_db = SessionLocal()
    try:
        account = session_db.get(PatientAccount, session["patient_account_id"])
        template_values = {
            "symptom_groups": symptom_groups,
            "common_symptoms": common_symptoms_for_ui(),
            "patient_account": account,
            "name": account.full_name if account else "",
            "address": account.address if account else "",
            "v3_enabled": V3_INTAKE_ENABLED,
        }
        if V3_INTAKE_ENABLED:
            v3_symptom_groups = get_v3_symptom_groups()
            template_values.update({
                "v3_symptom_groups": v3_symptom_groups,
                "v3_common_presentations": get_v3_common_presentations(),
                "v3_presentation_count": sum(
                    len(group_symptoms) for _, group_symptoms in v3_symptom_groups
                ),
                "selected_presentation_ids": [],
            })
        return render_template(
            "index.html",
            **template_values,
        )
    finally:
        session_db.close()


def render_intake_error(
    message,
    *,
    name="",
    address="",
    age="",
    selected_symptoms=None,
    selected_presentation_ids=None,
    other_symptom="",
    status_code=400,
):
    """Render the intake form with submitted values after validation failure."""
    if selected_symptoms is None:
        selected_symptoms = canonicalize_symptoms(request.form.getlist("symptoms"))
    if not other_symptom:
        other_symptom = (request.form.get("other_symptom") or "").strip()
    session_db = SessionLocal()
    try:
        account = session_db.get(PatientAccount, session["patient_account_id"])
        template_values = {
            "symptom_groups": get_symptom_groups(),
            "common_symptoms": common_symptoms_for_ui(),
            "patient_account": account,
            "name": name,
            "address": address,
            "age": age,
            "selected_symptoms": selected_symptoms or [],
            "selected_presentation_ids": selected_presentation_ids or [],
            "other_symptom": other_symptom,
            "location_error": message,
            "v3_enabled": V3_INTAKE_ENABLED,
        }
        if V3_INTAKE_ENABLED:
            v3_symptom_groups = get_v3_symptom_groups()
            template_values.update({
                "v3_symptom_groups": v3_symptom_groups,
                "v3_common_presentations": get_v3_common_presentations(),
                "v3_presentation_count": sum(
                    len(group_symptoms) for _, group_symptoms in v3_symptom_groups
                ),
            })
        return render_template(
            "index.html",
            **template_values,
        ), status_code
    finally:
        session_db.close()


@app.route("/patient/logout")
def patient_logout():
    session.pop("patient_account_id", None)
    return redirect(url_for("login"))


@app.route("/patient/history")
@patient_login_required
def patient_history():
    session_db = SessionLocal()
    try:
        account = session_db.get(PatientAccount, session["patient_account_id"])
        patients = session_db.query(Patient).filter(
            Patient.patient_account_id == session["patient_account_id"]
        ).order_by(Patient.patient_id.desc()).all()
        return render_template(
            "patient_history.html",
            patients=patients,
            patient_account=account,
        )
    finally:
        session_db.close()


@app.route("/patient/result/<int:patient_id>")
@patient_login_required
def patient_result(patient_id):
    session_db = SessionLocal()
    try:
        patient = session_db.query(Patient).filter(
            Patient.patient_id == patient_id,
            Patient.patient_account_id == session["patient_account_id"],
        ).first()
        if patient is None:
            return "Patient result not found.", 404

        hospital_name = "No Hospital Available (no beds/equipment match)"
        hospital_details = None
        if patient.hospital is not None:
            hospital_name = patient.hospital.hospital_name
            resources = patient.hospital.resources
            state = get_derived_hospital_state(session_db, patient.hospital)
            hospital_details = {
                "available_general_beds": resources.available_general_beds,
                "available_icu_beds": resources.available_icu_beds,
                "available_emergency_beds": resources.available_emergency_beds,
                "hospital_load": state["hospital_load"],
                "avg_waiting_time_minutes": state["avg_waiting_time_minutes"],
                "departments_available": ", ".join(
                    department.department_name
                    for department in patient.hospital.departments
                ),
                "ventilators_available": resources.ventilators_available,
                "oxygen_units": resources.oxygen_units,
                "patient_queue_length": state["patient_queue_length"],
                "operational_data_is_simulated": (
                    IS_EXTERNAL_DATABASE and has_real_hospital_schema()
                ),
                "coordinate_verification_status": (
                    patient.hospital.coordinate_verification_status
                    if IS_EXTERNAL_DATABASE and has_real_hospital_schema()
                    else None
                ),
            }

        directions_url = None
        if patient.hospital is not None:
            try:
                directions_url = build_directions_url(
                    patient.hospital.latitude,
                    patient.hospital.longitude,
                )
            except ValueError:
                # A malformed/missing hospital coordinate should not make an
                # otherwise valid patient result unusable.
                directions_url = None

        return render_template(
            "result.html",
            hospital=hospital_name,
            patient_id=patient.patient_id,
            los=round(patient.predicted_los, 2),
            priority=patient.priority,
            department=patient.department,
            severity=patient.severity_score,
            care_level=patient.care_level,
            symptoms=[symptom.strip() for symptom in patient.symptoms.split(",")],
            ventilator=patient.requires_ventilator,
            oxygen=patient.requires_oxygen,
            hospital_details=hospital_details,
            distance_km=None,
            location_provided=False,
            directions_url=directions_url,
            reservation_success=True,
            allocation_explanation=None,
            patient_account=patient.patient_account,
        )
    finally:
        session_db.close()

@app.route("/predict", methods=["POST"])
@patient_login_required
def predict():
    full_name = (
        request.form.get("full_name")
        or request.form.get("name")
        or ""
    ).strip()
    address = (request.form.get("address") or "").strip()
    submitted_age = request.form.get("age", "")

    if not full_name:
        return render_intake_error(
            "Full name is required.",
            name=full_name,
            address=address,
            age=submitted_age,
        )
    if len(full_name) > 200:
        return render_intake_error(
            "Full name must be 200 characters or fewer.",
            name=full_name,
            address=address,
            age=submitted_age,
        )
    if not address:
        return render_intake_error(
            "Address is required.",
            name=full_name,
            address=address,
            age=submitted_age,
        )
    if len(address) > 500:
        return render_intake_error(
            "Address must be 500 characters or fewer.",
            name=full_name,
            address=address,
            age=submitted_age,
        )

    try:
        age = int(submitted_age)
    except (TypeError, ValueError):
        return render_intake_error(
            "Please enter an age between 1 and 120.",
            name=full_name,
            address=address,
            age=submitted_age,
        )
    if not 1 <= age <= 120:
        return render_intake_error(
            "Please enter an age between 1 and 120.",
            name=full_name,
            address=address,
            age=submitted_age,
        )

    try:
        patient_latitude, patient_longitude = parse_patient_coordinates(request.form)
    except ValueError as error:
        return render_intake_error(
            str(error),
            name=full_name,
            address=address,
            age=age,
        )

    other_symptom = " ".join((request.form.get("other_symptom") or "").split())
    if len(other_symptom) > 500:
        return render_intake_error(
            "Other symptom details must be 500 characters or fewer.",
            name=full_name,
            address=address,
            age=age,
            other_symptom=other_symptom,
        )

    guarded_v3 = False
    v3_catalogue = None
    v3_presentations = ()
    v3_snapshot_payload = None

    if V3_INTAKE_ENABLED:
        submitted_presentation_ids = request.form.getlist("presentation_ids")
        try:
            v3_catalogue, v3_presentations = _v3_catalogue_selection(
                submitted_presentation_ids
            )
        except (TypeError, ValueError) as error:
            return render_intake_error(
                str(error),
                name=full_name,
                address=address,
                age=age,
                selected_presentation_ids=submitted_presentation_ids,
            )

        legacy_presentations, nonlegacy_presentations = _legacy_compatible_v3_selection(
            v3_catalogue,
            v3_presentations,
        )
        question_registry = get_question_registry()
        context_tokens = _v3_context_dependencies(v3_presentations)
        context_unconfigured = bool(context_tokens) and any(
            question_registry.evaluate_applicability(token).status != "APPLICABLE"
            for token in context_tokens
        )
        try:
            context_answers = _submitted_context_answers()
        except ValueError as error:
            return render_intake_error(
                str(error),
                name=full_name,
                address=address,
                age=age,
                selected_presentation_ids=submitted_presentation_ids,
            )

        # Non-legacy, mixed, and context-dependent selections are recorded as
        # unevaluated review work. They never enter legacy triage, LOS, routing,
        # allocation, or resource reservation.
        if nonlegacy_presentations or context_unconfigured:
            review_status = _pending_review_status(
                nonlegacy_presentations=nonlegacy_presentations,
                context_unconfigured=context_unconfigured,
            )
            if context_unconfigured:
                pending_routing_status = "CONTEXT_UNCONFIGURED"
            elif legacy_presentations and nonlegacy_presentations:
                pending_routing_status = "MIXED_SELECTION_PENDING_REVIEW"
            else:
                pending_routing_status = "NOT_EVALUATED_PENDING_REVIEW"

            try:
                review_submission_id = _create_pending_clinical_intake(
                    catalogue=v3_catalogue,
                    presentations=v3_presentations,
                    context_answers=context_answers,
                    full_name=full_name,
                    address=address,
                    age=age,
                    patient_account_id=session.get("patient_account_id"),
                    review_lifecycle_status=review_status,
                    routing_status=pending_routing_status,
                )
            except SnapshotValidationError as error:
                return render_intake_error(
                    f"The pending clinical-review metadata could not be validated: {error}",
                    name=full_name,
                    address=address,
                    age=age,
                    selected_presentation_ids=submitted_presentation_ids,
                )
            except RuntimeError as error:
                return render_intake_error(
                    str(error),
                    name=full_name,
                    address=address,
                    age=age,
                    selected_presentation_ids=submitted_presentation_ids,
                    status_code=503,
                )
            except Exception:
                return render_intake_error(
                    "The pending clinical-review submission could not be saved. No allocation was performed.",
                    name=full_name,
                    address=address,
                    age=age,
                    selected_presentation_ids=submitted_presentation_ids,
                    status_code=503,
                )

            return render_template(
                "result.html",
                pending_review=True,
                pending_review_status=review_status,
                review_submission_id=review_submission_id,
                symptoms=[item.display_name for item in v3_presentations],
                patient_account={"full_name": full_name, "address": address},
            )

        symptoms = [canonical for _, canonical in legacy_presentations]
        # The v1 triage rules are disabled, so this is a legacy compatibility
        # path rather than a fabricated approved TriageEvaluation. The Stage 6
        # orchestration boundary is reserved for a future genuinely approved
        # evaluation and is intentionally not invoked here.
        guarded_v3 = True
    else:
        # Only canonical catalogue symptoms enter triage and allocation. The
        # optional free-text note is deliberately kept outside the clinical input
        # contract so it cannot change severity, department, equipment, or score.
        symptoms = canonicalize_symptoms(request.form.getlist("symptoms"))
    # Keep identity/profile data on PatientAccount rather than duplicating it
    # into every clinical Patient record. The guarded path performs this only
    # after its catalogue/context/LOS safety checks have passed.
    patient_account = None
    if not guarded_v3:
        profile_session = SessionLocal()
        try:
            patient_account = profile_session.get(
                PatientAccount,
                session["patient_account_id"],
            )
            if patient_account is None:
                session.pop("patient_account_id", None)
                return redirect(url_for("login"))
            patient_account.full_name = full_name
            patient_account.address = address
            profile_session.commit()
        finally:
            profile_session.close()

        # SQLAlchemy expires ORM attributes on commit; pass a small detached view
        # to the template rather than a closed-session entity.
        patient_account = {
            "full_name": full_name,
            "address": address,
        }

    emergency = get_emergency(symptoms)
    severity = calculate_severity(symptoms, age, emergency)
    priority = get_priority(severity)
    department = get_department(symptoms)
    care_level = get_care_level(severity, emergency)

    ventilator = requires_ventilator(symptoms, severity)
    oxygen = requires_oxygen(symptoms)

    if guarded_v3:
        los_compatibility = _guarded_los_compatibility(department)
        if los_compatibility.status != LOS_SUPPORTED:
            return render_intake_error(
                "Automated allocation is unavailable for the selected presentation because the existing LOS model has no verified compatible department representation.",
                name=full_name,
                address=address,
                age=age,
                selected_presentation_ids=[item.presentation_id for item in v3_presentations],
                other_symptom=other_symptom,
            )
        if not has_patient_clinical_snapshot_schema():
            return render_intake_error(
                "The guarded intake workflow is unavailable because its clinical snapshot migration has not been applied to this database.",
                name=full_name,
                address=address,
                age=age,
                selected_presentation_ids=[item.presentation_id for item in v3_presentations],
                other_symptom=other_symptom,
            )
        try:
            v3_snapshot_payload = _v3_snapshot_payload(
                v3_catalogue,
                v3_presentations,
                {},
                "LEGACY_COMPATIBILITY",
            )
        except SnapshotValidationError as error:
            return render_intake_error(
                f"The clinical intake metadata could not be validated: {error}",
                name=full_name,
                address=address,
                age=age,
                selected_presentation_ids=[item.presentation_id for item in v3_presentations],
                other_symptom=other_symptom,
            )

        profile_session = SessionLocal()
        try:
            patient_account = profile_session.get(
                PatientAccount,
                session["patient_account_id"],
            )
            if patient_account is None:
                session.pop("patient_account_id", None)
                return redirect(url_for("login"))
            patient_account.full_name = full_name
            patient_account.address = address
            profile_session.commit()
        finally:
            profile_session.close()
        patient_account = {
            "full_name": full_name,
            "address": address,
        }

    # Prepare for model
    input_data = pd.DataFrame([{
        "age": age,
        "num_symptoms": len(symptoms),
        "emergency_flag": emergency,
        "severity_score": severity,
        "priority_level": priority,
        "required_department": department,
        "required_care_level": care_level,
        "requires_ventilator": ventilator,
        "requires_oxygen": oxygen
    }])

    input_data = pd.get_dummies(input_data)

    input_data = input_data.reindex(columns=model.feature_names_in_, fill_value=0)

    predicted_los = model.predict(input_data)[0]

    # Create full patient row for allocation
    patient = input_data.iloc[0].copy()
    patient["required_department"] = department
    patient["required_care_level"] = care_level
    patient["requires_ventilator"] = ventilator
    patient["requires_oxygen"] = oxygen

    # Get current hospital data from the database
    hospitals = get_hospitals_dataframe()

    # Evaluate and allocate patient.  The evaluation snapshot is retained so
    # explainability reflects the exact pre-reservation values used for rank.
    allocation_evaluation = evaluate_hospitals(
        patient,
        hospitals,
        patient_latitude=patient_latitude,
        patient_longitude=patient_longitude,
    )
    hospital = allocation_evaluation["selected_hospital_name"]

    # -----------------------------------------
    # Reserve resources after successful allocation
    # -----------------------------------------

    reservation_success = False
    patient_id = None

    if hospital != "No Hospital Available (no beds/equipment match)":

        matched = hospitals[
            hospitals["hospital_name"] == hospital
        ]

        if not matched.empty:

            selected_hospital_id = allocation_evaluation[
                "selected_hospital_id"
            ]

            patient_id = allocate_patient_atomically(
                hospital_id=selected_hospital_id,
                age=age,
                symptoms=symptoms,
                severity_score=severity,
                priority=priority,
                department=department,
                care_level=care_level,
                predicted_los=predicted_los,
                requires_ventilator=ventilator,
                requires_oxygen=oxygen,
                patient_account_id=session.get("patient_account_id"),
                clinical_snapshot_payload=(
                    v3_snapshot_payload if guarded_v3 else None
                ),
            )
            reservation_success = patient_id is not None

    # -----------------------------------------
    # Get UPDATED hospital information
    # -----------------------------------------

    hospitals = get_hospitals_dataframe()

    matched_hospital = hospitals[
        hospitals["hospital_name"] == hospital
    ]

    hospital_details = None
    # Preserve the distance calculated during the pre-reservation evaluation.
    distance_km = allocation_evaluation.get("selected_distance_km")

    directions_url = None
    if reservation_success:
        try:
            directions_url = build_directions_url(
                allocation_evaluation.get("selected_hospital_latitude"),
                allocation_evaluation.get("selected_hospital_longitude"),
                origin_latitude=patient_latitude,
                origin_longitude=patient_longitude,
            )
        except ValueError:
            # Hospital coordinates are data, so a malformed value should only
            # disable navigation rather than change allocation behavior.
            directions_url = None

    if not matched_hospital.empty:

        row = matched_hospital.iloc[0]

        hospital_details = {
            "available_general_beds":
                int(row["available_general_beds"]),

            "available_icu_beds":
                int(row["available_icu_beds"]),

            "available_emergency_beds":
                int(row["available_emergency_beds"]),

            "hospital_load":
                row["hospital_load"],

            "avg_waiting_time_minutes":
                int(row["avg_waiting_time_minutes"]),

            "departments_available":
                row["departments_available"],

            "ventilators_available":
                int(row["ventilators_available"]),

            "oxygen_units":
                int(row["oxygen_units"]),

            "patient_queue_length":
                int(row["patient_queue_length"])
        }

    allocation_explanation = (
        allocation_evaluation if reservation_success else None
    )

    return render_template(
        "result.html",
        hospital=hospital,
        patient_id=patient_id,
        los=round(predicted_los, 2),
        priority=priority,
        department=department,
        severity=severity,
        care_level=care_level,
        symptoms=symptoms,
        ventilator=ventilator,
        oxygen=oxygen,
        hospital_details=hospital_details,
        distance_km=distance_km,
        location_provided=patient_latitude is not None,
        directions_url=directions_url,
        reservation_success=reservation_success,
        allocation_explanation=allocation_explanation,
        patient_account=patient_account,
        other_symptom=other_symptom,
    )

if __name__ == "__main__":
    app.run(debug=True)
