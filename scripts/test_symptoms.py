"""Focused verification for the patient symptom catalogue and intake UI."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.app import (
    app,
    calculate_severity,
    get_department,
    get_emergency,
    get_priority,
    requires_oxygen,
)
import utils.database as database
from utils.symptoms import (
    ALIASES,
    CATALOGUE,
    CANONICAL_SYMPTOM_COUNT,
    CATEGORY_SYMPTOMS,
    canonicalize_symptoms,
    search_symptoms,
)


assert 250 <= CANONICAL_SYMPTOM_COUNT <= 300
assert len(CATEGORY_SYMPTOMS) == 16
assert all(len(values) >= 8 for values in CATEGORY_SYMPTOMS.values())
assert {"chest pain", "shortness of breath", "dizziness", "blurred vision", "abdominal pain", "vomiting", "fainting", "tingling"}.issubset(
    {item.name for item in CATALOGUE}
)
assert canonicalize_symptoms(["stomach ache", "belly pain", "abdominal pain"]) == ["abdominal pain"]
assert canonicalize_symptoms(["breathlessness", "shortness of breath"]) == ["shortness of breath"]
assert canonicalize_symptoms(["throwing up"]) == ["vomiting"]
assert canonicalize_symptoms(["breathless", "pins and needles", "blurred eyesight", "ringing in ear"]) == [
    "shortness of breath", "pins and needles", "blurred vision", "ringing in ears"
]
assert canonicalize_symptoms(["not a catalogue diagnosis"]) == []
assert len(ALIASES) >= 15

# Exact canonical matches rank ahead of prefixes, substrings, and aliases.
assert search_symptoms("chest pain")[0]["name"] == "chest pain"
assert search_symptoms("FEVER")[0]["name"] == "fever"
assert search_symptoms("faint")[0]["name"] == "fainting"
assert search_symptoms("not a real symptom") == []

# Existing representative triage behavior remains intact.
assert get_emergency(["chest pain"]) == 1
assert get_emergency(["shortness of breath"]) == 1
assert get_department(["chest pain"]) == "Cardiology"
assert get_department(["shortness of breath"]) == "Pulmonology"
assert get_department(["severe headache"]) == "Neurology"
assert get_department(["abdominal pain"]) == "Gastroenterology"
assert get_department(["cough"]) == "General Medicine"
assert requires_oxygen(["shortness of breath"]) == 1
assert get_priority(calculate_severity(["fever"], 30, 0)) == "Low"

session = database.SessionLocal()
account = session.query(database.PatientAccount).first()
patient = session.query(database.Patient).filter(
    database.Patient.patient_account_id == (account.patient_account_id if account else -1)
).first()
account_id = account.patient_account_id if account else None
patient_id = patient.patient_id if patient else None
session.close()

client = app.test_client()
with client.session_transaction() as flask_session:
    flask_session["patient_account_id"] = account_id

intake = client.get("/input")
assert intake.status_code == 200
html = intake.get_data(as_text=True)
assert html.count('class="symptom-pill" data-symptom-item') == CANONICAL_SYMPTOM_COUNT
assert 'id="symptom-search"' in html
assert "Common symptoms" in html
assert "Browse symptoms by category" in html
assert "data-category" in html
assert "Browse by category" in html
assert 'role="listbox"' in html
assert 'role="combobox"' in html
assert "symptom-search-result" in html
assert "data-search-result" in html
assert "results.addEventListener(\"click\"" in html
assert "selectSymptom(option.dataset.symptomId)" in html
assert "option.dataset.searchResult" in html
assert "selected-symptom-chip" in html
assert "remove-symptom" in html
assert "Other / Can't find my symptom" in html
assert 'name="other_symptom"' in html
assert '<input id="other-symptom-toggle" type="checkbox">' in html
assert 'id="other-symptom-fields" hidden' in html
# The browser interaction contract remains explicit: one checkbox per
# canonical symptom, alias-aware filtering, removable chips, and expandable
# categories.  These assertions keep the intake behavior testable without a
# browser dependency in the project test suite.
assert 'name="symptoms"' in html
assert "checkbox.checked = true" in html
assert "checkbox.checked = false" in html
assert "scoreMatch" in html
assert "currentMatches" in html
assert "closeResults()" in html
assert 'document.addEventListener("click"' in html
assert "category.open = true" not in html
assert 'details class="symptom-category" data-category>' in html
assert html.index("Symptoms") < html.index("Location")
assert "leaflet" in html.lower()

if patient_id is not None:
    result = client.get(f"/patient/result/{patient_id}")
    assert result.status_code == 200
    result_html = result.get_data(as_text=True)
    assert "Add more details about your symptoms (Optional)" in result_html
    assert "do not rerun allocation" in result_html

print("Symptom catalogue and intake tests passed.")
