"""DOM/JS contract regression for the search-result selection path.

The project has no browser automation dependency, so this test verifies the
rendered contract and executes the same canonical POST contract in an isolated
temporary database. A browser-level pointer click remains a manual check.
"""

from pathlib import Path
import sys
import tempfile
from html.parser import HTMLParser

from sqlalchemy import create_engine

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import utils.database as database
from app.app import app
from utils.symptoms import canonicalize_symptoms, search_symptoms


class SymptomDomParser(HTMLParser):
    """Capture the rendered catalogue IDs used by the autocomplete script."""

    def __init__(self):
        super().__init__()
        self.item_ids = []
        self.checkbox_ids = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if "data-symptom-item" in attributes:
            self.item_ids.append(attributes.get("data-symptom-id"))
        if "data-symptom-checkbox" in attributes:
            self.checkbox_ids.append(attributes.get("data-symptom-id"))


def add_test_hospital(session):
    hospital = database.Hospital(
        hospital_id=1,
        hospital_name="Autocomplete Test Hospital",
        latitude=12.97,
        longitude=77.59,
        total_beds=30,
    )
    hospital.resources = database.HospitalResource(
        available_general_beds=10,
        available_icu_beds=10,
        available_emergency_beds=10,
        total_general_beds=10,
        total_icu_beds=10,
        total_emergency_beds=10,
        ventilators_available=5,
        oxygen_units=5,
        total_ventilators=5,
        total_oxygen_units=5,
        operation_theatres=1,
    )
    for name in ("General Medicine", "Cardiology", "Emergency"):
        hospital.departments.append(database.HospitalDepartment(department_name=name))
    session.add(hospital)


with tempfile.TemporaryDirectory() as temporary_directory:
    engine = create_engine(
        f"sqlite:///{Path(temporary_directory) / 'autocomplete.db'}",
        connect_args={"check_same_thread": False},
    )
    original_engine = database.engine
    original_bind = database.SessionLocal.kw["bind"]
    database.engine = engine
    database.SessionLocal.configure(bind=engine)
    database.Base.metadata.create_all(bind=engine)
    try:
        session = database.SessionLocal()
        add_test_hospital(session)
        session.commit()
        session.close()

        client = app.test_client()
        assert client.post(
            "/register",
            data={
                "name": "Autocomplete Patient",
                "address": "Test Address",
                "email": "autocomplete@example.com",
                "password": "secret",
                "confirm_password": "secret",
            },
        ).status_code == 302
        html = client.get("/input").get_data(as_text=True)

        # The autocomplete catalogue reads item.dataset.symptomId from the
        # rendered labels. Keep this aligned with the canonical checkbox IDs.
        dom = SymptomDomParser()
        dom.feed(html)
        assert len(dom.item_ids) == len(dom.checkbox_ids) > 0
        assert all(dom.item_ids)
        assert dom.item_ids == dom.checkbox_ids

        # Exact "fa" result ordering and canonical identity.
        assert search_symptoms("fa")[0]["name"] == "fainting"
        assert 'data-symptom-id="fainting"' in html
        assert 'name="symptoms"' in html
        assert 'option.dataset.searchResult = "true"' in html
        assert 'option.dataset.symptomName = item.name' in html
        assert 'option.addEventListener("click"' in html
        assert 'selectSymptom(option.dataset.symptomId)' in html
        assert 'event.stopPropagation()' in html
        assert 'checkbox.dispatchEvent(new Event("change"' in html
        assert 'search.value = ""' in html
        assert 'closeResults()' in html
        assert 'if (!checkbox.checked)' in html
        assert 'checkbox.checked = false; renderSelected()' in html

        # Common search cases and alias resolution remain canonical.
        assert search_symptoms("chest pain")[0]["name"] == "chest pain"
        assert search_symptoms("fever")[0]["name"] == "fever"
        assert search_symptoms("faint")[0]["name"] == "fainting"
        assert canonicalize_symptoms(["fainting", "fainting"]) == ["fainting"]

        # The actual existing form contract accepts the canonical value once.
        response = client.post(
            "/predict",
            data={
                "name": "Autocomplete Patient",
                "address": "Test Address",
                "age": "30",
                "symptoms": ["fainting", "fainting"],
            },
        )
        assert response.status_code == 200
        session = database.SessionLocal()
        patients = session.query(database.Patient).all()
        assert len(patients) == 1
        assert patients[0].symptoms == "fainting"
        session.close()
    finally:
        database.engine = original_engine
        database.SessionLocal.configure(bind=original_bind)
        engine.dispose()

print("Symptom autocomplete DOM/form contract tests passed (browser click requires manual verification).")
