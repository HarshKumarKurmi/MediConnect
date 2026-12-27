"""Isolated Phase 6A presentation and terminology checks."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap


ROOT = Path(__file__).resolve().parents[1]
REAL_DEMO = ROOT / "data" / "mediconnect_real_demo.db"


def main() -> None:
    # Template/source checks do not import the application or open a database.
    templates = list((ROOT / "app" / "templates").glob("*.html"))
    assert all("REAL-" not in path.read_text(encoding="utf-8") for path in templates)
    assert all("Synthetic environment" not in path.read_text(encoding="utf-8") for path in templates)
    assert all("Synthetic database" not in path.read_text(encoding="utf-8") for path in templates)

    with tempfile.TemporaryDirectory() as temporary_directory:
        isolated_db = Path(temporary_directory) / "phase6a.db"
        shutil.copy2(REAL_DEMO, isolated_db)
        environment = os.environ.copy()
        environment["MEDICONNECT_DB_PATH"] = str(isolated_db)
        environment["MEDICONNECT_V3_INTAKE_ENABLED"] = "true"
        child = textwrap.dedent(
            """
            import re
            from app.app import app, get_v3_symptom_groups
            from utils.symptom_catalogue import get_catalogue

            catalogue = get_catalogue()
            assert len(catalogue.presentations) == 1154
            assert len({item.presentation_id for item in catalogue.presentations}) == 1154
            assert catalogue.legacy_presentation_for("chest pain").presentation_id

            client = app.test_client()
            with client.session_transaction() as state:
                state["patient_account_id"] = 1

            intake = client.get("/input")
            assert intake.status_code == 200
            html = intake.get_data(as_text=True)
            assert html.count('name="presentation_ids"') == 1154
            assert 'class="symptom-browser-disclosure"' in html
            disclosure = re.search(r'<details class="symptom-browser-disclosure"([^>]*)>', html)
            assert disclosure and "open" not in disclosure.group(1)
            assert html.count('<details class="symptom-category" data-category>') == len(get_v3_symptom_groups())
            assert 'Browse all symptoms by category' in html
            assert '1154 presentations' in html
            assert 'id="symptom-search"' in html and 'catalogue = items.map' in html
            assert 'id="location-heading">Patient Location' in html
            assert html.count('name="address"') == 1
            assert 'id="location-map"' in html and 'id="use-location"' in html
            assert html.count('type="submit"') == 1
            assert html.count('Find Best Hospital') == 1
            assert 'class="location-panel"' in html
            assert 'class="intake-submit-bar"' not in html
            assert 'saved for review rather than automatically routed or allocated' in html
            assert 'Predict LOS' not in html

            hospital_map = client.get('/hospital-map')
            assert hospital_map.status_code == 200
            map_html = hospital_map.get_data(as_text=True)
            assert 'Bengaluru Hospital Locations' in map_html
            assert 'Hospital 01' in map_html and 'Hospital 11' in map_html
            assert 'REAL-01' not in map_html and 'REAL-11' not in map_html
            assert 'real-demo' not in map_html.lower()
            assert 'Synthetic environment' not in map_html
            assert 'live beds, availability, queues, staffing, oxygen, ventilators' in map_html
            print('Phase 6A presentation checks passed in isolated database.')
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", child],
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise AssertionError(result.stdout + "\n" + result.stderr)
        print(result.stdout.strip())


if __name__ == "__main__":
    main()
