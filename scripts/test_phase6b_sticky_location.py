"""Isolated Phase 6B sticky location-panel and form-contract checks."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap


ROOT = Path(__file__).resolve().parents[1]
REAL_DEMO = ROOT / "data" / "mediconnect_real_demo.db"


def main() -> None:
    template = (ROOT / "app" / "templates" / "index.html").read_text(encoding="utf-8")
    styles = (ROOT / "app" / "static" / "styles.css").read_text(encoding="utf-8")
    app_source = (ROOT / "app" / "app.py").read_text(encoding="utf-8")

    assert 'class="intake-submit-bar"' not in template
    assert ".intake-submit-bar" not in styles
    assert "position: sticky" in styles
    assert "@media (max-width: 820px) { .location-panel { position: static; } }" in styles
    assert ".location-panel .location-map { height: 300px; }" in styles
    assert "invalidateSize" in template
    assert 'V3_INTAKE_ENABLED = _feature_flag' in app_source

    with tempfile.TemporaryDirectory() as temporary_directory:
        isolated_db = Path(temporary_directory) / "phase6b.db"
        shutil.copy2(REAL_DEMO, isolated_db)
        environment = os.environ.copy()
        environment["MEDICONNECT_DB_PATH"] = str(isolated_db)
        environment["MEDICONNECT_V3_INTAKE_ENABLED"] = "true"
        child = textwrap.dedent(
            """
            from app.app import app
            from utils.symptom_catalogue import get_catalogue

            catalogue = get_catalogue()
            assert len(catalogue.presentations) == 1154
            assert len({item.presentation_id for item in catalogue.presentations}) == 1154

            client = app.test_client()
            with client.session_transaction() as state:
                state["patient_account_id"] = 1

            response = client.get("/input")
            assert response.status_code == 200
            html = response.get_data(as_text=True)

            assert html.count('name="presentation_ids"') == 1154
            assert html.count('id="address"') == 1
            assert html.count('name="address"') == 1
            assert html.count('id="latitude"') == 1
            assert html.count('id="longitude"') == 1
            assert html.count('id="location-map"') == 1
            assert html.count('id="use-location"') == 1
            assert html.count('type="submit"') == 1
            assert html.count("Find Best Hospital") == 1
            assert 'class="intake-submit-bar"' not in html
            assert 'class="info-panel"' not in html

            panel_start = html.index('<aside class="location-panel"')
            panel_end = html.index("</aside>", panel_start)
            panel = html[panel_start:panel_end]
            for marker in (
                'id="location-heading"',
                'id="address"',
                'id="use-location"',
                'id="latitude"',
                'id="longitude"',
                'id="location-map"',
                'Find Best Hospital',
            ):
                assert marker in panel
            assert 'form="patient-intake-form"' in panel
            assert panel.count('form="patient-intake-form"') == 4
            assert 'class="location-panel"' in html
            assert 'saved for review rather than automatically routed or allocated' in html
            print("Phase 6B sticky location-panel checks passed in isolated database.")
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
