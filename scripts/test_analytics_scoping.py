"""Verify hospital analytics are scoped to the authenticated hospital."""

from hashlib import sha256
from pathlib import Path
import sys

import pandas as pd
from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.app import app
import utils.database as database


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


before_db = digest(PROJECT_ROOT / "data" / "mediconnect.db")
history = pd.read_csv(PROJECT_ROOT / "data" / "demand_history.csv", parse_dates=["date"])
session = database.SessionLocal()
before = {
    "hospitals": session.execute(text("SELECT COUNT(*) FROM hospitals")).scalar_one(),
    "patients": session.query(database.Patient).count(),
    "accounts": session.query(database.PatientAccount).count(),
}
session.close()

client = app.test_client()
for hospital_id, hospital_name, other_name in (
    (1, "Apollo Hospital", "Manipal Hospital"),
    (2, "Manipal Hospital", "Apollo Hospital"),
):
    login = client.post(
        "/hospital/login",
        data={"hospital_id": str(hospital_id), "password": "hospital123"},
        follow_redirects=False,
    )
    assert login.status_code == 302
    analytics = client.get("/analytics")
    assert analytics.status_code == 200
    html = analytics.get_data(as_text=True)
    assert f"{hospital_name} — Analytics" in html
    assert other_name not in html
    assert "Total hospitals" not in html
    assert "Highest-demand hospital" not in html
    assert "Demand comparison by hospital" not in html
    assert "Forecast horizon: Next 7 days" in html
    assert "Back to Dashboard" in html

    hospital_history = history[history["hospital_id"] == hospital_id]
    expected_observations = str(len(hospital_history))
    assert f"{expected_observations} historical observations" in html

# A query-string hospital ID cannot override the authenticated session.
tampered = client.get("/analytics?hospital_id=1")
assert tampered.status_code == 200
tampered_html = tampered.get_data(as_text=True)
assert "Manipal Hospital — Analytics" in tampered_html
assert "Apollo Hospital" not in tampered_html

session = database.SessionLocal()
assert session.execute(text("SELECT COUNT(*) FROM hospitals")).scalar_one() == before["hospitals"]
assert session.query(database.Patient).count() == before["patients"]
assert session.query(database.PatientAccount).count() == before["accounts"]
session.close()
assert digest(PROJECT_ROOT / "data" / "mediconnect.db") == before_db

print("Hospital analytics scoping tests passed.")

