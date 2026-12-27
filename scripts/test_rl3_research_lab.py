"""Focused RL-3 public Research Lab checks using isolated database copies."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.research_rl3 import (  # noqa: E402
    RESULT_DIR,
    SCENARIOS,
    STRATEGIES,
    load_research_lab,
    load_research_lab_from_dir,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    before = {path: sha256(path) for path in RESULT_DIR.iterdir() if path.is_file()}
    lab = load_research_lab()
    assert lab["available"]
    assert {row["name"] for row in lab["strategies"]} == set(STRATEGIES)
    assert {card["key"] for card in lab["scenario_cards"]} == set(SCENARIOS)
    expected_scores = {
        "Predictive Demand-Aware": 0.3936613752688525,
        "Current Score": 0.4444563944803418,
        "Reinforcement Learning": 0.48387086140738333,
        "Nearest Eligible": 0.5106235523399795,
    }
    actual_scores = {row["name"]: row["composite"] for row in lab["strategies"]}
    for name, expected in expected_scores.items():
        assert abs(actual_scores[name] - expected) < 1e-12
    assert lab["score_direction"] == "lower_is_better"
    assert lab["methodology"]["evaluation_rows"] == 32
    assert lab["methodology"]["summary_rows"] == 260
    assert lab["methodology"]["paired_rows"] == 195
    assert lab["methodology"]["matched_streams"] == 8
    assert set(lab["evaluation_by_scenario"]) == set(SCENARIOS)
    assert all(len(lab["evaluation_by_scenario"][scenario][strategy]) == 2 for scenario in SCENARIOS for strategy in STRATEGIES)
    assert lab["metric_meta"]["resource_utilization"]["direction"] == "contextual"

    with tempfile.TemporaryDirectory() as temp:
        fixture = Path(temp)
        for path in RESULT_DIR.iterdir():
            if path.is_file():
                shutil.copy2(path, fixture / path.name)
        (fixture / "summary_metrics.csv").unlink()
        try:
            load_research_lab_from_dir(fixture)
        except RuntimeError:
            pass
        else:
            raise AssertionError("missing artifacts must fail closed")

    assert "torch" not in sys.modules
    after = {path: sha256(path) for path in RESULT_DIR.iterdir() if path.is_file()}
    assert before == after

    with tempfile.TemporaryDirectory() as temp:
        isolated_db = Path(temp) / "isolated.db"
        shutil.copy2(ROOT / "data" / "mediconnect_real_demo.db", isolated_db)
        db_before = sha256(isolated_db)
        os.environ["MEDICONNECT_DB_PATH"] = str(isolated_db)
        from app.app import app  # noqa: WPS433,E402
        app.config.update(TESTING=True)
        client = app.test_client()

        public = client.get("/research")
        assert public.status_code == 200
        body = public.get_data(as_text=True)
        assert "Allocation Research Lab" in body
        assert "Predictive Demand-Aware" in body and "Nearest Eligible" in body
        assert "RL_WORSE_ON_RESEARCH_COMPOSITE" not in body
        assert "RL-2" not in body
        assert "dashboard-sidebar" not in body
        assert "synthetic allocation simulation" in body
        assert "strategy-filter" in body and "reset-research-view" in body
        assert "setScenario" in body and "heatmap-cell" in body
        assert "pointerenter" in body and "aria-pressed" in body
        assert "missing-bar" in body and "Seed:" in body
        assert "research-dashboard-body" in body
        assert "research-kpis" in body and "research-grid-top" in body and "research-grid-tradeoff" in body
        assert "Strategies evaluated" in body and "Matched scenario/seed runs" in body
        home = client.get("/")
        assert home.status_code == 200 and "/research" in home.get_data(as_text=True)
        with client.session_transaction() as session:
            session["patient_account_id"] = 1
        patient_nav = client.get("/")
        assert "Research" not in patient_nav.get_data(as_text=True)
        with client.session_transaction() as session:
            session.pop("patient_account_id", None)
        for chart_id in ("overall-composite-chart", "scenario-heatmap", "dot-wait", "dot-unmet", "dot-distance", "dot-imbalance", "utilization-scatter", "priority-chart"):
            assert chart_id in body

        for scenario in SCENARIOS:
            response = client.get(f"/research?scenario={scenario}")
            assert response.status_code == 200
            assert scenario in response.get_data(as_text=True) or scenario == "icu_reduction"
        invalid = client.get("/research?scenario=../../etc/passwd")
        assert invalid.status_code == 200

        old = client.get("/hospital/research?scenario=surge")
        assert old.status_code in {301, 302, 303, 307, 308}
        assert "/research?scenario=surge" in old.headers["Location"]
        assert sha256(isolated_db) == db_before

        from utils.database import engine  # noqa: WPS433,E402
        engine.dispose()

    print("RL-3 public research lab checks passed")


if __name__ == "__main__":
    main()
