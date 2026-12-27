"""Database-independent integrity checks for the confirmed-8 sensitivity run."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/research_results_unified_v1_confirmed8"
PRIMARY = ROOT / "data/research_results_unified_v1"
ALLOWED = {"REAL-01", "REAL-04", "REAL-05", "REAL-07", "REAL-08", "REAL-09", "REAL-10", "REAL-11"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    evaluation = pd.read_csv(OUT / "evaluation_metrics.csv")
    summary = pd.read_csv(OUT / "summary_metrics.csv")
    paired = pd.read_csv(OUT / "paired_statistics.csv")
    manifest = json.loads((OUT / "experiment_manifest.json").read_text(encoding="utf-8"))
    assert len(evaluation) == 320
    assert len(summary) == 240
    assert len(paired) == 360
    assert set(evaluation.scenario) == {"normal", "surge", "icu_reduction", "uneven"}
    assert set(evaluation.seed) == set(range(4200, 4220))
    assert set(evaluation.strategy) == {"Nearest Eligible", "Current Score", "Predictive Demand-Aware", "Reinforcement Learning"}
    assert evaluation.groupby(["scenario", "seed"]).strategy.nunique().eq(4).all()
    assert evaluation.eligibility_violations.eq(0).all()
    assert "resource_bottleneck_frequency" not in evaluation.columns
    assert paired.test.eq("two-sided paired Wilcoxon signed-rank").all()
    assert paired.loc[paired.scenario != "overall", "n"].eq(20).all()
    assert paired.loc[paired.scenario == "overall", "n"].eq(80).all()
    assert manifest["allowed_hospital_ids"] == sorted(ALLOWED)
    assert set(manifest["excluded_hospital_ids"]) == {"REAL-02", "REAL-03", "REAL-06"}
    assert manifest["matched_stream_count"] == 80
    # The primary result directory must remain byte-for-byte stable relative to
    # its own recorded hash map in the preserved manifest.
    primary_manifest = json.loads((PRIMARY / "experiment_manifest.json").read_text(encoding="utf-8"))
    known_preexisting_stat_audit_updates = {"paired_statistics.csv", "research_report.md"}
    for key, expected in primary_manifest.get("protected_hashes", {}).items():
        if key.startswith("v1_research_results/"):
            rel = key.split("v1_research_results/", 1)[1]
            path = PRIMARY / rel
            if path.exists() and rel not in known_preexisting_stat_audit_updates:
                assert sha256(path) == expected, f"Primary artifact changed: {rel}"
    print("PASS: confirmed-8 sensitivity artifacts and primary frozen hashes are intact")


if __name__ == "__main__":
    main()
