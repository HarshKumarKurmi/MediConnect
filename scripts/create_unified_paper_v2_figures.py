"""Render the three final v2 paper figures from frozen experiment artifacts."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import create_final_figures as base  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data/research_results_unified_v1"
OUT = ROOT / "final/unified_paper_v2/figures"
base.FINAL = OUT
base.PREVIEW = OUT

STRATEGIES = ["Nearest Eligible", "Current Score", "Predictive Demand-Aware", "Reinforcement Learning"]
COLORS = [base.WHITE, base.LIGHT, base.MID, base.rgb("#9CA3AF")]


def framework():
    s = base.Scene(515, 300)
    s.text(257.5, 14, "MediConnect unified research framework", 13, base.BLACK, "center", True)
    boxes = [
        ("REFERENCE NETWORK", ["11 Bengaluru branches; provenance-bearing identity and coordinates"]),
        ("SYNTHETIC / MODEL-DERIVED STATE", ["arrivals, LOS, capacity, availability and patient locations"]),
        ("FORECASTING", ["independent patient-demand and bed-demand Random Forest models"]),
        ("FOUR STRATEGIES", ["Nearest | Current Score | Predictive | DDQN research policy"]),
        ("MATCHED SCENARIOS", ["Normal | Surge | ICU reduction | Uneven redistribution"]),
        ("EVALUATION", ["distance, estimated wait, imbalance, unmet rate, utilisation and paired tests"]),
    ]
    x, w, h, start, gap = 34, 447, 31, 35, 8
    ys = []
    for i, (title, lines) in enumerate(boxes):
        y = start + i * (h + gap); ys.append(y); bh = 36 if i == len(boxes) - 1 else h
        s.rect(x, y, w, bh, fill=base.LIGHT if i else base.WHITE, stroke=base.BLACK, width=0.8)
        s.text(x + w / 2, y + 12, title, 8, base.BLACK, "center", True)
        base.text_lines(s, x + w / 2, y + 22, lines, 6.5, 8, "center", base.MID)
        if i: base.arrow(s, 257.5, ys[i - 1] + h + 1, 257.5, y - 2)
    s.text(257.5, 286, "Research outputs are isolated from the operational application and databases.", 7, base.MID, "center")
    return s


def load_imbalance(summary):
    s = base.Scene(515, 300); s.text(257.5, 14, "Unified load imbalance by scenario", 13, base.BLACK, "center", True)
    x, y, w, h = 62, 55, 430, 180
    base.axes(s, x, y, w, h, 4, 0.22, "Scenario", "Load imbalance", [], [0, .05, .10, .15, .20])
    scenarios = [("Normal", "normal"), ("Surge", "surge"), ("ICU reduction", "icu_reduction"), ("Uneven", "uneven")]
    group_w, bar_w = w / 4, 11
    for gi, (label, key) in enumerate(scenarios):
        center = x + (gi + .5) * group_w
        s.text(center, y + h + 40, label, 6.5, base.MID, "center")
        for si, strategy in enumerate(STRATEGIES):
            row = summary[(summary.scenario == key) & (summary.strategy == strategy) & (summary.metric == "load_imbalance")]
            val = float(row.iloc[0]["mean"]) if not row.empty else 0.0
            xx = center + (si - 1.5) * 15 - bar_w / 2; bh = val / .22 * h
            s.rect(xx, y + h - bh, bar_w, bh, fill=COLORS[si], stroke=base.BLACK, width=.6)
            s.text(xx + bar_w / 2, y + h - bh - 4, f"{val:.3f}", 5, base.BLACK, "center")
    for i, strategy in enumerate(STRATEGIES):
        s.rect(67 + (i % 2) * 205, 29 + (i // 2) * 13, 8, 8, fill=COLORS[i], stroke=base.BLACK, width=.5)
        s.text(79 + (i % 2) * 205, 37 + (i // 2) * 13, strategy, 6.5, base.BLACK)
    return s


def tradeoff(summary):
    s = base.Scene(320, 250); s.text(160, 14, "Distance versus load imbalance", 12, base.BLACK, "center", True)
    x, y, w, h = 48, 40, 220, 145
    base.axes(s, x, y, w, h, 16, .22, "Average distance (km)", "Load imbalance", [0, 5, 10, 15], [0, .05, .10, .15, .20])
    markers = ["circle", "square", "triangle", "diamond"]
    for i, strategy in enumerate(STRATEGIES):
        d = summary[(summary.scenario == "overall") & (summary.strategy == strategy) & (summary.metric == "avg_distance_km")].iloc[0]["mean"]
        li = summary[(summary.scenario == "overall") & (summary.strategy == strategy) & (summary.metric == "load_imbalance")].iloc[0]["mean"]
        xx, yy = x + float(d) / 16 * w, y + h - float(li) / .22 * h
        s.circle(xx, yy, 4, COLORS[i], base.BLACK, 1)
        s.text(xx + 6, yy + 3, strategy.replace("Reinforcement Learning", "RL"), 6.3, base.BLACK)
    s.text(160, 220, "Lower is better on both axes; values are simulated outcomes.", 7, base.MID, "center")
    return s


def forecasting(metrics):
    """Show diagnostics in separate metric rows; MAE/RMSE and R2 are not on one scale."""
    s = base.Scene(515, 300)
    s.text(257.5, 14, "Final-period demand forecasting diagnostics", 13, base.BLACK, "center", True)
    s.text(257.5, 29, "MAE/RMSE: demand units; R^2: unitless (lower error and higher R^2 are better)", 6.5, base.MID, "center")
    panels = [("Patient demand", metrics["patient_demand"]), ("Bed demand", metrics["bed_demand"])]
    names = [("MAE", "mae", "demand units"), ("RMSE", "rmse", "demand units"), ("R²", "r2", "unitless")]
    for idx, (title, vals) in enumerate(panels):
        x = 45 + idx * 242
        y = 50
        s.rect(x, y, 215, 205, fill=base.PALE, stroke=base.GRID, width=.7)
        s.text(x + 107.5, y + 17, title, 10, base.BLACK, "center", True)
        row_y = [y + 47, y + 101, y + 155]
        for yy, (label, key, unit) in zip(row_y, names):
            s.text(x + 12, yy + 11, label, 8, base.BLACK, "left", True)
            s.text(x + 52, yy + 11, f"{float(vals[key]):.4f}", 8, base.BLACK, "left")
            s.text(x + 118, yy + 11, unit, 6.5, base.MID, "left")
            s.line(x + 10, yy + 22, x + 205, yy + 22, base.GRID, .6)
    s.text(257.5, 278, "Independent patient- and bed-demand models; saved final-period metrics.", 7, base.MID, "center")
    return s


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(RESULTS / "summary_metrics.csv")
    base.render(framework(), "fig1_framework.pdf")
    base.render(load_imbalance(summary), "fig2_load_imbalance_scenarios.pdf")
    base.render(tradeoff(summary), "fig3_distance_imbalance_tradeoff.pdf")
    print("Created unified v2 paper figures from frozen unified V1 summaries.")


if __name__ == "__main__":
    main()
