"""Evaluate one confirmed-coordinate sensitivity scenario in isolation."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_rl.agents.double_dqn import DoubleDQNAgent  # noqa: E402
from research_rl.evaluation.comparison import (  # noqa: E402
    BASELINE_NAMES, matched_stream_fingerprint, simulate_baseline, simulate_rl,
)
from utils.research_pipeline_v2 import _load_los, generate_patient_stream, load_v2_inputs, transform_demand  # noqa: E402

CONFIRMED8 = ["REAL-01", "REAL-04", "REAL-05", "REAL-07", "REAL-08", "REAL-09", "REAL-10", "REAL-11"]
SCENARIOS = ["normal", "surge", "icu_reduction", "uneven"]
SEEDS = list(range(4200, 4220))
OUT = ROOT / "data/research_results_unified_v1_confirmed8/batches"
POLICY = ROOT / "research_rl/results/unified_v1_confirmed8/selected/confirmed8_selected_policy.pt"


def digest(values: list[str]) -> str:
    return hashlib.sha256("\n".join(values).encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario", choices=SCENARIOS)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=len(SEEDS))
    args = parser.parse_args()
    hospitals, profiles, demand = load_v2_inputs()
    filtered = hospitals[hospitals["real_hospital_id"].isin(CONFIRMED8)].copy()
    agent = DoubleDQNAgent.load(POLICY)
    los = _load_los(profiles)
    transformed = transform_demand(demand, args.scenario)
    dates = sorted(transformed["date"].unique())[:3]
    window = transformed[transformed["date"].isin(dates)].copy()
    rows, streams = [], []
    selected_seeds = SEEDS[args.start:args.start + args.count]
    for seed in selected_seeds:
        fingerprint = matched_stream_fingerprint(hospitals, profiles, demand, args.scenario, seed, 3)
        stream = generate_patient_stream(profiles, hospitals, window, seed, los)
        actual = [f"{r['arrival_date']}|{r['required_department']}|{r['required_care_level']}|{r['requires_ventilator']}|{r['requires_oxygen']}|{r['latitude']:.8f}|{r['longitude']:.8f}" for r in stream]
        if actual != fingerprint:
            raise RuntimeError(f"Stream mismatch: {args.scenario}/{seed}")
        streams.append({"scenario": args.scenario, "seed": seed, "arrivals": len(fingerprint), "stream_sha256": digest(fingerprint), "matched_primary_stream": True})
        for strategy in BASELINE_NAMES:
            result = simulate_baseline(strategy, filtered, profiles, demand, args.scenario, seed, episode_days=3, stream=stream)
            result["pair_key"] = f"{args.scenario}|{seed}"
            rows.append(result)
        result, rl_fp = simulate_rl(agent, args.scenario, seed, episode_days=3, return_stream=True, allowed_hospital_ids=CONFIRMED8)
        if rl_fp != fingerprint:
            raise RuntimeError(f"RL stream mismatch: {args.scenario}/{seed}")
        result["pair_key"] = f"{args.scenario}|{seed}"
        rows.append(result)
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = "" if (args.start == 0 and args.count == len(SEEDS)) else f"_{args.start}_{args.start + len(selected_seeds) - 1}"
    pd.DataFrame(rows).drop(columns=["resource_bottleneck_frequency"], errors="ignore").to_csv(OUT / f"{args.scenario}{suffix}.csv", index=False)
    pd.DataFrame(streams).to_csv(OUT / f"{args.scenario}{suffix}_streams.csv", index=False)
    print(f"Completed confirmed8 scenario {args.scenario} seeds {args.start}:{args.start + len(selected_seeds)}: {len(rows)} rows")


if __name__ == "__main__":
    main()
