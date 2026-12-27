"""Pre-flight and smoke tests for the frozen V2 experiment."""

from pathlib import Path
import copy
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.research_pipeline_v2 import (  # noqa: E402
    STRATEGIES,
    _calibrate,
    _integrity_checks,
    generate_patient_stream,
    input_hashes,
    load_v2_inputs,
    chronological_split,
    train_forecasters,
    transform_demand,
    transform_forecast,
    walk_forward_forecasts,
    _load_los,
    simulate_strategy,
)


def main():
    before = input_hashes()
    hospitals, profiles, demand = load_v2_inputs()
    splits = chronological_split(demand)
    _integrity_checks(hospitals, profiles, demand, splits, before)
    models, feature_names, _ = train_forecasters(demand, splits)
    dates = splits["calibration"][:2] + splits["final"][:2]
    forecasts = walk_forward_forecasts(demand, models, feature_names, dates, hospitals["real_hospital_id"].tolist())
    assert len(forecasts) == 44, "walk-forward forecast row count mismatch"
    assert all(row["date"] > demand[demand["real_hospital_id"] == row["real_hospital_id"]]["date"].min() for row in forecasts.to_dict("records"))

    los = _load_los(profiles)
    final_demand = transform_demand(demand, "normal").loc[lambda frame: frame["date"].isin(splits["final"])]
    final_forecast = transform_forecast(forecasts, demand, "normal")
    stream = generate_patient_stream(profiles, hospitals, final_demand, 0, los)
    fingerprints = [item["instance_id"] for item in stream]
    results = []
    for strategy in STRATEGIES:
        results.append(simulate_strategy(strategy, hospitals, copy.deepcopy(stream), final_demand, final_forecast, "normal", 0, 0.5))
    assert len({tuple(fingerprints) for _ in STRATEGIES}) == 1
    assert all(result["total_requests"] == len(stream) for result in results)
    assert input_hashes() == before, "V2 input changed during experiment smoke test"
    print("V2 experiment integrity and smoke tests passed.")


if __name__ == "__main__":
    main()
