"""Generate deterministic synthetic hospital demand history.

This data is for development/testing only. It is not real hospital
utilization and must not be interpreted as a clinical or operational claim.

Patient demand is simulated arrivals. Bed demand is simulated occupied/
required beds: prior occupancy persists using a hospital-specific synthetic
factor and a portion of current arrivals contributes new bed load. It is
intentionally independent from, and need not equal, patient demand.
"""

from pathlib import Path
import random

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "data" / "demand_history.csv"
RANDOM_SEED = 20260828
NUM_DAYS = 180
HOSPITAL_BASELINES = {
    1: 34, 2: 42, 3: 25, 4: 48, 5: 31,
    6: 39, 7: 45, 8: 28, 9: 36, 10: 30,
}

# Synthetic persistence/utilization assumptions used only to demonstrate
# occupied-bed carry-over.  These are not clinical LOS estimates.
HOSPITAL_PERSISTENCE = {
    hospital_id: 0.72 + (hospital_id % 5) * 0.025
    for hospital_id in HOSPITAL_BASELINES
}
HOSPITAL_UTILIZATION_PATTERN = {
    hospital_id: 0.90 + (hospital_id % 4) * 0.05
    for hospital_id in HOSPITAL_BASELINES
}


def generate_demand_history(output_path=OUTPUT_PATH):
    rng = random.Random(RANDOM_SEED)
    dates = pd.date_range("2025-01-01", periods=NUM_DAYS, freq="D")
    rows = []

    for hospital_id, baseline in HOSPITAL_BASELINES.items():
        previous_bed_demand = 0
        for date in dates:
            weekday = date.weekday()
            weekend_adjustment = -4 if weekday >= 5 else 2
            seasonal_adjustment = int(round(2 * ((date.dayofyear % 30) / 30)))
            patient_demand = max(
                1,
                baseline
                + weekend_adjustment
                + seasonal_adjustment
                + rng.randint(-4, 4),
            )
            average_severity = round(
                max(1.0, min(15.0, 6.0 + rng.uniform(-1.4, 1.4))),
                2,
            )
            # Consume two deterministic draws per row, as the original
            # generator did, while modelling bed demand independently from
            # arrivals.  A portion of yesterday's occupied beds persists and
            # today's arrivals add only part of their number to occupancy.
            persistence = max(
                0.60,
                min(0.90, HOSPITAL_PERSISTENCE[hospital_id] + rng.uniform(-0.04, 0.04)),
            )
            new_bed_load = max(
                0,
                round(
                    patient_demand
                    * (0.55 + 0.05 * HOSPITAL_UTILIZATION_PATTERN[hospital_id])
                    + rng.uniform(-1, 1)
                ),
            )
            bed_demand = max(
                0,
                round(previous_bed_demand * persistence + new_bed_load),
            )
            previous_bed_demand = bed_demand

            # Category demand is an occupancy mix, not a partition of today's
            # arrivals.  General demand is the residual so the categories sum
            # exactly to total simulated bed demand.
            icu_fraction = max(
                0.08,
                min(0.18, 0.10 + average_severity / 200 + (hospital_id % 3) * 0.01),
            )
            emergency_fraction = 0.16 + (hospital_id % 4) * 0.01
            icu_demand = min(bed_demand, max(0, round(bed_demand * icu_fraction)))
            emergency_demand = min(
                max(0, bed_demand - icu_demand),
                max(0, round(bed_demand * emergency_fraction)),
            )
            general_demand = bed_demand - icu_demand - emergency_demand

            rows.append({
                "date": date.date().isoformat(),
                "hospital_id": hospital_id,
                "day_of_week": weekday,
                "patient_demand": patient_demand,
                "general_bed_demand": general_demand,
                "icu_bed_demand": icu_demand,
                "emergency_bed_demand": emergency_demand,
                "bed_demand": bed_demand,
                "average_severity": average_severity,
            })

    dataframe = pd.DataFrame(rows)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(output_path, index=False)
    return dataframe


if __name__ == "__main__":
    generated = generate_demand_history()
    print(f"Generated {len(generated)} synthetic demand observations at {OUTPUT_PATH}")
