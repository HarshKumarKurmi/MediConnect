"""Refresh only V2 statistical results/reporting from frozen experiment outputs."""

import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.research_pipeline_v2 import (  # noqa: E402
    RESULTS_DIR,
    _paired,
    _write_report,
)


def main():
    output_dir = RESULTS_DIR
    config_path = output_dir / "experiment_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    raw = pd.read_csv(output_dir / "raw_results.csv")
    summary = pd.read_csv(output_dir / "summary_results.csv")
    paired = _paired(raw)
    paired.to_csv(output_dir / "paired_statistics.csv", index=False)
    forecast_metrics = pd.DataFrame(config["forecast_metrics"])
    _write_report(output_dir, config, forecast_metrics, summary, paired, raw)
    print("V2 paired statistics and statistical report refreshed without rerunning the experiment.")


if __name__ == "__main__":
    main()
