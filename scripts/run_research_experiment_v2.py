"""Run the frozen V2 allocation experiment.

All outputs are written beneath ``data/research_results_v2``. The V2 input
directory, production application, SQLite database, original manifest, and
V1 research results are read-only for this command.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.research_pipeline_v2 import RESULTS_DIR, run_experiment


def main():
    result = run_experiment(RESULTS_DIR)
    print(f"Selected alpha: {result['config']['selected_alpha']}")
    print(f"Raw results: {RESULTS_DIR / 'raw_results.csv'}")
    print(f"Summary results: {RESULTS_DIR / 'summary_results.csv'}")
    print(f"Paired statistics: {RESULTS_DIR / 'paired_statistics.csv'}")
    print(f"Forecast metrics: {result['config']['forecast_metrics']}")
    print(f"Report: {result['report']}")
    print(f"Figures generated: {len(result['figures'])}")


if __name__ == "__main__":
    main()
