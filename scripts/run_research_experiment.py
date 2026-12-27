"""Run the reproducible MediConnect research experiment.

Usage:
    python scripts/run_research_experiment.py

The default run uses twenty paired seeds (0..19) and writes only under
``data/research_results``. It never opens or writes ``data/mediconnect.db``.
"""

from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.research_pipeline import run_full_research_experiment


def main():
    parser = argparse.ArgumentParser(description="Run MediConnect's synthetic allocation research experiment.")
    parser.add_argument("--repetitions", type=int, default=20, help="Paired repetitions/seeds to run (default: 20).")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "research_results")
    args = parser.parse_args()
    if args.repetitions <= 0:
        parser.error("--repetitions must be positive")
    result = run_full_research_experiment(output_dir=args.output_dir, repetitions=args.repetitions)
    print(f"Selected alpha: {result['selected_alpha']}")
    print(f"Raw results: {result['raw_results']}")
    print(f"Summary results: {result['summary_results']}")
    print(f"Report: {result['report']}")
    print(f"Figures generated: {len(result['figures'])}")


if __name__ == "__main__":
    main()
