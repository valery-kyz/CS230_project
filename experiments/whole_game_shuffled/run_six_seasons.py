"""Run the same six whole-game models and three split seeds on six seasons."""
from __future__ import annotations

import argparse
from pathlib import Path

from . import run as shared
from .prepare_six_seasons import DEFAULT_OUTPUT as DEFAULT_DATA, DEFAULT_RAW, EXPECTED_SEASONS, prepare_all
from .report_six_seasons import write_report

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "outputs_6seasons"


def run(data_dir=DEFAULT_DATA, output=DEFAULT_OUTPUT, workers=3, resume=False):
    data, output = Path(data_dir).resolve(), Path(output).resolve()
    if not data.exists():
        prepare_all(data)
    coverage = shared.read(data / "six_season_coverage.json")
    if coverage["seasons"] != EXPECTED_SEASONS:
        raise ValueError("Require the complete six-season cohort")
    sources = [Path(__file__), ROOT / "prepare_six_seasons.py", ROOT / "report_six_seasons.py",
               shared.REPOSITORY_ROOT / "project/data_pipeline/features.py",
               shared.REPOSITORY_ROOT / "project/download/catalog.py"]
    result = shared.run(data, output, workers=workers, resume=resume,
        expected_cohort_size=coverage["eligible_games"], make_report=False, extra_source_files=sources)
    result.update(seasons=EXPECTED_SEASONS, coverage=coverage, cleaning_version="profiles_v2")
    shared.write_json(output / "summary.json", result)
    write_report(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=3, choices=(1, 2, 3))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, args.workers, args.resume)


if __name__ == "__main__":
    main()
