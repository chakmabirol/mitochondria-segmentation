"""Replay the numerical reference checks from the distributed result files."""

import argparse
from pathlib import Path

from mitoseg.analysis.verification import verify_reference
from mitoseg.config import CONFIGS, load_study


def main() -> int:
    """Print the offline verification report and fail if any check fails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=CONFIGS.parent / "results")
    args = parser.parse_args()
    report = verify_reference(args.results, load_study())
    for table, count in report.table_values.items():
        print(f"Table {table}  {count} verified values")
    print(f"Archived observations  {report.observations}")
    print(f"Provenance records  {report.provenance}")
    print(f"Benchmark split assignments  {report.manifest_rows}")
    print(f"Literature comparison rows  {report.literature_rows}")
    for error in report.errors:
        print(error)
    return int(bool(report.errors))


if __name__ == "__main__":
    raise SystemExit(main())
