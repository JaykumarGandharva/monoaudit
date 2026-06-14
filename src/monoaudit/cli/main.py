"""monoaudit command-line interface.

Usage:
    python -m monoaudit.cli.main audit applications.csv
    python -m monoaudit.cli.main audit applications.csv --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from monoaudit.io.loaders import load_applications_csv
from monoaudit.audit.report import run_audit


def _report_to_dict(report) -> dict:
    return {
        "n_applications": report.n_applications,
        "n_positions": report.n_positions,
        "systemic": {
            "n_applicants": report.systemic.n_applicants,
            "observed_systemic_rejection": report.systemic.observed_systemic_rejection,
            "baseline_systemic_rejection": report.systemic.baseline_systemic_rejection,
            "homogenization_index": report.systemic.homogenization_index,
            "excess_absolute": report.systemic.excess_absolute,
        },
        "positions_failing_four_fifths": report.positions_failing_four_fifths,
        "aggregate_passes": report.aggregate_passes,
        "disaggregated_passes": report.disaggregated_passes,
        "masking_detected": report.masking_detected,
        "per_position": {
            pid: {
                "reference_group": r.reference_group,
                "impact_ratios": r.impact_ratios,
                "flagged_groups": r.flagged_groups,
                "passes": r.passes_four_fifths,
            }
            for pid, r in report.per_position.items()
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="monoaudit")
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="run a disaggregated hiring audit")
    p_audit.add_argument("csv", help="path to applications CSV")
    p_audit.add_argument("--json", help="write full report as JSON to this path")
    p_audit.add_argument("--min-applications", type=int, default=2)
    p_audit.add_argument("--resamples", type=int, default=1000)
    p_audit.add_argument("--seed", type=int, default=0)

    args = parser.parse_args(argv)

    if args.command == "audit":
        apps = load_applications_csv(args.csv)
        report = run_audit(
            apps,
            min_applications=args.min_applications,
            baseline_resamples=args.resamples,
            seed=args.seed,
        )
        print(report.summary())
        if args.json:
            with open(args.json, "w", encoding="utf-8") as fh:
                json.dump(_report_to_dict(report), fh, indent=2)
            print(f"\nwrote JSON report -> {args.json}")
        # non-zero exit if the system fails the disaggregated audit, so CI /
        # procurement pipelines can gate on it
        return 0 if report.disaggregated_passes else 2
    return 1


if __name__ == "__main__":
    sys.exit(main())
