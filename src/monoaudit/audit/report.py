"""Audit orchestrator.

Runs the full disaggregated audit over a dataset of applications and produces
a single structured report:

  * per-position adverse impact (four-fifths) for every position
  * the market-level systemic-rejection / homogenization index
  * optional proxy-leakage check

Design note: this is the layer a regulator-facing report generator or a
litigation-defense export would sit on top of. It returns plain dataclasses /
dicts so serialization stays trivial and dependency-free.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections import defaultdict
from typing import Optional

from monoaudit.metrics.adverse_impact import adverse_impact, AdverseImpactResult
from monoaudit.metrics.systemic_rejection import systemic_rejection, SystemicRejectionResult
from monoaudit.baseline.independence import empirical_independence_baseline


@dataclass
class Application:
    applicant_id: str
    position_id: str
    selected: bool
    group: Optional[str] = None  # protected-group label, if consented


@dataclass
class AuditReport:
    n_applications: int
    n_positions: int
    per_position: dict[str, AdverseImpactResult]
    systemic: SystemicRejectionResult
    positions_failing_four_fifths: list[str]
    aggregate_passes: bool          # what an AGGREGATE audit would conclude
    disaggregated_passes: bool      # what the per-position audit concludes
    masking_detected: bool          # aggregate says fine, per-position doesn't

    def summary(self) -> str:
        lines = [
            "=== monoaudit report ===",
            f"applications={self.n_applications} positions={self.n_positions}",
            "",
            "-- systemic rejection --",
            self.systemic.summary(),
            "",
            f"-- per-position adverse impact --",
            f"positions failing four-fifths: "
            f"{self.positions_failing_four_fifths or 'none'}",
            f"aggregate audit verdict:      "
            f"{'PASS' if self.aggregate_passes else 'FAIL'}",
            f"disaggregated audit verdict:  "
            f"{'PASS' if self.disaggregated_passes else 'FAIL'}",
        ]
        if self.masking_detected:
            lines.append(
                "  !! MASKING: an aggregate audit would have certified this "
                "system as fair while per-position bias is present.")
        return "\n".join(lines)


def _aggregate_adverse_impact(apps: list[Application]) -> AdverseImpactResult:
    """Pool every position into one bucket — what a naive aggregate audit does."""
    outcomes = [(a.group, a.selected) for a in apps if a.group is not None]
    return adverse_impact("__aggregate__", outcomes)


def run_audit(
    applications: list[Application],
    *,
    min_applications: int = 2,
    baseline_resamples: int = 1000,
    seed: int = 0,
) -> AuditReport:
    if not applications:
        raise ValueError("no applications provided")

    positions = {a.position_id for a in applications}

    # per-position adverse impact (only positions with group data)
    by_position: dict[str, list[Application]] = defaultdict(list)
    for a in applications:
        if a.group is not None:
            by_position[a.position_id].append(a)

    per_position: dict[str, AdverseImpactResult] = {}
    for pid, apps in by_position.items():
        per_position[pid] = adverse_impact(
            pid, [(a.group, a.selected) for a in apps])

    failing = sorted(pid for pid, r in per_position.items()
                     if not r.passes_four_fifths)
    disaggregated_passes = len(failing) == 0

    # what an aggregate audit would say
    agg = _aggregate_adverse_impact(applications)
    aggregate_passes = agg.passes_four_fifths

    # systemic rejection vs independence baseline
    tuples = [(a.applicant_id, a.position_id, a.selected) for a in applications]
    base = empirical_independence_baseline(
        tuples, min_applications=min_applications,
        n_resamples=baseline_resamples, seed=seed)
    systemic = systemic_rejection(
        tuples, base, min_applications=min_applications)

    return AuditReport(
        n_applications=len(applications),
        n_positions=len(positions),
        per_position=per_position,
        systemic=systemic,
        positions_failing_four_fifths=failing,
        aggregate_passes=aggregate_passes,
        disaggregated_passes=disaggregated_passes,
        masking_detected=aggregate_passes and not disaggregated_passes,
    )
