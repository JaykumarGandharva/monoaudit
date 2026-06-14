"""Systemic rejection / outcome-homogenization measure.

Operationalizes the question: are the *same* applicants rejected by *every*
position they apply to, at a rate higher than independent decision-making
would produce?

We follow the homogenization framing of measuring the observed systemic-
failure probability against an independence baseline, so that we separate
"rejected everywhere because genuinely uncompetitive" (which the baseline
already predicts) from "rejected everywhere because correlated models share a
blind spot" (the excess over baseline).

The independence baseline itself is computed in monoaudit.baseline; this
module consumes a baseline estimate and reports the divergence.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict
from typing import Iterable


@dataclass(frozen=True)
class SystemicRejectionResult:
    n_applicants: int
    applications_per_applicant: float
    observed_systemic_rejection: float   # P(rejected by ALL applied positions)
    baseline_systemic_rejection: float   # under independence
    homogenization_index: float          # observed / baseline  (>1 => excess)
    excess_absolute: float               # observed - baseline

    def summary(self) -> str:
        return (
            f"applicants={self.n_applicants} "
            f"apps/applicant={self.applications_per_applicant:.2f}\n"
            f"  observed systemic rejection = {self.observed_systemic_rejection:.4f}\n"
            f"  baseline (independent)      = {self.baseline_systemic_rejection:.4f}\n"
            f"  homogenization index        = {self.homogenization_index:.2f}x\n"
            f"  absolute excess             = {self.excess_absolute:+.4f}"
        )


def observed_systemic_rejection(
    applications: Iterable[tuple[str, str, bool]],
    *,
    min_applications: int = 2,
) -> tuple[float, int, float]:
    """Compute observed P(rejected everywhere) among applicants who applied to
    at least `min_applications` positions.

    applications: iterable of (applicant_id, position_id, selected_bool).
    Returns (observed_rate, n_applicants_considered, mean_apps_per_applicant).
    """
    by_applicant: dict[str, list[bool]] = defaultdict(list)
    for applicant_id, _position_id, selected in applications:
        by_applicant[applicant_id].append(selected)

    considered = {a: r for a, r in by_applicant.items()
                  if len(r) >= min_applications}
    if not considered:
        return 0.0, 0, 0.0

    systemic = sum(1 for results in considered.values()
                   if not any(results))  # rejected by all
    n = len(considered)
    mean_apps = sum(len(r) for r in considered.values()) / n
    return systemic / n, n, mean_apps


def systemic_rejection(
    applications: Iterable[tuple[str, str, bool]],
    baseline_systemic_rejection_rate: float,
    *,
    min_applications: int = 2,
) -> SystemicRejectionResult:
    """Combine observed systemic rejection with a precomputed independence
    baseline into a homogenization index.
    """
    apps = list(applications)
    observed, n, mean_apps = observed_systemic_rejection(
        apps, min_applications=min_applications)

    base = baseline_systemic_rejection_rate
    index = (observed / base) if base > 0 else float("inf")
    return SystemicRejectionResult(
        n_applicants=n,
        applications_per_applicant=mean_apps,
        observed_systemic_rejection=observed,
        baseline_systemic_rejection=base,
        homogenization_index=index,
        excess_absolute=observed - base,
    )
