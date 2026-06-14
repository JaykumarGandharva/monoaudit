"""Independence baseline for systemic rejection.

If every position made its accept/reject decision *independently*, what is the
probability that an applicant who applied to k positions is rejected by all of
them? This baseline is the yardstick the homogenization index divides by.

Two estimators are provided:

1. `empirical_independence_baseline` — resample each applicant's k outcomes
   from the *marginal* per-position acceptance rates, destroying any
   cross-position correlation while preserving overall selectivity. This is
   the honest, assumption-light baseline.

2. `analytic_independence_baseline` — closed-form using the global mean
   acceptance rate; fast but ignores per-position heterogeneity. Provided for
   sanity-checking and documented as the weaker approximation.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Iterable


def _position_accept_rates(applications: list[tuple[str, str, bool]]) -> dict[str, float]:
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for _a, position, selected in applications:
        counts[position][1] += 1
        if selected:
            counts[position][0] += 1
    return {p: (s / t if t else 0.0) for p, (s, t) in counts.items()}


def empirical_independence_baseline(
    applications: Iterable[tuple[str, str, bool]],
    *,
    min_applications: int = 2,
    n_resamples: int = 1000,
    seed: int | None = 0,
) -> float:
    """Monte-Carlo estimate of systemic-rejection probability under
    independence, preserving each position's marginal acceptance rate and each
    applicant's set of applied positions, but removing correlation.
    """
    apps = list(applications)
    accept = _position_accept_rates(apps)

    by_applicant: dict[str, list[str]] = defaultdict(list)
    for applicant_id, position, _sel in apps:
        by_applicant[applicant_id].append(position)
    considered = {a: ps for a, ps in by_applicant.items()
                  if len(ps) >= min_applications}
    if not considered:
        return 0.0

    rng = random.Random(seed)
    systemic = 0
    total = 0
    for _ in range(n_resamples):
        for positions in considered.values():
            total += 1
            # rejected by all => for every applied position, a Bernoulli
            # draw with that position's accept rate comes up "reject".
            rejected_all = all(rng.random() >= accept[p] for p in positions)
            if rejected_all:
                systemic += 1
    return systemic / total if total else 0.0


def analytic_independence_baseline(
    applications: Iterable[tuple[str, str, bool]],
    *,
    min_applications: int = 2,
) -> float:
    """Closed-form baseline using the global acceptance rate p and the mean
    number of applications k: P(reject all) ~ (1 - p)^k.

    Weaker than the empirical estimator (ignores per-position variation); kept
    for cross-checking.
    """
    apps = list(applications)
    if not apps:
        return 0.0
    total_selected = sum(1 for *_x, sel in apps if sel)
    p = total_selected / len(apps)

    by_applicant: dict[str, int] = defaultdict(int)
    for applicant_id, _pos, _sel in apps:
        by_applicant[applicant_id] += 1
    ks = [k for k in by_applicant.values() if k >= min_applications]
    if not ks:
        return 0.0
    mean_k = sum(ks) / len(ks)
    return (1 - p) ** mean_k
