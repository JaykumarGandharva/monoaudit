"""Synthetic applications generator with *known* ground-truth bias.

Used by tests and examples to verify the toolkit detects bias that aggregate
audits miss, and recovers homogenization that an independence baseline would
not predict. Because we control the data-generating process, we know the
right answer.
"""

from __future__ import annotations

import random
from monoaudit.audit.report import Application


def make_simpson_dataset(seed: int = 0) -> list[Application]:
    """Construct a dataset exhibiting Simpson's-paradox masking.

    Two positions, two groups (A=advantaged, B=disadvantaged):
      * 'warehouse' over-selects group B
      * 'finance'   under-selects group B (the harm)
    Pooled together, the two cancel and the aggregate four-fifths ratio looks
    fine, while 'finance' fails on its own. This is the masking the
    disaggregated audit must catch.
    """
    rng = random.Random(seed)
    apps: list[Application] = []

    # Each applicant applies to BOTH positions, so the systemic-rejection
    # measure has multi-application applicants to work with.
    # finance:   A 0.50 vs B 0.25 -> ratio 0.50 < 0.8  (FAIL, the real harm)
    # warehouse: A 0.60 vs B 0.58 -> ratio ~0.97       (genuinely FAIR)
    # warehouse has far MORE applicants than finance, so its parity dominates
    # the pooled rates and an AGGREGATE audit reads as fair -> masks finance.
    rates = {
        ("finance", "A"): 0.50, ("finance", "B"): 0.25,
        ("warehouse", "A"): 0.60, ("warehouse", "B"): 0.58,
    }

    def add_group(group, n_finance, n_warehouse):
        for i in range(n_finance):
            apps.append(Application(
                applicant_id=f"{group}_f{i}", position_id="finance",
                selected=rng.random() < rates[("finance", group)], group=group))
        for i in range(n_warehouse):
            apps.append(Application(
                applicant_id=f"{group}_w{i}", position_id="warehouse",
                selected=rng.random() < rates[("warehouse", group)], group=group))
        # a subset apply to both, to feed the systemic-rejection measure
        for i in range(min(n_finance, n_warehouse)):
            aid = f"{group}_both{i}"
            apps.append(Application(aid, "finance",
                rng.random() < rates[("finance", group)], group))
            apps.append(Application(aid, "warehouse",
                rng.random() < rates[("warehouse", group)], group))

    add_group("A", n_finance=300, n_warehouse=1700)
    add_group("B", n_finance=300, n_warehouse=1700)
    return apps

    def add_group(group, n):
        for i in range(n):
            aid = f"{group}{i}"
            for position in ("finance", "warehouse"):
                apps.append(Application(
                    applicant_id=aid,
                    position_id=position,
                    selected=rng.random() < rates[(position, group)],
                    group=group,
                ))

    add_group("A", 800)
    add_group("B", 800)
    return apps


def make_monoculture_dataset(
    n_applicants: int = 2000,
    n_positions: int = 4,
    *,
    correlated: bool,
    accept_rate: float = 0.4,
    seed: int = 0,
) -> list[Application]:
    """Generate applicants applying to `n_positions`.

    If correlated=True, a hidden per-applicant 'quality' score drives every
    position's decision the same way -> strong cross-position correlation ->
    systemic rejection far above the independence baseline (monoculture).

    If correlated=False, each decision is an independent Bernoulli draw ->
    systemic rejection should match the baseline.
    """
    rng = random.Random(seed)
    apps: list[Application] = []
    for i in range(n_applicants):
        if correlated:
            quality = rng.random()  # shared latent driver
        for p in range(n_positions):
            if correlated:
                # threshold tuned so marginal accept ~ accept_rate
                selected = quality > (1 - accept_rate)
            else:
                selected = rng.random() < accept_rate
            apps.append(Application(
                applicant_id=f"cand{i}",
                position_id=f"pos{p}",
                selected=selected,
                group=None,
            ))
    return apps


def make_proxy_dataset(n: int = 600, *, leak: bool, seed: int = 0):
    """Return (features, protected) where features either encode the protected
    attribute (leak=True) or are independent of it (leak=False).
    """
    rng = random.Random(seed)
    features: list[list[float]] = []
    protected: list[int] = []
    for _ in range(n):
        a = 1 if rng.random() < 0.5 else 0
        if leak:
            # feature 0 correlated with attribute; others noise
            f0 = rng.gauss(1.5 if a else -1.5, 1.0)
        else:
            f0 = rng.gauss(0.0, 1.0)
        f1 = rng.gauss(0.0, 1.0)
        f2 = rng.gauss(0.0, 1.0)
        features.append([f0, f1, f2])
        protected.append(a)
    return features, protected
