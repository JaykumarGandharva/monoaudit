"""Per-position adverse-impact analysis.

Implements the EEOC four-fifths ("80%") rule at the granularity U.S.
employment law actually uses: one position at a time. Aggregating across
positions can mask disparity (a Simpson's-paradox structure), which is the
central methodological point of the algorithmic-monoculture-in-hiring work.

Nothing here depends on a model's internals; it operates purely on realized
selection outcomes, so it can audit a black-box vendor.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict
from math import sqrt
from typing import Iterable


@dataclass(frozen=True)
class GroupRate:
    group: str
    selected: int
    total: int

    @property
    def rate(self) -> float:
        return self.selected / self.total if self.total else 0.0


@dataclass(frozen=True)
class AdverseImpactResult:
    position: str
    rates: dict[str, GroupRate]
    reference_group: str          # highest-selection-rate group
    impact_ratios: dict[str, float]  # group_rate / reference_rate
    flagged_groups: list[str]     # ratio < 0.8 AND statistically significant
    passes_four_fifths: bool

    def summary(self) -> str:
        lines = [f"position={self.position!r} reference={self.reference_group!r} "
                 f"pass={self.passes_four_fifths}"]
        for g, gr in sorted(self.rates.items()):
            flag = "  <-- FLAG" if g in self.flagged_groups else ""
            lines.append(f"  {g:<12} rate={gr.rate:6.3f} "
                         f"ratio={self.impact_ratios[g]:6.3f}{flag}")
        return "\n".join(lines)


def _two_proportion_z(s1: int, n1: int, s2: int, n2: int) -> float:
    """Two-proportion z-test statistic. Returns 0.0 when undefined."""
    if n1 == 0 or n2 == 0:
        return 0.0
    p1, p2 = s1 / n1, s2 / n2
    p = (s1 + s2) / (n1 + n2)
    denom = sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if denom == 0:
        return 0.0
    return (p1 - p2) / denom


# |z| > 1.96 ~ two-sided p < 0.05
_Z_CRIT = 1.96


def adverse_impact(
    position: str,
    outcomes: Iterable[tuple[str, bool]],
    *,
    threshold: float = 0.8,
    require_significance: bool = True,
    min_group_size: int = 30,
) -> AdverseImpactResult:
    """Compute the four-fifths analysis for a single position.

    outcomes: iterable of (group_label, selected_bool).
    A group is flagged only if its impact ratio < threshold AND (optionally)
    the difference from the reference group is statistically significant and
    the group meets a minimum size, to avoid crying wolf on tiny samples.
    """
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [selected, total]
    for group, selected in outcomes:
        counts[group][1] += 1
        if selected:
            counts[group][0] += 1

    rates = {g: GroupRate(g, s, t) for g, (s, t) in counts.items()}
    if not rates:
        raise ValueError(f"no outcomes provided for position {position!r}")

    reference = max(rates.values(), key=lambda gr: (gr.rate, gr.total))
    ref_rate = reference.rate

    impact_ratios: dict[str, float] = {}
    flagged: list[str] = []
    for g, gr in rates.items():
        ratio = (gr.rate / ref_rate) if ref_rate > 0 else 1.0
        impact_ratios[g] = ratio
        if g == reference.group:
            continue
        below = ratio < threshold
        big_enough = gr.total >= min_group_size
        sig = True
        if require_significance:
            z = _two_proportion_z(reference.selected, reference.total,
                                  gr.selected, gr.total)
            sig = abs(z) > _Z_CRIT
        if below and big_enough and sig:
            flagged.append(g)

    return AdverseImpactResult(
        position=position,
        rates=rates,
        reference_group=reference.group,
        impact_ratios=impact_ratios,
        flagged_groups=sorted(flagged),
        passes_four_fifths=len(flagged) == 0,
    )
