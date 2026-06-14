"""monoaudit test suite.

Runs with plain asserts (no pytest dependency required), but is also
pytest-compatible. Verifies the toolkit recovers KNOWN ground-truth bias from
synthetic data — including the headline result that a disaggregated audit
catches what an aggregate audit certifies as clean.

    python3 tests/test_monoaudit.py
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from monoaudit import (
    run_audit, adverse_impact, detect_proxy,
    empirical_independence_baseline, systemic_rejection,
)
from monoaudit.io.synthetic import (
    make_simpson_dataset, make_monoculture_dataset, make_proxy_dataset,
)

RESULTS = []


def check(name, cond):
    RESULTS.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")


# --- adverse impact basics ------------------------------------------------ #
def test_adverse_impact_flags_clear_disparity():
    outcomes = [("A", True)] * 50 + [("A", False)] * 50 \
        + [("B", True)] * 10 + [("B", False)] * 90  # B rate 0.1 vs A 0.5
    r = adverse_impact("p", outcomes)
    check("adverse impact flags B (ratio 0.2 < 0.8)", "B" in r.flagged_groups)
    check("adverse impact fails four-fifths", not r.passes_four_fifths)


def test_adverse_impact_passes_when_fair():
    outcomes = [("A", True)] * 50 + [("A", False)] * 50 \
        + [("B", True)] * 48 + [("B", False)] * 52
    r = adverse_impact("p", outcomes)
    check("fair position passes four-fifths", r.passes_four_fifths)


def test_small_group_not_flagged():
    # tiny disadvantaged group should not be flagged (min_group_size guard)
    outcomes = [("A", True)] * 200 + [("A", False)] * 200 \
        + [("B", False)] * 5
    r = adverse_impact("p", outcomes, min_group_size=30)
    check("tiny group not flagged (avoids crying wolf)", "B" not in r.flagged_groups)


# --- the headline: aggregate masking -------------------------------------- #
def test_aggregate_masks_disaggregated():
    apps = make_simpson_dataset(seed=1)
    report = run_audit(apps, baseline_resamples=200)
    check("aggregate audit PASSES (masking)", report.aggregate_passes)
    check("disaggregated audit FAILS (finance)", not report.disaggregated_passes)
    check("masking is detected", report.masking_detected)
    check("finance flagged specifically", "finance" in report.positions_failing_four_fifths)


# --- monoculture / systemic rejection ------------------------------------- #
def test_monoculture_exceeds_baseline():
    apps = make_monoculture_dataset(correlated=True, seed=2)
    tuples = [(a.applicant_id, a.position_id, a.selected) for a in apps]
    base = empirical_independence_baseline(tuples, n_resamples=300, seed=2)
    res = systemic_rejection(tuples, base)
    check("correlated world: homogenization index > 1.5",
          res.homogenization_index > 1.5)
    check("correlated world: observed exceeds baseline",
          res.observed_systemic_rejection > res.baseline_systemic_rejection)


def test_independent_matches_baseline():
    apps = make_monoculture_dataset(correlated=False, seed=3)
    tuples = [(a.applicant_id, a.position_id, a.selected) for a in apps]
    base = empirical_independence_baseline(tuples, n_resamples=300, seed=3)
    res = systemic_rejection(tuples, base)
    # independent data: index should be close to 1 (no excess homogenization)
    check("independent world: index close to 1 (0.7-1.4)",
          0.7 <= res.homogenization_index <= 1.4)


# --- proxy detection ------------------------------------------------------ #
def test_proxy_detected_when_leaking():
    X, y = make_proxy_dataset(leak=True, seed=4)
    r = detect_proxy(X, y, attribute="race", seed=4)
    check("proxy leakage detected (AUC well above 0.5)", r.leakage and r.auc > 0.7)


def test_no_proxy_when_independent():
    X, y = make_proxy_dataset(leak=False, seed=5)
    r = detect_proxy(X, y, attribute="race", seed=5)
    check("no proxy when features independent (AUC ~ 0.5)", not r.leakage)


# --- robustness ----------------------------------------------------------- #
def test_empty_inputs_raise():
    raised = False
    try:
        run_audit([])
    except ValueError:
        raised = True
    check("empty audit raises ValueError", raised)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    print(f"Running {len(tests)} test groups\n" + "-" * 52)
    for t in tests:
        t()
    print("-" * 52)
    passed = sum(1 for _, ok in RESULTS if ok)
    total = len(RESULTS)
    print(f"\n{passed}/{total} assertions passed")
    sys.exit(0 if passed == total else 1)
