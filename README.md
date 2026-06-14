# monoaudit

> Disaggregated, monoculture-aware hiring-audit toolkit.
> Measures what aggregate bias audits miss.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-14%2F14-brightgreen)
![Status](https://img.shields.io/badge/status-reference%20implementation-orange)

## Why this exists

Most AI hiring-bias audits report a single, **aggregate** number across all the
positions a tool screens for. Recent research on algorithmic monoculture in
hiring shows that aggregation can **mask** real harm: a tool can look fair on
average while discriminating in specific positions, and the *same* applicants
can be rejected by *every* employer that shares a vendor — "systemic rejection"
that no single-tool audit detects.

`monoaudit` measures hiring outcomes at the resolution where harm actually
lives:

1. **Per-position adverse impact** — the EEOC four-fifths rule applied one
   position at a time (with significance testing and a minimum-group-size guard
   so it doesn't cry wolf on tiny samples).
2. **Systemic rejection / homogenization** — the probability that an applicant
   is rejected *everywhere they applied*, divided by an **independence
   baseline**, so you separate "uncompetitive everywhere" from "correlated
   models share a blind spot."
3. **Proxy leakage** — trains a classifier to recover a protected attribute
   from supposedly "blind" features/scores; high AUC means the features are
   acting as proxies for race/sex even with no explicit demographic input.

It operates purely on **realized outcomes**, so it can audit a black-box vendor
without access to the model internals.

## Quickstart

No dependencies — Python standard library only.

```bash
git clone https://github.com/OWNER/REPO.git
cd REPO
python tests/test_monoaudit.py          # 14/14 assertions
python examples/run_example.py          # see masking + proxy detection live
```

Audit your own data (CSV with `applicant_id, position_id, selected, group`):

```bash
pip install -e .
monoaudit audit your_applications.csv --json report.json
```

The CLI exits non-zero if the system fails the disaggregated audit, so it can
gate a procurement or CI pipeline.

## The headline result, reproduced

`examples/run_example.py` builds a dataset where a high-volume **fair**
position and a low-volume **biased** position are pooled. An aggregate audit
sees parity and passes; `monoaudit` catches it:

```
positions failing four-fifths: ['finance']
aggregate audit verdict:      PASS
disaggregated audit verdict:  FAIL
  !! MASKING: an aggregate audit would have certified this system as fair
     while per-position bias is present.
```

## Project layout

```
src/monoaudit/
  metrics/      adverse_impact.py, systemic_rejection.py
  baseline/     independence.py  (empirical Monte-Carlo + analytic)
  proxy/        detector.py      (dependency-free logistic regression)
  audit/        report.py        (orchestrator + aggregate-vs-disaggregated)
  io/           loaders.py (CSV), synthetic.py (ground-truth generators)
  cli/          main.py
  config/       defaults.py      (centralized, reviewable thresholds)
tests/          test_monoaudit.py
examples/       run_example.py, applications_sample.csv
```

## What this is — and is NOT

**Is:** a dependency-free **reference implementation** of disaggregated,
monoculture-aware audit *measurement*, with a synthetic-data test suite that
verifies it recovers known ground-truth bias (including masking that aggregate
audits miss).

**Is NOT** production-hardened compliance software. Out of scope here, by
design: differential privacy on published statistics, a clean-room for
multi-vendor data, the cross-vendor probe network, durable storage, and a
regulator-format report generator. Those are the roadmap, not the claim. Do not
present a `monoaudit` run as a legal LL144 / EU AI Act audit on its own — it is
a measurement core to build that on.

## Roadmap

- Differential-privacy layer on published group statistics.
- Cross-vendor monoculture monitor (shared probe panel across tools).
- Random-holdthrough experiment manager (outcome-based, not score-based).
- scikit-learn proxy adapter; richer significance tests.
- Regulator-format export (LL144 / EU AI Act / litigation-defense).

## License

MIT.
