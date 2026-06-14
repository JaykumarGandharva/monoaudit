# monoaudit design notes

## Principle
Audit at the resolution where harm lives: per-position, per-applicant-trajectory,
and (future) cross-vendor — never aggregate-only. Operate on realized outcomes so
black-box vendors can be audited without model access.

## Key decisions
- **Dependency-free core.** Independence/credibility matters for an auditor;
  fewer dependencies = smaller trust surface and trivial install. Richer models
  go behind optional extras (`[sklearn]`).
- **Empirical independence baseline** (Monte-Carlo, preserving per-position
  marginals) over the analytic `(1-p)^k`, because real positions have
  heterogeneous acceptance rates. Both are provided; the analytic one is for
  cross-checking only.
- **Significance + min-group-size guards** on adverse impact to avoid flagging
  noise in small samples.
- **Aggregate-vs-disaggregated comparison is first-class** — surfacing the
  masking factor is the product's core proof, not a side metric.

## Known limitations
No differential privacy yet (publishing group stats can re-identify); no
clean-room for multi-vendor data; cross-vendor correlation not yet implemented;
proxy detector is a linear model (will miss non-linear proxies until the sklearn
adapter lands).
