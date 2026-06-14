"""Default thresholds, centralized so audits are reproducible and reviewable."""
from dataclasses import dataclass

@dataclass(frozen=True)
class AuditConfig:
    four_fifths_threshold: float = 0.80   # EEOC 80% rule
    require_significance: bool = True
    min_group_size: int = 30
    min_applications: int = 2
    baseline_resamples: int = 1000
    proxy_leakage_threshold: float = 0.60  # AUC above this => proxy
    seed: int = 0

DEFAULT = AuditConfig()
