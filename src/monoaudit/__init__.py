"""monoaudit — disaggregated, monoculture-aware hiring-audit toolkit.

Measures what aggregate bias audits miss: per-position adverse impact,
systemic rejection vs an independence baseline (outcome homogenization), and
proxy leakage of protected attributes from "blind" features.
"""
from monoaudit.audit.report import Application, AuditReport, run_audit
from monoaudit.metrics.adverse_impact import adverse_impact, AdverseImpactResult
from monoaudit.metrics.systemic_rejection import systemic_rejection, SystemicRejectionResult
from monoaudit.baseline.independence import (
    empirical_independence_baseline, analytic_independence_baseline)
from monoaudit.proxy.detector import detect_proxy, ProxyResult

__version__ = "0.1.0"
__all__ = [
    "Application", "AuditReport", "run_audit",
    "adverse_impact", "AdverseImpactResult",
    "systemic_rejection", "SystemicRejectionResult",
    "empirical_independence_baseline", "analytic_independence_baseline",
    "detect_proxy", "ProxyResult",
]
