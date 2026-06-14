"""End-to-end example: detect masking + monoculture + proxy on synthetic data."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from monoaudit import run_audit, detect_proxy
from monoaudit.io.synthetic import make_simpson_dataset, make_proxy_dataset

print(">>> Disaggregated audit on a Simpson's-paradox dataset\n")
report = run_audit(make_simpson_dataset(seed=1), baseline_resamples=300)
print(report.summary())

print("\n>>> Proxy-leakage check on 'blind' features\n")
X, y = make_proxy_dataset(leak=True, seed=4)
print(detect_proxy(X, y, attribute="race", seed=4).summary())
