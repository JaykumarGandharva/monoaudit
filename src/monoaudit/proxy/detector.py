"""Proxy-leakage detector.

The subtle bias mechanism in behavioral hiring assessments is that even with
no explicit demographic input, the features (or the model's scores) can still
predict protected attributes because they are unevenly distributed across
groups. If a simple classifier can recover race/sex from the supposedly
"blind" signals well above chance, the signals are acting as proxies.

We deliberately use a dependency-free logistic-regression-by-gradient-descent
so the toolkit core stays installable anywhere. A scikit-learn adapter can be
layered on later for richer models; the interface is the same.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class ProxyResult:
    attribute: str
    auc: float                 # 0.5 == chance
    baseline_rate: float       # prevalence of the positive attribute class
    n: int
    leakage: bool              # auc materially above chance

    def summary(self) -> str:
        verdict = "PROXY LEAKAGE" if self.leakage else "no material leakage"
        return (f"attribute={self.attribute!r} n={self.n} "
                f"AUC={self.auc:.3f} (chance=0.5) -> {verdict}")


def _sigmoid(z: float) -> float:
    if z < -35:
        return 0.0
    if z > 35:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


def _standardize(X: list[list[float]]) -> list[list[float]]:
    if not X:
        return X
    d = len(X[0])
    means = [0.0] * d
    for row in X:
        for j in range(d):
            means[j] += row[j]
    means = [m / len(X) for m in means]
    var = [0.0] * d
    for row in X:
        for j in range(d):
            var[j] += (row[j] - means[j]) ** 2
    std = [math.sqrt(v / len(X)) or 1.0 for v in var]
    return [[(row[j] - means[j]) / std[j] for j in range(d)] for row in X]


def _train_logreg(X, y, *, epochs=300, lr=0.1, l2=1e-3, seed=0):
    rng = random.Random(seed)
    d = len(X[0])
    w = [rng.uniform(-0.01, 0.01) for _ in range(d)]
    b = 0.0
    n = len(X)
    for _ in range(epochs):
        gw = [0.0] * d
        gb = 0.0
        for i in range(n):
            pred = _sigmoid(sum(w[j] * X[i][j] for j in range(d)) + b)
            err = pred - y[i]
            for j in range(d):
                gw[j] += err * X[i][j]
            gb += err
        for j in range(d):
            w[j] -= lr * (gw[j] / n + l2 * w[j])
        b -= lr * (gb / n)
    return w, b


def _auc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, l in zip(scores, labels) if l == 1]
    neg = [s for s, l in zip(scores, labels) if l == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1
            elif sp == sn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def detect_proxy(
    features: list[list[float]],
    protected: list[int],
    *,
    attribute: str = "protected_attribute",
    holdout: float = 0.3,
    leakage_threshold: float = 0.6,
    seed: int = 0,
) -> ProxyResult:
    """Train a classifier to predict a binary protected attribute from the
    (demographic-free) features. Report holdout AUC; AUC materially above 0.5
    means the features encode the attribute, i.e. proxy leakage.
    """
    if len(features) != len(protected):
        raise ValueError("features and protected must align")
    n = len(features)
    if n < 20:
        raise ValueError("need at least 20 samples for a meaningful estimate")

    Xs = _standardize(features)
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    cut = int(n * (1 - holdout))
    tr, te = idx[:cut], idx[cut:]

    Xtr = [Xs[i] for i in tr]
    ytr = [protected[i] for i in tr]
    w, b = _train_logreg(Xtr, ytr, seed=seed)

    te_scores = [_sigmoid(sum(w[j] * Xs[i][j] for j in range(len(w))) + b) for i in te]
    te_labels = [protected[i] for i in te]
    auc = _auc(te_scores, te_labels)
    baseline_rate = sum(protected) / n

    return ProxyResult(
        attribute=attribute,
        auc=auc,
        baseline_rate=baseline_rate,
        n=n,
        leakage=auc >= leakage_threshold,
    )
