"""Detector agent: three complementary anomaly detectors fused with Fisher's method.

* iforest - Isolation Forest over all behavioural features
* ueba    - per-identity novelty (new IP, user agent, region, API, hour)
* rules   - signature knowledge: API risk priors, burst rules, threat intel

Each raw score is turned into an empirical p-value against the baseline
(training) window, so scores are comparable and the alert threshold maps to
a target false-positive rate instead of a magic number.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from .features import FEATURES

DETECTORS = ["iforest", "ueba", "rules"]
UEBA_FEATURES = ["api_rarity", "ip_novelty", "ua_novelty", "region_novelty", "hour_rarity"]


def _ecdf_pvalue(train: np.ndarray, x: np.ndarray) -> np.ndarray:
    """P(score >= x) under the training distribution, with +1 smoothing."""
    s = np.sort(train)
    above = len(s) - np.searchsorted(s, x, side="left")
    return (above + 1) / (len(s) + 1)


def _rules(f: pd.DataFrame) -> np.ndarray:
    burst_destructive = np.clip((np.expm1(f["win_destructive"]) - 10) / 40, 0, 1)
    burst_failures = np.clip((np.expm1(f["win_errors"]) - 5) / 20, 0, 1)
    parts = [f["risk"], 0.6 * f["intel_hit"], 0.8 * burst_destructive, 0.8 * burst_failures]
    keep = np.ones(len(f))
    for p in parts:
        keep *= 1 - np.asarray(p)
    return 1 - keep


def _ueba(f: pd.DataFrame) -> np.ndarray:
    return f[UEBA_FEATURES].to_numpy().sum(axis=1)


@dataclass
class Detector:
    target_fpr: float = 0.002
    seed: int = 0
    scaler: RobustScaler = field(default_factory=RobustScaler)
    model: IsolationForest | None = None
    baseline: dict[str, np.ndarray] = field(default_factory=dict)
    threshold: float = 1.0

    def _raw(self, f: pd.DataFrame) -> dict[str, np.ndarray]:
        x = self.scaler.transform(f[FEATURES].to_numpy())
        return {
            "iforest": -self.model.score_samples(x),
            "ueba": _ueba(f),
            "rules": _rules(f),
        }

    def fit(self, f: pd.DataFrame) -> "Detector":
        x = self.scaler.fit_transform(f[FEATURES].to_numpy())
        self.model = IsolationForest(n_estimators=200, max_samples=4096, random_state=self.seed, n_jobs=-1).fit(x)
        self.baseline = self._raw(f)
        fused = self._fused(self._pvalues(self.baseline))
        self.threshold = float(np.quantile(fused, 1 - self.target_fpr))
        return self

    def _pvalues(self, raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {k: _ecdf_pvalue(self.baseline[k], v) for k, v in raw.items()}

    @staticmethod
    def _fused(p: dict[str, np.ndarray]) -> np.ndarray:
        stat = -2 * sum(np.log(p[k]) for k in DETECTORS)
        return chi2.cdf(stat, df=2 * len(DETECTORS))

    def score(self, f: pd.DataFrame) -> pd.DataFrame:
        p = self._pvalues(self._raw(f))
        out = pd.DataFrame({k: 1 - p[k] for k in DETECTORS}, index=f.index)
        out["score"] = self._fused(p)
        stat = -2 * sum(np.log(p[k]) for k in DETECTORS)
        out["surprise"] = -np.log10(np.clip(chi2.sf(stat, df=2 * len(DETECTORS)), 1e-300, 1))  # -log10 p
        out["alert"] = out["score"] >= self.threshold
        return out
