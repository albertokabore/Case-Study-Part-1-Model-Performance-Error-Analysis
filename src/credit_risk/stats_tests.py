"""Statistical comparison of classifiers.

* :func:`corrected_resampled_ttest` - Nadeau & Bengio (2003) variance correction
  for repeated k-fold CV, where fold scores are *not* independent (training sets
  overlap), so a naive paired t-test is anti-conservative.
* :func:`friedman_nemenyi` - Demsar (2006) procedure for comparing many methods
  over many blocks (folds), with the Nemenyi critical difference.
* :func:`mcnemar_test` - paired test on hold-out *decisions* of two classifiers.
* :func:`delong_test` - paired test of two correlated ROC AUCs (DeLong et al.
  1988; fast algorithm of Sun & Xu 2014).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class TestResult:
    statistic: float
    p_value: float
    detail: dict

    def as_dict(self) -> dict:
        return {"statistic": self.statistic, "p_value": self.p_value, **self.detail}


def corrected_resampled_ttest(
    scores_a: np.ndarray, scores_b: np.ndarray, n_train: int, n_test: int
) -> TestResult:
    """Corrected repeated-CV paired t-test.

    var_corrected = (1/J + n_test/n_train) * s^2 of the J per-fold differences.
    """
    d = np.asarray(scores_a, float) - np.asarray(scores_b, float)
    J = d.size
    if J < 2:
        raise ValueError("need at least two paired fold scores")
    var = d.var(ddof=1)
    mean = d.mean()
    if var == 0:
        t = np.inf if mean != 0 else 0.0
    else:
        t = mean / np.sqrt((1.0 / J + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=J - 1)
    return TestResult(float(t), float(p), {"mean_diff": float(mean), "n_folds": J})


def friedman_nemenyi(scores: pd.DataFrame, alpha: float = 0.05, higher_is_better: bool = True):
    """Friedman test over methods (columns) blocked by folds (rows) + Nemenyi CD.

    Returns (TestResult, mean ranks Series (1 = best), critical difference).
    """
    scores = scores.dropna(axis=1, how="any")
    k = scores.shape[1]
    n = scores.shape[0]
    stat, p = stats.friedmanchisquare(*[scores[c].to_numpy() for c in scores.columns])
    ranks = (-scores if higher_is_better else scores).rank(axis=1, method="average")
    mean_ranks = ranks.mean().sort_values()
    q_alpha = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    cd = float(q_alpha * np.sqrt(k * (k + 1) / (6.0 * n)))
    return TestResult(float(stat), float(p), {"k_methods": k, "n_blocks": n}), mean_ranks, cd


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> TestResult:
    """McNemar's test with continuity correction (exact binomial if few discordant)."""
    y_true = np.asarray(y_true).astype(bool)
    ca = np.asarray(pred_a).astype(bool) == y_true
    cb = np.asarray(pred_b).astype(bool) == y_true
    b = int(np.sum(ca & ~cb))  # A right, B wrong
    c = int(np.sum(~ca & cb))  # A wrong, B right
    if b + c == 0:
        return TestResult(0.0, 1.0, {"a_only_correct": b, "b_only_correct": c, "method": "none"})
    if b + c < 25:
        p = float(stats.binomtest(min(b, c), b + c, 0.5).pvalue)
        return TestResult(float(min(b, c)), p, {"a_only_correct": b, "b_only_correct": c, "method": "exact"})
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    p = float(stats.chi2.sf(stat, df=1))
    return TestResult(float(stat), p, {"a_only_correct": b, "b_only_correct": c, "method": "chi2_cc"})


def _midrank(x: np.ndarray) -> np.ndarray:
    """1-based mid-ranks (ties share their average rank)."""
    return stats.rankdata(x, method="average")


def _delong_components(y_true: np.ndarray, scores: np.ndarray):
    """AUCs and DeLong covariance for k score vectors (rows of `scores`)."""
    y_true = np.asarray(y_true).astype(bool)
    pos = scores[:, y_true]
    neg = scores[:, ~y_true]
    m, n = pos.shape[1], neg.shape[1]
    k = scores.shape[0]
    tx = np.empty((k, m))
    ty = np.empty((k, n))
    tz = np.empty((k, m + n))
    for r in range(k):
        tx[r] = _midrank(pos[r])
        ty[r] = _midrank(neg[r])
        tz[r] = _midrank(np.concatenate([pos[r], neg[r]]))
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.atleast_2d(np.cov(v01))
    sy = np.atleast_2d(np.cov(v10))
    cov = sx / m + sy / n
    return aucs, cov


def delong_test(y_true: np.ndarray, score_a: np.ndarray, score_b: np.ndarray) -> TestResult:
    aucs, cov = _delong_components(y_true, np.vstack([score_a, score_b]))
    diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = diff / np.sqrt(var) if var > 0 else 0.0
    p = 2 * stats.norm.sf(abs(z))
    return TestResult(
        float(z),
        float(p),
        {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "auc_diff": float(diff), "se_diff": float(np.sqrt(max(var, 0)))},
    )


def delong_auc_ci(y_true: np.ndarray, score: np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    aucs, cov = _delong_components(y_true, np.atleast_2d(score))
    se = float(np.sqrt(cov[0, 0]))
    z = stats.norm.ppf(0.5 + level / 2)
    return float(aucs[0]), float(aucs[0] - z * se), float(aucs[0] + z * se)
