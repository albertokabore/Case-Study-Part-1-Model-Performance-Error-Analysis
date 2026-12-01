"""Bootstrap analysis.

Two distinct uses of the bootstrap:

1. **Model bootstrap (OOB study)** - :func:`bootstrap_oob_study` draws B
   training sets *with replacement*, fits one model per draw and scores it on
   its out-of-bag rows (~36.8 % of the data never drawn). This yields the OOB
   error distribution, Efron's .632 / .632+ estimators, and model-stability
   diagnostics (coefficient spread, per-applicant prediction spread, decision
   flips).

2. **Metric bootstrap (confidence intervals)** - :func:`bootstrap_metric_cis`
   resamples a fixed set of hold-out predictions to give percentile and BCa
   (bias-corrected and accelerated) intervals for every metric. The BCa
   acceleration constant needs a jackknife; a full leave-one-out jackknife over
   ~51k loans is computationally wasteful, so a *grouped* (delete-a-group)
   jackknife over G random groups is used as an approximation. Tests compare
   income-mean examples with full jackknife/SciPy calculations; they do not
   establish coverage for all classification metrics. Intervals condition on
   the fixed model and threshold and exclude model-selection uncertainty.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone

from .metrics import compute_metrics

# ----------------------------------------------------------------- CI machinery


def percentile_interval(boot: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    boot = np.asarray(boot, float)
    boot = boot[np.isfinite(boot)]
    a = (1 - level) / 2
    return float(np.quantile(boot, a)), float(np.quantile(boot, 1 - a))


def bca_interval(
    theta_hat: float, boot: np.ndarray, jack: np.ndarray, level: float = 0.95
) -> tuple[float, float]:
    """Efron (1987) BCa interval from bootstrap replicates and jackknife values."""
    boot = np.asarray(boot, float)
    boot = boot[np.isfinite(boot)]
    jack = np.asarray(jack, float)
    prop_less = np.mean(boot < theta_hat) + 0.5 * np.mean(boot == theta_hat)
    prop_less = np.clip(prop_less, 1.0 / (len(boot) + 1), 1 - 1.0 / (len(boot) + 1))
    z0 = stats.norm.ppf(prop_less)
    d = jack.mean() - jack
    denom = 6.0 * np.sum(d**2) ** 1.5
    accel = float(np.sum(d**3) / denom) if denom > 0 else 0.0
    alpha = (1 - level) / 2
    bounds = []
    for q in (alpha, 1 - alpha):
        zq = stats.norm.ppf(q)
        adj = stats.norm.cdf(z0 + (z0 + zq) / (1 - accel * (z0 + zq)))
        bounds.append(float(np.quantile(boot, adj)))
    return bounds[0], bounds[1]


def grouped_jackknife(
    fn: Callable[..., float], arrays: tuple[np.ndarray, ...], n_groups: int, rng: np.random.Generator
) -> np.ndarray:
    n = len(arrays[0])
    n_groups = min(n_groups, n)
    groups = np.array_split(rng.permutation(n), n_groups)
    out = np.empty(n_groups)
    mask = np.ones(n, dtype=bool)
    for g, idx in enumerate(groups):
        mask[idx] = False
        out[g] = fn(*(a[mask] for a in arrays))
        mask[idx] = True
    return out


def bootstrap_metric_cis(
    y_true: np.ndarray,
    proba: np.ndarray,
    metric_fns: Mapping[str, Callable[[np.ndarray, np.ndarray], float]],
    n_boot: int = 2000,
    level: float = 0.95,
    jackknife_groups: int = 200,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Percentile + BCa intervals for every metric; returns (summary, replicates)."""
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, float)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    names = list(metric_fns)
    boot = np.full((n_boot, len(names)), np.nan)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yb, pb = y_true[idx], proba[idx]
        if yb.min() == yb.max():
            continue
        for j, name in enumerate(names):
            boot[b, j] = metric_fns[name](yb, pb)

    rows = []
    for j, name in enumerate(names):
        fn = metric_fns[name]
        theta = fn(y_true, proba)
        jack = grouped_jackknife(fn, (y_true, proba), jackknife_groups, rng)
        p_lo, p_hi = percentile_interval(boot[:, j], level)
        b_lo, b_hi = bca_interval(theta, boot[:, j], jack, level)
        rows.append(
            {
                "metric": name,
                "estimate": theta,
                "boot_se": float(np.nanstd(boot[:, j], ddof=1)),
                "pct_low": p_lo,
                "pct_high": p_hi,
                "bca_low": b_lo,
                "bca_high": b_hi,
            }
        )
    summary = pd.DataFrame(rows).set_index("metric")
    return summary, pd.DataFrame(boot, columns=names)


# ------------------------------------------------------------- model bootstrap


@dataclass
class BootstrapStudy:
    """Results of fitting one model per bootstrap training set."""

    name: str
    per_model: pd.DataFrame  # OOB metrics of each bootstrap model
    proba: np.ndarray  # (B, n) predictions of every model on every row
    in_bag: np.ndarray  # (B, n) bool, row drawn into bootstrap sample b
    resub: dict  # metrics of a model fitted & scored on the full sample
    oob_ensemble: dict  # metrics of per-row OOB-averaged predictions
    estimators: pd.DataFrame  # apparent / OOB / .632 / .632+ estimates
    stability: dict
    coefficients: pd.DataFrame | None = field(default=None)


def feature_names_of(model) -> list[str]:
    """Names of the columns the final estimator of a fitted pipeline sees."""
    cols = model.named_steps["select"].columns
    if cols is not None:
        return list(cols)
    return list(model.named_steps["prep"].get_feature_names_out())


def _fit_predict(pipeline, X: pd.DataFrame, y: np.ndarray, idx: np.ndarray):
    model = clone(pipeline)
    model.fit(X.iloc[idx], y[idx])
    proba = model.predict_proba(X)[:, 1].astype(np.float32)
    coef = None
    est = model.named_steps["model"]
    if hasattr(est, "coef_"):
        names = feature_names_of(model)
        coef = pd.Series(est.coef_.ravel(), index=names)
    return proba, coef


def _632_plus(err_apparent: float, err_oob: float, gamma: float) -> tuple[float, float]:
    """Efron & Tibshirani (1997) .632 and .632+ estimates of prediction error."""
    e632 = 0.368 * err_apparent + 0.632 * err_oob
    err1 = min(err_oob, gamma)
    if err1 > err_apparent and gamma > err_apparent:
        r = (err1 - err_apparent) / (gamma - err_apparent)
    else:
        r = 0.0
    r = float(np.clip(r, 0, 1))
    w = 0.632 / (1 - 0.368 * r)
    e632p = (1 - w) * err_apparent + w * err1
    return float(e632), float(e632p)


def bootstrap_oob_study(
    name: str,
    pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    n_boot: int,
    threshold: float = 0.5,
    seed: int = 0,
    n_jobs: int = -1,
) -> BootstrapStudy:
    y = np.asarray(y).astype(int)
    n = len(y)
    rng = np.random.default_rng(seed)
    draws = [rng.integers(0, n, n) for _ in range(n_boot)]
    results = Parallel(n_jobs=n_jobs)(delayed(_fit_predict)(pipeline, X, y, idx) for idx in draws)
    proba = np.vstack([r[0] for r in results])
    in_bag = np.zeros((n_boot, n), dtype=bool)
    for b, idx in enumerate(draws):
        in_bag[b, idx] = True

    rows = []
    for b in range(n_boot):
        oob = ~in_bag[b]
        m = compute_metrics(y[oob], proba[b, oob], threshold)
        m["oob_fraction"] = float(oob.mean())
        rows.append(m)
    per_model = pd.DataFrame(rows)

    # Leave-one-out bootstrap: average each row's prediction over the models
    # for which it was out-of-bag (Efron's Err^(1) building block).
    oob_mask = ~in_bag
    counts = oob_mask.sum(axis=0)
    covered = counts > 0
    oob_avg = np.where(oob_mask, proba, 0).sum(axis=0)[covered] / counts[covered]
    oob_ensemble = compute_metrics(y[covered], oob_avg, threshold)
    oob_ensemble["coverage"] = float(covered.mean())

    # Per-row OOB misclassification error averaged over its OOB models (Err1).
    wrong = ((proba >= threshold).astype(int) != y[None, :]) & oob_mask
    err1 = float(np.mean(wrong.sum(axis=0)[covered] / counts[covered]))

    full_proba, _ = _fit_predict(pipeline, X, y, np.arange(n))
    resub = compute_metrics(y, full_proba, threshold)

    p1 = y.mean()
    q1 = float(np.mean(full_proba >= threshold))
    gamma_err = p1 * (1 - q1) + (1 - p1) * q1
    e632, e632p = _632_plus(1 - resub["accuracy"], err1, gamma_err)

    # Same estimators for the ranking loss 1 - AUC (no-information AUC = 0.5).
    auc_loss_oob = 1 - float(per_model["roc_auc"].mean())
    a632, a632p = _632_plus(1 - resub["roc_auc"], auc_loss_oob, 0.5)

    estimators = pd.DataFrame(
        {
            "misclassification_error": {
                "apparent (resubstitution)": 1 - resub["accuracy"],
                "OOB / leave-one-out bootstrap": err1,
                ".632": e632,
                ".632+": e632p,
                "no-information rate": gamma_err,
            },
            "one_minus_auc": {
                "apparent (resubstitution)": 1 - resub["roc_auc"],
                "OOB / leave-one-out bootstrap": auc_loss_oob,
                ".632": a632,
                ".632+": a632p,
                "no-information rate": 0.5,
            },
        }
    )

    decisions = proba >= threshold
    share_flagged = decisions.mean(axis=0)
    stability = {
        "mean_prediction_sd": float(proba.std(axis=0).mean()),
        "median_prediction_sd": float(np.median(proba.std(axis=0))),
        "p95_prediction_sd": float(np.quantile(proba.std(axis=0), 0.95)),
        "share_rows_with_decision_flip": float(np.mean((share_flagged > 0) & (share_flagged < 1))),
        "share_rows_flip_over_10pct": float(np.mean((share_flagged > 0.1) & (share_flagged < 0.9))),
        "oob_auc_cv": float(per_model["roc_auc"].std() / per_model["roc_auc"].mean()),
    }

    coefficients = None
    coefs = [r[1] for r in results if r[1] is not None]
    if coefs:
        C = pd.DataFrame(coefs)
        lo, hi = C.quantile(0.025), C.quantile(0.975)
        coefficients = pd.DataFrame(
            {
                "mean": C.mean(),
                "sd": C.std(),
                "ci_low": lo,
                "ci_high": hi,
                "sign_stability": np.maximum((C > 0).mean(), (C < 0).mean()),
                "ci_excludes_zero": (lo > 0) | (hi < 0),
            }
        ).sort_values("mean", key=np.abs, ascending=False)

    return BootstrapStudy(
        name=name,
        per_model=per_model,
        proba=proba,
        in_bag=in_bag,
        resub=resub,
        oob_ensemble=oob_ensemble,
        estimators=estimators,
        stability=stability,
        coefficients=coefficients,
    )
