"""Cross-validation strategies and their stability / variance comparison.

Three complementary questions are answered:

1. *Within one run*, how much do fold scores vary (fold-level SD) and how well
   does each scheme preserve the 18 % default rate in every fold?
2. *Across re-shuffles*, how much does the CV **estimate itself** move when only
   the random partition changes (estimator variance)? A reliable scheme gives
   the same answer regardless of the seed.
3. *Against the truth*: on small samples (where LOOCV is affordable) how far is
   each scheme's estimate from the model's real performance, measured on a large
   independent set (bias and RMSE)?

A forward-chaining ``TimeSeriesSplit`` on loans ordered by issue date tests
whether temporal dependence (vintage effects) changes the conclusions.
"""

from __future__ import annotations

import time
from typing import Iterable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import (
    KFold,
    LeaveOneOut,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)

from .metrics import compute_metrics


def _fit_score(pipeline, X, y, train_idx, test_idx, threshold):
    t0 = time.perf_counter()
    model = clone(pipeline)
    model.fit(X.iloc[train_idx], y[train_idx])
    proba = model.predict_proba(X.iloc[test_idx])[:, 1]
    elapsed = time.perf_counter() - t0
    m = compute_metrics(y[test_idx], proba, threshold)
    m.update(
        n_train=len(train_idx),
        n_test=len(test_idx),
        train_pos_rate=float(y[train_idx].mean()),
        test_pos_rate=float(y[test_idx].mean()),
        fit_seconds=elapsed,
    )
    return test_idx, proba, m


def evaluate_splits(
    pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    splits: Iterable[tuple[np.ndarray, np.ndarray]],
    threshold: float = 0.5,
    n_jobs: int = -1,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Fit/score on every (train, test) split.

    Returns per-fold metrics and pooled out-of-fold probabilities (NaN for rows
    never in a test fold; for repeated schemes the last repeat wins).
    """
    y = np.asarray(y).astype(int)
    splits = list(splits)
    out = Parallel(n_jobs=n_jobs)(
        delayed(_fit_score)(pipeline, X, y, tr, te, threshold) for tr, te in splits
    )
    folds = pd.DataFrame([o[2] for o in out])
    folds.index.name = "fold"
    oof = np.full(len(y), np.nan)
    for te, proba, _ in out:
        oof[te] = proba
    return folds, oof


def cv_splitters(seed: int) -> dict[str, object]:
    return {
        "KFold (k=5)": KFold(5, shuffle=True, random_state=seed),
        "KFold (k=10)": KFold(10, shuffle=True, random_state=seed),
        "Stratified KFold (k=5)": StratifiedKFold(5, shuffle=True, random_state=seed),
        "Stratified KFold (k=10)": StratifiedKFold(10, shuffle=True, random_state=seed),
    }


def summarize_folds(folds: pd.DataFrame, metrics=("roc_auc", "pr_auc", "f1", "recall", "brier")) -> dict:
    from scipy import stats

    k = len(folds)
    row = {"n_folds": k}
    for m in metrics:
        vals = folds[m].dropna()
        mean, sd = vals.mean(), vals.std(ddof=1)
        half = stats.t.ppf(0.975, max(len(vals) - 1, 1)) * sd / np.sqrt(len(vals))
        row[f"{m}_mean"] = mean
        row[f"{m}_sd"] = sd
        row[f"{m}_cv_pct"] = 100 * sd / mean if mean else np.nan
        row[f"{m}_ci_low"] = mean - half
        row[f"{m}_ci_high"] = mean + half
    row["fold_pos_rate_sd"] = folds["test_pos_rate"].std(ddof=1)
    row["fold_pos_rate_range"] = folds["test_pos_rate"].max() - folds["test_pos_rate"].min()
    row["total_fit_seconds"] = folds["fit_seconds"].sum()
    return row


def compare_cv_strategies(
    pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    issue_dates: pd.Series,
    seed: int,
    n_jobs: int = -1,
    n_time_splits: int = 5,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Single run of every strategy on the same data; returns summary + fold tables."""
    y = np.asarray(y).astype(int)
    fold_tables: dict[str, pd.DataFrame] = {}
    for name, splitter in cv_splitters(seed).items():
        folds, _ = evaluate_splits(pipeline, X, y, splitter.split(X, y), n_jobs=n_jobs)
        fold_tables[name] = folds

    # Forward chaining in issue-date order: train on the past, test on the future.
    order = np.argsort(pd.to_datetime(issue_dates).to_numpy(), kind="mergesort")
    tss = TimeSeriesSplit(n_splits=n_time_splits)
    splits = [(order[tr], order[te]) for tr, te in tss.split(order)]
    folds, _ = evaluate_splits(pipeline, X, y, splits, n_jobs=n_jobs)
    dates = pd.to_datetime(issue_dates).to_numpy()
    folds["test_period"] = [
        f"{pd.Timestamp(dates[te].min()):%Y-%m} to {pd.Timestamp(dates[te].max()):%Y-%m}" for _, te in splits
    ]
    folds["train_period_end"] = [f"{pd.Timestamp(dates[tr].max()):%Y-%m}" for tr, _ in splits]
    fold_tables[f"TimeSeriesSplit (k={n_time_splits})"] = folds

    summary = pd.DataFrame({name: summarize_folds(f) for name, f in fold_tables.items()}).T
    return summary, fold_tables


def cv_estimator_variance(
    pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    seed: int,
    n_repeats: int,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Re-run each shuffled scheme with `n_repeats` seeds; one row per (scheme, repeat)."""
    y = np.asarray(y).astype(int)
    jobs = []
    for r in range(n_repeats):
        for name, splitter in cv_splitters(seed + 1000 + r).items():
            for f, (tr, te) in enumerate(splitter.split(X, y)):
                jobs.append((name, r, f, tr, te))
    out = Parallel(n_jobs=n_jobs)(
        delayed(_fit_score)(pipeline, X, y, tr, te, 0.5) for _, _, _, tr, te in jobs
    )
    rows = []
    for (name, r, f, _, _), (_, _, m) in zip(jobs, out):
        rows.append({"scheme": name, "repeat": r, "fold": f, **m})
    folds = pd.DataFrame(rows)
    per_repeat = (
        folds.groupby(["scheme", "repeat"])
        .agg(
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_fold_sd=("roc_auc", "std"),
            pr_auc_mean=("pr_auc", "mean"),
            pr_auc_fold_sd=("pr_auc", "std"),
            f1_mean=("f1", "mean"),
            pos_rate_sd=("test_pos_rate", "std"),
            fit_seconds=("fit_seconds", "sum"),
        )
        .reset_index()
    )
    return per_repeat


def summarize_estimator_variance(per_repeat: pd.DataFrame) -> pd.DataFrame:
    g = per_repeat.groupby("scheme")
    return pd.DataFrame(
        {
            "repeats": g.size(),
            "roc_auc_estimate_mean": g["roc_auc_mean"].mean(),
            "roc_auc_estimate_sd_across_seeds": g["roc_auc_mean"].std(),
            "roc_auc_mean_fold_sd": g["roc_auc_fold_sd"].mean(),
            "pr_auc_estimate_sd_across_seeds": g["pr_auc_mean"].std(),
            "pr_auc_mean_fold_sd": g["pr_auc_fold_sd"].mean(),
            "mean_fold_pos_rate_sd": g["pos_rate_sd"].mean(),
            "mean_seconds_per_run": g["fit_seconds"].mean(),
        }
    )


def loocv_bias_variance_study(
    pipeline,
    X_pool: pd.DataFrame,
    y_pool: np.ndarray,
    X_truth: pd.DataFrame,
    y_truth: np.ndarray,
    sample_size: int,
    replicates: int,
    seed: int,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """LOOCV vs k-fold on small samples, judged against a large independent truth set.

    For each replicate a fresh stratified sample of `sample_size` loans is drawn;
    the "true" performance is that of the model fitted on the whole sample and
    scored on the independent truth set. Each scheme's *pooled* out-of-fold
    estimate is compared with it (LOOCV folds hold one loan, so ranking metrics
    can only be computed on pooled predictions; pooled estimates are used for
    every scheme so the comparison is like-for-like).
    """
    y_pool = np.asarray(y_pool).astype(int)
    y_truth = np.asarray(y_truth).astype(int)
    rows = []
    for r in range(replicates):
        idx, _ = train_test_split(
            np.arange(len(y_pool)),
            train_size=sample_size,
            stratify=y_pool,
            random_state=seed + r,
        )
        Xs, ys = X_pool.iloc[idx], y_pool[idx]
        model = clone(pipeline).fit(Xs, ys)
        truth = compute_metrics(y_truth, model.predict_proba(X_truth)[:, 1])
        schemes = {
            "LOOCV": LeaveOneOut(),
            **cv_splitters(seed + 10_000 + r),
        }
        for name, splitter in schemes.items():
            t0 = time.perf_counter()
            folds, oof = evaluate_splits(pipeline, Xs, ys, splitter.split(Xs, ys), n_jobs=n_jobs)
            seconds = time.perf_counter() - t0
            pooled = compute_metrics(ys, oof)
            rows.append(
                {
                    "replicate": r,
                    "scheme": name,
                    "n_fits": len(folds),
                    "wall_seconds": seconds,
                    "est_roc_auc": pooled["roc_auc"],
                    "est_pr_auc": pooled["pr_auc"],
                    "est_brier": pooled["brier"],
                    "true_roc_auc": truth["roc_auc"],
                    "true_pr_auc": truth["pr_auc"],
                    "true_brier": truth["brier"],
                    "fold_brier_sd": folds["brier"].std(ddof=1),
                }
            )
    out = pd.DataFrame(rows)
    for m in ("roc_auc", "pr_auc", "brier"):
        out[f"err_{m}"] = out[f"est_{m}"] - out[f"true_{m}"]
    return out


def summarize_loocv_study(study: pd.DataFrame) -> pd.DataFrame:
    g = study.groupby("scheme")
    return pd.DataFrame(
        {
            "fits_per_run": g["n_fits"].first(),
            "mean_wall_seconds": g["wall_seconds"].mean(),
            "roc_auc_bias": g["err_roc_auc"].mean(),
            "roc_auc_rmse": g["err_roc_auc"].apply(lambda e: float(np.sqrt(np.mean(e**2)))),
            "roc_auc_estimate_sd": g["est_roc_auc"].std(),
            "brier_bias": g["err_brier"].mean(),
            "brier_rmse": g["err_brier"].apply(lambda e: float(np.sqrt(np.mean(e**2)))),
        }
    ).sort_values("roc_auc_rmse")
