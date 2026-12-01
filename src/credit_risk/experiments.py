"""End-to-end study, organised as the seven steps of the case-study brief.

Each ``stage_*`` function consumes the shared context ``ctx`` (data, split and
the decisions taken by earlier stages), writes its tables/figures to
``reports/`` and returns a results dict. :func:`run_stage` caches results so a
rerun (or the notebook) can reuse them; delete ``reports/cache`` to recompute.

Data roles (all disjoint):

* ``test``       20 % stratified hold-out - used once, in the final stage.
* ``selection``  dev sample for imputation choice + feature selection.
* ``experiment`` dev sample for CV-strategy, resampling and model comparison.
* ``holdout_pool`` remaining dev rows (truth set for the LOOCV study).
* ``dev``        all development rows - final model fit + threshold choice.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, train_test_split

from . import plotting as P
from .bootstrap import bootstrap_metric_cis, bootstrap_oob_study
from .config import Config
from .data import class_balance_report, load_modeling_data, make_split
from .error_analysis import (
    calibration_table,
    confusion_table,
    cost_model_summary,
    dollar_cost_of_errors,
    error_profile,
    high_confidence_errors,
    risk_decile_table,
    segment_error_rates,
)
from .features import NUMERIC_FEATURES, DomainFeatureEngineer, build_preprocessor
from .metrics import CostModel, compute_metrics, metric_functions, threshold_sweep
from .models import MODEL_LABELS, make_pipeline
from .resampling import METHOD_ORDER, imbalance_treatments, resampled_class_counts, run_resampling_study
from .selection import select_features
from .stats_tests import (
    corrected_resampled_ttest,
    delong_auc_ci,
    delong_test,
    friedman_nemenyi,
    mcnemar_test,
)
from .validation import (
    compare_cv_strategies,
    cv_estimator_variance,
    evaluate_splits,
    loocv_bias_variance_study,
    summarize_estimator_variance,
    summarize_loocv_study,
)

log = logging.getLogger(__name__)

SUMMARY_METRICS = ["roc_auc", "pr_auc", "f1", "precision", "recall", "g_mean", "balanced_accuracy", "mcc", "brier"]


# ------------------------------------------------------------------ utilities


def _table(cfg: Config, df: pd.DataFrame, name: str, index: bool = True) -> pd.DataFrame:
    cfg.tables_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.tables_dir / f"{name}.csv", index=index, float_format="%.6g")
    return df


def _fig(cfg: Config, name: str) -> Path:
    return cfg.figures_dir / f"{name}.png"


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, float) and np.isnan(o):
        return None
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.DataFrame):
        return _jsonable(o.to_dict(orient="index"))
    if isinstance(o, pd.Series):
        return _jsonable(o.to_dict())
    if isinstance(o, Path):
        return str(o)
    return o


def plot_resampling(cfg: Config, ctx: dict, r: dict) -> None:
    summary = r["summary"]
    cols = ["roc_auc", "pr_auc", "f1", "precision", "recall", "g_mean", "mcc", "brier", "log_loss"]
    for model in ("logreg", "hgb"):
        view = summary.loc[model].reindex(METHOD_ORDER)
        view = view[[f"{c}_mean" for c in cols]].rename(columns=lambda c: c.removesuffix("_mean"))
        n_folds = cfg.resampling_splits * cfg.resampling_repeats
        P.plot_resampling_heatmap(view, cols, _fig(cfg, f"05_resampling_heatmap_{model}"),
                                  f"Resampling methods - {MODEL_LABELS[model]} (mean of {n_folds} folds)")
        P.plot_precision_recall_tradeoff(view, _fig(cfg, f"05_resampling_pr_tradeoff_{model}"),
                                         f"Precision vs recall at threshold 0.5 - {MODEL_LABELS[model]}")
        for metric in ("pr_auc", "f1"):
            fr = r["friedman"][f"{model}:{metric}"]
            P.plot_rank_cd(pd.Series(fr["mean_ranks"]), fr["nemenyi_cd"], _fig(cfg, f"05_resampling_ranks_{model}_{metric}"),
                           f"Friedman/Nemenyi ranks - {MODEL_LABELS[model]}, {metric.replace('_', '-').upper()} "
                           f"(Friedman p={fr['p_value']:.2g})")


def plot_final(cfg: Config, ctx: dict, r: dict) -> None:
    best = MODEL_LABELS[ctx["best_model"]]
    yt = ctx["data"].y.to_numpy()[ctx["split"].test]
    cost = CostModel(fn_cost=r["cost_model"]["fn_cost_usd"], fp_cost=r["cost_model"]["fp_cost_usd"])
    t_f1, t_cost = r["decisions"]["t_f1"], r["decisions"]["t_cost"]
    sweep = threshold_sweep(yt, r["test_proba"][best], np.linspace(0.02, 0.98, 97), cost)
    P.plot_threshold_sweep(sweep, {"0.5 (default)": 0.5, f"F1-optimal {t_f1:.3f}": t_f1, f"cost-optimal {t_cost:.3f}": t_cost},
                           _fig(cfg, "09_threshold_sweep"))


# Figures drawn from (possibly cached) stage results, so they can be restyled without recomputing.
PLOTTERS = {"resampling": plot_resampling, "final": plot_final}


def run_stage(cfg: Config, name: str, fn: Callable[[Config, dict], dict], ctx: dict, use_cache: bool = True) -> dict:
    cache = cfg.output_dir / "cache" / f"{name}.joblib"
    if use_cache and cache.is_file():
        log.info("[%s] loaded from cache", name)
        res = joblib.load(cache)
    else:
        t0 = time.perf_counter()
        log.info("[%s] running", name)
        res = fn(cfg, ctx)
        res["_seconds"] = time.perf_counter() - t0
        cache.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(res, cache, compress=3)
        log.info("[%s] done in %.1fs", name, res["_seconds"])
    ctx.setdefault("results", {})[name] = res
    ctx.update(res.get("decisions", {}))
    if name in PLOTTERS:
        P.set_style()
        PLOTTERS[name](cfg, ctx, res)
    return res


def _fold_summary(folds: pd.DataFrame, by: list[str], metrics=SUMMARY_METRICS) -> pd.DataFrame:
    g = folds.groupby(by)[list(metrics)]
    mean = g.mean().add_suffix("_mean")
    sd = g.std(ddof=1).add_suffix("_sd")
    out = pd.concat([mean, sd], axis=1)
    return out[[c for m in metrics for c in (f"{m}_mean", f"{m}_sd")]]


def _xy(ctx: dict, rows: np.ndarray):
    md = ctx["data"]
    return md.X.iloc[rows], md.y.to_numpy()[rows]


# --------------------------------------------------------- step 1: collection


def load_context(cfg: Config) -> dict:
    P.set_style()
    cfg.ensure_dirs()
    md = load_modeling_data(cfg)
    split = make_split(md.y, cfg)
    return {"data": md, "split": split}


def stage_data(cfg: Config, ctx: dict) -> dict:
    md, sp = ctx["data"], ctx["split"]
    balance = _table(cfg, class_balance_report(md.y), "01_class_balance")
    P.plot_class_balance(md.y, md.meta["issue_date"], _fig(cfg, "01_class_balance"))
    P.plot_missingness(md.X, _fig(cfg, "01_missingness"))
    miss = md.X.isna().mean().sort_values(ascending=False)
    _table(cfg, miss.rename("missing_share").to_frame(), "01_missingness")
    by_year = md.y.groupby(md.meta["issue_date"].dt.year.to_numpy()).agg(["size", "mean"])
    by_year.columns = ["n_loans", "default_rate"]
    _table(cfg, by_year, "01_default_rate_by_year")
    roles = pd.DataFrame(
        {
            "rows": [len(sp.dev), len(sp.test), len(sp.selection), len(sp.experiment), len(sp.holdout_pool)],
            "default_rate": [md.y.iloc[i].mean() for i in (sp.dev, sp.test, sp.selection, sp.experiment, sp.holdout_pool)],
        },
        index=["development (80%)", "test hold-out (20%)", "selection sample", "experiment sample", "remaining dev pool"],
    )
    _table(cfg, roles, "01_data_roles")
    eng = DomainFeatureEngineer().transform(md.X.iloc[sp.selection])
    corr = eng[NUMERIC_FEATURES].corr(method="spearman")
    P.plot_correlation(corr, _fig(cfg, "03_feature_correlation"))
    pairs = (
        corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack().rename("spearman").reset_index()
        .assign(abs_r=lambda d: d["spearman"].abs()).sort_values("abs_r", ascending=False).head(15)
    )
    _table(cfg, pairs, "03_top_correlated_pairs", index=False)
    return {
        "n_resolved_loans": len(md.y),
        "n_raw_features": md.X.shape[1],
        "default_rate": float(md.y.mean()),
        "imbalance_ratio": float((1 - md.y.mean()) / md.y.mean()),
        "issue_date_range": [str(md.meta["issue_date"].min().date()), str(md.meta["issue_date"].max().date())],
        "class_balance": balance,
        "roles": roles,
        "by_year": by_year,
        "top_correlated_pairs": pairs,
    }


# ------------------------------------------------------ step 2: preprocessing


def _masking_rmse(X: pd.DataFrame, seed: int, frac: float = 0.10) -> pd.DataFrame:
    """Hide 10 % of observed numeric values and score each imputer's reconstruction."""
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
    from sklearn.linear_model import BayesianRidge
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(seed)
    eng = DomainFeatureEngineer().transform(X)[NUMERIC_FEATURES]
    # When a raw value is missing, every feature derived from it is missing too.
    # Masking only the raw column would let an imputer invert the deterministic
    # derived features (e.g. dti from dti_with_new_loan) - an unrealistic leak.
    derived = {
        "revol_util": ["dti_x_revol_util", "inq_x_revol_util"],
        "emp_length_years": [],
        "log_tot_cur_bal": [],
        "log_total_rev_hi_lim": ["revol_util_calc"],
        "credit_age_months": [],
        "dti": ["dti_with_new_loan", "dti_x_revol_util"],
        "log_annual_inc": ["loan_to_income", "installment_to_income", "dti_with_new_loan",
                           "revol_bal_to_income", "lti_x_int_rate"],
        "int_rate": ["int_rate_x_term", "lti_x_int_rate"],
    }
    targets = list(derived)
    scaler = StandardScaler().fit(eng)
    Z = pd.DataFrame(scaler.transform(eng), columns=eng.columns)
    masked = Z.copy()
    hidden = {}
    for c in targets:
        obs = np.flatnonzero(Z[c].notna().to_numpy())
        pick = rng.choice(obs, size=int(frac * len(obs)), replace=False)
        hidden[c] = pick
        for col in [c, *derived[c]]:
            masked.iloc[pick, masked.columns.get_loc(col)] = np.nan
    imputers = {
        "median": SimpleImputer(strategy="median"),
        "mean": SimpleImputer(strategy="mean"),
        "knn": KNNImputer(n_neighbors=5, weights="distance"),
        "iterative": IterativeImputer(BayesianRidge(), max_iter=10, random_state=seed, skip_complete=True),
    }
    rows = {}
    for name, imp in imputers.items():
        filled = pd.DataFrame(imp.fit_transform(masked), columns=Z.columns)
        rows[name] = {
            c: float(np.sqrt(np.mean((filled[c].to_numpy()[idx] - Z[c].to_numpy()[idx]) ** 2)))
            for c, idx in hidden.items()
        }
    out = pd.DataFrame(rows).T
    out["mean_rmse"] = out.mean(axis=1)
    return out


def stage_imputation(cfg: Config, ctx: dict) -> dict:
    sp = ctx["split"]
    rows = sp.selection[: cfg.imputation_sample]
    X, y = _xy(ctx, rows)
    splits = list(StratifiedKFold(5, shuffle=True, random_state=cfg.seed).split(X, y))
    tables = {}
    for imp in ["median", "mean", "knn", "iterative"]:
        pipe = make_pipeline("logreg", imputer=imp, class_weight="balanced", seed=cfg.seed)
        # KNN imputation materialises ~1 GB distance blocks per fit: limit parallelism.
        jobs = 1 if imp == "knn" else cfg.n_jobs
        folds, _ = evaluate_splits(pipe, X, y, splits, n_jobs=jobs)
        tables[imp] = folds
    # Proper multiple imputation: m stochastic MICE draws, one model per draw,
    # predictions pooled (averaged) per test fold.
    mice_rows = []
    for f, (tr, te) in enumerate(splits):
        jobs = [(m, tr, te) for m in range(cfg.mice_imputations)]
        from joblib import Parallel, delayed

        def _one(m, tr, te):
            pipe = make_pipeline("logreg", imputer="mice", class_weight="balanced", seed=cfg.seed + 101 * m)
            t0 = time.perf_counter()
            pipe.fit(X.iloc[tr], y[tr])
            return pipe.predict_proba(X.iloc[te])[:, 1], time.perf_counter() - t0

        out = Parallel(n_jobs=cfg.n_jobs)(delayed(_one)(m, tr, te) for m, tr, te in jobs)
        pooled = np.mean([o[0] for o in out], axis=0)
        met = compute_metrics(y[te], pooled)
        met["fit_seconds"] = sum(o[1] for o in out)
        met["test_pos_rate"] = float(y[te].mean())
        mice_rows.append(met)
    tables[f"mice (m={cfg.mice_imputations}, pooled)"] = pd.DataFrame(mice_rows)

    folds = pd.concat({k: v for k, v in tables.items()}, names=["imputer", "fold"]).reset_index()
    _table(cfg, folds, "02_imputation_folds", index=False)
    summary = _fold_summary(folds, ["imputer"], ["roc_auc", "pr_auc", "brier", "f1"])
    summary["fit_seconds_per_fold"] = folds.groupby("imputer")["fit_seconds"].mean()
    n_tr, n_te = len(splits[0][0]), len(splits[0][1])
    base = tables["median"]["pr_auc"].to_numpy()
    tests = {}
    for name, t in tables.items():
        if name == "median":
            continue
        tests[name] = corrected_resampled_ttest(t["pr_auc"].to_numpy(), base, n_tr, n_te).as_dict()
    tests_df = pd.DataFrame(tests).T
    summary = summary.join(tests_df[["mean_diff", "p_value"]].rename(columns={"mean_diff": "pr_auc_diff_vs_median", "p_value": "p_vs_median"}))
    _table(cfg, summary, "02_imputation_summary")

    # Decision rule (fixed before seeing results): keep median imputation unless
    # a single-pipeline alternative is significantly better on PR-AUC (corrected
    # t-test p < 0.05). KNN (~90 s per fit on 20k rows) and pooled MICE (m fits
    # per model) are evaluated here but are too costly to carry into the
    # hundreds of fits of later stages, so only mean / iterative may replace it.
    eligible = summary.loc[[i for i in summary.index if i in ("mean", "iterative")]]
    better = eligible[(eligible["p_vs_median"] < 0.05) & (eligible["pr_auc_diff_vs_median"] > 0)]
    chosen = str(better["pr_auc_diff_vs_median"].idxmax()) if len(better) else "median"

    plot_df = summary.assign(lo=lambda d: d["pr_auc_mean"] - d["pr_auc_sd"], hi=lambda d: d["pr_auc_mean"] + d["pr_auc_sd"])
    P.plot_interval_rows(plot_df, "pr_auc_mean", "lo", "hi", "Imputation methods: 5-fold PR-AUC (mean +/- SD)",
                         "PR-AUC (logistic regression, class-weighted)", _fig(cfg, "02_imputation"))
    return {"summary": summary, "decisions": {"imputer": chosen}}


def stage_imputation_masking(cfg: Config, ctx: dict) -> dict:
    """Direct imputation-quality check: hide 10 % of observed values, score reconstruction."""
    X, _ = _xy(ctx, ctx["split"].selection[:5000])
    rmse = _table(cfg, _masking_rmse(X, cfg.seed), "02_imputation_masking_rmse")
    return {"masking_rmse": rmse}


# ------------------------------------------------- step 3: feature extraction


def stage_selection(cfg: Config, ctx: dict) -> dict:
    sp = ctx["split"]
    Xs, ys = _xy(ctx, sp.selection)
    res = select_features(Xs, ys, imputer=ctx["imputer"], seed=cfg.seed, n_jobs=cfg.n_jobs)
    _table(cfg, res.table, "03_feature_selection")
    _table(cfg, res.rfecv_curve, "03_rfecv_curve", index=False)
    P.plot_feature_selection(res.table, res.lasso_path, res.rfecv_curve, res.lasso_C, _fig(cfg, "03_feature_selection"))

    # Validate the selected subsets on the (disjoint) experiment sample.
    Xe, ye = _xy(ctx, sp.experiment)
    t = res.table
    subsets = {
        "All engineered features": None,
        "Consensus (>=2 of 3 methods)": res.selected,
        "RFECV only": t.index[t["vote_rfe"]].tolist(),
        "LASSO only": t.index[t["vote_lasso"]].tolist(),
        f"Mutual information top {res.mi_top_k}": t.index[t["vote_mi"]].tolist(),
    }
    splits = list(StratifiedKFold(5, shuffle=True, random_state=cfg.seed).split(Xe, ye))
    rows = []
    for name, feats in subsets.items():
        pipe = make_pipeline("logreg", features=feats, imputer=ctx["imputer"], class_weight="balanced", seed=cfg.seed)
        folds, _ = evaluate_splits(pipe, Xe, ye, splits, n_jobs=cfg.n_jobs)
        rows.append({"subset": name, "n_features": len(feats) if feats else int(len(t)),
                     **{f"{m}_mean": folds[m].mean() for m in ("roc_auc", "pr_auc", "brier")},
                     **{f"{m}_sd": folds[m].std() for m in ("roc_auc", "pr_auc")}})
    validation = _table(cfg, pd.DataFrame(rows).set_index("subset"), "03_subset_validation")
    return {
        "table": res.table,
        "selected": res.selected,
        "lasso_C": res.lasso_C,
        "rfecv_n": int(t["vote_rfe"].sum()),
        "lasso_n": int(t["vote_lasso"].sum()),
        "mi_top_k": res.mi_top_k,
        "validation": validation,
        "decisions": {"features": res.selected},
    }


# ----------------------------------------------- step 4: cross-validation


def stage_cv(cfg: Config, ctx: dict) -> dict:
    sp, md = ctx["split"], ctx["data"]
    Xe, ye = _xy(ctx, sp.experiment)
    pipe = make_pipeline("logreg", features=ctx["features"], imputer=ctx["imputer"], class_weight="balanced", seed=cfg.seed)

    summary, folds = compare_cv_strategies(pipe, Xe, ye, md.meta["issue_date"].iloc[sp.experiment], cfg.seed, cfg.n_jobs)
    _table(cfg, summary, "04_cv_single_run_summary")
    for name, f in folds.items():
        _table(cfg, f, "04_cv_folds_" + name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("=", ""))
    P.plot_cv_folds(folds, "roc_auc", _fig(cfg, "04_cv_fold_auc"), "ROC-AUC of every fold, by CV strategy (experiment sample)")
    P.plot_cv_folds(folds, "pr_auc", _fig(cfg, "04_cv_fold_prauc"), "PR-AUC of every fold, by CV strategy (experiment sample)")
    tss_name = [k for k in folds if k.startswith("TimeSeries")][0]
    P.plot_time_series_folds(folds[tss_name], _fig(cfg, "04_cv_time_series"))

    per_repeat = cv_estimator_variance(pipe, Xe, ye, cfg.seed, cfg.cv_seed_repeats, cfg.n_jobs)
    _table(cfg, per_repeat, "04_cv_seed_repeats", index=False)
    variance = _table(cfg, summarize_estimator_variance(per_repeat), "04_cv_estimator_variance")
    P.plot_estimator_variance(variance, _fig(cfg, "04_cv_estimator_variance"))

    # LOOCV: affordable only on small samples. Truth = large independent dev rows.
    pool_idx = sp.holdout_pool
    truth_rows, rest = train_test_split(
        pool_idx, train_size=min(cfg.loocv_truth_size, len(pool_idx) // 2),
        stratify=md.y.iloc[pool_idx], random_state=cfg.seed + 7,
    )
    Xt, yt = _xy(ctx, truth_rows)
    Xp, yp = _xy(ctx, rest)
    loocv = loocv_bias_variance_study(pipe, Xp, yp, Xt, yt, cfg.loocv_sample, cfg.loocv_replicates, cfg.seed, cfg.n_jobs)
    _table(cfg, loocv, "04_loocv_study", index=False)
    loocv_summary = _table(cfg, summarize_loocv_study(loocv), "04_loocv_summary")
    P.plot_loocv_study(loocv, _fig(cfg, "04_loocv_study"))
    return {
        "single_run": summary,
        "time_series_folds": folds[tss_name],
        "estimator_variance": variance,
        "loocv_summary": loocv_summary,
        "loocv_study": loocv,
    }


# ------------------------------------------------------ step 5: resampling


def stage_resampling(cfg: Config, ctx: dict) -> dict:
    sp = ctx["split"]
    Xe, ye = _xy(ctx, sp.experiment)
    folds = run_resampling_study(
        Xe, ye, ctx["features"], models=("logreg", "hgb"), imputer=ctx["imputer"],
        n_splits=cfg.resampling_splits, n_repeats=cfg.resampling_repeats, seed=cfg.seed,
        hgb_max_iter=cfg.hgb_max_iter, hgb_learning_rate=cfg.hgb_learning_rate, n_jobs=cfg.n_jobs,
    )
    _table(cfg, folds, "05_resampling_folds", index=False)
    summary = _fold_summary(folds, ["model", "method"], SUMMARY_METRICS + ["log_loss"])
    summary["fit_seconds_mean"] = folds.groupby(["model", "method"])["fit_seconds"].mean()
    _table(cfg, summary, "05_resampling_summary")

    tr_sample = next(iter(StratifiedKFold(cfg.resampling_splits, shuffle=True, random_state=cfg.seed).split(Xe, ye)))[0]
    counts = _table(cfg, resampled_class_counts(Xe.iloc[tr_sample], ye[tr_sample], ctx["features"], ctx["imputer"], cfg.seed),
                    "05_resampled_class_counts")

    n = len(ye)
    n_te = n // cfg.resampling_splits
    stats_rows, friedman = [], {}
    for model in ("logreg", "hgb"):
        f = folds[folds["model"] == model]
        for metric in ("pr_auc", "roc_auc", "f1", "g_mean", "brier"):
            wide = f.pivot(index="fold", columns="method", values=metric)[METHOD_ORDER]
            res, ranks, cd = friedman_nemenyi(wide, higher_is_better=(metric != "brier"))
            friedman[f"{model}:{metric}"] = {"chi2": res.statistic, "p_value": res.p_value, "nemenyi_cd": cd,
                                             "mean_ranks": ranks.to_dict()}
            base = wide["None (baseline)"].to_numpy()
            for method in METHOD_ORDER[1:]:
                t = corrected_resampled_ttest(wide[method].to_numpy(), base, n - n_te, n_te)
                stats_rows.append({"model": model, "metric": metric, "method": method, "mean_diff_vs_baseline": t.detail["mean_diff"],
                                   "t": t.statistic, "p_value": t.p_value})
    tests = _table(cfg, pd.DataFrame(stats_rows), "05_resampling_vs_baseline_tests", index=False)
    fr = pd.DataFrame({k: {kk: vv for kk, vv in v.items() if kk != "mean_ranks"} for k, v in friedman.items()}).T
    _table(cfg, fr, "05_friedman_tests")

    # Pre-registered selection rule: the (model, treatment) with the highest
    # mean PR-AUC (threshold-free and appropriate under imbalance).
    pr = summary["pr_auc_mean"]
    best_model, best_method = pr.idxmax()
    best_f1 = summary["f1_mean"].idxmax()
    return {
        "summary": summary,
        "counts": counts,
        "tests": tests,
        "friedman": friedman,
        "best_by_pr_auc": (best_model, best_method),
        "best_by_f1_at_0.5": best_f1,
        "decisions": {"treatment": best_method},
    }


# ---------------------------------------------- model comparison (step 7 input)


def _pipe(ctx: dict, cfg: Config, model: str, treatment: str | None = None, seed: int | None = None, n_jobs=None):
    sampler, cw = imbalance_treatments(cfg.seed)[treatment or ctx["treatment"]]
    return make_pipeline(model, sampler=clone(sampler) if sampler is not None else None, features=ctx["features"],
                         imputer=ctx["imputer"], class_weight=cw, seed=cfg.seed if seed is None else seed,
                         hgb_max_iter=cfg.hgb_max_iter, hgb_learning_rate=cfg.hgb_learning_rate, n_jobs=n_jobs)


def stage_models(cfg: Config, ctx: dict) -> dict:
    sp = ctx["split"]
    Xe, ye = _xy(ctx, sp.experiment)
    splits = list(StratifiedKFold(10, shuffle=True, random_state=cfg.seed + 3).split(Xe, ye))
    tables = {}
    for model in ("logreg", "rf", "hgb"):
        folds, _ = evaluate_splits(_pipe(ctx, cfg, model, n_jobs=1), Xe, ye, splits, n_jobs=cfg.n_jobs)
        tables[MODEL_LABELS[model]] = folds
    folds = pd.concat(tables, names=["model", "fold"]).reset_index()
    _table(cfg, folds, "06_model_comparison_folds", index=False)
    summary = _table(cfg, _fold_summary(folds, ["model"]), "06_model_comparison_summary")
    n_te = len(splits[0][1])
    n_tr = len(splits[0][0])
    pairs = []
    names = list(tables)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            for metric in ("roc_auc", "pr_auc", "f1"):
                t = corrected_resampled_ttest(tables[names[i]][metric].to_numpy(), tables[names[j]][metric].to_numpy(), n_tr, n_te)
                pairs.append({"model_a": names[i], "model_b": names[j], "metric": metric,
                              "mean_diff_a_minus_b": t.detail["mean_diff"], "t": t.statistic, "p_value": t.p_value})
    tests = _table(cfg, pd.DataFrame(pairs), "06_model_pairwise_tests", index=False)
    best_label = summary["pr_auc_mean"].idxmax()
    best = {v: k for k, v in MODEL_LABELS.items()}[best_label]
    P.plot_cv_folds({k: v for k, v in tables.items()}, "pr_auc", _fig(cfg, "06_model_comparison_prauc"),
                    f"Model comparison: 10-fold stratified CV PR-AUC (treatment: {ctx['treatment']})")
    return {"summary": summary, "tests": tests, "decisions": {"best_model": best}}


# ------------------------------------------------------ step 6: bootstrap


def stage_bootstrap(cfg: Config, ctx: dict) -> dict:
    sp = ctx["split"]
    rng = np.random.default_rng(cfg.seed + 11)
    rows = np.sort(rng.choice(sp.experiment, size=min(cfg.bootstrap_train_size, len(sp.experiment)), replace=False))
    X, y = _xy(ctx, rows)
    studies = {}
    models = ["logreg"] + ([ctx["best_model"]] if ctx["best_model"] != "logreg" else [])
    for m in models:
        studies[MODEL_LABELS[m]] = bootstrap_oob_study(
            MODEL_LABELS[m], _pipe(ctx, cfg, m, n_jobs=1), X, y, cfg.n_bootstrap_models, threshold=0.5,
            seed=cfg.seed + 13, n_jobs=cfg.n_jobs,
        )
    per_model_ci = {}
    est_tables = {}
    for name, st in studies.items():
        _table(cfg, st.per_model, "07_bootstrap_oob_per_model_" + "".join(ch if ch.isalnum() else "_" for ch in name.lower()).strip("_"))
        q = st.per_model[["roc_auc", "pr_auc", "f1", "recall", "precision", "brier", "accuracy"]]
        per_model_ci[name] = pd.DataFrame({"mean": q.mean(), "sd": q.std(), "p2.5": q.quantile(0.025), "p97.5": q.quantile(0.975)})
        est_tables[name] = st.estimators
    ci_df = _table(cfg, pd.concat(per_model_ci, names=["model", "metric"]), "07_bootstrap_oob_distribution")
    est_df = _table(cfg, pd.concat(est_tables, names=["model", "estimator"]), "07_bootstrap_632_estimators")
    stab = _table(cfg, pd.DataFrame({n: s.stability for n, s in studies.items()}).T, "07_bootstrap_stability")
    oob_ens = _table(cfg, pd.DataFrame({n: s.oob_ensemble for n, s in studies.items()}).T, "07_bootstrap_oob_ensemble")
    P.plot_bootstrap_distributions(studies, _fig(cfg, "07_bootstrap_distributions"))
    coef = studies[MODEL_LABELS["logreg"]].coefficients
    _table(cfg, coef, "07_bootstrap_lr_coefficients")
    P.plot_coefficient_forest(coef, _fig(cfg, "07_bootstrap_lr_coefficients"))

    # Native random-forest OOB estimate on the same rows, for reference.
    # No resampler here: with synthetic rows in the training data the forest's
    # own OOB rows would include synthetic loans and the estimate would be invalid.
    rf = make_pipeline("rf", features=ctx["features"], imputer=ctx["imputer"], seed=cfg.seed, n_jobs=cfg.n_jobs).fit(X, y)
    rf_oob = float(rf.named_steps["model"].oob_score_)
    return {
        "oob_distribution": ci_df,
        "estimators_632": est_df,
        "stability": stab,
        "oob_ensemble": oob_ens,
        "lr_coefficients": coef,
        "rf_native_oob_accuracy": rf_oob,
        "rf_note": "built-in RandomForest OOB accuracy (no resampling, threshold 0.5) on the same rows",
        "n_rows": len(y),
        "n_models": cfg.n_bootstrap_models,
    }


# --------------------------------------- final model, test-set CIs, error analysis


def _choose_thresholds(y, p, cost: CostModel) -> dict:
    grid = np.round(np.linspace(0.02, 0.98, 481), 4)
    sw = threshold_sweep(y, p, grid, cost)
    return {
        "default_0.5": 0.5,
        "f1_optimal": float(grid[int(np.argmax(sw["f1"]))]),
        "cost_optimal": float(grid[int(np.argmin(sw["cost_per_loan"]))]),
    }


def stage_final(cfg: Config, ctx: dict) -> dict:
    md, sp = ctx["data"], ctx["split"]
    dev = sp.dev
    if cfg.final_dev_size and cfg.final_dev_size < len(dev):
        dev, _ = train_test_split(dev, train_size=cfg.final_dev_size, stratify=md.y.iloc[dev], random_state=cfg.seed)
    Xd, yd = _xy(ctx, dev)
    Xt, yt = _xy(ctx, sp.test)
    meta_d = md.meta.iloc[dev]
    cost = CostModel.from_outcomes(yd, meta_d["funded_amnt"], meta_d["total_pymnt"])

    candidates = {"best": ctx["best_model"], "reference": "logreg" if ctx["best_model"] != "logreg" else "hgb"}
    out = {"cost_model": cost_model_summary(cost)}
    preds, thresholds = {}, {}
    oof_splits = list(StratifiedKFold(5, shuffle=True, random_state=cfg.seed + 5).split(Xd, yd))
    for role, m in candidates.items():
        pipe = _pipe(ctx, cfg, m, n_jobs=1)
        # ~164k-row training folds: 3 in parallel keeps memory within ~8 GB.
        _, oof = evaluate_splits(pipe, Xd, yd, oof_splits, n_jobs=3)
        thresholds[m] = _choose_thresholds(yd, oof, cost)
        final = _pipe(ctx, cfg, m, n_jobs=cfg.n_jobs).fit(Xd, yd)  # all cores for the single refit
        preds[m] = final.predict_proba(Xt)[:, 1]
        if role == "best":
            joblib.dump(final, cfg.output_dir / "cache" / "final_model.joblib", compress=3)
            out["dev_oof_metrics"] = compute_metrics(yd, oof, thresholds[m]["f1_optimal"])
            out["dev_oof_proba"] = oof
    best = ctx["best_model"]
    ref = candidates["reference"]

    rows = []
    for m in (best, ref):
        for tname, t in thresholds[m].items():
            rows.append({"model": MODEL_LABELS[m], "threshold_rule": tname, "threshold": t,
                         **compute_metrics(yt, preds[m], t),
                         "cost_per_loan_usd": cost.expected_cost(yt, preds[m], t)})
    test_metrics = _table(cfg, pd.DataFrame(rows), "08_test_metrics", index=False)

    t_best = thresholds[best]["f1_optimal"]
    t_cost = thresholds[best]["cost_optimal"]
    ci, boots = bootstrap_metric_cis(yt, preds[best], metric_functions(t_best, cost), cfg.n_bootstrap_ci, cfg.ci_level,
                                     cfg.jackknife_groups, cfg.seed + 17)
    _table(cfg, ci, "08_test_bootstrap_ci_f1_threshold")
    ci_cost, _ = bootstrap_metric_cis(yt, preds[best], metric_functions(t_cost, cost), cfg.n_bootstrap_ci, cfg.ci_level,
                                      cfg.jackknife_groups, cfg.seed + 19)
    _table(cfg, ci_cost, "08_test_bootstrap_ci_cost_threshold")
    auc, lo, hi = delong_auc_ci(yt, preds[best], cfg.ci_level)
    P.plot_ci_comparison(ci.drop(index=["brier", "log_loss", "cost_per_loan_usd"], errors="ignore"), _fig(cfg, "08_test_ci"),
                         f"{MODEL_LABELS[best]} - test-set 95% CIs at F1-optimal threshold {t_best:.3f}")

    dl = delong_test(yt, preds[best], preds[ref]).as_dict()
    mc = {name: mcnemar_test(yt, preds[best] >= thresholds[best][name], preds[ref] >= thresholds[ref][name]).as_dict()
          for name in ("f1_optimal", "cost_optimal")}

    P.plot_roc_pr({MODEL_LABELS[best]: (yt, preds[best]), MODEL_LABELS[ref]: (yt, preds[ref])}, yt.mean(), _fig(cfg, "08_test_roc_pr"))
    out.update(
        test_metrics=test_metrics,
        thresholds={MODEL_LABELS[k]: v for k, v in thresholds.items()},
        ci_f1_threshold=ci,
        ci_cost_threshold=ci_cost,
        delong_auc_ci=(auc, lo, hi),
        delong_best_vs_ref=dl,
        mcnemar_best_vs_ref=mc,
        test_proba={MODEL_LABELS[best]: preds[best], MODEL_LABELS[ref]: preds[ref]},
        test_prevalence=float(yt.mean()),
        decisions={"t_f1": t_best, "t_cost": t_cost},
    )
    return out


def stage_errors(cfg: Config, ctx: dict) -> dict:
    md, sp = ctx["data"], ctx["split"]
    Xt, yt = _xy(ctx, sp.test)
    meta = md.meta.iloc[sp.test]
    fin = ctx["results"]["final"]
    best_label = MODEL_LABELS[ctx["best_model"]]
    p = fin["test_proba"][best_label]
    out = {}
    for tag, t in (("f1", ctx["t_f1"]), ("cost", ctx["t_cost"])):
        cm = _table(cfg, confusion_table(yt, p, t), f"09_confusion_{tag}_threshold")
        P.plot_confusion(cm, _fig(cfg, f"09_confusion_{tag}"), f"{best_label} - test set, threshold {t:.3f} ({tag}-optimal)")
        out[f"confusion_{tag}"] = cm
        out[f"dollars_{tag}"] = dollar_cost_of_errors(yt, p, t, meta["funded_amnt"].to_numpy(), meta["total_pymnt"].to_numpy())
    dollars = _table(cfg, pd.DataFrame({k: out[f"dollars_{k}"] for k in ("f1", "cost")}), "09_dollar_impact")
    t = ctx["t_f1"]
    seg = segment_error_rates(Xt, yt, p, t)
    for name, df in seg.items():
        _table(cfg, df, f"09_segment_errors_{name}")
    P.plot_segment_errors(seg["grade"], _fig(cfg, "09_segment_grade"), f"Error rates by LC grade (threshold {t:.3f})")
    P.plot_segment_errors(seg["purpose"].sort_values("n", ascending=False), _fig(cfg, "09_segment_purpose"),
                          f"Error rates by loan purpose (threshold {t:.3f})")
    P.plot_segment_errors(seg["issue_year"], _fig(cfg, "09_segment_year"), f"Error rates by issue year (threshold {t:.3f})")
    profile = _table(cfg, error_profile(Xt, yt, p, t), "09_error_profile")
    deciles = _table(cfg, risk_decile_table(yt, p), "09_risk_deciles")
    calib = {lbl: calibration_table(yt, pp) for lbl, pp in fin["test_proba"].items()}
    for lbl, c in calib.items():
        _table(cfg, c, "09_calibration_" + "".join(ch if ch.isalnum() else "_" for ch in lbl.lower()).strip("_"))
    P.plot_calibration(calib, _fig(cfg, "09_calibration"))
    hce = high_confidence_errors(yt, p)
    out.update(dollars=dollars, segments=seg, profile=profile, deciles=deciles, calibration=calib,
               high_confidence_errors=hce)
    return out


# ------------------------------------------------------------------ driver


STAGES: list[tuple[str, Callable]] = [
    ("data", stage_data),
    ("imputation", stage_imputation),
    ("imputation_masking", stage_imputation_masking),
    ("selection", stage_selection),
    ("cv", stage_cv),
    ("resampling", stage_resampling),
    ("models", stage_models),
    ("bootstrap", stage_bootstrap),
    ("final", stage_final),
    ("errors", stage_errors),
]


def export_summary(cfg: Config, ctx: dict) -> Path:
    skip = {"dev_oof_proba", "test_proba", "loocv_study", "table", "segments", "calibration"}
    payload = {
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in cfg.__dict__.items()},
        "decisions": {k: ctx.get(k) for k in ("imputer", "features", "treatment", "best_model", "t_f1", "t_cost")},
        "results": {s: {k: v for k, v in r.items() if k not in skip} for s, r in ctx.get("results", {}).items()},
    }
    path = cfg.output_dir / "results_summary.json"
    path.write_text(json.dumps(_jsonable(payload), indent=2, default=str))
    return path


def run_all(cfg: Config | None = None, use_cache: bool = True, only: list[str] | None = None) -> dict:
    cfg = cfg or Config.from_env()
    ctx = load_context(cfg)
    for name, fn in STAGES:
        if only and name not in only:
            # Skipped stages still contribute their cached decisions/results.
            if (cfg.output_dir / "cache" / f"{name}.joblib").is_file():
                run_stage(cfg, name, fn, ctx, use_cache=True)
            continue
        run_stage(cfg, name, fn, ctx, use_cache=use_cache and not only)
    export_summary(cfg, ctx)
    return ctx
