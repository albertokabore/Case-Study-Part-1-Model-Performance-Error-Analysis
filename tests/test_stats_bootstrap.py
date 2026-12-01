"""Metric, statistical-test and bootstrap tests on real Kaggle loans.

Real scores: LC's interest rate / sub-grade (assigned at origination) against
the real default outcome; each project function is compared with an
independent reference implementation.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar

from credit_risk.bootstrap import bca_interval, bootstrap_metric_cis, grouped_jackknife, percentile_interval
from credit_risk.metrics import ALL_METRICS, CostModel, compute_metrics, metric_functions, threshold_sweep
from credit_risk.stats_tests import (
    corrected_resampled_ttest,
    delong_auc_ci,
    delong_test,
    friedman_nemenyi,
    mcnemar_test,
)


def _proba(score):
    """Map a real score to [0, 1] by its empirical rank (monotone, keeps AUC)."""
    return stats.rankdata(score) / (len(score) + 1)


def test_threshold_metrics_match_sklearn(scored):
    y, p = scored["y"], _proba(scored["int_rate"])
    m = compute_metrics(y, p, threshold=0.7)
    pred = p >= 0.7
    assert m["precision"] == pytest.approx(precision_score(y, pred))
    assert m["recall"] == pytest.approx(recall_score(y, pred))
    assert m["f1"] == pytest.approx(f1_score(y, pred))
    assert m["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(y, pred))
    assert m["mcc"] == pytest.approx(matthews_corrcoef(y, pred))
    assert m["g_mean"] == pytest.approx(np.sqrt(m["recall"] * m["specificity"]))
    assert m["roc_auc"] == pytest.approx(roc_auc_score(y, scored["int_rate"]))


def test_threshold_sweep_matches_direct_counts(scored):
    y, p = scored["y"], _proba(scored["sub_grade_num"])
    t = np.array([0.3, 0.5, 0.8])
    sw = threshold_sweep(y, p, t)
    for i, th in enumerate(t):
        d = compute_metrics(y, p, th)
        assert sw["precision"][i] == pytest.approx(d["precision"])
        assert sw["recall"][i] == pytest.approx(d["recall"])


def test_cost_model_from_real_outcomes(scored):
    y, funded, paid = scored["y"], scored["funded"], scored["total_pymnt"]
    c = CostModel.from_outcomes(y, funded, paid)
    net = paid - funded
    assert c.fn_cost == pytest.approx(np.clip(-net[y == 1], 0, None).mean())
    assert c.fp_cost == pytest.approx(np.clip(net[y == 0], 0, None).mean())
    assert c.fn_cost > c.fp_cost > 0  # a default costs more than a forgone good loan
    assert c.bayes_threshold() == pytest.approx(c.fp_cost / (c.fp_cost + c.fn_cost))


def test_ci_metrics_include_probability_loss_and_business_cost(scored):
    from sklearn.metrics import log_loss

    y, p = scored["y"], _proba(scored["int_rate"])
    cost = CostModel.from_outcomes(y, scored["funded"], scored["total_pymnt"])
    fns = metric_functions(0.7, cost)
    assert set(ALL_METRICS) <= set(fns)
    assert fns["log_loss"](y, p) == pytest.approx(log_loss(y, p))
    fn = np.sum((y == 1) & (p < 0.7))
    fp = np.sum((y == 0) & (p >= 0.7))
    assert fns["cost_per_loan_usd"](y, p) == pytest.approx((fn * cost.fn_cost + fp * cost.fp_cost) / len(y))


def _fold_aucs(scored, names, n_splits=10):
    y = scored["y"]
    folds = StratifiedKFold(n_splits, shuffle=True, random_state=0).split(y, y)
    return pd.DataFrame([{n: roc_auc_score(y[te], scored[n][te]) for n in names} for _, te in folds])


def test_corrected_ttest_formula_and_conservativeness(scored):
    df = _fold_aucs(scored, ["int_rate", "sub_grade_num"])
    a, b = df["int_rate"].to_numpy(), df["sub_grade_num"].to_numpy()
    n_test = len(scored["y"]) // 10
    res = corrected_resampled_ttest(a, b, n_train=9 * n_test, n_test=n_test)
    d = a - b
    t_manual = d.mean() / np.sqrt((1 / 10 + 1 / 9) * d.var(ddof=1))
    assert res.statistic == pytest.approx(t_manual)
    assert res.p_value >= stats.ttest_rel(a, b).pvalue  # never less conservative than naive


def test_friedman_matches_scipy_and_ranks_real_signals(scored):
    df = _fold_aucs(scored, ["int_rate", "sub_grade_num", "revol_util"])
    res, ranks, cd = friedman_nemenyi(df)
    ref = stats.friedmanchisquare(df["int_rate"], df["sub_grade_num"], df["revol_util"])
    assert res.statistic == pytest.approx(ref.statistic) and res.p_value == pytest.approx(ref.pvalue)
    assert ranks.index[-1] == "revol_util"  # utilisation alone is the weakest signal
    assert cd > 0


def test_mcnemar_matches_statsmodels(scored):
    y = scored["y"]
    a = _proba(scored["int_rate"]) >= 0.6
    b = _proba(scored["revol_util"]) >= 0.6
    res = mcnemar_test(y, a, b)
    ca, cb = a == y, b == y
    table = [[np.sum(ca & cb), np.sum(ca & ~cb)], [np.sum(~ca & cb), np.sum(~ca & ~cb)]]
    ref = sm_mcnemar(table, exact=False, correction=True)
    assert res.statistic == pytest.approx(ref.statistic)
    assert res.p_value == pytest.approx(ref.pvalue)


def test_delong_matches_sklearn_and_bootstrap(scored):
    y, a, b = scored["y"], scored["int_rate"], scored["revol_util"]
    r = delong_test(y, a, b)
    assert r.detail["auc_a"] == pytest.approx(roc_auc_score(y, a))
    assert r.detail["auc_b"] == pytest.approx(roc_auc_score(y, b))
    rng = np.random.default_rng(0)  # bootstrap resampling of the real rows
    diffs = []
    for _ in range(400):
        i = rng.integers(0, len(y), len(y))
        diffs.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    assert r.detail["se_diff"] == pytest.approx(np.std(diffs, ddof=1), rel=0.2)
    auc, lo, hi = delong_auc_ci(y, a)
    assert lo < auc < hi


def test_bca_matches_scipy_on_real_income(scored):
    x = scored["annual_inc"][:400]  # right-skewed real incomes
    rng = np.random.default_rng(0)
    boot = np.array([rng.choice(x, x.size).mean() for _ in range(4000)])
    jack = grouped_jackknife(np.mean, (x,), n_groups=x.size, rng=rng)  # full jackknife
    lo, hi = bca_interval(x.mean(), boot, jack, 0.95)
    ref = stats.bootstrap((x,), np.mean, n_resamples=4000, method="BCa", random_state=1).confidence_interval
    width = ref.high - ref.low
    assert lo == pytest.approx(ref.low, abs=0.1 * width) and hi == pytest.approx(ref.high, abs=0.1 * width)
    plo, phi = percentile_interval(boot)
    assert plo < x.mean() < phi


def test_grouped_jackknife_bca_close_to_full_jackknife(scored):
    x = scored["annual_inc"][:2000]
    rng = np.random.default_rng(0)
    boot = np.array([rng.choice(x, x.size).mean() for _ in range(2000)])
    full = bca_interval(x.mean(), boot, grouped_jackknife(np.mean, (x,), x.size, rng))
    grouped = bca_interval(x.mean(), boot, grouped_jackknife(np.mean, (x,), 200, rng))
    width = full[1] - full[0]
    assert full[0] == pytest.approx(grouped[0], abs=0.05 * width)
    assert full[1] == pytest.approx(grouped[1], abs=0.05 * width)


def test_bootstrap_metric_cis_cover_estimate(scored):
    y, p = scored["y"], _proba(scored["int_rate"])
    fns = {"roc_auc": lambda a, b: roc_auc_score(a, b), "mean_p": lambda a, b: float(b.mean())}
    summary, boots = bootstrap_metric_cis(y, p, fns, n_boot=300, jackknife_groups=50, seed=0)
    for m in fns:
        r = summary.loc[m]
        assert r["pct_low"] <= r["estimate"] <= r["pct_high"]
        assert r["bca_low"] <= r["estimate"] <= r["bca_high"]
    assert boots.shape == (300, 2)
