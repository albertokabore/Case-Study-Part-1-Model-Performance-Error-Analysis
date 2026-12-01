"""Data and feature tests on real Kaggle loans."""

import numpy as np
import pandas as pd
import pytest

from credit_risk.config import Config
from credit_risk.data import (
    DEFAULT_STATUSES,
    LEAKAGE_COLUMNS,
    NON_DEFAULT_STATUSES,
    TARGET,
    build_modeling_data,
    make_split,
)
from credit_risk.features import (
    ENGINEERED_COLUMNS,
    ONEHOT_FEATURES,
    INDICATOR_FEATURES,
    DomainFeatureEngineer,
    build_preprocessor,
    parse_emp_length,
)


def test_target_uses_only_resolved_loans(raw_head):
    md = build_modeling_data(raw_head)
    resolved = raw_head["loan_status"].isin(DEFAULT_STATUSES | NON_DEFAULT_STATUSES)
    assert len(md.y) == int(resolved.sum())
    assert md.y.name == TARGET
    expected = raw_head.loc[resolved, "loan_status"].isin(DEFAULT_STATUSES).astype(int).to_numpy()
    np.testing.assert_array_equal(md.y.to_numpy(), expected)
    # still-running loans (Current, Late, In Grace Period) are excluded
    assert (~resolved).sum() > 0


def test_no_leakage_columns_in_features(full_data):
    assert not (set(full_data.X.columns) & LEAKAGE_COLUMNS)
    assert "total_pymnt" in full_data.meta.columns  # kept for cost calibration only


def test_split_roles_are_disjoint_and_stratified(full_data):
    sp = make_split(full_data.y, Config())
    assert not set(sp.dev) & set(sp.test)
    assert len(sp.dev) + len(sp.test) == len(full_data.y)
    assert not set(sp.selection) & set(sp.experiment)
    assert set(sp.selection) | set(sp.experiment) | set(sp.holdout_pool) == set(sp.dev)
    rate = full_data.y.mean()
    for rows in (sp.test, sp.selection, sp.experiment):
        assert abs(full_data.y.iloc[rows].mean() - rate) < 0.002


def test_parse_emp_length_on_real_values(full_data):
    raw = full_data.X["emp_length"]
    parsed = parse_emp_length(raw)
    for value in raw.dropna().unique():
        got = parsed[raw == value].iloc[0]
        if value == "10+ years":
            assert got == 10
        elif value == "< 1 year":
            assert got == 0
        else:
            assert got == int(value.split()[0])
    assert parsed[raw.isna()].isna().all()


def test_domain_features_match_formulas_on_real_loans(modeling):
    X = modeling.X
    f = DomainFeatureEngineer().transform(X)
    assert list(f.columns) == ENGINEERED_COLUMNS
    inc, loan, inst, dti = X["annual_inc"], X["loan_amnt"], X["installment"], X["dti"]
    np.testing.assert_allclose(f["loan_to_income"], loan / inc)
    np.testing.assert_allclose(f["installment_to_income"], inst * 12 / inc)
    np.testing.assert_allclose(f["dti_with_new_loan"], dti + inst / (inc / 12) * 100)
    np.testing.assert_allclose(f["term_months"], X["term"].str.extract(r"(\d+)")[0].astype(float))
    np.testing.assert_allclose(f["int_rate_x_term"], X["int_rate"] * f["term_months"] / 36)
    issue = pd.to_datetime(X["issue_d"], format="%b-%Y").dt.to_period("M")
    first = pd.to_datetime(X["earliest_cr_line"], format="%b-%Y").dt.to_period("M")
    age = np.array([(a - b).n if pd.notna(a) and pd.notna(b) else np.nan for a, b in zip(issue, first)], float)
    np.testing.assert_allclose(f["credit_age_months"], age)
    grade_letter = X["sub_grade"].str[0]
    np.testing.assert_array_equal(f["grade_num"], grade_letter.map(dict(zip("ABCDEFG", range(1, 8)))))
    np.testing.assert_array_equal(
        f["ever_delinquent"], (X["mths_since_last_delinq"].notna() | (X["delinq_2yrs"] > 0)).astype(float)
    )
    np.testing.assert_allclose(f["log_annual_inc"], np.log1p(inc))


def test_zero_denominators_give_nan_not_inf(full_data):
    # 87 real loans report a total revolving credit limit of 0.
    X = full_data.X[full_data.X["total_rev_hi_lim"] == 0]
    assert len(X) > 0
    f = DomainFeatureEngineer().transform(X)
    assert f["revol_util_calc"].isna().all()
    num = f.select_dtypes("number").to_numpy()
    assert not np.isinf(num).any()


@pytest.mark.parametrize("imputer", ["median", "mean", "knn", "iterative", "mice"])
def test_preprocessor_is_complete_and_fold_invariant(full_data, imputer):
    year = pd.to_datetime(full_data.X["issue_d"], format="%b-%Y").dt.year
    early = np.flatnonzero(year == 2010)[:500]  # bureau totals never recorded before 2012
    late = np.flatnonzero(year == 2014)[:500]
    assert full_data.X["tot_cur_bal"].iloc[early].isna().all()
    X_late, y_late = full_data.X.iloc[late], full_data.y.iloc[late]
    X_early, y_early = full_data.X.iloc[early], full_data.y.iloc[early]

    prep = build_preprocessor(imputer=imputer, seed=0)
    Z = prep.fit_transform(X_late, y_late)
    assert not Z.isna().any().any()
    for c in INDICATOR_FEATURES:
        assert f"missingindicator_{c}" in Z.columns
    # A training fold where a column is entirely missing keeps that column:
    # numeric, indicator and target-encoded columns are identical. (Rare one-hot
    # levels may be pooled as "infrequent" in a small fold; ColumnSubset fills
    # absent one-hot levels with 0 downstream - tested in test_pipelines.)
    Z_early = build_preprocessor(imputer=imputer, seed=0).fit_transform(X_early, y_early)
    non_onehot = [c for c in Z.columns if not c.startswith(tuple(f"{o}_" for o in ONEHOT_FEATURES))]
    assert [c for c in Z_early.columns if c in non_onehot] == non_onehot
    assert set(non_onehot) <= set(Z_early.columns)
    assert not Z_early.isna().any().any()
    Zt = prep.transform(X_early)
    assert list(Zt.columns) == list(Z.columns) and not Zt.isna().any().any()


def test_pipeline_with_selected_features_trains_on_pre2012_fold(full_data):
    from credit_risk.models import make_pipeline

    year = pd.to_datetime(full_data.X["issue_d"], format="%b-%Y").dt.year
    early = np.flatnonzero(year == 2010)[:500]
    late = np.flatnonzero(year == 2014)[:500]
    feats = ["int_rate", "log_tot_cur_bal", "missingindicator_log_tot_cur_bal", "home_ownership_OWN", "zip_code"]
    pipe = make_pipeline("logreg", features=feats, seed=0)
    pipe.fit(full_data.X.iloc[early], full_data.y.iloc[early])
    p = pipe.predict_proba(full_data.X.iloc[late])[:, 1]
    assert p.shape == (500,) and np.isfinite(p).all()
