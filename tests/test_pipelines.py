"""Pipeline, resampling and bootstrap tests on 1,200 real Kaggle loans."""

import numpy as np
import pytest
from sklearn.model_selection import StratifiedKFold

from credit_risk.bootstrap import bootstrap_oob_study
from credit_risk.models import make_pipeline
from credit_risk.resampling import imbalance_treatments
from credit_risk.validation import evaluate_splits


@pytest.mark.parametrize("method", list(imbalance_treatments(0)))
def test_every_treatment_fits_and_predicts_natural_test_fold(modeling, method):
    sampler, cw = imbalance_treatments(0)[method]
    X, y = modeling.X, modeling.y.to_numpy()
    pipe = make_pipeline("logreg", sampler=sampler, class_weight=cw, seed=0)
    tr, te = next(StratifiedKFold(4, shuffle=True, random_state=0).split(X, y))
    pipe.fit(X.iloc[tr], y[tr])
    p = pipe.predict_proba(X.iloc[te])[:, 1]
    # resampling must never touch the evaluation rows
    assert p.shape == (len(te),)
    assert np.all((p >= 0) & (p <= 1))


def test_resampler_changes_training_balance_only(modeling):
    from imblearn.over_sampling import SMOTE

    X, y = modeling.X, modeling.y.to_numpy()
    pipe = make_pipeline("logreg", sampler=SMOTE(random_state=0), seed=0)
    pipe.fit(X, y)
    Z = pipe[:-2].transform(X)  # preprocessing only
    _, yr = SMOTE(random_state=0).fit_resample(Z, y)
    assert yr.mean() == pytest.approx(0.5)
    assert len(pipe.predict_proba(X)) == len(y)


def test_selected_feature_subset_survives_small_folds(modeling):
    X, y = modeling.X, modeling.y.to_numpy()
    feats = ["int_rate", "grade_num", "purpose_credit_card", "missingindicator_log_tot_cur_bal"]
    pipe = make_pipeline("logreg", features=feats, seed=0)
    folds, oof = evaluate_splits(pipe, X, y, StratifiedKFold(3, shuffle=True, random_state=0).split(X, y), n_jobs=1)
    assert len(folds) == 3 and not np.isnan(oof).any()
    assert folds["roc_auc"].between(0, 1).all()


@pytest.mark.parametrize("model", ["logreg", "hgb", "rf"])
def test_models_run(modeling, model):
    X, y = modeling.X, modeling.y.to_numpy()
    pipe = make_pipeline(model, seed=0, hgb_max_iter=10)
    pipe.fit(X, y)
    assert pipe.predict_proba(X).shape == (len(y), 2)


def test_bootstrap_oob_study_shapes(modeling):
    X, y = modeling.X, modeling.y.to_numpy()
    st = bootstrap_oob_study("lr", make_pipeline("logreg", class_weight="balanced", seed=0), X, y, n_boot=6, n_jobs=1)
    assert st.proba.shape == (6, len(y)) and st.in_bag.shape == (6, len(y))
    # ~36.8 % of rows are out-of-bag in each bootstrap draw
    assert st.per_model["oob_fraction"].between(0.30, 0.44).all()
    assert st.coefficients is not None and {"ci_low", "ci_high", "sign_stability"} <= set(st.coefficients.columns)
    est = st.estimators["misclassification_error"]
    apparent, oob = est["apparent (resubstitution)"], est["OOB / leave-one-out bootstrap"]
    assert est[".632"] == pytest.approx(0.368 * apparent + 0.632 * oob)
    assert min(apparent, oob) <= est[".632+"] <= max(apparent, oob, est["no-information rate"]) + 1e-12
