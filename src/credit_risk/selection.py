"""Feature selection: mutual information, LASSO (L1 logistic) and RFE-CV, plus a vote.

Selection is run on a dedicated *selection sample* that is disjoint from the
data later used to compare CV strategies, resampling methods and models, so the
chosen feature set does not optimistically bias those comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_selection import RFECV, mutual_info_classif
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold

from .features import build_preprocessor


@dataclass
class SelectionResult:
    table: pd.DataFrame  # one row per candidate feature
    selected: list[str]
    lasso_path: pd.DataFrame  # coefficients (columns) by C (rows)
    lasso_C: float
    rfecv_curve: pd.DataFrame  # n_features -> mean/std CV AUC
    mi_top_k: int


def select_features(
    X: pd.DataFrame,
    y: pd.Series,
    imputer: str = "median",
    seed: int = 0,
    n_jobs: int = -1,
    min_votes: int = 2,
) -> SelectionResult:
    y = np.asarray(y).astype(int)
    prep = build_preprocessor(imputer=imputer, seed=seed)
    Z = prep.fit_transform(X, y)
    Z = Z.loc[:, Z.std() > 1e-12]  # drop constant columns
    cols = list(Z.columns)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)

    # 1) Mutual information (model-free, captures non-linear dependence)
    binary = [Z[c].nunique() <= 2 for c in cols]
    mi = mutual_info_classif(Z.to_numpy(), y, discrete_features=np.array(binary), n_neighbors=3, random_state=seed)

    # 2) LASSO: L1-penalised logistic regression, C chosen by CV log-loss
    Cs = np.logspace(-4, 0, 15)
    lasso = LogisticRegressionCV(
        Cs=Cs,
        penalty="l1",
        solver="liblinear",
        cv=cv,
        scoring="neg_log_loss",
        max_iter=2000,
        n_jobs=n_jobs,
        random_state=seed,
    )
    lasso.fit(Z, y)
    lasso_coef = pd.Series(lasso.coef_.ravel(), index=cols)
    path = {}
    for C in Cs:
        m = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=2000, random_state=seed)
        m.fit(Z, y)
        path[C] = m.coef_.ravel()
    lasso_path = pd.DataFrame(path, index=cols).T
    lasso_path.index.name = "C"

    # 3) Recursive feature elimination with CV (wrapper method)
    rfecv = RFECV(
        LogisticRegression(max_iter=2000),
        step=2,
        min_features_to_select=5,
        cv=cv,
        scoring="roc_auc",
        n_jobs=n_jobs,
    )
    rfecv.fit(Z, y)
    curve = pd.DataFrame(
        {
            "n_features": rfecv.cv_results_["n_features"],
            "mean_auc": rfecv.cv_results_["mean_test_score"],
            "std_auc": rfecv.cv_results_["std_test_score"],
        }
    )

    table = pd.DataFrame(
        {
            "mutual_info": mi,
            "lasso_coef": lasso_coef.values,
            "rfe_rank": rfecv.ranking_,
        },
        index=cols,
    )
    table["mi_rank"] = table["mutual_info"].rank(ascending=False, method="first").astype(int)
    n_rfe = int(rfecv.support_.sum())
    n_lasso = int((table["lasso_coef"] != 0).sum())
    mi_top_k = int(np.median([n_rfe, n_lasso]))
    table["vote_mi"] = table["mi_rank"] <= mi_top_k
    table["vote_lasso"] = table["lasso_coef"] != 0
    table["vote_rfe"] = rfecv.support_
    table["votes"] = table[["vote_mi", "vote_lasso", "vote_rfe"]].sum(axis=1)
    table["selected"] = table["votes"] >= min_votes
    table = table.sort_values(["votes", "mutual_info"], ascending=[False, False])
    selected = table.index[table["selected"]].tolist()
    return SelectionResult(
        table=table,
        selected=selected,
        lasso_path=lasso_path,
        lasso_C=float(lasso.C_[0]),
        rfecv_curve=curve,
        mi_top_k=mi_top_k,
    )
