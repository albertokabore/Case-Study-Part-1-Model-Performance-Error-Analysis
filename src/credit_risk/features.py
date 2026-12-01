"""Preprocessing and domain feature engineering.

Everything here is an sklearn transformer so that it is (re)fitted *inside*
every cross-validation / bootstrap training fold. Fitting an imputer, target
encoder or scaler on the full data before splitting would leak test-fold
statistics into training and inflate every validation estimate.

Pipeline layout produced by :func:`build_preprocessor`::

    raw LC columns
      -> DomainFeatureEngineer   (stateless: parsing, ratios, history flags, interactions)
      -> ColumnTransformer
           numeric      : imputer (median | mean | knn | iterative | mice) + missing
                          indicators -> StandardScaler | MinMaxScaler
           low-card cat : most-frequent impute -> one-hot (rare levels pooled)
           high-card cat: constant impute -> cross-fitted TargetEncoder -> scaler
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (activates API)
from sklearn.impute import IterativeImputer, KNNImputer, MissingIndicator, SimpleImputer
from sklearn.linear_model import BayesianRidge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler, TargetEncoder

GRADE_ORDER = {g: i for i, g in enumerate("ABCDEFG", start=1)}

# Heavy right-skewed monetary amounts -> log1p before scaling.
LOG_COLUMNS = [
    "loan_amnt",
    "installment",
    "annual_inc",
    "revol_bal",
    "tot_coll_amt",
    "tot_cur_bal",
    "total_rev_hi_lim",
]

BASE_NUMERIC = [
    "int_rate",
    "dti",
    "delinq_2yrs",
    "inq_last_6mths",
    "mths_since_last_delinq",
    "mths_since_last_record",
    "mths_since_last_major_derog",
    "open_acc",
    "pub_rec",
    "revol_util",
    "total_acc",
    "collections_12_mths_ex_med",
    "acc_now_delinq",
] + [f"log_{c}" for c in LOG_COLUMNS]

DERIVED_NUMERIC = [
    # application / affordability
    "term_months",
    "emp_length_years",
    "grade_num",
    "sub_grade_num",
    "loan_to_income",
    "installment_to_income",
    "dti_with_new_loan",
    # credit utilisation
    "revol_util_calc",
    "revol_bal_to_income",
    "open_acc_ratio",
    # credit age
    "credit_age_months",
    # payment-history patterns
    "ever_delinquent",
    "recent_delinquency_24m",
    "has_public_record",
    "has_major_derog",
    "n_derogatory_events",
    "high_inquiries",
    "emp_title_missing",
    # interaction terms between correlated variables
    "int_rate_x_term",
    "dti_x_revol_util",
    "lti_x_int_rate",
    "inq_x_revol_util",
]

NUMERIC_FEATURES = BASE_NUMERIC + DERIVED_NUMERIC
ONEHOT_FEATURES = ["home_ownership", "verification_status", "purpose", "initial_list_status"]
TARGET_ENCODED_FEATURES = ["addr_state", "zip_code"]
ENGINEERED_COLUMNS = NUMERIC_FEATURES + ONEHOT_FEATURES + TARGET_ENCODED_FEATURES

# Columns whose missingness is informative in LC data (e.g. "months since last
# delinquency" is missing when the applicant never was delinquent).
INDICATOR_FEATURES = [
    "mths_since_last_delinq",
    "mths_since_last_record",
    "mths_since_last_major_derog",
    "revol_util",
    "emp_length_years",
    "log_tot_coll_amt",
    "log_tot_cur_bal",
    "log_total_rev_hi_lim",
    "credit_age_months",
]

IMPUTERS = ("median", "mean", "knn", "iterative", "mice")


def parse_emp_length(s: pd.Series) -> pd.Series:
    """'10+ years' -> 10, '< 1 year' -> 0, '3 years' -> 3, 'n/a' / NaN -> NaN."""
    txt = s.astype("string").str.strip()
    out = txt.str.extract(r"(\d+)", expand=False).astype("float64")
    out = out.mask(txt.str.startswith("<", na=False), 0.0)
    return out


def _safe_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    den = den.astype("float64").where(den > 0)
    return (num.astype("float64") / den).replace([np.inf, -np.inf], np.nan)


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless domain feature construction from raw Lending Club columns.

    Stateless by design (``fit`` learns nothing), so it cannot leak information
    across folds. Inputs that cannot be computed (e.g. zero income) become NaN
    and are handled by the downstream imputer.
    """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        out = pd.DataFrame(index=X.index)

        for c in BASE_NUMERIC:
            if not c.startswith("log_"):
                out[c] = pd.to_numeric(X[c], errors="coerce")
        for c in LOG_COLUMNS:
            out[f"log_{c}"] = np.log1p(pd.to_numeric(X[c], errors="coerce").clip(lower=0))

        loan = X["loan_amnt"].astype("float64")
        inc = X["annual_inc"].astype("float64")
        inst = X["installment"].astype("float64")
        dti = X["dti"].astype("float64")
        int_rate = X["int_rate"].astype("float64")
        revol_util = X["revol_util"].astype("float64")

        out["term_months"] = X["term"].astype("string").str.extract(r"(\d+)", expand=False).astype("float64")
        out["emp_length_years"] = parse_emp_length(X["emp_length"])
        out["grade_num"] = X["grade"].map(GRADE_ORDER).astype("float64")
        sub = X["sub_grade"].astype("string")
        out["sub_grade_num"] = (
            (sub.str[0].map(GRADE_ORDER) - 1) * 5 + pd.to_numeric(sub.str[1], errors="coerce")
        ).astype("float64")

        out["loan_to_income"] = _safe_ratio(loan, inc)
        out["installment_to_income"] = _safe_ratio(inst * 12.0, inc)
        # DTI reported by LC excludes the new loan; add the new monthly payment.
        monthly_inc = inc / 12.0
        out["dti_with_new_loan"] = _safe_ratio(dti / 100.0 * monthly_inc + inst, monthly_inc) * 100.0

        out["revol_util_calc"] = _safe_ratio(X["revol_bal"], X["total_rev_hi_lim"])
        out["revol_bal_to_income"] = _safe_ratio(X["revol_bal"], inc)
        out["open_acc_ratio"] = _safe_ratio(X["open_acc"], X["total_acc"])

        issue = pd.to_datetime(X["issue_d"], format="%b-%Y", errors="coerce")
        first = pd.to_datetime(X["earliest_cr_line"], format="%b-%Y", errors="coerce")
        age = (issue.dt.year - first.dt.year) * 12 + (issue.dt.month - first.dt.month)
        out["credit_age_months"] = age.astype("float64").where(age >= 0)

        msld = out["mths_since_last_delinq"]
        out["ever_delinquent"] = (msld.notna() | (out["delinq_2yrs"] > 0)).astype("float64")
        out["recent_delinquency_24m"] = (msld <= 24).astype("float64")
        out["has_public_record"] = (
            (out["pub_rec"] > 0) | out["mths_since_last_record"].notna()
        ).astype("float64")
        out["has_major_derog"] = out["mths_since_last_major_derog"].notna().astype("float64")
        out["n_derogatory_events"] = (
            out["delinq_2yrs"].fillna(0)
            + out["pub_rec"].fillna(0)
            + out["collections_12_mths_ex_med"].fillna(0)
        )
        out["high_inquiries"] = (out["inq_last_6mths"] >= 3).astype("float64")
        out["emp_title_missing"] = X["emp_title"].isna().astype("float64")

        out["int_rate_x_term"] = int_rate * out["term_months"] / 36.0
        out["dti_x_revol_util"] = dti * revol_util / 100.0
        out["lti_x_int_rate"] = out["loan_to_income"] * int_rate
        out["inq_x_revol_util"] = out["inq_last_6mths"] * revol_util / 100.0

        home = X["home_ownership"].astype("string")
        out["home_ownership"] = home.where(home.isin(["MORTGAGE", "RENT", "OWN"]), "OTHER")
        for c in ["verification_status", "purpose", "initial_list_status"]:
            out[c] = X[c].astype("string")
        for c in TARGET_ENCODED_FEATURES:
            out[c] = X[c].astype("string")

        num = out[NUMERIC_FEATURES].astype("float64")
        cat = out[ONEHOT_FEATURES + TARGET_ENCODED_FEATURES].astype(object)
        cat = cat.where(cat.notna(), np.nan)
        return pd.concat([num, cat], axis=1)[ENGINEERED_COLUMNS]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(ENGINEERED_COLUMNS, dtype=object)


class EmptyColumnFiller(BaseEstimator, TransformerMixin):
    """Zero-fill columns that are entirely missing in the *training* data.

    Bureau totals (tot_cur_bal, ...) were not collected before 2012, so early
    time-series training folds see them as 100 % missing. Imputers handle such
    columns inconsistently (some drop them), so they are filled up-front and
    the feature space stays identical in every fold.
    """

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.empty_ = [c for c in X.columns if X[c].isna().all()]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        if self.empty_:
            X[self.empty_] = 0.0
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


class LowMemoryKNNImputer(KNNImputer):
    """KNNImputer computing distances in 128 MB chunks (default: 1 GB per chunk).

    Identical results; only the peak memory of the pairwise-distance step changes,
    which matters when several folds are imputed in parallel on an 8 GB machine.
    """

    def transform(self, X):
        from sklearn import config_context

        with config_context(working_memory=128):
            return super().transform(X)


def _numeric_imputer(imputer: str, seed: int):
    # keep_empty_features: a column can be entirely missing in a training fold
    # (e.g. bureau totals were not collected before 2012 -> early time-series
    # folds); keeping it (filled with 0) keeps the feature space fold-invariant.
    if imputer == "median":
        return [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if imputer == "mean":
        return [("impute", SimpleImputer(strategy="mean", keep_empty_features=True))]
    if imputer == "knn":
        # KNN distances need comparable scales: standardise first (NaN-aware).
        return [
            ("prescale", StandardScaler()),
            ("impute", LowMemoryKNNImputer(n_neighbors=5, weights="distance", keep_empty_features=True)),
        ]
    if imputer in ("iterative", "mice"):
        # 'iterative' = deterministic chained equations (posterior mean);
        # 'mice' = one stochastic draw from the posterior predictive (use several
        # seeds + pooling for proper multiple imputation, see experiments).
        return [
            (
                "impute",
                IterativeImputer(
                    estimator=BayesianRidge(),
                    max_iter=10,
                    tol=1e-3,
                    sample_posterior=(imputer == "mice"),
                    initial_strategy="median",
                    skip_complete=True,
                    keep_empty_features=True,
                    random_state=seed,
                ),
            )
        ]
    raise ValueError(f"unknown imputer {imputer!r}; choose from {IMPUTERS}")


def build_column_transformer(
    imputer: str = "median", scaler: str = "standard", seed: int = 0
) -> ColumnTransformer:
    """Column-wise imputation / encoding / scaling of the engineered frame."""
    scale = {"standard": StandardScaler, "minmax": MinMaxScaler}[scaler]
    numeric = Pipeline([("empty", EmptyColumnFiller())] + _numeric_imputer(imputer, seed) + [("scale", scale())])
    onehot = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=50,
                    sparse_output=False,
                ),
            ),
        ]
    )
    target_enc = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("te", TargetEncoder(target_type="binary", cv=5, random_state=seed)),
            ("scale", scale()),
        ]
    )
    columns = ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES),
            # features="all" -> identical indicator columns in every fold.
            ("miss", MissingIndicator(features="all"), INDICATOR_FEATURES),
            ("ohe", onehot, ONEHOT_FEATURES),
            ("te", target_enc, TARGET_ENCODED_FEATURES),
        ],
        verbose_feature_names_out=False,
    )
    columns.set_output(transform="pandas")
    return columns


def preprocessing_steps(imputer: str = "median", scaler: str = "standard", seed: int = 0) -> list:
    """Flat (name, transformer) steps; imblearn pipelines forbid nested Pipelines."""
    return [
        ("engineer", DomainFeatureEngineer()),
        ("prep", build_column_transformer(imputer=imputer, scaler=scaler, seed=seed)),
    ]


def build_preprocessor(
    imputer: str = "median", scaler: str = "standard", seed: int = 0
) -> Pipeline:
    """Feature engineering + column-wise preprocessing, emitting a named DataFrame."""
    pipe = Pipeline(preprocessing_steps(imputer=imputer, scaler=scaler, seed=seed))
    pipe.set_output(transform="pandas")
    return pipe


_ONEHOT_PREFIXES = tuple(f"{c}_" for c in ONEHOT_FEATURES)


class ColumnSubset(BaseEstimator, TransformerMixin):
    """Keep a fixed list of (post-preprocessing) feature names - the selected features."""

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        if self.columns is not None:
            missing = [c for c in self.columns if c not in X.columns and not c.startswith(_ONEHOT_PREFIXES)]
            if missing:
                raise KeyError(f"selected features absent after preprocessing: {missing}")
        return self

    def transform(self, X):
        if self.columns is None:
            return X
        # A one-hot level can be absent from a small training fold (pooled into
        # "infrequent"); its indicator is then identically zero.
        return X.reindex(columns=list(self.columns), fill_value=0.0)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns if self.columns is not None else input_features, dtype=object)
