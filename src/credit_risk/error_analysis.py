"""Error analysis: where, how often and how expensively the classifier is wrong."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

from .features import DomainFeatureEngineer
from .metrics import CostModel, confusion_counts

OUTCOME_LABELS = {
    (1, 1): "TP (default caught)",
    (0, 1): "FP (good loan declined)",
    (1, 0): "FN (default approved)",
    (0, 0): "TN (good loan approved)",
}


def outcome_labels(y_true: np.ndarray, y_pred: np.ndarray) -> pd.Series:
    return pd.Series(
        [OUTCOME_LABELS[(int(t), int(p))] for t, p in zip(y_true, y_pred)], name="outcome"
    )


def confusion_table(y_true, proba, threshold: float) -> pd.DataFrame:
    tp, fp, fn, tn = confusion_counts(y_true, np.asarray(proba) >= threshold)
    return pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["actual: non-default", "actual: default"],
        columns=["predicted: non-default", "predicted: default"],
    )


def dollar_cost_of_errors(
    y_true: np.ndarray,
    proba: np.ndarray,
    threshold: float,
    funded: np.ndarray,
    total_pymnt: np.ndarray,
) -> dict:
    """Realised (loan-level) dollar consequences of the decisions on the test set.

    * FN: approved defaulters -> realised loss funded - total_pymnt.
    * FP: declined good loans -> forgone net income total_pymnt - funded.
    * TP: declined defaulters -> loss avoided.
    """
    y = np.asarray(y_true).astype(bool)
    flag = np.asarray(proba) >= threshold
    net = np.asarray(total_pymnt, float) - np.asarray(funded, float)
    fn = y & ~flag
    fp = ~y & flag
    tp = y & flag
    return {
        "threshold": float(threshold),
        "n_fn": int(fn.sum()),
        "n_fp": int(fp.sum()),
        "fn_loss_usd": float(np.clip(-net[fn], 0, None).sum()),
        "fp_forgone_income_usd": float(np.clip(net[fp], 0, None).sum()),
        "tp_loss_avoided_usd": float(np.clip(-net[tp], 0, None).sum()),
        "approve_all_loss_usd": float(np.clip(-net[y], 0, None).sum()),
        "approve_all_income_usd": float(np.clip(net[~y], 0, None).sum()),
        "policy_net_usd": float(net[~flag].sum()),  # realised P&L of approved book
        "approve_all_net_usd": float(net.sum()),
        "approval_rate": float((~flag).mean()),
    }


def segment_error_rates(
    X_raw: pd.DataFrame, y_true: np.ndarray, proba: np.ndarray, threshold: float
) -> dict[str, pd.DataFrame]:
    """False-negative / false-positive rates by business segment."""
    y = np.asarray(y_true).astype(int)
    flag = (np.asarray(proba) >= threshold).astype(int)
    eng = DomainFeatureEngineer().transform(X_raw)
    inc_q = pd.qcut(X_raw["annual_inc"].rank(method="first"), 5, labels=["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"])
    segments = {
        "grade": X_raw["grade"].astype(str),
        "term": X_raw["term"].astype(str).str.strip(),
        "purpose": X_raw["purpose"].astype(str),
        "home_ownership": eng["home_ownership"].astype(str),
        "verification_status": X_raw["verification_status"].astype(str),
        "income_quintile": inc_q.astype(str),
        "issue_year": pd.to_datetime(X_raw["issue_d"], format="%b-%Y").dt.year.astype(str),
        "emp_length": X_raw["emp_length"].fillna("missing").astype(str),
    }
    out = {}
    for name, seg in segments.items():
        df = pd.DataFrame({"seg": seg.to_numpy(), "y": y, "flag": flag, "p": np.asarray(proba)})
        rows = []
        for level, g in df.groupby("seg"):
            pos, neg = g["y"] == 1, g["y"] == 0
            rows.append(
                {
                    name: level,
                    "n": len(g),
                    "default_rate": g["y"].mean(),
                    "mean_pred_pd": g["p"].mean(),
                    "flag_rate": g["flag"].mean(),
                    "fnr (missed defaults)": ((g["flag"] == 0) & pos).sum() / max(pos.sum(), 1),
                    "fpr (good declined)": ((g["flag"] == 1) & neg).sum() / max(neg.sum(), 1),
                    "error_rate": (g["flag"] != g["y"]).mean(),
                }
            )
        out[name] = pd.DataFrame(rows).set_index(name)
    return out


PROFILE_COLUMNS = [
    "int_rate",
    "sub_grade_num",
    "annual_inc",
    "loan_amnt",
    "dti",
    "revol_util",
    "inq_last_6mths",
    "credit_age_months",
    "emp_length_years",
    "term_months",
    "loan_to_income",
]


def error_profile(X_raw: pd.DataFrame, y_true, proba, threshold: float) -> pd.DataFrame:
    """Mean applicant characteristics per confusion-matrix cell."""
    eng = DomainFeatureEngineer().transform(X_raw)
    frame = pd.DataFrame(
        {
            "int_rate": eng["int_rate"],
            "sub_grade_num": eng["sub_grade_num"],
            "annual_inc": X_raw["annual_inc"].to_numpy(),
            "loan_amnt": X_raw["loan_amnt"].to_numpy(),
            "dti": eng["dti"],
            "revol_util": eng["revol_util"],
            "inq_last_6mths": eng["inq_last_6mths"],
            "credit_age_months": eng["credit_age_months"],
            "emp_length_years": eng["emp_length_years"],
            "term_months": eng["term_months"],
            "loan_to_income": eng["loan_to_income"],
        }
    ).reset_index(drop=True)
    frame["predicted_pd"] = np.asarray(proba)
    frame["outcome"] = outcome_labels(y_true, np.asarray(proba) >= threshold).to_numpy()
    prof = frame.groupby("outcome").mean(numeric_only=True)
    prof.insert(0, "n", frame.groupby("outcome").size())
    return prof.loc[[o for o in OUTCOME_LABELS.values() if o in prof.index]]


def risk_decile_table(y_true, proba) -> pd.DataFrame:
    """Lift / capture table by predicted-PD decile (decile 10 = riskiest)."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba)
    dec = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=range(1, 11)).astype(int)
    df = pd.DataFrame({"decile": dec, "y": y, "p": p})
    g = df.groupby("decile")
    t = pd.DataFrame(
        {
            "n": g.size(),
            "min_pd": g["p"].min(),
            "max_pd": g["p"].max(),
            "mean_pred_pd": g["p"].mean(),
            "observed_default_rate": g["y"].mean(),
            "defaults": g["y"].sum(),
        }
    ).sort_index(ascending=False)
    t["cum_capture_of_defaults"] = t["defaults"].cumsum() / y.sum()
    t["lift"] = t["observed_default_rate"] / y.mean()
    return t


def calibration_table(y_true, proba, n_bins: int = 10) -> pd.DataFrame:
    frac_pos, mean_pred = calibration_curve(y_true, proba, n_bins=n_bins, strategy="quantile")
    return pd.DataFrame({"mean_predicted_pd": mean_pred, "observed_default_rate": frac_pos})


def high_confidence_errors(y_true, proba, low: float = 0.10, high: float = 0.70) -> dict:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba)
    return {
        "defaults_with_pd_below_low": int(((y == 1) & (p < low)).sum()),
        "share_of_defaults_below_low": float(((y == 1) & (p < low)).sum() / max((y == 1).sum(), 1)),
        "good_loans_with_pd_above_high": int(((y == 0) & (p > high)).sum()),
        "share_of_good_above_high": float(((y == 0) & (p > high)).sum() / max((y == 0).sum(), 1)),
        "low": low,
        "high": high,
    }


def cost_model_summary(cost: CostModel) -> dict:
    return {
        "fn_cost_usd": cost.fn_cost,
        "fp_cost_usd": cost.fp_cost,
        "fn_to_fp_ratio": cost.ratio,
        "bayes_threshold_if_calibrated": cost.bayes_threshold(),
    }
