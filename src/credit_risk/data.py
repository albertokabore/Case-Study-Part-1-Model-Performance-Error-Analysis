"""Data collection: load the Kaggle Lending Club file, define the target, block leakage.

Target definition
-----------------
Only loans whose outcome is *known* are usable for supervised learning:

* default (1): ``Charged Off``, ``Default``,
  ``Does not meet the credit policy. Status:Charged Off``
* non-default (0): ``Fully Paid``,
  ``Does not meet the credit policy. Status:Fully Paid``

``Current``, ``Issued``, ``In Grace Period`` and the ``Late`` statuses are still
running, so their final outcome is unknown and they are excluded (labelling them
"non-default" would plant label noise in the majority class).

Leakage control
---------------
A credit decision is made at origination, so only information available at
application time may be used as a feature. Every payment/recovery field
recorded *after* issuance (``total_pymnt``, ``recoveries``, ``last_pymnt_d``,
``out_prncp`` ...) is excluded from the feature matrix. Three of them are kept
in a separate ``meta`` frame purely to calibrate the business cost of errors
(they never reach a model).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import KAGGLE_DATASET, Config

log = logging.getLogger(__name__)

TARGET = "default"

DEFAULT_STATUSES = frozenset(
    {"Charged Off", "Default", "Does not meet the credit policy. Status:Charged Off"}
)
NON_DEFAULT_STATUSES = frozenset(
    {"Fully Paid", "Does not meet the credit policy. Status:Fully Paid"}
)

# Application-time attributes (features). Columns >95 % missing in resolved
# loans (open_il_*, joint-application fields...) and free text are left out.
NUMERIC_RAW = [
    "loan_amnt",
    "int_rate",
    "installment",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "inq_last_6mths",
    "mths_since_last_delinq",
    "mths_since_last_record",
    "mths_since_last_major_derog",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "collections_12_mths_ex_med",
    "acc_now_delinq",
    "tot_coll_amt",
    "tot_cur_bal",
    "total_rev_hi_lim",
]
CATEGORICAL_RAW = [
    "term",
    "grade",
    "sub_grade",
    "emp_length",
    "home_ownership",
    "verification_status",
    "purpose",
    "addr_state",
    "zip_code",
    "initial_list_status",
]
DATE_RAW = ["issue_d", "earliest_cr_line"]
TEXT_FLAG_RAW = ["emp_title"]  # only used to derive "employer reported" flag

FEATURE_RAW = NUMERIC_RAW + CATEGORICAL_RAW + DATE_RAW + TEXT_FLAG_RAW

# Post-origination outcome fields: never features; used only to price errors.
COST_RAW = ["funded_amnt", "total_pymnt", "recoveries"]

# Explicit leakage list (documentation + a guard used in tests).
LEAKAGE_COLUMNS = frozenset(
    {
        "loan_status",
        "funded_amnt_inv",
        "total_pymnt",
        "total_pymnt_inv",
        "total_rec_prncp",
        "total_rec_int",
        "total_rec_late_fee",
        "recoveries",
        "collection_recovery_fee",
        "last_pymnt_d",
        "last_pymnt_amnt",
        "next_pymnt_d",
        "last_credit_pull_d",
        "out_prncp",
        "out_prncp_inv",
        "pymnt_plan",
    }
)

LOAD_COLUMNS = FEATURE_RAW + COST_RAW + ["loan_status"]


@dataclass(frozen=True)
class ModelingData:
    """Feature frame, binary target and non-feature metadata, row-aligned."""

    X: pd.DataFrame
    y: pd.Series
    meta: pd.DataFrame  # issue_date + cost-calibration columns


def locate_raw_csv(cfg: Config) -> Path:
    """Find ``loan.csv``: $CREDIT_RISK_CSV, then ./data/raw, then the Kaggle download."""
    env = os.environ.get("CREDIT_RISK_CSV")
    if env:
        path = Path(env)
        if not path.is_file():
            raise FileNotFoundError(f"CREDIT_RISK_CSV points to a missing file: {path}")
        return path
    local = cfg.data_dir / "raw" / "loan.csv"
    if local.is_file():
        return local
    try:
        import kagglehub
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise FileNotFoundError(
            "loan.csv not found. Place it at data/raw/loan.csv, set CREDIT_RISK_CSV, "
            "or `pip install kagglehub` to download it automatically."
        ) from exc
    log.info("Downloading %s from Kaggle via kagglehub", KAGGLE_DATASET)
    root = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    matches = sorted(root.rglob("loan.csv"))
    if not matches:
        raise FileNotFoundError(f"loan.csv not found in Kaggle download at {root}")
    return matches[0]


def load_raw(path: Path) -> pd.DataFrame:
    """Read only the columns the study needs (the full file is ~440 MB)."""
    df = pd.read_csv(path, usecols=LOAD_COLUMNS, low_memory=False)
    log.info("Loaded raw file %s: %s rows x %s cols", path.name, *df.shape)
    return df


def build_modeling_data(raw: pd.DataFrame) -> ModelingData:
    """Filter to resolved loans, build the target and separate features from metadata."""
    missing = set(LOAD_COLUMNS) - set(raw.columns)
    if missing:
        raise KeyError(f"raw data lacks required columns: {sorted(missing)}")

    resolved = raw[raw["loan_status"].isin(DEFAULT_STATUSES | NON_DEFAULT_STATUSES)]
    resolved = resolved.reset_index(drop=True)
    y = resolved["loan_status"].isin(DEFAULT_STATUSES).astype(np.int8).rename(TARGET)

    X = resolved[FEATURE_RAW].copy()
    leaked = LEAKAGE_COLUMNS & set(X.columns)
    assert not leaked, f"leakage columns in feature matrix: {leaked}"

    meta = resolved[COST_RAW].copy()
    meta["issue_date"] = pd.to_datetime(resolved["issue_d"], format="%b-%Y", errors="coerce")
    return ModelingData(X=X, y=y, meta=meta)


def load_modeling_data(cfg: Config, use_cache: bool = True) -> ModelingData:
    """Load resolved loans, caching the filtered frame as Parquet for fast reruns."""
    cache = cfg.data_dir / "processed" / "resolved_loans.parquet"
    if use_cache and cache.is_file():
        frame = pd.read_parquet(cache)
    else:
        raw = load_raw(locate_raw_csv(cfg))
        md = build_modeling_data(raw)
        frame = pd.concat([md.X, md.meta, md.y], axis=1)
        cache.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(cache, index=False)
    X = frame[FEATURE_RAW]
    meta = frame[COST_RAW + ["issue_date"]]
    y = frame[TARGET].astype(np.int8)
    return ModelingData(X=X, y=y, meta=meta)


@dataclass(frozen=True)
class Split:
    """Index sets (positions into ModelingData) for every data role in the study."""

    dev: np.ndarray
    test: np.ndarray
    selection: np.ndarray  # subset of dev, disjoint from `experiment`
    experiment: np.ndarray  # subset of dev
    holdout_pool: np.ndarray  # dev rows in neither working sample


def make_split(y: pd.Series, cfg: Config) -> Split:
    """Stratified dev/test split, then disjoint stratified working samples within dev."""
    idx = np.arange(len(y))
    dev, test = train_test_split(
        idx, test_size=cfg.test_size, stratify=y, random_state=cfg.seed
    )
    dev = np.sort(dev)
    test = np.sort(test)

    n_sel = min(cfg.selection_sample, len(dev) // 4)
    n_exp = min(cfg.experiment_sample, len(dev) // 2)
    rest, selection = train_test_split(
        dev, test_size=n_sel, stratify=y.iloc[dev], random_state=cfg.seed + 1
    )
    pool, experiment = train_test_split(
        rest, test_size=n_exp, stratify=y.iloc[rest], random_state=cfg.seed + 2
    )
    return Split(
        dev=dev,
        test=test,
        selection=np.sort(selection),
        experiment=np.sort(experiment),
        holdout_pool=np.sort(pool),
    )


def class_balance_report(y: pd.Series) -> pd.DataFrame:
    counts = y.value_counts().sort_index()
    out = pd.DataFrame({"count": counts, "share": counts / counts.sum()})
    out.index = out.index.map({0: "non-default (0)", 1: "default (1)"})
    out.loc["imbalance ratio (majority:minority)", "count"] = counts.max() / counts.min()
    return out
