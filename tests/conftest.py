"""Shared fixtures - built exclusively from the assignment's Kaggle dataset.

No synthetic or simulated data is used anywhere in the test-suite: every test
runs on real loans from ``loan.csv`` (Kaggle ``ranadeep/credit-risk-dataset``)
and checks the project's code against independent references (scikit-learn,
SciPy, statsmodels, or the formula applied directly to the real columns).
Tests are skipped if the dataset is not available locally.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from credit_risk.config import Config  # noqa: E402
from credit_risk.data import LOAD_COLUMNS, ModelingData, load_modeling_data, locate_raw_csv  # noqa: E402


@pytest.fixture(scope="session")
def full_data() -> ModelingData:
    try:
        return load_modeling_data(Config())
    except FileNotFoundError as exc:  # pragma: no cover - depends on environment
        pytest.skip(f"Kaggle dataset not available: {exc}")


@pytest.fixture(scope="session")
def raw_head() -> pd.DataFrame:
    """First 60,000 raw rows of loan.csv (all nine loan statuses occur in them)."""
    try:
        path = locate_raw_csv(Config())
    except FileNotFoundError as exc:  # pragma: no cover
        pytest.skip(f"Kaggle dataset not available: {exc}")
    return pd.read_csv(path, usecols=LOAD_COLUMNS, nrows=60_000, low_memory=False)


def _stratified_rows(y: pd.Series, n: int, seed: int) -> np.ndarray:
    from sklearn.model_selection import train_test_split

    idx, _ = train_test_split(np.arange(len(y)), train_size=n, stratify=y, random_state=seed)
    return np.sort(idx)


@pytest.fixture(scope="session")
def modeling(full_data) -> ModelingData:
    """1,200 real resolved loans (stratified sample) for pipeline tests."""
    rows = _stratified_rows(full_data.y, 1_200, seed=0)
    return ModelingData(
        X=full_data.X.iloc[rows].reset_index(drop=True),
        y=full_data.y.iloc[rows].reset_index(drop=True),
        meta=full_data.meta.iloc[rows].reset_index(drop=True),
    )


@pytest.fixture(scope="session")
def scored(full_data):
    """3,000 real loans: true default flag plus real risk scores (no model needed).

    LC's interest rate and sub-grade are genuine risk signals assigned at
    origination, so they serve as real 'classifier scores' for testing metric,
    statistical-test and bootstrap code.
    """
    rows = _stratified_rows(full_data.y, 3_000, seed=1)
    X = full_data.X.iloc[rows]
    sub = X["sub_grade"].astype(str)
    sub_num = (sub.str[0].map({g: i for i, g in enumerate("ABCDEFG")}) * 5 + sub.str[1].astype(int)).to_numpy(float)
    return {
        "y": full_data.y.iloc[rows].to_numpy().astype(int),
        "int_rate": X["int_rate"].to_numpy(float),
        "sub_grade_num": sub_num,
        "revol_util": X["revol_util"].fillna(X["revol_util"].median()).to_numpy(float),
        "annual_inc": X["annual_inc"].to_numpy(float),
        "funded": full_data.meta["funded_amnt"].iloc[rows].to_numpy(float),
        "total_pymnt": full_data.meta["total_pymnt"].iloc[rows].to_numpy(float),
    }
