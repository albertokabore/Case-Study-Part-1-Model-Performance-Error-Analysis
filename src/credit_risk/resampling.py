"""Class-imbalance treatments compared under identical repeated stratified CV.

Resamplers sit inside the imblearn pipeline after preprocessing, so synthetic
or removed rows only ever touch the *training* fold; every test fold keeps the
real-world default rate. Cost-sensitive class weighting is included as a
non-resampling reference point.

Note on SMOTE-family methods: after one-hot encoding, interpolation produces
fractional dummy values. SMOTENC avoids this but is far slower on ~60 features;
since the one-hot block is a minority of columns here, standard SMOTE/ADASYN are
used and the caveat is reported.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.over_sampling import ADASYN, SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler, TomekLinks
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import RepeatedStratifiedKFold

from .features import build_preprocessor
from .models import make_pipeline
from .validation import _fit_score

METHOD_ORDER = [
    "None (baseline)",
    "Class weighting",
    "Random oversampling",
    "Random undersampling",
    "SMOTE",
    "ADASYN",
    "Tomek links",
    "SMOTE-ENN",
    "SMOTE-Tomek",
]


def imbalance_treatments(seed: int) -> dict[str, tuple[object | None, str | None]]:
    """name -> (sampler, class_weight)."""
    return {
        "None (baseline)": (None, None),
        "Class weighting": (None, "balanced"),
        "Random oversampling": (RandomOverSampler(random_state=seed), None),
        "Random undersampling": (RandomUnderSampler(random_state=seed), None),
        "SMOTE": (SMOTE(k_neighbors=5, random_state=seed), None),
        "ADASYN": (ADASYN(n_neighbors=5, random_state=seed), None),
        "Tomek links": (TomekLinks(), None),
        "SMOTE-ENN": (SMOTEENN(random_state=seed), None),
        "SMOTE-Tomek": (SMOTETomek(random_state=seed), None),
    }


def resampled_class_counts(X, y, features, imputer: str, seed: int) -> pd.DataFrame:
    """Training-set size and default share after each sampler (one illustrative fit)."""
    prep = build_preprocessor(imputer=imputer, seed=seed)
    Z = prep.fit_transform(X, y)
    if features is not None:
        Z = Z[list(features)]
    y = np.asarray(y).astype(int)
    rows = []
    for name, (sampler, _) in imbalance_treatments(seed).items():
        if sampler is None:
            yr = y
        else:
            _, yr = clone(sampler).fit_resample(Z, y)
        rows.append(
            {
                "method": name,
                "n_rows": len(yr),
                "n_default": int(np.sum(yr == 1)),
                "n_non_default": int(np.sum(yr == 0)),
                "default_share": float(np.mean(yr == 1)),
            }
        )
    return pd.DataFrame(rows).set_index("method")


def run_resampling_study(
    X: pd.DataFrame,
    y: np.ndarray,
    features,
    models=("logreg", "hgb"),
    imputer: str = "median",
    n_splits: int = 5,
    n_repeats: int = 2,
    seed: int = 0,
    hgb_max_iter: int = 200,
    hgb_learning_rate: float = 0.05,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Per-fold metrics for every (model, treatment, fold); identical folds for all."""
    y = np.asarray(y).astype(int)
    splits = list(RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed).split(X, y))
    jobs = []
    for model in models:
        for method, (sampler, cw) in imbalance_treatments(seed).items():
            pipe = make_pipeline(
                model,
                sampler=sampler,
                features=features,
                imputer=imputer,
                class_weight=cw,
                seed=seed,
                hgb_max_iter=hgb_max_iter,
                hgb_learning_rate=hgb_learning_rate,
            )
            for f, (tr, te) in enumerate(splits):
                jobs.append((model, method, f, pipe, tr, te))
    out = Parallel(n_jobs=n_jobs)(
        delayed(_fit_score)(pipe, X, y, tr, te, 0.5) for _, _, _, pipe, tr, te in jobs
    )
    rows = [
        {"model": model, "method": method, "fold": f, **m}
        for (model, method, f, *_), (_, _, m) in zip(jobs, out)
    ]
    return pd.DataFrame(rows)
