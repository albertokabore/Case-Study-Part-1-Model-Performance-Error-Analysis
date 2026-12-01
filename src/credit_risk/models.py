"""Model / pipeline factory.

Every estimator is wrapped in an ``imblearn.pipeline.Pipeline`` so that the
resampling step is applied **only while fitting** (to the training fold) and is
skipped at prediction time - test folds always keep their natural class mix.
"""

from __future__ import annotations

from typing import Sequence

from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from .features import ColumnSubset, preprocessing_steps

MODEL_NAMES = ("logreg", "hgb", "rf")
MODEL_LABELS = {
    "logreg": "Logistic regression",
    "hgb": "Hist. gradient boosting",
    "rf": "Random forest",
}


def make_estimator(
    name: str,
    seed: int = 0,
    class_weight: str | None = None,
    hgb_max_iter: int = 200,
    hgb_learning_rate: float = 0.05,
    n_jobs: int | None = None,
):
    if name == "logreg":
        return LogisticRegression(
            C=1.0, max_iter=2000, solver="lbfgs", class_weight=class_weight
        )
    if name == "hgb":
        # Early stopping off: with resampled training data the internal
        # validation split would contain synthetic samples.
        return HistGradientBoostingClassifier(
            max_iter=hgb_max_iter,
            learning_rate=hgb_learning_rate,
            max_leaf_nodes=31,
            min_samples_leaf=50,
            l2_regularization=1.0,
            early_stopping=False,
            class_weight=class_weight,
            random_state=seed,
        )
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=20,
            max_features="sqrt",
            oob_score=True,
            class_weight=class_weight,
            n_jobs=n_jobs,
            random_state=seed,
        )
    raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")


def make_pipeline(
    model: str = "logreg",
    sampler=None,
    features: Sequence[str] | None = None,
    imputer: str = "median",
    scaler: str = "standard",
    class_weight: str | None = None,
    seed: int = 0,
    hgb_max_iter: int = 200,
    hgb_learning_rate: float = 0.05,
    n_jobs: int | None = None,
) -> ImbPipeline:
    """preprocess -> (feature subset) -> (resampler) -> classifier."""
    steps = [
        *preprocessing_steps(imputer=imputer, scaler=scaler, seed=seed),
        ("select", ColumnSubset(list(features) if features is not None else None)),
    ]
    if sampler is not None:
        steps.append(("resample", sampler))
    steps.append(
        (
            "model",
            make_estimator(
                model,
                seed=seed,
                class_weight=class_weight,
                hgb_max_iter=hgb_max_iter,
                hgb_learning_rate=hgb_learning_rate,
                n_jobs=n_jobs,
            ),
        )
    )
    return ImbPipeline(steps)
