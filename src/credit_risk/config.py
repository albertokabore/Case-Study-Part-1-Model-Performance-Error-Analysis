"""Central experiment configuration.

Every experiment size and random seed lives here, so a run can be reproduced
exactly and a fast "smoke" configuration can be swapped in for tests and CI.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
KAGGLE_DATASET = "ranadeep/credit-risk-dataset"


@dataclass(frozen=True)
class Config:
    """Experiment configuration (immutable; derive variants with :meth:`with_`)."""

    seed: int = 42
    # Hold-out test set: touched exactly once, at the very end of the study.
    test_size: float = 0.20

    # Working samples drawn (disjointly) from the development set. The full
    # development set (~205k loans) is used for the final model; comparative
    # experiments run on stratified samples so that dozens of pipelines x folds
    # stay tractable on a laptop.
    selection_sample: int = 20_000  # feature-selection data (disjoint from CV data)
    experiment_sample: int = 40_000  # CV-strategy / resampling / model comparison
    imputation_sample: int = 20_000  # imputation-method comparison
    mice_imputations: int = 5  # m for proper multiple imputation (MICE)

    # Cross-validation study
    cv_seed_repeats: int = 20  # re-shuffles used to measure CV-estimator variance
    loocv_sample: int = 1_000  # LOOCV fits n models, so it runs on a small sample
    loocv_replicates: int = 5  # independent small samples for the LOOCV bias/variance study
    loocv_truth_size: int = 30_000  # independent rows that define the "true" performance

    # Resampling study (RepeatedStratifiedKFold n_splits x n_repeats)
    resampling_splits: int = 5
    resampling_repeats: int = 2

    # Final model: rows of the development set used (None = all ~205k).
    final_dev_size: int | None = None

    # Bootstrap study
    n_bootstrap_models: int = 200  # bootstrap training sets (OOB study)
    bootstrap_train_size: int = 20_000
    n_bootstrap_ci: int = 2_000  # resamples for percentile / BCa intervals
    jackknife_groups: int = 200  # grouped jackknife for the BCa acceleration
    ci_level: float = 0.95

    # Gradient boosting capacity used throughout
    hgb_max_iter: int = 200
    hgb_learning_rate: float = 0.05

    n_jobs: int = 3  # 8 cores, but <1 GB RAM free on the 8 GB dev machine: memory-bound
    output_dir: Path = field(default=PROJECT_ROOT / "reports")
    data_dir: Path = field(default=PROJECT_ROOT / "data")

    @property
    def figures_dir(self) -> Path:
        return self.output_dir / "figures"

    @property
    def tables_dir(self) -> Path:
        return self.output_dir / "tables"

    def with_(self, **changes) -> "Config":
        return replace(self, **changes)

    def ensure_dirs(self) -> None:
        for d in (self.output_dir, self.figures_dir, self.tables_dir, self.data_dir):
            d.mkdir(parents=True, exist_ok=True)

    @classmethod
    def fast(cls, **overrides) -> "Config":
        """Tiny configuration for smoke tests; finishes in well under a minute."""
        base = dict(
            selection_sample=1_500,
            experiment_sample=2_500,
            imputation_sample=1_500,
            mice_imputations=2,
            cv_seed_repeats=2,
            loocv_sample=120,
            loocv_replicates=2,
            loocv_truth_size=1_000,
            resampling_splits=3,
            resampling_repeats=1,
            n_bootstrap_models=8,
            bootstrap_train_size=1_000,
            n_bootstrap_ci=200,
            jackknife_groups=40,
            hgb_max_iter=30,
            final_dev_size=6_000,
        )
        base.update(overrides)
        return cls(**base)

    @classmethod
    def from_env(cls) -> "Config":
        """``CREDIT_RISK_FAST=1`` selects the smoke configuration."""
        return cls.fast() if os.environ.get("CREDIT_RISK_FAST") == "1" else cls()
