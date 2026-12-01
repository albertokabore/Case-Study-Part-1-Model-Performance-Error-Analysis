"""Generate notebooks/credit_risk_case_study.ipynb (then execute it with nbconvert).

The notebook drives the same stage functions as scripts/run_pipeline.py. Stage
results are cached in reports/cache, so after a full pipeline run executing
the notebook only re-renders results; delete the cache to recompute inside it.
Every number printed in the notebook is computed from the stage results - no
figures are typed in by hand.
"""

from __future__ import annotations

from pathlib import Path

import sys

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import notebook_text as T  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
cells = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip()))


def narrative(text: str | None, heading: str) -> None:
    if text is None:
        raise SystemExit(f"notebook_text.py: section '{heading}' has not been written yet")
    md(text)


md(
    """
# Case Study Part 1 - Model Performance & Error Analysis
## Credit risk assessment with comprehensive validation

**Albert Kabore**

PhD student in AI

University of the Cumberlands

**Data:** Lending Club loans 2007-2015, Kaggle `ranadeep/credit-risk-dataset` (`loan.csv`, 887,379 loans x 74 columns),
the example dataset named in the assignment. No other data source is used.

This notebook walks through the seven steps of the brief. All computation lives in the `credit_risk` package
(`src/credit_risk/`); each step below calls one stage function, shows its tables and figures, and prints a short
data-driven summary. The corrected Word report is in `reports/`.

> Stage results are cached in `reports/cache/`. After `python scripts/run_pipeline.py` this notebook simply
> renders them; delete that folder to recompute everything here (about 2 hours on an 8-core, 8 GB laptop).
"""
)
narrative(T.INTRODUCTION, "introduction")
code(
    """
import sys, warnings, logging
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

import numpy as np, pandas as pd
from IPython.display import Image, display, Markdown
pd.set_option("display.max_columns", 40, "display.width", 200, "display.float_format", "{:.4f}".format)

from credit_risk.config import Config
from credit_risk import experiments as E
from credit_risk.models import MODEL_LABELS

cfg = Config().with_(output_dir=ROOT / "reports", data_dir=ROOT / "data")
ctx = E.load_context(cfg)
fig = lambda name, width=900: display(Image(filename=str(cfg.figures_dir / f"{name}.png"), width=width))
print(f"Resolved loans: {len(ctx['data'].y):,}")
"""
)

# ----------------------------------------------------------------- step 1
md(
    """
## Step 1 - Data collection & class imbalance

* **Target.** Only loans with a *known* outcome are used: `Fully Paid` (0) versus `Charged Off` / `Default` (1),
  including the two "does not meet the credit policy" variants. `Current`, `Issued`, `In Grace Period` and `Late`
  loans have not finished yet, so their outcome is unknown and they are excluded.
* **Leakage control.** Predictors describe the borrower and loan terms at origination; rate and grade assume
  the lender's offer is known. Post-origination fields
  (payments, recoveries, last payment / credit-pull dates, outstanding principal...) are removed. `funded_amnt`
  and `total_pymnt` are kept *only* to price errors in dollars.
* **Credit score.** This Kaggle file has no FICO column. Lending Club's own `grade` / `sub_grade` (assigned from the
  applicant's credit profile) is the available proxy and is used as such.
* **Data roles.** 20% stratified test hold-out (used once, at the end). Within the 80% development set,
  disjoint stratified samples are used for preprocessing/feature-selection decisions and for the comparative
  experiments.
"""
)
code(
    """
r = E.run_stage(cfg, "data", E.stage_data, ctx)
display(r["class_balance"]); display(r["roles"])
print(f"Default rate {r['default_rate']:.2%} -> imbalance {r['imbalance_ratio']:.2f} : 1 (non-default : default); "
      f"issue dates {r['issue_date_range'][0]} to {r['issue_date_range'][1]}")
fig("01_class_balance"); fig("01_missingness", 650)
"""
)

narrative(T.OBS_STEP1, "class balance outputs")

# ----------------------------------------------------------------- step 2
md(
    """
## Step 2 - Preprocessing

* **Missing values** - five strategies compared with the same 5-fold stratified CV and model (class-weighted
  logistic regression): median, mean, KNN (k=5, distance-weighted, on standardised data), iterative chained-equation
  imputation (BayesianRidge, posterior mean) and multiple stochastic chained-equation imputations (MICE,
  one model per completed data set, predictions pooled). Pooling is predictive; Rubin-rule inference is not
  implemented. Missing-value indicators are added for potentially informative missingness.
  A masking experiment (hide 10% of observed values, measure reconstruction RMSE in SD units) checks imputation
  quality directly.
* **Encoding** - one-hot for low-cardinality nominal variables (home ownership, verification, purpose, listing
  status; rare levels pooled); cross-fitted **target encoding** for high-cardinality `addr_state` (51 levels) and
  `zip_code` (~890 levels); grade/sub-grade/term/employment length as ordinal numbers.
* **Scaling** - standardisation (z-scores); skewed dollar amounts are log-transformed first.
* **Derived features** - loan-to-income, payment-to-income, DTI including the new instalment, recomputed revolving
  utilisation, revolving balance-to-income, open-account ratio (see Step 3 for the rest).

Every transformer is fitted inside each training fold only.
"""
)
code(
    """
r = E.run_stage(cfg, "imputation", E.stage_imputation, ctx)
display(r["summary"])
display(E.run_stage(cfg, "imputation_masking", E.stage_imputation_masking, ctx)["masking_rmse"])
print("Imputer carried forward:", ctx["imputer"])
fig("02_imputation", 700)
"""
)

narrative(T.OBS_STEP2, "imputation outputs")

# ----------------------------------------------------------------- step 3
md(
    """
## Step 3 - Feature extraction & selection

Domain features: **payment-history patterns** (ever / recently delinquent, public record, major derogatory,
count of derogatory events, inquiry intensity), **credit age** (months from earliest credit line to issue date),
affordability ratios and **interaction terms** (rate x term, DTI x utilisation,
loan-to-income x rate, inquiries x utilisation).

Three selection methods are run on the *selection sample*: mutual information (filter), LASSO / L1-logistic with
CV-chosen penalty (embedded) and RFECV with logistic regression (wrapper). A feature is kept if at least two of
the three choose it. The subsets are then evaluated on the separate *experiment sample*. The selectors' own
inner CV uses a matrix preprocessed on all selection rows; its internal scores are exploratory.
"""
)
code(
    """
r = E.run_stage(cfg, "selection", E.stage_selection, ctx)
print(f"RFECV kept {r['rfecv_n']}, LASSO kept {r['lasso_n']} (C={r['lasso_C']:.4g}), MI top-k = {r['mi_top_k']}; "
      f"consensus = {len(r['selected'])} features")
display(r["validation"])
display(r["table"].head(40))
fig("03_feature_selection", 1100); fig("03_feature_correlation", 750)
"""
)

narrative(T.OBS_STEP3, "feature-selection outputs")

# ----------------------------------------------------------------- step 4
md(
    """
## Step 4 - Cross-validation strategies

* Single run of k-fold (k=5, 10), stratified k-fold (k=5, 10) and **TimeSeriesSplit** after sorting by issue month.
  Boundary months overlap, features were selected using later loans, and historical label availability is
  unknown. Treat this as a date-ordered sensitivity analysis, rather than a historical backtest.
* **Estimator variance:** each shuffled scheme is re-run with many different seeds; the SD of the resulting CV
  estimates measures how much the answer depends on the random partition.
* **LOOCV** needs one fit per loan, so it is studied on small samples (n = 1,000) where it is feasible, against
  a finite reference estimate measured on 30,000 development loans outside the sampling pool. The five small
  samples are separately drawn and may overlap.
"""
)
code(
    """
r = E.run_stage(cfg, "cv", E.stage_cv, ctx)
cols = [c for c in r["single_run"].columns if c.split("_")[0] in ("roc", "pr", "fold", "total", "n")]
display(r["single_run"][cols])
display(r["estimator_variance"]); display(r["loocv_summary"]); display(r["time_series_folds"])
fig("04_cv_fold_auc"); fig("04_cv_estimator_variance"); fig("04_loocv_study"); fig("04_cv_time_series")
"""
)

narrative(T.OBS_STEP4, "validation outputs")

# ----------------------------------------------------------------- step 5
md(
    """
## Step 5 - Resampling for class imbalance

Random over-/under-sampling, SMOTE, ADASYN, Tomek-link cleaning, SMOTE-ENN and SMOTE-Tomek, plus no treatment and
balanced class weighting as references. Each sits *inside* the pipeline (training folds only), for logistic
regression and histogram gradient boosting, on identical repeated stratified folds (5x2). Comparison uses
imbalance-appropriate metrics (PR-AUC, ROC-AUC, F1, G-mean, MCC, recall, precision, Brier), a Friedman test with
Nemenyi critical difference, and corrected resampled t-tests against the untreated baseline. The pairwise
p-values are unadjusted. Friedman/Nemenyi results are exploratory because folds are dependent.
"""
)
code(
    """
r = E.run_stage(cfg, "resampling", E.stage_resampling, ctx)
display(r["counts"])
show = [c for c in r["summary"].columns if c.endswith("_mean")]
display(r["summary"][show])
print("Best (model, treatment) by mean PR-AUC:", r["best_by_pr_auc"], "| best by F1 at 0.5:", r["best_by_f1_at_0.5"])
display(pd.DataFrame({k: {kk: vv for kk, vv in v.items() if kk != "mean_ranks"} for k, v in r["friedman"].items()}).T)
fig("05_resampling_heatmap_logreg", 1000); fig("05_resampling_heatmap_hgb", 1000)
fig("05_resampling_pr_tradeoff_hgb", 700); fig("05_resampling_ranks_hgb_pr_auc", 750); fig("05_resampling_ranks_hgb_f1", 750)
"""
)
narrative(T.OBS_STEP5, "resampling outputs")
code(
    """
r = E.run_stage(cfg, "models", E.stage_models, ctx)
display(r["summary"]); display(r["tests"])
print("Model carried forward:", MODEL_LABELS[ctx["best_model"]], "with treatment:", ctx["treatment"])
fig("06_model_comparison_prauc", 800)
"""
)

narrative(T.OBS_MODELS, "models")

# ----------------------------------------------------------------- step 6
md(
    """
## Step 6 - Bootstrap analysis

B bootstrap training sets are drawn with replacement from one fixed 20,000-loan subset. Each fitted pipeline
is scored on its OOB loans. Reported: OOB distributions, OOB ensemble predictions, .632/.632+ estimators, and
prediction/coefficient stability. The 1-AUC .632 extension is heuristic. Stability mixes in-bag and OOB cases.
Native forest OOB accuracy is descriptive because preprocessing precedes its internal bootstrap. Test-metric
percentile and approximate BCa intervals are reported next; OOB percentile ranges are a different quantity.
"""
)
code(
    """
r = E.run_stage(cfg, "bootstrap", E.stage_bootstrap, ctx)
display(r["oob_distribution"]); display(r["estimators_632"]); display(r["stability"]); display(r["oob_ensemble"])
print(f"Random-forest built-in OOB accuracy on the same {r['n_rows']:,} rows: {r['rf_native_oob_accuracy']:.4f}")
display(r["lr_coefficients"].head(20))
fig("07_bootstrap_distributions", 1100); fig("07_bootstrap_lr_coefficients", 800)
"""
)

narrative(T.OBS_STEP6, "bootstrap outputs")

# ----------------------------------------------------------------- step 7
md(
    """
## Step 7 - Final model, test-set confidence intervals and error analysis

The chosen pipeline is refitted on the full development set. Decision thresholds are chosen on development
out-of-fold predictions only: F1-optimal (best precision/recall balance) and cost-optimal, using a cost model
estimated from development loans (average realised loss on a default vs. average net income on a repaid loan).
The test set is scored after model and threshold selection. 95% intervals use paired test-row bootstrap
resampling and approximate BCa acceleration (2,000 resamples, grouped jackknife), plus DeLong for ROC-AUC.
They condition on the fitted model, thresholds and development cost weights. They do not describe individual
outcome certainty or include retraining uncertainty. The full development OOF evaluation is not nested.
"""
)
code(
    """
r = E.run_stage(cfg, "final", E.stage_final, ctx)
print("Cost model:", {k: round(v, 3) for k, v in r["cost_model"].items()})
print("Thresholds chosen on development OOF predictions:", r["thresholds"])
display(r["test_metrics"])
display(r["ci_f1_threshold"]); display(r["ci_cost_threshold"])
auc, lo, hi = r["delong_auc_ci"]; print(f"DeLong 95% CI for test ROC-AUC: {auc:.4f} [{lo:.4f}, {hi:.4f}]")
print("DeLong best vs reference:", r["delong_best_vs_ref"]); print("McNemar:", r["mcnemar_best_vs_ref"])
fig("08_test_roc_pr", 1000); fig("08_test_ci", 750); fig("09_threshold_sweep", 1000)
"""
)
code(
    """
r = E.run_stage(cfg, "errors", E.stage_errors, ctx)
display(r["confusion_f1"]); display(r["confusion_cost"]); display(r["dollars"])
display(r["profile"]); display(r["deciles"])
for k in ("grade", "term", "purpose", "income_quintile", "issue_year"):
    display(Markdown(f"**Errors by {k}**")); display(r["segments"][k])
print("High-confidence errors:", r["high_confidence_errors"])
fig("09_confusion_f1", 450); fig("09_confusion_cost", 450); fig("09_calibration", 500)
fig("09_segment_grade", 700); fig("09_segment_year", 700); fig("09_segment_purpose", 700)
"""
)
narrative(T.OBS_STEP7, "test performance and error outputs")
code(
    """
path = E.export_summary(cfg, ctx)
print("Machine-readable summary written to", path.relative_to(ROOT))
"""
)
narrative(T.FINAL_INSIGHTS, "final insights")
narrative(T.RECOMMENDATIONS, "recommendations")
narrative(T.CONCLUSION, "conclusion")
md("The corrected research report is `reports/Credit_Risk_Case_Study_Report_Black_Text.docx`.")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "credit_risk_case_study.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
