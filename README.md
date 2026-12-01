# Case Study Part 1 - Model Performance & Error Analysis

Credit-risk (loan default) classification with rigorous validation: multiple
imputation strategies, domain feature engineering, three feature-selection
methods, shuffled, leave-one-out and date-ordered validation, nine
class-imbalance treatments, a bootstrap/OOB study with percentile
and BCa confidence intervals, and a cost-aware error analysis.

**Dataset:** Lending Club loans 2007-2015 from Kaggle,
[`ranadeep/credit-risk-dataset`](https://www.kaggle.com/datasets/ranadeep/credit-risk-dataset)
(`loan/loan.csv`, 887,379 rows x 74 columns), the example dataset named in the
assignment. No other data is used.

| Deliverable | Location |
|---|---|
| Research report - Word | [`reports/Credit_Risk_Case_Study_Report_Black_Text.docx`](reports/Credit_Risk_Case_Study_Report_Black_Text.docx) |
| Executed notebook: introduction, all seven methods with bullet analyses following the outputs, final insights, recommendations, conclusion | [`notebooks/credit_risk_case_study.ipynb`](notebooks/credit_risk_case_study.ipynb) |
| Every result table (CSV) | [`reports/tables/`](reports/tables/) |
| Every figure (PNG) | [`reports/figures/`](reports/figures/) |
| Machine-readable summary | [`reports/results_summary.json`](reports/results_summary.json) |

The editable report source is `scripts/report_source.md`.

## Project layout

```
src/credit_risk/
  config.py          experiment sizes & seeds (one place), fast smoke config
  data.py            Kaggle download, target definition, leakage control, data roles
  features.py        domain features + imputation / encoding / scaling transformers
  selection.py       mutual information, LASSO, RFECV, consensus vote
  models.py          imblearn pipelines (resampling only ever touches training folds)
  validation.py      k-fold, stratified, LOOCV, time-series CV; estimator variance; LOOCV bias study
  resampling.py      ROS, RUS, SMOTE, ADASYN, Tomek, SMOTE-ENN, SMOTE-Tomek, class weights
  bootstrap.py       OOB bootstrap study, .632/.632+, percentile & BCa intervals
  stats_tests.py     corrected resampled t-test, Friedman/Nemenyi, McNemar, DeLong
  metrics.py         imbalance metrics, cost model, threshold sweep
  error_analysis.py  confusion/cost accounting, segment error rates, error profiles, calibration
  plotting.py        report figures
  experiments.py     the study, one stage per assignment step, with result caching
scripts/
  run_pipeline.py    run everything headless
  build_notebook.py  (re)generate the notebook (narrative text in notebook_text.py)
  build_report_docx.py  build the corrected Word report from scripts/report_source.md with python-docx
  refresh_ci_metrics.py  add omitted CI metrics from saved test predictions
  build_report_docx.js  alternative Word builder (needs: npm install docx@9)
tests/               pytest suite (real Kaggle loans only; skipped if the dataset is absent)
```

## Reproduce

```bash
python -m pip install -r requirements.txt
python scripts/run_pipeline.py            # ~2 h on an 8-core / 8 GB laptop (memory-bound); downloads data via kagglehub
python scripts/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/credit_risk_case_study.ipynb
python -m pytest                          # tests run on real loans from the Kaggle file (no synthetic data)
python scripts/build_report_docx.py        # rebuild the single corrected report
```

* The raw file is located in this order: `$CREDIT_RISK_CSV`, `data/raw/loan.csv`,
  then an automatic `kagglehub` download (public dataset). `data/` is git-ignored.
* Stage results are cached in `reports/cache/` (git-ignored); `--fresh` recomputes.
* `python scripts/run_pipeline.py --fast --output-dir <tmp>` runs a small smoke version of every stage. `--keep-awake` stops Windows from sleeping during a long run.
* All randomness is seeded from `Config.seed` (42).

## Validation design and limits

* Features describe borrowers and loan terms at origination. Post-origination payment fields only estimate
  development costs and describe retrospective errors. Rates and grades assume the lender's offer is known.
* Comparative CV and external bootstrap fits refit preprocessing and resampling within training folds.
  Feature-selection inner CV instead uses a preprocessed selection matrix; its scores are exploratory.
* The 20% test set is separate from model and threshold selection. Selection and experiment samples are
  disjoint, but the experiment sample is reused across comparisons and both are included in final development.
* Stratified 10-fold was the most repeatable shuffled scheme. The date-ordered study shares boundary months,
  uses features selected from later loans, and lacks historical outcome-availability timestamps. It is a
  sensitivity analysis, not a validated historical backtest.
* `pr_auc` in the tables means average precision. Bootstrap test intervals condition on fixed predictions
  and thresholds; BCa acceleration is approximated with a grouped jackknife.
* The report includes final insights, recommendations and study limitations. Observations analyse the displayed outputs and appear as
  bullets immediately after the relevant results in the notebook. The separate Research Project Rubric was not provided, so rubric compliance
  could not be verified.
