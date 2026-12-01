# Credit Risk Assessment with Comprehensive Validation

### Case Study Part 1: Model Performance & Error Analysis

**Albert Kabore**

PhD student in AI

University of the Cumberlands

**Dataset:** Lending Club loan data 2007–2015, Kaggle `ranadeep/credit-risk-dataset` (`loan/loan.csv`, 887,379 loans × 74 columns), the example dataset named in the assignment. No other data source was used.

**Reproducibility:** all code is in `src/credit_risk/`; every number below is read from the CSV tables in `reports/tables/`, produced by `python scripts/run_pipeline.py` (random seed 42).

## Abstract

This study evaluates loan-default prediction using 256,939 Lending Club loans with observed repayment or default outcomes. Defaults account for 18.38% of the sample. The experiments compare five imputation approaches, three feature selectors, shuffled and date-ordered cross-validation, nine imbalance treatments, three classifiers, and 200 bootstrap fits per model. Stratified 10-fold CV was the most repeatable shuffled scheme; LOOCV had the largest estimation error in five small-sample comparisons. No imbalance treatment showed a statistically resolved improvement in risk ranking. The selected histogram gradient-boosting model achieved **ROC-AUC 0.717 (95% CI 0.711–0.723)** and **average precision 0.360 (0.350–0.369)** on a held-out set of 51,388 loans. At the development-selected F1 threshold, recall was **58.6%**, precision **32.4%**, and F1 **0.417**. False positives were more frequent, while the development cost model assigned a missed default 4.3 times the cost of declining a repaying loan. The estimates apply to funded loans with recorded outcomes. Incomplete follow-up, development-data reuse and gaps in the temporal validation prevent extending them directly to future applicants.

## 1. Introduction

Credit decisions involve two costs: approving a loan that defaults and declining one that would have been repaid. This study estimates default risk and examines how validation, class imbalance and decision thresholds affect those errors. The analysis compares performance estimates across data partitions, measures variation under resampling, and traces the financial consequences of missed defaults and false alarms.

The work follows the seven steps of the assignment brief:

1. data collection and verification of class imbalance;
2. preprocessing with several imputation methods, categorical encoding, scaling and derived ratios;
3. domain feature engineering and feature selection with RFE, mutual information and LASSO;
4. a comparison of cross-validation strategies: k-fold (k = 5, 10), stratified k-fold, LOOCV and a time-series split;
5. a comparison of resampling methods for class imbalance: random over- and undersampling, SMOTE, ADASYN, Tomek links, SMOTE-ENN and SMOTE-Tomek;
6. bootstrap analysis with out-of-bag (OOB) error and percentile/BCa confidence intervals;
7. interpretation, error analysis and business recommendations.

## 2. Data

### 2.1 Target definition

Only loans with a **known final outcome** are usable for supervised learning. `Fully Paid` loans (including "does not meet the credit policy. Status: Fully Paid") are labelled 0. `Charged Off` and `Default` loans (including the policy variant) are labelled 1. Loans that are `Current`, `Issued`, `In Grace Period` or `Late` had not finished at the data cut-off, so their outcome is unknown. Labelling them as non-defaults would introduce label noise, so they were excluded.

### 2.2 Class imbalance

| Class | Loans | Share |
|---|---:|---:|
| Non-default (0) | 209,711 | 81.62% |
| Default (1) | 47,228 | 18.38% |
| **Total resolved loans** | **256,939** | |

The imbalance ratio is **4.44 : 1**. Predicting non-default for every loan would give 81.6% accuracy but zero recall for defaults. Accuracy is therefore reported only as context. The main measures are ROC-AUC, average precision, precision, recall, F1, G-mean, MCC, Brier score, and log loss. Throughout the saved tables, `pr_auc` means scikit-learn's **average precision (AP)**, a recall-weighted summary of precision; it is not the trapezoidal area under the precision–recall curve. The observed default prevalence, 0.1838, provides a reference for AP. See the [average precision documentation](https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.average_precision_score.html).

![Class balance and default rate by year](../reports/figures/01_class_balance.png)

Observed default rates differ by issue year, from 12.1% (2015) to 26.2% (2007). Among 2007–2014 vintages, the minimum is 13.7% (2009). These differences motivate date-ordered validation, although they do not by themselves establish temporal dependence. In particular, the 2015 sample contains only loans whose repayment or default outcome was already observed. Its rate cannot be interpreted as the eventual default rate of the complete 2015 cohort.

### 2.3 Feature coverage required by the brief

| Required by the brief | Available in the dataset |
|---|---|
| Credit score | No FICO field in this file. Lending Club's `grade`/`sub_grade` (assigned from the applicant's credit profile) and `int_rate` are used as the credit-score proxy |
| Income | `annual_inc` |
| Loan amount | `loan_amnt`, `installment`, `term` |
| Employment history | `emp_length` (years) and whether an employer title was given |
| Credit history | delinquencies, public records, inquiries, revolving balance and utilisation, open/total accounts, earliest credit line |
| Binary outcome | derived from `loan_status` (Section 2.1) |

### 2.4 Leakage control and data roles

Predictors describe the borrower and the loan at **origination**. Payment and recovery fields recorded afterward (`total_pymnt`, `recoveries`, `last_pymnt_d`, `out_prncp`, `last_credit_pull_d` and others) are excluded. `funded_amnt` and `total_pymnt` are retained separately to estimate development costs and describe errors. Grade, interest rate, installment, and term describe Lending Club's offer, so the model assumes those terms are already known. It is not an independent assessment of applicants before loan pricing, and this funded-loan dataset does not represent rejected applicants.

| Data role | Loans | Default rate | Used for |
|---|---:|---:|---|
| Test hold-out (20%, stratified) | 51,388 | 18.38% | final evaluation, used once |
| Development set (80%) | 205,551 | 18.38% | final model fit and threshold choice |
| ↳ selection sample | 20,000 | 18.38% | imputation choice, feature selection |
| ↳ experiment sample | 40,000 | 18.38% | CV, resampling and model comparisons |
| ↳ remaining pool | 145,551 | 18.38% | independent "truth" set for the LOOCV study |

The selection and experiment samples do not overlap. This separates feature discovery from the later comparisons. In those comparisons, preprocessing and resampling are fitted within each training fold, consistent with [imbalanced-learn's guidance on leakage](https://imbalanced-learn.org/stable/common_pitfalls.html). The selector's own inner CV uses a matrix preprocessed on the complete selection sample, however, so its internal scores are exploratory. The experiment sample is also reused to choose the treatment and classifier. Final development OOF predictions use those fixed choices and include the selection rows; they are suitable for threshold development but are not a nested evaluation of the entire selection process. The separate test set remains outside model and threshold selection.

## 3. Methods

### 3.1 Preprocessing (Step 2)

* **Missing values.** Five approaches were compared under identical 5-fold stratified CV with class-weighted logistic regression: median, mean, KNN (k = 5, distance-weighted, on standardised data), deterministic iterative imputation with Bayesian ridge, and multiple stochastic chained-equation imputations. The last approach fitted five models and averaged their validation predictions. This is predictive pooling; it does not implement Rubin's rules for parameter inference or establish that the imputation model is correctly specified. Missing indicators were added for nine columns. Missing delinquency history may indicate no recorded event, but missingness can also reflect collection practices. A masking experiment hid 10% of observed values for eight variables and dependent features to compare reconstruction error under artificial missingness.
* **Encoding.** One-hot encoding for low-cardinality nominal variables (home ownership, verification status, purpose, listing status; rare levels pooled). Cross-fitted **target encoding** for the high-cardinality `addr_state` (51 levels) and `zip_code` (~890 levels). Ordinal numbers for grade, sub-grade, term and employment length.
* **Scaling.** Standardisation (z-scores), applied after a log transform of skewed dollar amounts.
* **Derived ratios.** Loan-to-income, payment-to-income, **debt-to-income including the new instalment**, recomputed **credit utilisation** (revolving balance ÷ revolving limit), revolving balance-to-income and the open-account ratio.

### 3.2 Feature engineering and selection (Step 3)

* **Payment-history patterns:** ever delinquent, delinquent within 24 months, public record, major derogatory event, count of derogatory events, high inquiry activity.
* **Credit age:** months from the earliest credit line to the issue date.
* **Interactions:** interest rate × term, DTI × utilisation, loan-to-income × interest rate, and inquiries × utilisation represent plausible joint effects. Correlation screening separately found substantial redundancy: interest rate and sub-grade have Spearman ρ = 0.97, and interest rate correlates with its rate × term interaction at 0.93. These examples do not establish that all interaction inputs are strongly correlated or that an interaction is predictive.
* **Selection:** mutual information (filter), LASSO / L1-logistic regression with the penalty chosen by CV (embedded), and RFECV with logistic regression (wrapper), all run on the selection sample. A feature was kept if **at least two of the three** methods chose it.

### 3.3 Cross-validation study (Step 4)

* One run each of KFold (k = 5, 10), StratifiedKFold (k = 5, 10), and TimeSeriesSplit (5 folds after sorting 40,000 experiment loans by issue month), using the same pipeline. The saved time splits divide rows within a month, so training and validation share boundary months. Features were also selected using loans from later dates, and historical label availability was not reconstructed. This is a date-ordered sensitivity analysis rather than a strict historical backtest.
* **Estimator variance:** each shuffled scheme was rerun with 20 different random seeds. The standard deviation of the 20 CV estimates shows how much the answer depends on the random partition.
* **LOOCV** needs one model per observation, so it was studied on five separately drawn samples of 1,000 loans. The draws may overlap. Its estimate and the k-fold estimates were compared with performance on a shared reference set of 30,000 development loans outside the sampling pool. This gives empirical differences and RMSE relative to a finite reference estimate, not known population truth.

### 3.4 Resampling study (Step 5)

Nine treatments were compared: none, balanced class weighting, random oversampling, random undersampling, SMOTE, ADASYN, Tomek links, SMOTE-ENN, and SMOTE-Tomek. Balanced class weighting uses inverse class frequencies; it is distinct from the dollar-based decision cost model. Treatments were applied within training folds for logistic regression and histogram gradient boosting on identical repeated stratified folds (5 × 2). The implementation selects the model/treatment pair with the highest mean AP. Corrected resampled t-tests compare treatments with the baseline. Their p-values are unadjusted across multiple comparisons. Friedman/Nemenyi results are included as exploratory summaries: the folds overlap and are not independent datasets, the setting addressed by [Demšar (2006)](https://jmlr.org/papers/v7/demsar06a.html). These tests do not establish a definitive winner.

### 3.5 Model comparison

Logistic regression, random forest (300 trees) and histogram gradient boosting, each with the chosen treatment, were compared by stratified 10-fold CV, using pairwise corrected resampled t-tests.

### 3.6 Bootstrap analysis (Step 6)

First, a fixed 20,000-loan subset was sampled without replacement from the experiment sample. Two hundred bootstrap samples of size 20,000 were then drawn with replacement from that subset. One logistic-regression and one gradient-boosting model was fitted per draw and scored on loans absent from that draw. The study reports OOB metric distributions, OOB-averaged ensemble predictions, apparent error, .632/.632+ error estimates, and prediction/coefficient stability. The .632 calculations for 1 − AUC are heuristic extensions, since AUC is a pairwise ranking statistic. Stability summaries use predictions for all subset rows, mixing in-bag and OOB cases. Feature and treatment choices are held fixed, so the study excludes uncertainty in the full model-selection procedure.

### 3.7 Final model, confidence intervals and error analysis (Step 7)

The selected pipeline was fitted on all 205,551 development loans. Five-fold development OOF predictions selected thresholds from a grid: one maximised F1 and one minimised a fixed cost model. The development-average cost of a missed default was **$8,167**, calculated as mean `max(funded_amnt − total_pymnt, 0)` among defaults. Declining a repaying loan cost **$1,899**, calculated as mean `max(total_pymnt − funded_amnt, 0)` among non-defaults. These fixed weights have ratio 4.30 : 1; they are not the realised average costs of the eventual test errors. Models and thresholds were fixed before test scoring. Paired bootstrap resampling of test labels and fixed predictions produced percentile and approximate BCa intervals (2,000 resamples; 200-group jackknife acceleration). They quantify test-sample uncertainty conditional on the fitted model and thresholds, not uncertainty in retraining or an individual's outcome. DeLong intervals and paired DeLong/McNemar tests supplement this analysis. McNemar tests overall error rates, not F1 or financial value.

## 4. Results

### 4.1 Imputation (Step 2)

| Imputer | ROC-AUC | PR-AUC (SD) | Brier | s / fold | ΔPR-AUC vs median | p |
|---|---:|---:|---:|---:|---:|---:|
| Median | 0.7090 | 0.3397 (0.0188) | 0.2173 | 2.4 | — | — |
| Mean | 0.7090 | 0.3396 (0.0188) | 0.2173 | 1.7 | −0.0002 | 0.34 |
| KNN | 0.7088 | 0.3391 (0.0173) | 0.2174 | 87.2 | −0.0006 | 0.71 |
| Iterative (chained equations) | 0.7086 | 0.3396 (0.0191) | 0.2174 | 48.7 | −0.0002 | 0.93 |
| MICE, m = 5, pooled | 0.7089 | 0.3393 (0.0191) | 0.2172 | 268.5 | −0.0004 | 0.51 |

Masking experiment (RMSE in standard-deviation units; lower is better): **KNN 0.858, iterative 0.912, mean 1.018, median 1.024**.

### 4.2 Feature selection (Step 3)

RFECV kept 63 of 75 candidate features, LASSO 47 (C = 0.139 chosen by CV log-loss), and the mutual-information cut-off was the top 55. **57 features received at least two votes.** All three methods ranked interest rate first, followed by the rate × term and loan-to-income × rate interactions, grade/sub-grade, loan-to-income and term. Credit age, the derogatory-event count and the inquiries × utilisation interaction were among the 18 features dropped.

| Feature subset (validated on the separate experiment sample) | Features | ROC-AUC | PR-AUC |
|---|---:|---:|---:|
| All engineered features | 75 | 0.7052 | 0.3465 |
| **Consensus (≥ 2 of 3 methods)** | **57** | **0.7054** | **0.3472** |
| RFECV only | 63 | 0.7051 | 0.3471 |
| LASSO only | 47 | 0.7058 | 0.3479 |
| Mutual information top 55 | 55 | 0.7045 | 0.3452 |

![Feature selection](../reports/figures/03_feature_selection.png)

### 4.3 Cross-validation strategies (Step 4)

| Scheme | Folds | ROC-AUC mean | Fold SD | SD of estimate across 20 reshuffles | Fold default-rate SD |
|---|---:|---:|---:|---:|---:|
| KFold k = 5 | 5 | 0.7052 | 0.0084 | 0.00048 | 0.0042 |
| KFold k = 10 | 10 | 0.7057 | 0.0096 | 0.00026 | 0.0068 |
| Stratified k = 5 | 5 | 0.7054 | 0.0116 | 0.00038 | 0.0001 |
| **Stratified k = 10** | 10 | 0.7059 | 0.0130 | **0.00023** | **0.0001** |
| TimeSeriesSplit (5) | 5 | 0.6960 | 0.0058 | — (deterministic) | 0.0275 |

*Mean, fold SD and fold default-rate SD come from the single run. The reshuffle SD comes from 20 additional seeded runs; TimeSeriesSplit has no random partition, so it has none.*

LOOCV study (n = 1,000 per sample, five draws, reference set = 30,000 separate loans):

| Scheme | Fits | Mean time (s) | ROC-AUC bias | ROC-AUC RMSE |
|---|---:|---:|---:|---:|
| KFold k = 5 | 5 | 0.37 | +0.0054 | **0.0127** |
| Stratified k = 5 | 5 | 0.32 | +0.0081 | 0.0136 |
| KFold k = 10 | 10 | 0.72 | +0.0068 | 0.0155 |
| Stratified k = 10 | 10 | 0.68 | +0.0090 | 0.0175 |
| LOOCV | 1,000 | 61.6 | +0.0148 | 0.0220 |

![Estimator variance](../reports/figures/04_cv_estimator_variance.png)

![Time-series split](../reports/figures/04_cv_time_series.png)

### 4.4 Resampling methods (Step 5)

Training-set composition after each method, for one 32,000-loan training fold: random oversampling and SMOTE produce 52,238 rows (50% defaults); random undersampling 11,762 rows (50%); ADASYN 54,152 (51.8%); Tomek links removes 1,377 majority-class loans (19.2% defaults); SMOTE-ENN 35,706 (69.6%); SMOTE-Tomek 52,190 (50%).

Mean of 10 folds (5 × 2 repeated stratified CV):

| Treatment | LR PR-AUC | LR F1@0.5 | LR Brier | HGB PR-AUC | HGB F1@0.5 | HGB recall@0.5 | HGB Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| None (baseline) | 0.3482 | 0.088 | 0.1375 | 0.3487 | 0.109 | 0.061 | 0.1374 |
| Class weighting | 0.3475 | 0.404 | 0.2181 | 0.3489 | 0.404 | 0.602 | 0.2037 |
| Random oversampling | 0.3470 | 0.404 | 0.2180 | 0.3467 | 0.402 | 0.587 | 0.2012 |
| Random undersampling | 0.3463 | 0.402 | 0.2189 | 0.3382 | 0.401 | 0.657 | 0.2216 |
| SMOTE | 0.3304 | 0.392 | 0.2150 | 0.3421 | 0.163 | 0.099 | 0.1391 |
| ADASYN | 0.3229 | 0.387 | 0.2283 | 0.3438 | 0.147 | 0.087 | 0.1388 |
| Tomek links | 0.3482 | 0.128 | 0.1377 | **0.3501** | 0.153 | 0.090 | 0.1376 |
| SMOTE-ENN | 0.3404 | 0.369 | 0.3606 | 0.3405 | 0.403 | 0.579 | 0.2153 |
| SMOTE-Tomek | 0.3303 | 0.391 | 0.2150 | 0.3427 | 0.161 | 0.097 | 0.1390 |

Exploratory Friedman calculations give nominal p-values at most 1.4 × 10⁻⁵ (Nemenyi CD = 3.80 ranks), but overlapping CV folds violate the independent-block interpretation. Corrected t-tests against baseline give the following **unadjusted** results:

* **PR-AUC, logistic regression:** SMOTE −0.018 (p = 0.0009), ADASYN −0.025 (p = 0.0001), SMOTE-Tomek −0.018 (p = 0.0009) and SMOTE-ENN −0.008 (p = 0.018) are significantly *worse*. No method is significantly better.
* **PR-AUC, gradient boosting:** only random undersampling differs significantly (−0.0105, p = 0.0004, worse). Tomek links +0.0014 (p = 0.46) and class weighting +0.0002 (p = 0.94) are not significant.
* **F1 at 0.5:** every treatment except Tomek links raises F1 for logistic regression by about 0.28–0.32 (all p < 0.001). For gradient boosting, class weighting, random over/undersampling and SMOTE-ENN raise it by about 0.29; SMOTE, ADASYN, SMOTE-Tomek and Tomek links by only 0.04–0.05.

![Resampling - gradient boosting](../reports/figures/05_resampling_heatmap_hgb.png)

### 4.5 Model comparison

| Model (Tomek links) | ROC-AUC | PR-AUC | F1@0.5 | Recall@0.5 | Precision@0.5 | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Histogram gradient boosting | 0.7058 | 0.3491 | 0.147 | 0.087 | 0.494 | 0.1378 |
| Logistic regression | 0.7052 | 0.3482 | 0.125 | 0.072 | 0.487 | 0.1378 |
| Random forest | 0.7046 | 0.3485 | 0.090 | 0.049 | 0.525 | 0.1377 |

Pairwise corrected t-tests detected no ROC-AUC or AP difference (all unadjusted p ≥ 0.55). F1 at 0.5 differed (HGB > LR, p = 0.006; HGB > RF and LR > RF, p < 0.001). These comparisons concern a particular cutoff; tuning a cutoff can change their ranking but does not guarantee equal performance.

### 4.6 Bootstrap analysis (Step 6)

Two hundred bootstrap samples of size 20,000 were drawn from one fixed 20,000-loan subset of the experiment sample. Each fitted model was scored on its OOB rows, averaging about 36.8% of that subset. The table describes variability across fits and their changing OOB evaluation sets; its percentile ranges are not confidence intervals for the final model's population performance.

OOB metric distribution across the 200 models (mean, with 2.5th–97.5th percentiles):

| Metric | Logistic regression | Gradient boosting |
|---|---|---|
| ROC-AUC | 0.698 (0.685–0.707) | 0.686 (0.674–0.697) |
| PR-AUC | 0.330 (0.311–0.347) | 0.319 (0.302–0.335) |
| F1 @ 0.5 | 0.133 (0.104–0.153) | 0.151 (0.128–0.178) |
| Recall @ 0.5 | 0.078 (0.060–0.093) | 0.092 (0.077–0.110) |
| Precision @ 0.5 | 0.459 (0.397–0.514) | 0.435 (0.376–0.498) |
| Brier | 0.139 (0.134–0.143) | 0.141 (0.137–0.146) |

Error estimators (misclassification at 0.5; and 1 − ROC-AUC):

| Estimator | LR error | HGB error | LR 1−AUC | HGB 1−AUC |
|---|---:|---:|---:|---:|
| Apparent (resubstitution) | 0.178 | 0.148 | 0.275 | 0.127 |
| OOB (leave-one-out bootstrap) | 0.185 | 0.187 | 0.303 | 0.314 |
| .632 | 0.182 | 0.173 | 0.292 | 0.246 |
| .632+ | 0.183 | 0.180 | 0.293 | 0.272 |
| No-information rate | 0.200 | 0.213 | 0.500 | 0.500 |

A random forest's built-in OOB accuracy was 0.820. This is descriptive only: preprocessing, including supervised target encoding, was fitted before the forest's internal bootstrap, so the score is not an independent validation of the complete pipeline. The external bootstrap refits preprocessing within each draw and is the appropriate OOB analysis here. OOB-averaged ensembles achieved ROC-AUC 0.705 (LR) and 0.706 (HGB), close to CV, but ensemble predictions evaluate a different predictor from an individual fitted model.

Stability across the 200 bootstrap models:

| | Logistic regression | Gradient boosting |
|---|---:|---:|
| Mean SD of an applicant's predicted PD | 0.035 | 0.064 |
| 95th percentile of that SD | 0.085 | 0.150 |
| Applicants whose decision at 0.5 flips in ≥1 model | 16.0% | 33.2% |
| Applicants flagged by 10–90% of models | 5.9% | 13.5% |

Of the 57 logistic-regression coefficients, 21 have bootstrap percentile ranges excluding zero, and 27 retain the same sign in at least 95% of fits. Interest rate has the largest mean standardised coefficient (+0.785). These are conditional stability diagnostics: the feature list is fixed, scaling is refitted, and predictor correlation complicates interpretation. They are not selection-adjusted significance tests or causal effects.

![Bootstrap distributions](../reports/figures/07_bootstrap_distributions.png)

![Coefficient stability](../reports/figures/07_bootstrap_lr_coefficients.png)

### 4.7 Final model on the test set (Step 7)

Development OOF performance was ROC-AUC 0.716 and AP 0.356; held-out performance was **ROC-AUC 0.717 and AP 0.360**. Their agreement is reassuring within this resolved-loan population, but it does not prove absence of selection bias or establish performance on future vintages.

| Model | Threshold rule | Threshold | Precision | Recall | F1 | Specificity | MCC | Exp. cost / application |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gradient boosting | default 0.5 | 0.500 | 0.523 | 0.075 | 0.131 | 0.985 | 0.144 | $1,412 |
| **Gradient boosting** | **F1-optimal** | **0.226** | **0.324** | **0.586** | **0.417** | 0.725 | 0.255 | $1,049 |
| Gradient boosting | cost-optimal | 0.194 | 0.299 | 0.669 | 0.413 | 0.647 | 0.248 | **$1,045** |
| Logistic regression | default 0.5 | 0.500 | 0.512 | 0.077 | 0.133 | 0.984 | 0.142 | $1,412 |
| Logistic regression | F1-optimal | 0.218 | 0.312 | 0.585 | 0.407 | 0.710 | 0.240 | $1,074 |
| Logistic regression | cost-optimal | 0.192 | 0.295 | 0.664 | 0.408 | 0.643 | 0.241 | $1,059 |

Test ROC-AUC: gradient boosting 0.7170 versus logistic regression 0.7098; difference +0.0072, DeLong z = 8.19, **p = 2.5 × 10⁻¹⁶**. At the F1-optimal thresholds, McNemar's test: 2,245 loans classified correctly only by gradient boosting against 1,601 only by logistic regression (**p = 3.5 × 10⁻²⁵**).

**Bootstrap confidence intervals** (gradient boosting, F1-optimal threshold 0.226; 2,000 resamples):

| Metric | Estimate | Percentile 95% CI | BCa 95% CI |
|---|---:|---|---|
| ROC-AUC | 0.7170 | 0.7113 – 0.7226 | 0.7114 – 0.7227 |
| PR-AUC | 0.3596 | 0.3501 – 0.3692 | 0.3502 – 0.3693 |
| Precision | 0.3240 | 0.3167 – 0.3309 | 0.3169 – 0.3310 |
| Recall | 0.5858 | 0.5756 – 0.5961 | 0.5758 – 0.5964 |
| Specificity | 0.7247 | 0.7206 – 0.7291 | 0.7206 – 0.7289 |
| F1 | 0.4172 | 0.4093 – 0.4246 | 0.4095 – 0.4249 |
| F2 | 0.5043 | 0.4957 – 0.5129 | 0.4959 – 0.5130 |
| Balanced accuracy | 0.6552 | 0.6496 – 0.6609 | 0.6498 – 0.6610 |
| G-mean | 0.6515 | 0.6455 – 0.6577 | 0.6457 – 0.6579 |
| MCC | 0.2553 | 0.2459 – 0.2648 | 0.2461 – 0.2651 |
| Accuracy | 0.6992 | 0.6952 – 0.7033 | 0.6951 – 0.7032 |
| Brier score | 0.1362 | 0.1342 – 0.1380 | 0.1343 – 0.1382 |
| Log loss | 0.4316 | 0.4265 – 0.4364 | 0.4267 – 0.4366 |
| Fixed-weight error cost / loan | $1,048.60 | $1,029.46 – $1,067.75 | $1,029.53 – $1,067.95 |

Log-loss and cost intervals use the saved test predictions with the same bootstrap settings and fixed thresholds. At threshold 0.194, fixed-weight cost is $1,045.26 (percentile 95% interval $1,028.39–$1,062.25; approximate BCa $1,028.25–$1,062.06). These intervals exclude uncertainty in the development-estimated cost weights. The small difference between the two thresholds has not been tested with a paired cost-difference interval.

DeLong's 95% interval for ROC-AUC is 0.7114–0.7225. Intervals at the cost-selected threshold are in `tables/08_test_bootstrap_ci_cost_threshold.csv`; recall is 0.669 (0.659–0.678) and precision 0.299 (0.292–0.305). For the classification metrics above, percentile and approximate BCa bounds differ by at most 0.0006. Agreement between methods does not validate coverage or remove selection and censoring bias. The bootstrap assumes independent, exchangeable test loans and holds the fitted model, thresholds, and cost weights fixed.

![ROC and PR curves](../reports/figures/08_test_roc_pr.png)

![Test-set confidence intervals](../reports/figures/08_test_ci.png)

![Threshold analysis](../reports/figures/09_threshold_sweep.png)

### 4.8 Error analysis (Step 7)

**Confusion matrix** (test set, gradient boosting, threshold 0.226):

| | Predicted non-default | Predicted default |
|---|---:|---:|
| Actual non-default | 30,396 (TN) | 11,546 (FP) |
| Actual default | 3,913 (FN) | 5,533 (TP) |

At the cost-optimal threshold of 0.194: TN 27,124, FP 14,818, FN 3,131, TP 6,315.

**Retrospective dollar accounting on the test set** (undiscounted cash: `total_pymnt − funded_amnt` per loan). Loss and forgone-income components are clipped at zero; book net cash uses signed values. These are hypothetical decisions on historically funded loans, not measured gains from a deployed policy:

| | Threshold 0.226 | Threshold 0.194 |
|---|---:|---:|
| Approval rate | 66.8% | 58.9% |
| Losses on approved defaults (FN) | $27.0M | $21.2M |
| Income forgone on declined good loans (FP) | $33.3M | $40.2M |
| Losses avoided on declined defaults (TP) | $49.7M | $55.5M |
| Net cash of the approved book | **$18.5M** | $17.4M |
| Net cash if every loan were approved | $2.1M | $2.1M |

The constant-cost objective and loan-level cash accounting answer different questions. Although threshold 0.194 minimised development-weighted error cost, threshold 0.226 had higher retrospective test book cash ($18.5M vs $17.4M). The test result must not be used to retune the threshold. Neither figure establishes incremental profit after funding, operating costs, time discounting, or changes in borrower behaviour.

**Error profile** (mean values per confusion-matrix cell, threshold 0.226):

| Outcome | Loans | Interest rate | Sub-grade (1 = A1) | Annual income | DTI | Revolving util. | Predicted PD |
|---|---:|---:|---:|---:|---:|---:|---:|
| TP (default caught) | 5,533 | 18.2% | 18.8 | $58,721 | 20.1 | 63.4% | 0.371 |
| FP (good loan declined) | 11,546 | 17.6% | 17.8 | $60,111 | 19.6 | 61.8% | 0.334 |
| FN (default approved) | 3,913 | 12.9% | 10.5 | $75,699 | 15.7 | 54.1% | 0.145 |
| TN (good loan approved) | 30,396 | 11.6% | 8.8 | $79,497 | 14.8 | 49.8% | 0.116 |

**By segment.** Missed defaults are concentrated in the "safe" grades: 85.2% of false negatives are grade A–C loans, and the model misses 99.1% of grade-A defaults and 82.1% of grade-B defaults. Conversely, 62.4% of false positives are grade D–G loans, and 84%–94% of good E–G loans are declined. Sixty-month loans are flagged 70% of the time against 22% for 36-month loans. Error rates fall steadily with income: the share of good borrowers declined is 44.6% in the lowest income quintile and 14.6% in the highest.

**Risk deciles.** The riskiest decile has a 43.7% observed default rate (lift 2.38) and the safest 3.7%. The riskiest 30% of applicants contain 54.7% of all defaults.

**Calibration.** In every decile the predicted default rate is within 0.031 of the observed rate (figure below). Loans issued in 2015 are the exception by vintage: 18.6% predicted against 11.7% observed.

**Errors at low and high predicted risk.** 826 defaults (8.7% of test defaults) received a score below 0.10, while one repaying loan scored above 0.70. A probability below 0.10 still allows defaults; these counts do not, on their own, imply overconfidence or an absence of useful predictors.

![Confusion matrix](../reports/figures/09_confusion_f1.png)

![Errors by grade](../reports/figures/09_segment_grade.png)

![Calibration](../reports/figures/09_calibration.png)

## 5. Final insights

* Stratified 10-fold was the most repeatable shuffled validation method, with AUC SD 0.00023 across 20 partitions. LOOCV had higher reference-set RMSE in the five small-sample comparisons. Neither result replaces a test on later, fully observed loan cohorts.
* Better reconstruction of missing values did not translate into a measured AP gain. Median imputation was retained for its lower computation cost; predictive pooling across stochastic imputations did not include Rubin-rule inference.
* Consensus selection reduced the candidate set from 75 to 57 features with little change in AUC. Since preprocessing was fitted before the selectors' inner CV, their internal scores remain subject to leakage.
* The resampling experiments did not establish an AP improvement over baseline. Tomek links gave HGB the highest mean AP, while class weighting increased F1 at 0.5. Weighting and threshold adjustment affect different parts of the decision process, and increased Brier scores warrant closer examination of the probabilities.
* HGB achieved the highest observed final F1 among HGB and logistic regression: 0.417 at threshold 0.226, with 32.4% precision and 58.6% recall. Its test AUC exceeded logistic regression by 0.0072. DeLong supports the AUC difference; McNemar tests overall error, and neither test establishes significance of the 0.010 F1 difference.
* False positives were almost three times as frequent as missed defaults: 11,546 versus 3,913. The fixed development cost ratio was 4.3:1 in the opposite direction. Retrospective test accounting gave $33.3M of forgone income and $27.0M of missed-default losses at threshold 0.226; these amounts are not measured profit from a deployed policy.
* Logistic regression varied less across the bootstrap fits: mean prediction SD was 0.035 versus 0.064 for HGB. This comparison used smaller training samples, mixed in-bag and OOB predictions, and held feature selection fixed. It does not supply individual uncertainty intervals for the final models.
* The held-out AUC interval of roughly 0.711-0.723 describes sampling uncertainty for a fixed model under the bootstrap assumptions. Shared issue months, future-informed feature selection and incomplete outcome histories limit the temporal comparison. The results support conclusions about the selected resolved-loan sample, not guaranteed performance on future applicants.

## 6. Recommendations

* Select a cutoff against a documented lending objective using development data. Thresholds 0.194 and 0.226 reduced fixed-weight test error cost by about 26% relative to 0.5, but the comparison is retrospective and holds cost weights fixed.
* Test risk tiers in a prospective pilot. Decile default rates ranged from 3.7% to 43.7%; these differences can guide review priorities, but they do not determine an acceptable rejection rate.
* Compare an unweighted model with a tuned threshold against balanced class weighting. Assess calibration separately before using either model's scores for pricing or loss estimates.
* Rebuild temporal validation around whole issue months. Fit feature selection on training history, use only outcomes known at each cutoff, and evaluate cohorts with adequate follow-up.
* Retain logistic regression as a comparison model and check explanations where predictors are correlated. Its smaller bootstrap variation matters alongside HGB's modest test AUC advantage.
* Examine subgroup errors and geographic proxies. Good borrowers in the lowest income quintile had a 44.6% false-positive rate, compared with 14.6% in the highest. These differences require investigation; they do not, by themselves, establish discrimination.
* Evaluate additional bureau information available before origination. Post-issuance payment behaviour belongs in an account-monitoring model and cannot be used to make an earlier credit decision.

## 7. Limitations

* **No credit score.** The Kaggle file has no FICO field; grade, sub-grade and interest rate are proxies that already encode Lending Club's own risk view.
* **Outcome censoring.** Only finished loans are used. For recent vintages (especially 2015), finished loans over-represent early pay-offs and early defaults, so those default rates are not representative of the full cohort.
* **Dollar figures are simplified.** They are undiscounted cash flows that ignore funding, servicing and acquisition costs, and assume declined applicants generate neither income nor loss.
* **Sampling for tractability.** Comparative experiments used 20,000–40,000-loan samples, and the LOOCV study five samples of 1,000 loans, because of compute limits (8 GB RAM). The final model and test evaluation used the full data.
* **Limited tuning.** Hyperparameters were fixed sensible defaults rather than tuned, and only three model families were compared.
* **SMOTE on mixed data.** SMOTE and ADASYN interpolate one-hot columns and ordinal codes, producing fractional categorical representations. SMOTENC was not evaluated, so the results should not be generalised to category-aware synthetic sampling.
* **Development reuse and inner preprocessing.** Feature-selection inner CV uses preprocessing fitted to all selection rows. Treatment and model selection reuse the experiment sample, and final development OOF scores are not nested. These internal comparisons may be optimistic; the held-out test is the final evaluation within this dataset.
* **Incomplete historical validation.** Date-ordered folds share boundary months, the feature list uses later loans, and labels available at past cutoffs are unknown. The final random test hold-out is not an out-of-time test.
* **Statistical inference.** Friedman/Nemenyi calculations use dependent folds, pairwise p-values are unadjusted, and fold-based t intervals in the CSV summaries ignore fold dependence. Treat these as exploratory summaries. BCa acceleration is approximated using groups; existing numerical checks do not establish interval coverage for every reported metric.
* **Population and outcome definition.** Only funded loans with observed outcomes are included. There is no common prediction horizon, rejected-applicant evaluation, or borrower-level grouping check. The reported metrics therefore estimate discrimination in the selected resolved-loan population rather than a fixed-horizon default probability for all applicants.

## 8. Conclusion

The selected HGB model achieved test AUC 0.717 and AP 0.360. Its two development-selected thresholds caught
59%-67% of defaults while flagging 33%-41% of test loans. No resampling method showed a resolved ranking gain,
and median imputation retained similar predictive performance at lower computation cost. The analysis also
exposed limits in the validation design: development data were reused, some internal preprocessing preceded
CV, and date-ordered splits did not reconstruct historical lending decisions. These limits define where the
results apply and what further evidence is needed before using the model on new applicants.

## References

* Bouckaert, R. R., & Frank, E. (2004). Evaluating the replicability of significance tests for comparing learning algorithms. *PAKDD 2004*, 3–12.
* Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research, 16*, 321–357.
* DeLong, E. R., DeLong, D. M., & Clarke-Pearson, D. L. (1988). Comparing the areas under two or more correlated receiver operating characteristic curves: A nonparametric approach. *Biometrics, 44*(3), 837–845.
* Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *Journal of Machine Learning Research, 7*, 1–30.
* Efron, B. (1987). Better bootstrap confidence intervals. *Journal of the American Statistical Association, 82*(397), 171–185.
* Efron, B., & Tibshirani, R. (1997). Improvements on cross-validation: The .632+ bootstrap method. *Journal of the American Statistical Association, 92*(438), 548–560.
* He, H., Bai, Y., Garcia, E. A., & Li, S. (2008). ADASYN: Adaptive synthetic sampling approach for imbalanced learning. *IEEE IJCNN 2008*, 1322–1328.
* Kohavi, R. (1995). A study of cross-validation and bootstrap for accuracy estimation and model selection. *IJCAI 1995*, 1137–1143.
* Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning, 52*(3), 239–281.
* Ranadeep. (n.d.). *Credit risk dataset* [Data set: Lending Club loan data 2007–2015]. Kaggle. https://www.kaggle.com/datasets/ranadeep/credit-risk-dataset
* Sun, X., & Xu, W. (2014). Fast implementation of DeLong's algorithm for comparing the areas under correlated receiver operating characteristic curves. *IEEE Signal Processing Letters, 21*(11), 1389–1393.
* Tomek, I. (1976). Two modifications of CNN. *IEEE Transactions on Systems, Man, and Cybernetics, SMC-6*(11), 769–772.
* van Buuren, S., & Groothuis-Oudshoorn, K. (2011). mice: Multivariate imputation by chained equations in R. *Journal of Statistical Software, 45*(3), 1–67.
