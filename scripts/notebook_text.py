"""Narrative text for the notebook: introduction, bullet analyses of displayed outputs,
final insights, recommendations and conclusion.

Every number quoted here was read from the result tables in reports/tables/
produced by the pipeline run on the Kaggle dataset; cross-check against those CSVs.
"""

INTRODUCTION = """
## Introduction

Credit-risk modelling involves two decisions: estimating default risk and choosing how to act on that estimate.
This study uses Lending Club's 2007-2015 loan file to examine both. Of 887,379 recorded loans, 256,939 have an
observed repayment or default outcome. The model uses borrower information and loan terms known at origination;
interest rate and grade assume the lender's offer is already available.

The experiments follow the seven assignment steps: data assessment, imputation and encoding, feature selection,
cross-validation, imbalance treatments, bootstrap analysis, and error interpretation. A separate 20% test set
is excluded from model and threshold selection. In the tables, `pr_auc` denotes average precision, not
trapezoidal PR area. Statistical tests provide supporting evidence with the dependence and multiple-comparison
limitations discussed in the report. Results describe historically funded loans with observed outcomes;
they do not establish performance for all applicants or future loan vintages.
"""

OBS_STEP1 = """
### Observations: class balance and data coverage

* Defaults account for 47,228 of the 256,939 labelled loans (18.38%), a 4.44:1 class imbalance. Predicting non-default for every loan would give 81.6% accuracy and miss every default.
* The absence of FICO scores limits the credit-score comparison. Lending Club's grades provide a proxy, but they also make the model partly dependent on the lender's existing risk assessment.
* Observed default rates range from 12.1% in 2015 to 26.2% in 2007. Because recent loans have incomplete follow-up, these figures describe loans with recorded outcomes rather than complete issue-year cohorts.
"""

OBS_STEP2 = """
### Observations: imputation results

* Across five imputation approaches, AP ranged from 0.3391 to 0.3397 and ROC-AUC from 0.7086 to 0.7090. The corrected comparisons found no improvement over median imputation; they do not prove that the methods are equivalent.
* KNN and iterative imputation reconstructed masked values more accurately: RMSE was about 0.86 and 0.91 SD, compared with roughly 1.02 for mean and median imputation.
* Median imputation was retained because it cost less to compute without a measured loss in prediction. The stochastic-imputation comparison averaged predictions from five fits; it did not apply Rubin's rules for parameter inference.
"""

OBS_STEP3 = """
### Observations: feature-selection results

* The selectors retained different numbers of predictors: 63 for RFECV, 47 for L1 logistic regression and 55 for mutual information. The 57-feature consensus is a compromise between these choices, rather than evidence of a uniquely optimal feature set.
* Interest rate, grade and affordability interactions appeared among the selected predictors. Their importance needs to be read alongside the strong correlations between several features.
* Consensus AUC was 0.7054 on the experiment sample, compared with 0.7052 using all features. The smaller set gave similar measured discrimination, although this was not an equivalence test.
* Preprocessing preceded the selectors' inner CV. Those internal scores therefore cannot serve as an unbiased evaluation of feature selection.
"""

OBS_STEP4 = """
### Observations: validation estimates

* Stratified 10-fold gave the smallest AUC variation across 20 reshuffles (SD 0.00023). This measures sensitivity to the partition of this sample.
* In five draws of 1,000 loans, LOOCV had the largest RMSE against the reference-set estimate (0.022) and required 1,000 fits per draw.
* Sorting by issue date reduced AUC to 0.696. Training and validation still share boundary months, and feature selection used later loans. Historical label availability is also unknown, so this result does not establish future performance.
"""

OBS_STEP5 = """
### Observations: resampling results

* No resampling method produced a statistically resolved AP improvement over the untreated baseline. HGB with Tomek links had the highest mean AP (0.3501), but its advantage was small.
* Class weighting and random resampling raised F1 to about 0.40 at the 0.5 cutoff. Several balancing treatments also increased Brier score, indicating less accurate probability estimates.
* Weighting changes model fitting. Threshold tuning changes decisions while keeping the fitted scores; the two operations are not equivalent.
* Pairwise p-values were not adjusted for multiple comparisons. Friedman/Nemenyi calculations use overlapping folds and should be read as exploratory.
"""

OBS_MODELS = """
### Observations: classifier comparison

* With Tomek cleaning, CV AP ranged from 0.3482 to 0.3491 across the three classifiers; ROC-AUC ranged from 0.7046 to 0.7058. Corrected tests did not resolve a ranking difference.
* HGB was carried forward because it had the highest mean AP. Its higher recall at 0.5 concerns that cutoff, rather than every possible operating point.
* Logistic regression offers a simpler comparison model. Random forest was not included in the subsequent comparison using the full development set and tuned thresholds.
"""

OBS_STEP7 = """
### Observations: test performance and errors

* On 51,388 held-out loans, HGB reached ROC-AUC 0.717 (95% interval approximately 0.711-0.723) and AP 0.360.
* At threshold 0.226, recall was 58.6%, precision 32.4% and F1 0.417. There were 11,546 false positives and 3,913 missed defaults.
* The development cost model assigned $8,167 to a missed default and $1,899 to a false positive. These fixed weights are different from the realised average costs of test errors.
* Bootstrap intervals condition on the fitted predictions, thresholds and cost weights. They describe uncertainty in aggregate metrics, not certainty about a borrower's outcome.
"""

FINAL_INSIGHTS = """
## Final insights

* Stratified 10-fold was the most repeatable shuffled validation method, with AUC SD 0.00023 across 20 partitions. LOOCV had higher reference-set RMSE in the five small-sample comparisons. Neither result replaces a test on later, fully observed loan cohorts.
* Better reconstruction of missing values did not translate into a measured AP gain. Median imputation was retained for its lower computation cost; predictive pooling across stochastic imputations did not include Rubin-rule inference.
* Consensus selection reduced the candidate set from 75 to 57 features with little change in AUC. Since preprocessing was fitted before the selectors' inner CV, their internal scores remain subject to leakage.
* The resampling experiments did not establish an AP improvement over baseline. Tomek links gave HGB the highest mean AP, while class weighting increased F1 at 0.5. Weighting and threshold adjustment affect different parts of the decision process, and increased Brier scores warrant closer examination of the probabilities.
* HGB achieved the highest observed final F1 among HGB and logistic regression: 0.417 at threshold 0.226, with 32.4% precision and 58.6% recall. Its test AUC exceeded logistic regression by 0.0072. DeLong supports the AUC difference; McNemar tests overall error, and neither test establishes significance of the 0.010 F1 difference.
* False positives were almost three times as frequent as missed defaults: 11,546 versus 3,913. The fixed development cost ratio was 4.3:1 in the opposite direction. Retrospective test accounting gave $33.3M of forgone income and $27.0M of missed-default losses at threshold 0.226; these amounts are not measured profit from a deployed policy.
* Logistic regression varied less across the bootstrap fits: mean prediction SD was 0.035 versus 0.064 for HGB. This comparison used smaller training samples, mixed in-bag and OOB predictions, and held feature selection fixed. It does not supply individual uncertainty intervals for the final models.
* The held-out AUC interval of roughly 0.711-0.723 describes sampling uncertainty for a fixed model under the bootstrap assumptions. Shared issue months, future-informed feature selection and incomplete outcome histories limit the temporal comparison. The results support conclusions about the selected resolved-loan sample, not guaranteed performance on future applicants.
"""

RECOMMENDATIONS = """
## Recommendations

* Select a cutoff against a documented lending objective using development data. Thresholds 0.194 and 0.226 reduced fixed-weight test error cost by about 26% relative to 0.5, but the comparison is retrospective and holds cost weights fixed.
* Test risk tiers in a prospective pilot. Decile default rates ranged from 3.7% to 43.7%; these differences can guide review priorities, but they do not determine an acceptable rejection rate.
* Compare an unweighted model with a tuned threshold against balanced class weighting. Assess calibration separately before using either model's scores for pricing or loss estimates.
* Rebuild temporal validation around whole issue months. Fit feature selection on training history, use only outcomes known at each cutoff, and evaluate cohorts with adequate follow-up.
* Retain logistic regression as a comparison model and check explanations where predictors are correlated. Its smaller bootstrap variation matters alongside HGB's modest test AUC advantage.
* Examine subgroup errors and geographic proxies. Good borrowers in the lowest income quintile had a 44.6% false-positive rate, compared with 14.6% in the highest. These differences require investigation; they do not, by themselves, establish discrimination.
* Evaluate additional bureau information available before origination. Post-issuance payment behaviour belongs in an account-monitoring model and cannot be used to make an earlier credit decision.
"""

CONCLUSION = """
## Conclusion

The selected HGB model achieved test AUC 0.717 and AP 0.360. Its two development-selected thresholds caught
59%-67% of defaults while flagging 33%-41% of test loans. No resampling method showed a resolved ranking gain,
and median imputation retained similar predictive performance at lower computation cost. The analysis also
exposed limits in the validation design: development data were reused, some internal preprocessing preceded
CV, and date-ordered splits did not reconstruct historical lending decisions. These limits define where the
results apply and what further evidence is needed before using the model on new applicants.
"""

OBS_STEP6 = """
### Observations: bootstrap results

* Mean OOB AUC favoured logistic regression over HGB (0.698 versus 0.686) in the 200-fit bootstrap comparison. This result concerns models trained on resamples of the 20,000-loan subset; it does not determine which final model performs better after fitting on the full development set.
* HGB had a larger training-to-OOB error gap. Its mean prediction SD was 0.064, compared with 0.035 for logistic regression.
* OOB percentile ranges describe variation across fits and changing evaluation sets. They are not confidence intervals for the final model's performance.
* The stability calculation combines in-bag and OOB predictions and fixes the feature list. Native forest OOB accuracy is descriptive because its internal bootstrap follows preprocessing.
"""
