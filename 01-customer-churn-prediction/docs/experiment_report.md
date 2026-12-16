# Experiment 01 · Customer retention

[Project overview](../README.md) · [Executed notebook](../notebooks/experiment.ipynb)

1. [Explore the training data](#data-and-exploration)
2. [Compare candidates](#validation-and-search)
3. [Review the final decisions](#frozen-holdout-results)
4. [Interpret the scores](#explanations-and-customer-segmentation)
5. [Design a retention pilot](#retention-experiments-and-limitations)

## Research question

Can account, billing and subscription fields rank churn risk better than a constant prediction, and how many additional calls would a recall-oriented decision require?

**Finding.** Logistic regression achieved a holdout ROC-AUC of 0.8465 against the prior baseline of 0.5000. Calling every customer at or above 0.36 would reach 265 churners among 463 contacts. The labels show who churned. They cannot tell us how many of those customers a call would retain.

## Data and exploration

The [IBM snapshot](../data/README.md) has 7,043 distinct customer IDs, no duplicate records, 19 predictors and a binary label. All 11 missing total charges were blank at zero tenure. Imputing zero retains the newly opened accounts. The stratified 80/20 split with seed 42 yielded 1,495 churners among 5,634 training rows and 374 among 1,409 holdout rows.

| Training subgroup | Customers | Churn rate |
|---|---:|---:|
| Tenure up to 12 months | 1,737 | 47.32% |
| Tenure over 12 months | 3,897 | 17.27% |
| Month-to-month | 3,102 | 42.75% |
| One year | 1,173 | 11.08% |
| Two years | 1,359 | 2.87% |

The tenure and contract groupings overlap. The large early-tenure difference motivated a log-tenure feature alongside raw tenure. Customers who already expect to stay may choose longer contracts, which complicates any causal interpretation.

![Training churn by contract](../results/figures/contract.png)

[Class counts](../results/figures/target.png) · [Missingness](../results/figures/missing.png) · [Distributions](../results/figures/distributions.png) · [Tenure](../results/figures/tenure.png) · [Monthly charges](../results/figures/monthly_charges.png) · [Correlations](../results/figures/correlation.png)

## Validation and search

### Model selection

The [search space](architecture.md) covers 26 configurations. Identical shuffled stratified folds keep comparisons paired. Mean ROC-AUC ranks models. Exact ties favor average precision, recall and F1 in that order. If these also tie, the model and configuration names give a reproducible order. Timings help assess computational cost and can vary with machine load.

The dummy model establishes the performance of a constant probability. Its 73.46% test accuracy at 0.50 comes with zero detected churners.

CV denotes cross-validation. SD is the sample standard deviation across folds. AP means average precision.

| Selected configuration | CV ROC-AUC ± SD | CV AP |
|---|---:|---:|
| Logistic regression, C=10 | 0.8503 ± 0.0129 | 0.6728 |
| XGBoost, depth 2, 100 trees | 0.8492 ± 0.0132 | 0.6661 |
| LightGBM, 5 leaves, 100 trees | 0.8487 ± 0.0126 | 0.6678 |
| Linear SVM, C=0.01 | 0.8482 ± 0.0122 | 0.6705 |
| Random forest, minimum leaf 30 | 0.8480 ± 0.0109 | 0.6649 |
| KNN, 75 neighbors | 0.8430 ± 0.0118 | 0.6516 |
| Decision tree, depth 5 | 0.8273 ± 0.0129 | 0.6144 |
| Dummy prior | 0.5000 ± 0.0000 | 0.2654 |

### Final ranking and runtime

| Model | Test ROC-AUC | Test AP |
|---|---:|---:|
| Logistic regression | 0.8465 | 0.6609 |
| XGBoost | 0.8447 | 0.6617 |
| LightGBM | 0.8469 | 0.6636 |
| Linear SVM | 0.8458 | 0.6623 |
| Random forest | 0.8454 | 0.6590 |
| KNN | 0.8416 | 0.6346 |
| Decision tree | 0.8276 | 0.6203 |
| Dummy prior | 0.5000 | 0.2654 |

See [the measured times for each model](../results/model_comparison.csv) or step 8 in the [executed notebook](../notebooks/experiment.ipynb) for a compact comparison in milliseconds. Timing covers the final pipeline fit on 5,634 rows and one prediction batch of 1,409 rows. It excludes the search, metric calculation, plotting and explanations. Runtime depends on hardware and system load. The validation lead over XGBoost was only 0.0011, small relative to fold variation. Fold SD describes variation across overlapping training splits. It is an unreliable basis for claims of statistical superiority. The slightly stronger LightGBM holdout result had no role in selection.

[Validation detail](../results/cross_validation_results.csv) · [Holdout metrics](../results/model_comparison.csv) · [Comparison chart](../results/figures/comparison.png) · [Confusion matrices](../results/figures/confusion.png)

### Class imbalance

The following five-fold means isolate the effect of imbalance handling with logistic regression at C=1 and cutoff 0.50.

| Strategy | ROC-AUC | Recall | F1 | Brier error |
|---|---:|---:|---:|---:|
| Original classes | 0.8503 | 0.5378 | 0.5985 | 0.1330 |
| Balanced weights | 0.8502 | 0.7953 | 0.6315 | 0.1617 |
| Random oversampling | 0.8497 | 0.8047 | 0.6356 | 0.1619 |

Both adjustments increased recall at the default cutoff and worsened probability error. Their ranking performance was similar. A separate threshold search lets the team change the contact rule while preserving the selected model's probability scale.

### Calibration

The selected model's pooled out-of-fold Brier score was 0.132937. A sigmoid fitted within three inner stratified folds of each outer training partition reduced it to 0.132913. The improvement of 0.000024 fell below the experiment's 0.0001 minimum for adding calibration. This tolerance is a modeling choice. The final unadjusted model had a holdout Brier score of 0.135306. See the [reliability curve](../results/figures/calibration.png) for ten groups of similar size.

### Choosing the cutoff

No campaign costs were provided. The training search maximized pooled F1 over 0.01 through 0.99 in steps of 0.01, preferring the lower threshold on ties. At 0.36 the out-of-fold precision was 0.5878, recall 0.6983 and F1 0.6383. These are development estimates because configuration selection uses the same folds.

## Frozen holdout results

| Outcome | Default 0.50 | Selected 0.36 |
|---|---:|---:|
| Customers contacted | 301 | 463 |
| Churners reached | 200 | 265 |
| Customers contacted who stayed | 101 | 198 |
| Customers left alone who stayed | 934 | 837 |
| Churners missed | 174 | 109 |
| Precision | 0.6645 | 0.5724 |
| Recall | 0.5348 | 0.7086 |
| F1 | 0.5926 | 0.6332 |
| Accuracy | 0.8048 | 0.7821 |

At 0.36, balanced accuracy was **0.7586**, specificity **0.8087** and Matthews correlation coefficient **0.4863**. The model missed 109 churners and incorrectly flagged 198 customers who stayed. Relative to the default policy, the expanded contact list contains 65 more churners among 162 additional contacts. The marginal precision is 40.12%. Evaluate whether those extra calls justify their cost.

### Do repeated profiles affect the result?

All 7,043 identifiers are unique. After removing the identifier and label, 40 rows repeat an earlier combination of the 19 features. Thirteen holdout customers share their feature values with at least one training customer. These records belong to distinct customers.

As a sensitivity check, we kept the model and cutoff fixed and rescored the holdout after excluding those 13 matches.

| Evaluation group | Customers | ROC-AUC | F1 |
|---|---:|---:|---:|
| Full holdout | 1,409 | 0.8465 | 0.6332 |
| Profiles absent from training | 1,396 | 0.8470 | 0.6327 |

The changes were below 0.001 on both measures. The full holdout remains the primary evaluation. See `profile_sensitivity` in the [selected model summary](../results/best_model_summary.json).

### How much could the estimates vary?

The fixed model and cutoff were evaluated on 1,000 bootstrap samples. Each draw sampled customers with replacement within the two observed classes, preserving the holdout counts. The endpoints are the 2.5th and 97.5th percentiles.

| Metric | Estimate | 95% bootstrap interval |
|---|---:|---:|
| ROC-AUC | 0.8465 | 0.8249–0.8666 |
| Precision | 0.5724 | 0.5391–0.6086 |
| Recall | 0.7086 | 0.6604–0.7540 |
| F1 | 0.6332 | 0.6000–0.6667 |

These [intervals](../results/best_model_summary.json) describe sampling variation at the observed class balance. They exclude model retraining, a different customer mix and changes over time. They played no role in selection.

### Reading the ranking metrics

[ROC-AUC](../results/figures/roc.png) measures ranking across cutoffs. [Average precision](../results/figures/precision_recall.png) weights precision by the change in recall and was 0.6609. Trapezoidal PR-AUC linearly interpolates between precision–recall points and was 0.6601.

A constant predictor has just one nontrivial operating point. Interpolating to the artificial endpoint of precision 1 at recall 0 yields a misleading 0.6327 PR-AUC for the dummy. Its AP of 0.2654 is the meaningful baseline, shown horizontally on the chart. Precision is reported as zero when no positives are predicted.

![Selected confusion matrix](../results/figures/selected_confusion.png)

## Explanations and customer segmentation

[Native coefficients](../results/figures/native_importance.png) describe the fitted representation. [Permutation importance](../results/permutation_importance.csv) uses ten shuffles per raw field and the mean drop in holdout ROC-AUC. [SHAP](../results/shap_summary.csv) uses a fixed sample of 100 training records for the reference distribution and 200 holdout customers for explanations. The linear explainer assigns log-odds contributions. The implementation sums related indicator contributions and combines both tenure terms before averaging absolute values.

| Field | Mean absolute SHAP | Mean ROC-AUC loss when shuffled |
|---|---:|---:|
| Monthly charges | 1.5891 | 0.1137 |
| Internet service | 1.1311 | 0.1241 |
| Contract | 0.6277 | 0.0507 |
| Tenure | 0.5594 | 0.0705 |

### Two customers

The [individual examples](../results/shap_examples.json) use the extremes of the sample to illustrate opposing effects. The 90.11% prediction includes +1.53 log-odds from one month of tenure, +1.16 from internet service and −2.05 from monthly charges. The 0.56% prediction includes −1.24 from a two-year contract. The baseline is −1.3653 log-odds. Adding **all** contributions and applying the logistic function reproduced every sampled probability within tolerance.

Service bundles and charges are highly dependent. Independent shuffling can produce implausible plans, and a coefficient's direction cannot predict the effect of changing the price.

### Risk groups

| Segment | Customers | Churners | Mean score | Observed rate |
|---|---:|---:|---:|---:|
| Low, below 0.18 | 698 | 46 | 5.79% | 6.59% |
| Medium, 0.18 to below 0.36 | 248 | 63 | 26.49% | 25.40% |
| High, at least 0.36 | 463 | 265 | 58.65% | 57.24% |

The lower boundary is half the training-selected cutoff, a convenient descriptive split. These segments do not measure responsiveness to outreach.

## Retention experiments and limitations

1. **Early support.** Randomly offer first-year customers a setup and service check. Track subsequent churn over a predefined horizon and monitor unwanted contacts.
2. **Contract clarity.** Offer month-to-month customers a clear comparison of terms and costs. Preserve the option to stay on the current plan. Measure incremental retention against a control group.
3. **Billing review.** Test a voluntary plan review in the higher-risk group. Track complaint rates and net value after staff time and incentives. Avoid assuming that the largest SHAP feature is the best intervention.

The snapshot has no reliable time split, future observation window or treatment history. A later cohort, a defined scoring date, subgroup error analysis, randomized intervention outcomes and a budget-based decision rule are prerequisites for operational conclusions. All model families used a bounded search. More extensive searches would require a new independent evaluation cohort for a fresh assessment.
