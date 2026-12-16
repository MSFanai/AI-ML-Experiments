# Final audit · Customer churn prediction

[Project overview](../README.md) · [Experiment report](experiment_report.md) · [Architecture](architecture.md)

The audit covered all 19 sections of [AGENTS.md](../AGENTS.md). The local experiment ran successfully on Windows with Python 3.11.2 and the prepared CPU environment. A second run from a clean project copy reproduced the scores.

## 1. What the experiment delivers

- Validation of the IBM Telco snapshot, training-only exploration and fold-local preprocessing.
- Eight model families, 26 configurations, 130 outer validation fits, class weighting, random oversampling and a training-only calibration check.
- Out-of-fold threshold selection, a reserved holdout, classification and ranking metrics, runtime measurements and uncertainty estimates.
- Native feature weights, repeated permutation importance, SHAP, risk segments and retention hypotheses.
- A saved preprocessing and prediction pipeline, JSON and CSV scoring, an [executed notebook](../notebooks/experiment.ipynb) and [19 figures](../results/figures/).

## 2. Measured performance

The validation column is mean ROC-AUC ± sample standard deviation over five folds. The holdout uses 1,409 customers. F1 in this table uses the same 0.50 cutoff for all eight models.

| Classifier | Validation ROC-AUC | Test ROC-AUC | Test F1 |
|---|---:|---:|---:|
| Logistic regression | 0.8503 ± 0.0129 | 0.8465 | 0.5926 |
| XGBoost | 0.8492 ± 0.0132 | 0.8447 | 0.5710 |
| LightGBM | 0.8487 ± 0.0126 | 0.8469 | 0.5779 |
| Linear SVM | 0.8482 ± 0.0122 | 0.8458 | 0.5788 |
| Random forest | 0.8480 ± 0.0109 | 0.8454 | 0.5535 |
| KNN | 0.8430 ± 0.0118 | 0.8416 | 0.5983 |
| Decision tree | 0.8273 ± 0.0129 | 0.8276 | 0.5989 |
| Dummy | 0.5000 ± 0.0000 | 0.5000 | 0.0000 |

See [all validation statistics](../results/cross_validation_results.csv), [fold metrics](../results/fold_metrics.csv) and the [full test comparison](../results/model_comparison.csv). Runtime measurements include pipeline execution and vary between runs.

## 3. Why logistic regression won

**Logistic regression with C=10** led mean validation ROC-AUC. Its advantage over XGBoost was about 0.0011. This is small relative to fold variation. LightGBM achieved the highest test ROC-AUC, 0.8469. The test results had no role in the selection.

The winner's original out-of-fold Brier error was 0.132937. Additional sigmoid calibration reduced it to 0.132913, below the required improvement of 0.0001. The original probabilities were kept.

The [training search](../results/threshold_search.csv) maximized F1 at **0.36**. No business cost matrix was available.

| Selected policy | Holdout result |
|---|---:|
| Contacted customers | 463 |
| Churners reached | 265 |
| Customers contacted who stayed | 198 |
| Churners missed | 109 |
| Customers correctly left alone | 837 |
| Accuracy | 78.21% |
| Balanced accuracy | 75.86% |
| Precision | 57.24% |
| Recall | 70.86% |
| Specificity | 80.87% |
| F1 | 0.6332 |
| Matthews correlation coefficient | 0.4863 |
| ROC-AUC | 0.8465 |
| Average precision | 0.6609 |
| Trapezoidal PR-AUC | 0.6601 |
| Brier error | 0.1353 |

Moving from 0.50 to 0.36 reaches 65 more churners and 97 more customers who stayed. A false positive consumes outreach capacity. A false negative misses an opportunity to help. The [selected model summary](../results/best_model_summary.json) includes conditional bootstrap intervals for the fixed model.

## 4. Verification evidence

### Data and leakage checks

The CSV fingerprint matched the [original checksum](../data/README.md). The 7,043 customer IDs were unique. The 11 blank totals occurred only at zero tenure. Eight were in training and three in the holdout.

Training and test indices were disjoint. Five stratified folds each held out 299 churners. The tests checked training-only scaler statistics, oversampling and out-of-fold coverage. The linear SVM fits its probability mapping around the full pipeline in three inner folds.

Thirteen holdout customers shared all 19 feature values with at least one training customer. Excluding these matches for a separate sensitivity analysis gave ROC-AUC 0.8470 and F1 0.6327 on 1,396 customers. The primary results retain everyone.

### Automated and independent checks

| Check | Outcome |
|---|---|
| Pytest with warnings treated as errors | 56 passed in the workspace and 56 in a clean copy |
| Independent validation | Refit all eight finalists with scikit-learn out-of-fold prediction and checked all 40 fold results |
| Final evaluation | Recomputed all eight holdout metric sets and the winner's saved probabilities |
| Cutoff and calibration | Rechecked all 99 threshold rows and both out-of-fold Brier scores |
| Explanations | Independently reconstructed 200 linear SHAP explanations and both individual examples |
| Permutation scores | Reproduced all 19 means and standard deviations over 10 shuffles |
| Nonlinear SHAP | Checked additivity on two training examples with a decision tree |
| Notebook | Executed all 15 code cells from a fresh kernel and verified embedded plots |
| Visual review | Reviewed all 19 figures and checked PNG integrity and resolution |
| CLI | Checked JSON, CSV, saved output and missing-model behavior |
| Dependencies | All 124 pins matched the environment and `pip check` passed |
| Repeatability | Eight tables matched exactly between final runs after excluding runtime columns |

The two reruns used the same prepared interpreter. The clean project copy began without a model or result files. Neither rerun creates an independent new evaluation cohort.

## 5. Corrections made during the audit

- Rejected undefined single-class evaluations, overlapping partitions and misaligned labels before they can produce misleading results.
- Added checks for malformed IDs, padded duplicate IDs and unexpected training fields. JSON output preserves probability precision.
- Made exact score ties independent of variable wall-clock timings. Prevented a second sigmoid from wrapping an already calibrated SVM.
- Added the profile sensitivity check and verified the full and restricted results in the notebook.
- Added rollback for file replacement errors and a test that simulates a locked output.
- Corrected count labels, added exact validation scores to the chart and clarified charge intervals.
- Extended ignore rules for private credentials and prediction exports. Removed the temporary prediction file from earlier verification.

## 6. Remaining limits

The [retention recommendations](experiment_report.md#retention-experiments-and-limitations) are hypotheses. This educational snapshot lacks an intervention history, a dependable observation timeline and campaign economics. Test later cohorts, subgroup performance and randomized interventions before operational use.

The threshold and parameter searches share the same training folds. Validation estimates can be optimistic. The bootstrap intervals condition on the selected model and observed class balance. Correlated features can also make isolated SHAP effects difficult to interpret.

Keep the Joblib model and its checksum under local control. A digest detects corruption but cannot authenticate an untrusted pair of files. The output rollback handles ordinary file errors. A power loss or simultaneous writers can still disrupt a run.

## 7. Project layout

```text
01-customer-churn-prediction/
├── AGENTS.md
├── README.md
├── .gitignore
├── requirements.txt
├── .venv/                         local environment
├── data/
│   ├── README.md
│   └── Telco-Customer-Churn.csv   local dataset
├── docs/
│   ├── architecture.md
│   ├── experiment_report.md
│   ├── final_audit.md
│   └── interview_questions.md
├── examples/
│   ├── customer.json
│   └── customers.csv
├── models/                        local artifacts
│   ├── churn.joblib
│   └── churn.sha256
├── notebooks/
│   └── experiment.ipynb
├── results/
│   ├── best_model_summary.json
│   ├── cross_validation_results.csv
│   ├── fold_metrics.csv
│   ├── metrics.json
│   ├── model_comparison.csv
│   ├── native_importance.csv
│   ├── permutation_importance.csv
│   ├── risk_segments.csv
│   ├── shap_examples.json
│   ├── shap_summary.csv
│   ├── threshold_search.csv
│   └── figures/                   19 PNGs
├── src/
│   ├── __init__.py
│   ├── artifact.py
│   ├── config.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── evaluate.py
│   ├── explain.py
│   ├── plots.py
│   ├── predict.py
│   ├── preprocessing.py
│   ├── run_experiment.py
│   ├── train.py
│   └── utils.py
└── tests/
    ├── test_data.py
    ├── test_experiment.py
    └── test_reliability.py
```

The layout omits ignored interpreter, plotting and test caches.

## 8. Commands

From the project root in PowerShell, use the existing virtual environment. For a fresh installation, see [environment setup](../README.md#1-prepare-the-environment) and [data preparation](../data/README.md).

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m pip check
& $python -m src.run_experiment
& $python -m pytest -q -W error
```

Score a single [synthetic customer](../examples/customer.json) and a [batch](../examples/customers.csv).

```powershell
& $python -m src.predict --json examples/customer.json
& $python -m src.predict --csv examples/customers.csv
& $python -m src.predict --csv examples/customers.csv --output predictions.csv
```

Use a new output filename for each export. To inspect the notebook interactively, select the project kernel in VS Code and run all cells after training.

## 9. GitHub readiness

The source, documentation, synthetic examples, aggregate results, figures and notebook are ready for review. Git ignore checks in a disposable repository verified 15 excluded paths and 11 intended publication paths. The project directory itself has no Git repository. No changes were staged, committed or pushed.

Keep the original dataset, virtual environment, local model, checksum and private exports out of Git. The data guide links to the upstream file. Installing the pinned packages from a fresh external package index and downloading the CSV again were outside this local reproducibility check.
