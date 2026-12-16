# Architecture and implementation guide

[Project overview](../README.md) · [Results](experiment_report.md) · [Interview guide](interview_questions.md)

## 1. Start at the entry point

Run `python -m src.run_experiment` from the project root with the prepared interpreter. Module execution lets Python resolve imports within `src`. Paths come from the package location. There is no server, database, network training step or paid service.

```mermaid
flowchart TD
    A[config.py] --> B[data_loader.py]
    B --> C[Training split]
    C --> D[eda.py]
    C --> E[train.py with preprocessing.py]
    E --> F[Freeze model and threshold]
    F --> G[evaluate.py]
    B --> H[Reserved holdout]
    H --> G
    G --> I[plots.py and explain.py]
    I --> J[artifact.py]
    J --> K[Joblib bundle and checksum]
    K --> L[predict.py]
```

| Module | Responsibility |
|---|---|
| [config](../src/config.py) | Resolve paths with pathlib, set seed 42, list raw fields and allowed values. |
| [data_loader](../src/data_loader.py) | Validate the raw file, normalize amounts, remove ID, encode the target and split once. Share feature validation with prediction. |
| [eda](../src/eda.py) | Plot distributions, rates and correlations using training rows. |
| [preprocessing](../src/preprocessing.py) | Return a fresh pipeline with a column transformer, optional sampler and estimator. |
| [train](../src/train.py) | Define candidates, generate folds, collect out-of-fold predictions, compare calibration and freeze the selection. |
| [evaluate](../src/evaluate.py) | Time fit and prediction, calculate metrics and choose a threshold using training scores. |
| [run_experiment](../src/run_experiment.py) | Coordinate stages, refit finalists, report holdout metrics and write results. |
| [plots](../src/plots.py) and [utils](../src/utils.py) | Render evaluation charts, share plotting conventions and write strict JSON. |
| [explain](../src/explain.py) | Extract native weights, permute raw columns, aggregate SHAP and verify reconstructed scores. |
| [artifact](../src/artifact.py) | Store the model with its schema and cutoff, classify scores and assign risk tiers. |
| [predict](../src/predict.py) | Parse local JSON or CSV, run validation and inference and print or save predictions. |

## 2. Follow a row through one fold

1. The loader checks the fixed data contract without estimating distributions for preprocessing. The feature frame has 19 columns. Stratification preserves the approximate positive fraction. The training and test indices are disjoint.

2. Five-fold validation puts each training customer into one validation partition. A cloned pipeline learns from the other four partitions. The selected model's out-of-fold score for a customer therefore comes from a fit that excluded that customer.

3. A `ColumnTransformer` sends three numbers through constant imputation and standardization. Each standardized value is its deviation from the training mean divided by the training standard deviation. A second branch computes and scales `log(1 + tenure)`, emphasizing early changes. Full one-hot encoding of 16 categorical fields produces 43 indicators in the final fit. Together these yield 47 columns.

4. Scaling controls the influence of units in distances and penalized linear fits. The shared representation keeps comparisons consistent. The tree models can split on scaled values too. The encoder tolerates a legitimate category absent in one fold, while the external validator rejects unknown domain values.

5. When enabled, `RandomOverSampler` duplicates full minority examples inside the fit. Sampling after encoding preserves valid one-hot combinations. The sampler is inactive during prediction. Ordinary interpolation of category indicators could create fractional service states.

6. The estimator returns positive-class probabilities. A linear SVM needs a fitted mapping from margins to probabilities. Three inner stratified folds fit this sigmoid around the **whole pipeline**, keeping validation rows out of preprocessing.

7. The code writes validation scores back into their original positions, pools them for threshold selection and fits the chosen configuration on all 5,634 training examples. The parameter search and threshold search share training folds. Validation scores can therefore be optimistic. Only the reserved holdout assesses the finalized procedure.

Each fit checks that feature and target indices agree and that training and evaluation indices are disjoint. Keep the original row indices when calling these functions. A separate [profile check](experiment_report.md#do-repeated-profiles-affect-the-result) measures how much repeated feature combinations affect the final scores.

## 3. Compare the eight algorithms

| Family | Intuition | Candidate settings |
|---|---|---|
| Dummy | Returns the training class prior for everyone. | Prior only |
| Logistic regression | Adds weighted features in log-odds and converts the sum to a probability. Larger C reduces regularization. | C of 0.01, 0.1, 1 or 10, plus balanced and randomly oversampled variants at 1 |
| KNN | Estimates risk from neighboring examples. More neighbors smooth noisy estimates. | 5, 25 or 75 neighbors |
| Decision tree | Recursively splits customers into groups with more homogeneous outcomes. | Depth 3, 5 or 9 and minimum leaf size 20 |
| Random forest | Averages 150 trees trained on randomized samples and feature subsets. | Minimum leaf sizes 1, 10 or 30, plus balanced weights at 10 |
| Linear SVM | Finds a separating margin, then calibrates the signed distance. | C of 0.01, 0.1 or 1 |
| XGBoost | Adds trees sequentially to reduce prediction errors using gradient information. | Depth and tree count of (2, 100), (3, 100), (5, 150) |
| LightGBM | Uses histogram splits and expands promising leaves. | Leaf and tree counts of (5, 100), (12, 100), (24, 150) |

Both boosting families use a learning rate of 0.06. The bounded search keeps CPU work modest. The entry point limits numerical thread pools to one thread, and estimators with explicit worker settings use one worker.

## 4. Inspect a run

- [fold_metrics.csv](../results/fold_metrics.csv) has one row per configuration and outer fold. [cross_validation_results.csv](../results/cross_validation_results.csv) reports arithmetic means and sample standard deviations. The `finalist` flag identifies each family's best setting.
- [threshold_search.csv](../results/threshold_search.csv) holds pooled out-of-fold precision, recall and F1 for 99 candidate cutoffs, plus counts of contacts, true positives, unnecessary contacts and missed churners. Sorted probabilities allow binary search to count scores at or above each cutoff. [model_comparison.csv](../results/model_comparison.csv) reports holdout scores at 0.50.
- [metrics.json](../results/metrics.json) records the environment, data fingerprint, split counts and holdout results. [best_model_summary.json](../results/best_model_summary.json) contains the selected policy and stratified bootstrap intervals for the frozen model.
- [native_importance.csv](../results/native_importance.csv) covers linear and tree models. The SVM weights describe the margin before calibration. Tree measures use each library's native convention, including impurity decrease, gain or split count. Their scales differ.
- [permutation_importance.csv](../results/permutation_importance.csv), [shap_summary.csv](../results/shap_summary.csv) and [shap_examples.json](../results/shap_examples.json) explain the winner. The two examples omit customer identifiers.

## 5. Verify model files and predictions

The runner stages tables, figures, model and checksum in a temporary directory inside the project. A failure during computation leaves the previous run in place. The runner backs up existing outputs before each replacement and attempts to restore them if a file is locked. Close locked files before retrying. Avoid concurrent runs in the same directory.

The local Joblib bundle includes the complete fitted estimator, ordered input schema, category vocabulary, model name and threshold. Prediction checks the current schema against the bundle, reorders validated data and never refits it. The loader checks the exact bytes against `models/churn.sha256` before deserialization. It checks fitted feature names, class order and the threshold after loading. The digest detects accidental corruption. It cannot authenticate files supplied by another person. Train both files locally. Output CSV creation is exclusive to prevent accidental replacement of an existing file.

The [data tests](../tests/test_data.py) cover contract violations, missing charges, unseen fold categories and resampling. The [experiment tests](../tests/test_experiment.py) audit fold membership, check fitted statistics against training-only values, exercise metric formulas and round-trip a temporary model. The [reliability tests](../tests/test_reliability.py) exercise ambiguous inputs, integrity checks, threshold calculations and bootstrap reproducibility. The [notebook](../notebooks/experiment.ipynb) independently recomputes the selected model's scores from the saved pipeline.
