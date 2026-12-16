# Customer churn prediction

**Experiment 01 · Binary classification · Python 3.11 · Local CPU**

Which telecom customers might benefit from a retention call? This experiment ranks churn risk, compares eight algorithms and shows how a contact threshold changes the team's workload.

**Logistic regression** identified **265 of 374 churners** in the holdout at a cutoff of **0.36**. Acting on every flag would mean 463 calls, including 198 to customers who stayed. The data cannot establish how many calls would prevent a cancellation.

## Start here

- **Run the project** with the PowerShell steps below.
- **Walk through the results** in the [executed notebook](notebooks/experiment.ipynb).
- **Understand the decisions** in the [experiment report](docs/experiment_report.md).
- **Review the evidence** in the [final audit](docs/final_audit.md).
- **Explore the code** in the [architecture guide](docs/architecture.md) or practice with [21 interview questions](docs/interview_questions.md).

## 1. Prepare the environment

Open PowerShell in the project root. If you already have the prepared `.venv` and dataset, continue to step 2.

On a fresh checkout, create the environment and install the [pinned dependencies](requirements.txt).

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Follow the [data guide](data/README.md) to place the [IBM Telco CSV](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) in `data/`. The original CSV and saved model stay local.

The verified environment uses Python 3.11.2. Pandas and NumPy prepare the data. Scikit-learn, imbalanced-learn, XGBoost and LightGBM handle training. SHAP and Matplotlib explain the results. Joblib saves the model, Pytest checks the code and Jupyter runs the walkthrough.

## 2. Train and verify

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m src.run_experiment
.\.venv\Scripts\python.exe -m pytest -q
```

Training runs locally without paid services. A successful run refreshes `results/` and writes `models/churn.joblib` with `models/churn.sha256`. Select the same virtual environment in VS Code to run the [notebook](notebooks/experiment.ipynb). It verifies the saved scores without retraining.

## 3. Score customers

Use only model files you trained locally from trusted code. The checksum detects corruption. Anyone able to replace both files can also change the checksum. Loading an untrusted Joblib file can execute code.

**One customer** · Use the [JSON example](examples/customer.json) as a template.

```powershell
.\.venv\Scripts\python.exe -m src.predict --json examples/customer.json
```

**A batch** · Use the [CSV example](examples/customers.csv). Omit `--output predictions.csv` to print the rows.

```powershell
.\.venv\Scripts\python.exe -m src.predict `
    --csv examples/customers.csv `
    --output predictions.csv
```

Supply all 19 input fields. Omit `Churn`. An optional `customerID` links each score to its input row. The CLI preserves order and refuses to overwrite an existing output file. See the [input rules](data/README.md#prediction-inputs) for validation details.

| Example | Probability | Prediction | Risk |
|---|---:|---:|---|
| demo-01 | 0.7213 | 1 | High |
| demo-02 | 0.0107 | 0 | Low |

## 4. Follow the workflow

The 7,043 customers include 5,174 who stayed and 1,869 who churned (26.54%). The 21 columns include an identifier and the label. All 11 blank charge totals occur at zero tenure. The pipeline imputes zero, scales numerical values, adds log-transformed tenure and one-hot encodes categories.

```mermaid
flowchart TD
    A[Validate data and remove ID] --> B[Stratified split with seed 42]
    B --> C[5,634 training customers]
    C --> D[Explore data and compare five-fold scores]
    D --> E[Select by ROC-AUC]
    E --> F[Check calibration and select cutoff]
    F --> G[Refit on training rows]
    B --> H[1,409 reserved customers]
    G --> I[Evaluate and explain]
    H --> I
    I --> J[Save model and score new records]
```

The search covers 26 configurations and 130 outer validation fits. Each candidate uses identical folds. Preprocessing, optional oversampling and calibration learn only from training partitions. The selected model uses the original class distribution.

## 5. Compare models

ROC-AUC measures how well the model ranks churners above customers who stayed. A constant score gives 0.50. A perfect ranking gives 1.00.

Rows follow the mean of five validation folds. The ± value is one fold standard deviation. AP means average precision on the holdout.

| Model | Validation ROC-AUC | Test ROC-AUC | Test AP |
|---|---:|---:|---:|
| Logistic regression | 0.8503 ± 0.0129 | 0.8465 | 0.6609 |
| XGBoost | 0.8492 ± 0.0132 | 0.8447 | 0.6617 |
| LightGBM | 0.8487 ± 0.0126 | 0.8469 | 0.6636 |
| Linear SVM | 0.8482 ± 0.0122 | 0.8458 | 0.6623 |
| Random forest | 0.8480 ± 0.0109 | 0.8454 | 0.6590 |
| K-nearest neighbors | 0.8430 ± 0.0118 | 0.8416 | 0.6346 |
| Decision tree | 0.8273 ± 0.0129 | 0.8276 | 0.6203 |
| Dummy prior | 0.5000 ± 0.0000 | 0.5000 | 0.2654 |

Logistic regression with `C=10` led validation. LightGBM had a marginally higher holdout ROC-AUC. Model selection was already complete when the holdout was scored. The small validation differences warrant caution.

![Mean ROC-AUC and fold variation](results/figures/cross_validation.png)

<details>
<summary>Classification metrics at the common 0.50 cutoff</summary>

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Logistic regression | 0.8048 | 0.6645 | 0.5348 | 0.5926 |
| XGBoost | 0.8006 | 0.6655 | 0.5000 | 0.5710 |
| LightGBM | 0.8020 | 0.6655 | 0.5107 | 0.5779 |
| Linear SVM | 0.8027 | 0.6678 | 0.5107 | 0.5788 |
| Random forest | 0.7984 | 0.6718 | 0.4706 | 0.5535 |
| K-nearest neighbors | 0.7942 | 0.6207 | 0.5775 | 0.5983 |
| Decision tree | 0.7984 | 0.6347 | 0.5668 | 0.5989 |
| Dummy prior | 0.7346 | 0.0000 | 0.0000 | 0.0000 |

</details>

- [Individual fold scores](results/fold_metrics.csv) and [validation summaries](results/cross_validation_results.csv)
- [All holdout metrics](results/model_comparison.csv) and [run metadata](results/metrics.json)
- [Selected model and uncertainty intervals](results/best_model_summary.json)

## 6. Choose whom to contact

Without a stated campaign budget, the experiment optimizes F1, the harmonic mean of precision and recall. It tries 99 thresholds using training predictions from models that excluded the scored customer.

| Holdout outcome | Default 0.50 | Selected 0.36 |
|---|---:|---:|
| Customers flagged | 301 | 463 |
| Churners reached | 200 | 265 |
| Flagged customers who stayed | 101 | 198 |
| Precision | 66.45% | 57.24% |
| Recall | 53.48% | 70.86% |
| F1 | 0.5926 | 0.6332 |

The additional 162 calls reach 65 more churners and 97 more customers who stayed. A missed churner means a lost opportunity to intervene. An unnecessary call costs staff time and can inconvenience a customer.

![Training threshold and contact volume](results/figures/threshold.png)

## 7. Interpret the risk scores

| Risk tier | Probability | Customers | Observed churn |
|---|---|---:|---:|
| High | ≥ 0.36 | 463 | 57.24% |
| Medium | 0.18 to < 0.36 | 248 | 25.40% |
| Low | < 0.18 | 698 | 6.59% |

Monthly charges, internet service, contract and tenure lead [global SHAP](results/shap_summary.csv). Shuffling internet service lowered holdout ROC-AUC by 0.1241 on average. Plan features are interdependent, so their contributions can offset each other.

The chart compares the highest and lowest scores among 200 sampled holdout customers. Orange increases the model's log-odds and teal decreases them.

![Individual customer explanations](results/figures/shap_individual.png)

## 8. Plan a retention experiment

- **High risk** — Test voluntary service and billing reviews.
- **Medium risk** — Test low-cost onboarding reminders, especially for newer customers.
- **Low risk** — Maintain standard support and monitor outcomes.

Early-tenure and month-to-month customers had elevated training churn rates. Randomize outreach and compare incremental retention, complaints and cost with standard support. These associations alone cannot establish an intervention's effect.

This educational snapshot lacks a reliable timeline, intervention histories and campaign economics. Before operational use, define a prediction horizon, validate on a later cohort, assess subgroup errors and calibration, and choose a contact rule using capacity and measured value.

[Explore all figures](results/figures/) · [Read the full report](docs/experiment_report.md)
