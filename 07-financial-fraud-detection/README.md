# Financial Fraud Detection

**55 of 75 frauds flagged, 20 missed and 28 false alarms in 56,962 later transactions.** The frozen rule generated 83 reviews. Its **4.922 false alarms per 10,000 legitimate transactions** met the experimental limit of five. One more would have exceeded it. On previously unseen predictor vectors alone the rate reached **5.076**.

This reproducible offline benchmark asks how much fraud can be flagged for manual review under a fixed false alarm budget. It makes no payment decisions. See the [walkthrough](notebooks/experiment.ipynb), [aggregate evidence](results/data.json) and [figures](results/figures/).

## Holdout evidence

| Rule | Reviews | TP | FP | TN | FN | Fraud precision | Fraud recall | FP per 10,000 legitimate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen ≥ 0.2906226322555695 | 83 | 55 | 28 | 56,859 | 20 | 66.27% | 73.33% | 4.922 |
| Same model ≥ 0.5 | 68 | 54 | 14 | 56,873 | 21 | 79.41% | 72.00% | 2.461 |
| Development prior ≥ 0.5 | 0 | 0 | 0 | 56,887 | 75 | Undefined | 0% | 0 |

Relative to 0.5, the frozen cutoff found **one additional fraud for 15 additional reviews**. The prior achieved 99.8683% accuracy while missing every fraud. With no positive predictions, its fraud precision is undefined. The report uses JSON `null` for ratios with no denominator or insufficient support.

| Frozen classification | Precision | Recall | F1 |
|---|---:|---:|---:|
| Legitimate (0) | 99.9648% | 99.9508% | 99.9578% |
| Fraud (1) | 66.2651% | 73.3333% | 69.6203% |

Macro F1 was 0.8479, accuracy 99.9157%, balanced accuracy 86.6421%, fraud average precision (AP) 0.7087 and ROC AUC 0.9738. The missed fraud rate was 26.67%. Descriptive 95% Wilson intervals span **62.37–82.02%** for recall and **3.41–7.11** for false alarms per 10,000 legitimate transactions. Correlated transactions and only 75 frauds limit interpretation.

Flagged fraud totaled **5,011.11 of 7,729.26** dataset units (64.83%). Missed fraud totaled **2,718.15**. These quantities do not establish currency, savings, recovery or costs. Amounts below 10 contributed 20 false alarms and nine misses among 21,741 legitimate transactions and 45 frauds. Four of six [amount bands](results/figures/amounts.png) contain fewer than ten frauds. Counts in those groups offer little evidence about future rates.

![Holdout confusion matrix](results/figures/confusion.png)

## Design and leakage controls

```mermaid
flowchart TD
    A[Verify source and sort by Time] --> B[First 60% · development]
    B --> C[Three expanding validation folds]
    C --> D[Choose by mean AP and refit on development]
    D --> E[Next 20% · choose review cutoff]
    E --> F[Freeze pipeline and rule together]
    F --> G[Last 20% · evaluate once and audit unseen vectors]
```

| Window | Elapsed seconds | Rows | Legitimate | Fraud |
|---|---:|---:|---:|---:|
| Development | 0–120,396 | 170,888 | 170,528 | 360 |
| Cutoff | 120,397–145,247 | 56,957 | 56,900 | 57 |
| Holdout | 145,248–172,792 | 56,962 | 56,887 | 75 |

Stable time sorting and positional boundaries keep the entire boundary timestamp on the left. Labels never choose boundaries. Only V1–V28 and Amount enter the pipelines. All learned transformations use training rows within each fold. No global resampling or evaluation balancing occurs. Development has 0.211% fraud and no constant predictors. Amount is right-skewed with a median of 21.90 and mean of 87.34.

### Model selection

Four consecutive development blocks give three expanding folds with 84, 56 and 100 validation frauds. AP weights precision by increments in recall, unlike trapezoidal PR area which linearly interpolates. Select the highest mean fraud AP, then lowest population SD, then earliest [grid](src/config.py) entry. The prior serves only as a reference and scored well below the winner.

| Configuration | Mean AP | SD |
|---|---:|---:|
| Prior dummy | 0.0019 | 0.0004 |
| Logistic, C = 0.1 | 0.6334 | 0.0946 |
| Logistic, C = 1, balanced | 0.7145 | 0.0976 |
| Forest, depth 10, minimum leaf 4 | 0.7792 | 0.0747 |
| Forest, depth 18, minimum leaf 2, balanced per bootstrap | 0.7879 | 0.0437 |
| Forest, unrestricted depth, minimum leaf 1 | 0.7763 | 0.0551 |
| **Histogram boosting, 7 leaves, L2 = 2** | **0.8023** | **0.0245** |
| Histogram boosting, 15 leaves, L2 = 5, balanced | 0.7865 | 0.0451 |

Logistic regression standardizes the components and log1p-transformed Amount. Forests use 100 trees with 70% bootstrap samples and two training workers. Boosting uses 100 iterations, a learning rate of 0.08 and no internal validation. Seed 42 controls randomness. The [comparison plot](results/figures/comparison.png) shows variation across folds.

### Choosing the cutoff

Sort scores descending, count full tied groups and include a no-alert option. Maximize recall with `10,000 × FP ≤ budget × (FP + TN)`, then minimize FP, then prefer the higher cutoff. A zero-recall optimum disables reviews. The primary budget stays fixed at five. The fitted model and rule remain frozen during holdout scoring.

| Limit per 10,000 | Cutoff (rounded) | Reviews | TP | FP | Precision | Recall |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.848454 | 38 | 33 | 5 | 86.84% | 57.89% |
| **5** | **0.290623** | **66** | **43** | **23** | **65.15%** | **75.44%** |
| 10 | 0.290623 | 66 | 43 | 23 | 65.15% | 75.44% |

Doubling the primary limit on the cutoff window found no additional fraud. The [trade-off curve](results/figures/tradeoff.png) shows this plateau. Always use the saved full-precision threshold for decisions.

## Data and limitations

The **Credit Card Fraud Detection** dataset is a collaboration between Worldline and the Machine Learning Group at Université libre de Bruxelles. The [TensorFlow tutorial](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data) links the [public CSV](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv). The [source guide](data/README.md) gives the checksum and offline recovery steps.

- All 284,807 rows and 31 columns passed verification, with 492 frauds, 284,315 legitimate transactions and zero missing or nonfinite entries. Time and predictors use float64 and Class uses int8.
- There were 1,081 extra exact rows and 9,144 extra occurrences of 5,149 repeated predictor vectors. Of those vectors, 4,383 recurred across timestamps and none had conflicting labels. Without transaction IDs, identical values cannot establish duplicate events. All rows remain in the main evaluation.
- The unseen-vector diagnostic retained 55,240 rows (96.98%), including all 75 frauds and 55,165 legitimate transactions. The excluded 1,722 rows were true negatives. The same 28 false alarms exceeded the subset allowance of 27 by one. The diagnostic does not alter the chosen rule.
- [Permutation importance](results/figures/importance.png) used five seeded shuffles on a stratified sample of 15,000 rows (35 frauds) from the last development validation fold, with training confined to earlier blocks. V14 and V10 gave the largest mean AP drops (0.624 and 0.307). Correlation can distort these associations. Anonymous features have no interpretable business meaning here.
- The source spans about two days. Drift, unavailable cardholder IDs, unknown upstream PCA fitting and an unrealistic assumption of immediate fraud labels limit generalization. These results apply only to this dataset.

## Reproduce in Windows PowerShell

Start in this directory with Python 3.11 installed. The first run needs network access for packages and the source CSV. The tests use isolated synthetic fixtures. The training command revalidates the cache and regenerates the [trusted local bundle](models/README.md), aggregate JSON and eight plots.

```powershell
if (!(Test-Path .venv)) { py -3.11 -m venv .venv }
$python = ".\.venv\Scripts\python.exe"
& $python --version
& $python -m pip install -r requirements.txt
& $python -m pip check
& $python -m pytest -q
& $python -m src.data
& $python -m src.train
```

A repeat run after tightening numeric validation, recording selection order and clarifying overlapping plot markers used the same design and settings.

### Score synthetic inputs

Supply one JSON object or a headered CSV with exactly `V1` through `V28` and `Amount`, in any order. Use finite numeric values and nonnegative Amount. Exclude Time, Class, IDs, duplicate fields and booleans. See the [single](examples/single.json) and [batch](examples/transactions.csv) examples.

```powershell
& $python -m src.predict --json examples/single.json
$out = "results/predictions-$([guid]::NewGuid()).csv"
& $python -m src.predict --csv examples/transactions.csv --output $out
Get-Content $out
```

Results preserve input order and include a one-based row number, uncalibrated fraud score, rule mode, threshold, predicted class and review flag. Scores at or above the threshold flag a review. No-alert mode uses a null threshold (blank in CSV). Batch output requires a fresh filename. Keep predictions, source data and model files local.

### Execute the walkthrough

```powershell
& $python -m ipykernel install --prefix .venv --name python3
$env:PATH = "$PWD\.venv\Scripts;$env:PATH"
$env:JUPYTER_PATH = "$PWD\.venv\share\jupyter"
& $python -m jupyter nbconvert --to notebook --execute notebooks/experiment.ipynb --output executed.ipynb --output-dir .venv --ExecutePreprocessor.timeout=600
```

The notebook reads saved aggregates and images. Its executed copy stays inside the environment.
