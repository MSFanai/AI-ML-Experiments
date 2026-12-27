# Network Intrusion Detection

How many suspicious IoT flows can a classifier detect while keeping false alarms on ordinary traffic at or below 1%?

**The frozen Random Forest rule detected 23,616 of 23,857 intrusions (98.99%) and raised 5 false alarms on 2,500 benign flows (2 per 1,000).** It met the experimental ceiling on this holdout. It missed 114 of 126 UDP scan flows, a weakness hidden by the overall recall.

This offline benchmark uses existing labeled flows. Its two outputs are benign (0) and intrusion (1). Original categories are used to examine errors, with no claim of attack identification or deployment readiness.

## Holdout results

| Decision rule | TN | FP | FN | TP | Intrusion recall | False alarms per 1,000 benign | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Forest ≥ 0.825, frozen | 2,495 | 5 | 241 | 23,616 | 98.99% | 2.0 | 0.9739 |
| Forest ≥ 0.5 | 2,483 | 17 | 99 | 23,758 | 99.59% | 6.8 | 0.9874 |
| Class prior | 0 | 2,500 | 0 | 23,857 | 100% | 1,000 | 0.4751 |

Both forest rules met the ceiling here. The frozen cutoff avoided 12 false alarms at the cost of 142 more missed intrusions compared with 0.5. It remained fixed after evaluation. The prior calls every flow an intrusion, so its benign precision is undefined.

| Frozen rule | Precision | Recall | F1 |
|---|---:|---:|---:|
| Benign | 0.9119 | 0.9980 | 0.9530 |
| Intrusion | 0.9998 | 0.9899 | 0.9948 |

Accuracy was 99.07% and balanced accuracy was 99.39%. The false positive rate FP / (FP + TN) was 0.20%. The miss rate FN / (FN + TP) was 1.01%. The same forest scores gave [ROC AUC](results/figures/roc.png) of 0.999647 and [intrusion average precision](results/figures/precision_recall.png) of 0.999941.

![Holdout errors by original category](results/figures/category_errors.png)

The other 127 missed intrusions came from `ARP_poisioning`. All 21,133 holdout `DOS_SYN_Hping` flows were detected. Just one FIN scan and seven SSH examples reached the holdout. Asterisks mark fewer than 50 rows. See the [confusion matrix](results/figures/confusion.png) and [aggregate report](results/data.json) for full metrics and category support. Undefined values are JSON null.

## Data and workflow

B. S. Sharmila and Rohini Nagapadma (2023), [RT-IoT2022](https://archive.ics.uci.edu/dataset/942/rt-iot2022), UCI Machine Learning Repository, [DOI 10.24432/C5P338](https://doi.org/10.24432/C5P338), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The table contains 123,117 rows, including 12,507 benign and 110,610 intrusion flows. The [data guide](data/README.md) documents the 12 exact labels, UCI summary discrepancies, validation and binary mapping. The [ordered schema](src/schema.py) admits 81 numeric predictors including both ports and two categorical predictors, `proto` and `service`. It excludes the exported index, target, identifiers and split metadata.

```mermaid
flowchart LR
    A[Validate UCI table] --> B[Group identical flows]
    B --> C[Training folds]
    C --> D[Select model and cutoff]
    D --> E[Refit on training data]
    B --> F[Reserved holdout]
    E --> G[Evaluate once]
    F --> G
```

- **Isolation.** Equal values across the 79 predictors remaining after removing both ports, protocol and service define 18,262 groups. Eight contain both binary labels. All members stay together, including in the full model. Seed 42 shuffles group IDs before stratified group assignment by original category. Of five outer folds, choose maximum category coverage on both sides, then closest to 20% by row count. The largest group alone has 25,894 rows. The resulting holdout has 26,357 rows (21.41%) with zero row or group overlap and no rebalancing.
- **Training.** The 96,760 training rows are [89.7% intrusions](results/figures/balance.png). Three grouped validation folds use independent pipelines with median numeric imputation, most-frequent categorical imputation, bounded one-hot encoding that accepts unseen levels and standardization for logistic regression. Fits run sequentially with at most two native threads per library. Histogram boosting uses 100 iterations without an internal random split.
- **Selection.** Rank default predictions by mean macro F1, then balanced accuracy, then the simpler configuration in [grid order](src/pipelines.py). The table shows [mean ± population standard deviation](results/figures/comparison.png) across training folds. These scores guide selection only.

| Candidate | Settings | Macro F1 |
|---|---|---:|
| DummyClassifier | Prior | 0.4727 ± 0.0006 |
| Logistic regression | C = 1 | 0.9431 ± 0.0426 |
| Logistic regression | C = 1, balanced | 0.8074 ± 0.1858 |
| Random Forest | 80 trees, minimum leaf 4, balanced | 0.8505 ± 0.1984 |
| **Random Forest** | **80 trees, minimum leaf 1** | **0.9644 ± 0.0415** |
| Histogram gradient boosting | 15 leaves | 0.9585 ± 0.0471 |
| Histogram gradient boosting | 31 leaves, balanced | 0.9371 ± 0.0788 |

The [threshold search](results/figures/threshold.png) compared every distinct out-of-fold score plus a no-alert fallback. Maximize intrusion recall at a benign false positive rate ≤ 1%, breaking ties by fewer false positives and then higher cutoff. The winning 0.825 rule gave 85.46% training-fold recall and 100 false alarms among 10,007 benign flows. The gap from holdout recall illustrates the variability across groups.

## Interpretation and limits

All 3,307 training flows with service `mqtt` were benign. Removing `id.orig_p`, `id.resp_p`, `proto` and `service` together changed default training-fold macro F1 from 0.9644 to 0.9629 and false alarms from 204 to 223. The modest change suggests these fields help but other predictors also carry strong signals.

Shuffling `flow_iat.min` reduced macro F1 by 0.1163 on average across three permutations of 1,500 validation rows excluded from that fit. [Permutation importance](results/figures/importance.png) measures predictive association. Related fields can mask each other. Timing and device patterns may reflect capture artifacts. Grouping identical flows leaves correlated flows, and this split cannot establish performance on unseen devices, later periods or different traffic prevalence.

## Reproduce in PowerShell

Run from this directory using Python 3.11. Create the environment with `py -3.11 -m venv .venv` if absent. The tested environment used Python 3.11.2. Only dependency installation and initial acquisition require internet access. [Manual data placement](data/README.md) also works.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python -m pip check
& $python -m pytest -q
& $python -m src.data
& $python -m src.train
& $python -m src.predict --json examples/single.json
& $python -m src.predict --csv examples/flows.csv --output results/predictions.csv
& $python -m ipykernel install --prefix .venv --name python3
$env:PATH = "$PWD\.venv\Scripts;$env:PATH"
$env:JUPYTER_PATH = "$PWD\.venv\share\jupyter"
& $python -m jupyter nbconvert --to notebook --execute notebooks/experiment.ipynb --output executed.ipynb --output-dir .venv --ExecutePreprocessor.timeout=600
```

Training regenerates the [local model bundle](models/README.md), figures and aggregate report. The [notebook](notebooks/experiment.ipynb) reads the saved aggregates without refitting. Both [single](examples/single.json) and [batch](examples/flows.csv) examples are hand-constructed. Scores are uncalibrated. Choose a new output filename on subsequent predictions. Raw files, local models and per-row outputs stay outside version control.
