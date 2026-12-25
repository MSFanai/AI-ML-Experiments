# Electrical Grid Stability Prediction

**How often does a classifier miss an unstable configuration in a simulated four-node grid?**

The selected model missed **39 of 1,276 unstable cases (3.06%)** on a held-out set of 2,000 simulations. It also flagged **57 of 724 stable cases (7.87%)**. The threshold was fixed at 0.50 before testing.

[Teaching notebook](notebooks/experiment.ipynb) · [Measured results](results/metrics.json) · [Data and input fields](data/README.md)

## Final test results

| Measure | Value |
| --- | ---: |
| Accuracy | 95.20% |
| Balanced accuracy | 94.54% |
| Precision for unstable | 95.60% |
| Recall for unstable | 96.94% |
| F1 for unstable | 0.9626 |
| ROC AUC | 0.9926 |
| Average precision | 0.9960 |

![Actual stable cases split into 667 correct and 57 false alarms. Actual unstable cases split into 39 misses and 1,237 correct warnings.](results/figures/confusion.png)

*Read across each row. The lower-left cell counts unstable configurations classified as stable. The miss rate is 39 divided by 1,276, or one minus recall.*

Lowering the threshold can catch more unstable cases while increasing false alarms. The appropriate trade-off depends on the costs of each error. A future cutoff should be chosen on validation data and checked on fresh cases. The [precision–recall curve](results/figures/precision_recall.png) shows how warning quality changes with coverage. The [ROC curve](results/figures/roc.png) compares detection and false alarm rates. Both use probability scores.

## How the model was chosen

Vadim Arzamasov’s [UCI dataset 471](https://doi.org/10.24432/C5PG66) (2018, CC BY 4.0) simulates one producer and three consumers. The original 10,000 rows passed [validation](data/README.md). We reserved a stratified 20% test set with seed 42 before exploring the other 8,000 rows.

1. Encode `stabf` as stable (0) and unstable (1). Exclude `stab` because its sign reveals the answer. Drop `p1` because consumer powers determine it. Keep only `tau1`–`tau4`, `p2`–`p4` and `g1`–`g4`.
2. Compare a majority baseline, scaled logistic regression, a 200-tree random forest and histogram gradient boosting (HGB) on the same five shuffled stratified folds. Each pipeline fits preprocessing inside its training fold.
3. Try 15 or 31 leaves per boosting tree, with and without consumer summaries. Use 300 iterations and learning rate 0.1. Select the highest mean unstable F1, breaking ties by recall. Predict unstable at a probability of at least 0.50.
4. Refit the winner on all training rows, check [model reload](models/README.md) and evaluate once on the reserved rows.

![Five-fold F1 ranges from 0.7790 for the majority baseline to 0.9549 for boosting with 15 leaves.](results/figures/comparison.png)

*Dots show fold means and bars show one standard deviation. HGB with up to 15 leaves and no summaries scored 0.9549 ± 0.0056. Adding summaries scored 0.9546. The difference is small compared with fold variation.*

The [training labels](results/figures/balance.png) are 63.8% unstable. [Training distributions](results/figures/distributions.png) show more short reaction times among stable rows. In [validation permutation importance](results/figures/importance.png), shuffling reaction times and price coefficients reduced F1 more than shuffling power. This describes model reliance on one validation fold and cannot establish causation.

## Limits

These results apply to one simulated topology and fixed control assumptions. They do not establish real-grid reliability, performance under changing conditions or calibrated failure probabilities. A different network or measurement process would need independent validation.

## Reproduce in Windows PowerShell

Run from this experiment folder with Python 3.11. The tested environment used Python 3.11.2. If the folder has no virtual environment yet, create it once with `py -3.11 -m venv .venv`. Reuse an existing environment.

```powershell
.\.venv\Scripts\python.exe -m pip install --disable-pip-version-check --no-input -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m src.train --help
.\.venv\Scripts\python.exe -m src.train
```

Training downloads and caches the original CSV if necessary, then writes the model, metrics and seven figures. Training uses one worker. Fold timings vary. For an offline run, follow the [manual download instructions](data/README.md) and use this command **instead of** the last command above.

```powershell
.\.venv\Scripts\python.exe -m src.train --csv .\data\raw\Data_for_UCI_named.csv
```

### Predict one configuration or a batch

Use only a [trusted, locally trained model](models/README.md). Supply the eleven inputs above. Optional `p1` must balance consumption and is discarded. Targets, unexpected fields and out-of-range values are rejected.

```powershell
.\.venv\Scripts\python.exe -m src.predict --help
.\.venv\Scripts\python.exe -m src.predict --single .\examples\single.json
.\.venv\Scripts\python.exe -m src.predict --batch .\examples\grid.csv
```

The [single example](examples/single.json) matches the first [CSV row](examples/grid.csv). Its unstable probability of about 0.999996 exceeds 0.50, so the output label is `unstable`. Batch results preserve input order.

### Verify and run the notebook

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m src.notebook --help
.\.venv\Scripts\python.exe -m src.notebook
```

The tests use offline fixtures. The notebook runner starts a fresh kernel with the same Python executable, verifies the dataset digest and reads the saved evaluation without retraining. It updates the notebook only after successful execution.
