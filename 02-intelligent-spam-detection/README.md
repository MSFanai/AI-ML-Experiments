# Intelligent spam detection

**Experiment 02 · SMS classification · Python 3.11 · Local CPU**

How much spam can a filter catch without hiding legitimate conversations? This experiment compares five classifiers, measures both kinds of mistakes and provides a command-line filter for single messages and CSV files.

**Balanced logistic regression caught 120 of 128 spam messages** in a held-out sample of 1,032 unique messages. Seven legitimate messages triggered false alarms. The labels measure spam only. A flag cannot establish fraud.

## Start here

- [Run the notebook](notebooks/experiment.ipynb) for a guided walkthrough with saved outputs.
- [Check the dataset](data/README.md) for provenance, validation and licensing.
- [Inspect the evaluation](results/metrics.json) for the complete classification report, configuration, timings and versions.

## 1. Prepare the environment

Open PowerShell in `02-intelligent-spam-detection`. If the local environment is ready, go to step 2. On a fresh checkout, confirm that `python` is Python 3.11 before creating the environment.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

The verified environment runs Windows and Python 3.11.2. Pandas and NumPy organize the data. Scikit-learn handles text features, training and evaluation. Matplotlib produces the figures and Joblib saves the fitted pipeline. The [dependency pins](requirements.txt) include the Jupyter kernel, notebook execution tools, Pytest and Ruff.

## 2. Train locally

```powershell
.\.venv\Scripts\python.exe -m src.run_experiment
```

The first run downloads the [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection). Subsequent runs verify the cached ZIP and work offline. Training rebuilds the figures and tables, then saves the complete pipeline and calibration model in `models/spam.joblib`. The companion `models/spam.json` records the checksum, training settings, software versions and scores.

**Only load models you trained from trusted code.** Loading an untrusted Joblib file can execute code. A checksum detects corruption. Someone who can replace both files can also replace the checksum. Retrain if the environment changes.

## 3. Classify messages

Run a single prediction.

```powershell
.\.venv\Scripts\python.exe -m src.predict --message "Can we meet at the library after lunch?"
```

Run a batch with the [synthetic examples](examples/messages.csv). Choose a new output filename each time.

```powershell
.\.venv\Scripts\python.exe -m src.predict --csv examples/messages.csv --output predictions/batch.csv
```

| Synthetic example | Classification | Estimated spam probability |
|---|---|---:|
| Can we meet at the library after lunch? | legitimate | 0.000331 |
| FREE prize! You have won a cash reward. Reply WIN now to claim! | spam | 0.999986 |
| Your book is ready for pickup at the front desk. | legitimate | 0.032186 |
| Team meeting at 3 pm, see you there. | legitimate | 0.001383 |

- Use a UTF-8 CSV with one column named `message`. Additional columns are ignored. Quote fields containing commas or line breaks.
- The CLI accepts up to 10,000 characters per message and 10,000 records per file, with a 10 MB file limit. It rejects empty messages, invalid control characters and malformed rows.
- Output records follow the input order, numbered from 1. The CLI omits source text and refuses to overwrite files. Keep private input files under `predictions/` and avoid putting personal text in shell history.
- Probabilities are estimates for messages resembling the training data. Very long, unfamiliar or non-English messages can produce misleading scores.

## 4. Understand the workflow

| Path | Purpose |
|---|---|
| [data/](data/README.md) | Source guide and local raw archive |
| [src/data_loader.py](src/data_loader.py) | Download, checksum, validation and duplicate removal |
| [src/eda.py](src/eda.py) and [src/plots.py](src/plots.py) | Training summaries and visualizations |
| [src/preprocessing.py](src/preprocessing.py) and [src/train.py](src/train.py) | TF-IDF features and stratified model comparison |
| [src/evaluate.py](src/evaluate.py) and [src/explain.py](src/explain.py) | Calibration, metrics, error analysis and word weights |
| [src/run_experiment.py](src/run_experiment.py) | Full experiment workflow |
| [src/artifact.py](src/artifact.py) and [src/predict.py](src/predict.py) | Local model storage in `models/` and inference |
| [examples/](examples/), [notebooks/](notebooks/), [results/](results/) and [tests/](tests/) | Sample inputs, walkthrough, evidence and verification |

### Dataset and exploration

The original 5,574 messages included 747 spam messages. Validation found no missing values or conflicting labels. Removing 403 exact repeats and 12 additional normalized repeats left **5,159 unique messages**, including 642 spam (12.44%). Splitting after deduplication keeps identical normalized messages out of different folds.

![Original and unique SMS counts by label](results/figures/distribution.png)

The stratified split reserves 1,032 messages for testing and uses 4,127 for exploration and training. In training, median length was 148.5 characters for spam and 53 for legitimate messages. At least five consecutive digits occurred in 75.9% of spam and fewer than 0.1% of legitimate messages.

![Pattern rates within each training class](results/figures/patterns.png)

Explore [message lengths](results/figures/length.png) and [word frequencies](results/figures/words.png).

### Features and model selection

1. Normalize Unicode, case and whitespace. Keep punctuation, numbers, currency signs and link fragments. Treat links as text.
2. Build word unigrams and bigrams with TF-IDF. Compare them with a combined representation that adds character sequences of length 3–5 within word boundaries. Use logarithmic term frequency and require two training documents per feature.
3. Use five shuffled stratified folds and seed 42. Fit each feature pipeline on the fold's training rows and share those sparse matrices across classifiers. The majority baseline ignores features.
4. Compare 25 configurations. Try Naive Bayes smoothing of 0.1 or 1.0, and linear models with `C` of 1 or 4 and uniform or balanced class weights. Rank by mean spam F1, breaking ties by precision and then name.
5. Refit the winner on all training rows. Learn a sigmoid probability mapping from out-of-fold training margins using unweighted logistic regression. Keep the classifier's original decision boundary. A positive margin means spam, corresponding to an estimated probability above approximately 0.4591 for this fit.

## 5. Compare validation results

Each row shows the best configuration in its family. Precision and recall refer to spam. F1 is their harmonic mean. The standard deviation reflects variation across the five folds.

| Model | Accuracy | Precision | Recall | F1 | F1 SD |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.9910 | 0.9801 | 0.9475 | **0.9634** | 0.0140 |
| Linear SVM | 0.9903 | 0.9858 | 0.9358 | 0.9600 | 0.0164 |
| Multinomial Naive Bayes | 0.9898 | 0.9743 | 0.9435 | 0.9584 | 0.0106 |
| Complement Naive Bayes | 0.9869 | 0.9409 | 0.9552 | 0.9478 | 0.0137 |
| Majority dummy | 0.8755 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

The dummy classifier achieved 87.55% accuracy while missing every spam message. We score precision as zero when there are no flags. **Balanced logistic regression with C = 1** improved from 0.9569 F1 with word features to 0.9634 with both feature types. Its lead over the best SVM was small relative to fold variation.

[Comparison chart](results/figures/comparison.png) · [All configurations](results/model_comparison.csv) · [Fold scores](results/fold_metrics.csv)

## 6. Evaluate the held-out messages

Only the selected model was evaluated on the test split. Of 127 flags, 120 were correct. Eight spam messages reached the inbox.

| Metric | Holdout |
|---|---:|
| Accuracy | 98.55% |
| Spam precision | 94.49% |
| Spam recall | 93.75% |
| Spam F1 | 0.9412 |
| Macro F1 | 0.9664 |
| ROC-AUC | 0.9960 |
| Average precision | 0.9865 |
| Brier score | 0.0096 |

![Holdout confusion matrix](results/figures/confusion.png)

Macro F1 gives both classes equal weight. Average precision summarizes how precision changes as recall increases. The Brier score measures mean squared probability error, where lower is better. A low average still allows confident mistakes.

![ROC and precision-recall curves](results/figures/curves.png)

## 7. Inspect mistakes and influential words

- **False positives** — Six of the seven incorrectly flagged legitimate messages contained no digits.
- **False negatives** — Only three of the eight missed spam messages contained five or more consecutive digits.

[Error summaries](results/errors.csv) omit message bodies. The chart shows signed coefficients for alphabetic words found in at least 20 training messages. The fitted pipeline has 43,776 features. A word's contribution depends on its TF-IDF value, and related word and character features share information. These associations cannot establish intent.

![Common word coefficients by direction](results/figures/importance.png)

## 8. Test and reproduce

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m src.run_notebook
```

Tests use synthetic data and require no download. The notebook runner starts a fresh kernel, retrains, refreshes results and saves the executed notebook on success. Alternatively, open it in VS Code and select the project's virtual environment. Repeated runs use the same split and folds. Timings vary by machine.

## 9. Limitations and future work

The collection reflects historical SMS sources and language patterns. A random split can leave similar campaign templates on both sides. Removing repeats also changes the message mix compared with a real inbox. No fraud-specific labels are available.

Before deploying a filter, evaluate newer messages grouped by campaign or sender, measure errors across languages, and check probability calibration under realistic spam rates. Choose a review policy based on the relative cost of losing legitimate messages and missing spam.

## Dataset citation and acknowledgements

Almeida, T. & Hidalgo, J. (2011). [SMS Spam Collection](https://doi.org/10.24432/C5CC84) [Dataset]. UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Thanks to the corpus authors and original contributors. The [data guide](data/README.md) describes the source collections, transformations and introductory paper.
