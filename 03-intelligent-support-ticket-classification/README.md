# Intelligent Support Ticket Classification

Classify an English support request into **11 categories** and **27 intents** using only the customer’s message. Two calibrated classifiers recommend a generic support queue or flag the ticket for manual review. Everything runs locally on CPU with Python 3.11.

[Quick start](#quick-start) · [Results](#measured-results) · [Notebook](notebooks/experiment.ipynb) · [Data provenance](data/README.md) · [Model files](models/README.md)

![Experiment workflow](results/figures/workflow.png)

## Quick start

Run these PowerShell commands from this directory. Use the existing virtual environment, or create one with `py -3.11 -m venv .venv` on a fresh checkout. The verified environment used Python 3.11.2 on Windows. Installation and the initial public CSV download need internet access.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m pip check
& $py -m src.download_data
& $py -m src.data
& $py -m src.train
& $py -m src.evaluate
& $py -m src.visualization
```

Training replaces the local model pair. Evaluation and visualization refresh the corresponding reports. Only load trusted, locally trained joblib files. Rebuild after changing dependencies.

### Predict a single ticket

```powershell
& $py -m src.predict --message "Please cancel my order before the warehouse packs it."
```

The measured result was `ORDER` (0.988585) and `cancel_order` (0.985284), routed to **Order support**. These are separate calibrated estimates. No support system receives any requests.

### Predict a CSV batch

```powershell
& $py -m src.predict --csv examples/tickets.csv --output predictions-demo.csv
```

Supply UTF-8 CSV with a unique `message` header and at least one record. Use a new output filename each time. The output contains one-based record numbers, labels, both confidences, a review flag, reason and route. Input fields stay out of the output. Invalid records stop the batch before writing. Messages must contain letters after normalization and fit within 2,000 characters. Keep private inputs and outputs in ignored local storage.

## Data and exploration

[Bitext’s hybrid synthetic English support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) is available under [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/). The [source record](data/README.md) includes the pinned revision, filename and SHA-256.

- **26,872 rows, five columns**. Only `instruction` is vectorized. The generation flags, assistant responses and labels never enter the feature matrix.
- No missing values, duplicate full rows or inconsistent mappings. There were 2,237 repeated messages and 3,090 repeats after normalization, counting occurrences beyond the first.
- Each intent belongs to one category. Intent counts range from 950 to 1,000. Categories range from 950 for CANCEL to 5,986 for ACCOUNT. For example, `cancel_order` belongs to ORDER and `check_cancellation_fee` belongs to CANCEL.
- Raw lengths range from 6 to 92 characters with a median of 48. The frequent training phrases “i need” and “can i” illustrate recurring request patterns.

[Quality checks](results/figures/quality.png) · [Categories](results/figures/categories.png) · [Intents by category](results/figures/intents.png) · [Lengths](results/figures/lengths.png) · [Vocabulary](results/figures/vocabulary.png) · [Data summary](results/data.json)

## Methodology

1. **Validate and normalize.** Reject malformed or blank records. Normalize Unicode, case, apostrophes and whitespace. Remove numbers and synthetic slot names to reduce reliance on identifiers. Keep negation and punctuation. Retain one row per normalized input.
2. **Split before learning.** Group by the remaining letters and digits, ignoring punctuation and spacing. Use seeded group ordering (42) and stratify on intent. All 23,351 groups stay intact across partitions and validation folds.
3. **Compare on training folds.** Learn TF-IDF separately in each fit portion, ignoring terms seen in fewer than two messages. Compare words and adjacent word pairs with within-word character sequences of length 3–5. Sublinear term frequency reduces repetition effects.
4. **Select by three-fold mean macro F1.** Each class has equal weight. Exact ties favor lower variation, faster batch prediction and smaller serialized size, in that order. The majority dummy supplies a reference. Multinomial Naive Bayes models class-specific term usage, Complement Naive Bayes uses the other classes, logistic regression learns linear class scores, and a linear SVM separates classes by margin. The bounded search uses NB smoothing 0.1, logistic C=4 and SVM C in {1, 4}.
5. **Calibrate and route.** Refit each winner on the training partition. Fit sigmoid calibrators on separate data. Require category and intent agreement and both probabilities at or above the threshold. Choose the lowest cutoff from 0.60 to 1.00 in 0.01 steps reaching 99.5% joint accuracy among accepted review-validation tickets. Send everything to review if no cutoff qualifies.
6. **Evaluate once decisions are fixed.** Reload both pipelines and score every held-out ticket, including those flagged for review. Repeated runs check reproducibility.

| Partition | Messages | Purpose |
| --- | ---: | --- |
| Training | 14,268 | Grouped cross-validation and refitting |
| Calibration | 2,378 | Scale decision scores to probabilities |
| Review validation | 2,379 | Choose the routing threshold |
| Final test | 4,757 | Independent evaluation |
| Total | 23,782 | After deduplication |

## Measured results

Both tasks selected **character TF-IDF with a linear SVM at C=4**. The validation scores below describe uncalibrated candidates. The test scores describe the persisted calibrated pipelines.

| Task | Training macro F1¹ | Validation macro F1 ± SD | Test macro F1 | Dummy test macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Category | 99.9928% | 99.9213% ± 0.0176 pp | 99.9785% | 3.2154% |
| Intent | 99.9859% | 99.8019% ± 0.0960 pp | 99.8759% | 0.2989% |

¹ Mean on the fit portions of the three folds. SD is the population standard deviation across validation folds in percentage points.

![Cross-validation comparison](results/figures/comparison.png)

| Held-out metric | Category | Intent |
| --- | ---: | ---: |
| Accuracy | 99.9790% | 99.8739% |
| Balanced accuracy | 99.9849% | 99.8763% |
| Macro precision | 99.9722% | 99.8768% |
| Macro recall | 99.9849% | 99.8763% |
| Macro F1 | 99.9785% | 99.8759% |
| Weighted F1 | 99.9790% | 99.8738% |
| Errors | 1 | 6 |

At the selected **0.60 threshold**, 2,372 of 2,379 review-validation tickets were accepted with both labels correct. On the final test, 4,747 of 4,757 were accepted (99.79% coverage). Ten went to manual review, including two disagreements. Four accepted predictions had at least one wrong label, giving **99.92% joint accuracy among accepted tickets**.

Training through threshold selection took **23.07 s**, including 0.83 s and 1.26 s for category and intent refitting with calibration. Combined batch inference took **0.297 s** for the test set (0.0624 ms per message, excluding model loading). The compressed pair occupied **973,089 bytes**. Timing and serialized size can vary across runs.

[Fold results and configuration](results/validation.json) · [Test metrics and per-class support](results/test.json) · [Fold variation](results/figures/cross_validation.png) · [Category confusion](results/figures/category_confusion.png) · [Intent confusion](results/figures/intent_confusion.png) · [Category weights](results/figures/category_features.png) · [Intent weights](results/figures/intent_features.png)

## Error analysis and limits

The category classifier assigned one ORDER ticket to DELIVERY. Three of 168 order-change requests were classified as new orders, giving `change_order` the weakest intent recall (98.21%). The other three intent mistakes confused complaints with customer-service contact, refund requests with tracking, and registration problems with account creation. These distinctions depend on the requested action even when the topic is clear.

The training-to-validation gaps are small, but synthetic phrasing makes this benchmark unusually easy. **2,110 of 4,757 test messages** had a nearest training cosine similarity of at least 0.90 in training-fitted character TF-IDF space. All observed errors occurred in the lower-similarity group. Grouping prevents direct equivalents crossing splits, while paraphrases and common templates remain.

These scores cannot establish effectiveness on real conversations. Unfamiliar topics can still receive confident predictions. Next steps include holding out entire template families, collecting privacy-reviewed human labels, testing multi-intent requests and revalidating calibration and review costs on new traffic.

## Tests and notebook

```powershell
& $py -m pytest -q
& $py -m src.run_notebook
```

Tests use small controlled fixtures without downloads. The notebook runner starts a fresh kernel in the active environment and keeps outputs in memory. The [walkthrough](notebooks/experiment.ipynb) reuses local models by default, verifies test results and regenerates figures. Set `REBUILD = True` in the training cell to repeat selection interactively.

## Project map

| Location | Contents |
| --- | --- |
| `data/` and `models/` | Provenance and rebuild guides, ignored local data and artifacts |
| `src/` | Acquisition, validation, preprocessing, training, calibration, evaluation, prediction and figures |
| `examples/tickets.csv` | Six independently written demonstration messages |
| `notebooks/` | Executable experiment walkthrough |
| `results/` | Aggregate JSON reports and 12 PNG figures |
| `tests/` | Offline pytest suite |
| `requirements.txt` | Pinned environment dependencies |
