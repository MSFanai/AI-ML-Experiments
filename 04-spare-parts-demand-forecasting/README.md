# Spare Parts Demand Forecasting

Forecast next week's demand for each spare part, estimate replenishment targets and replay a year of weekly inventory decisions. This local Python 3.11 experiment uses **simulated demand** for 12 parts, from frequently replaced filters to rarely ordered pumps.

With the same safety buffer, switching from historical averages to Gradient Boosting reduced unfilled demand from **528 to 219 units**. Fill rate rose from **92.58% to 96.92%**, while excess inventory increased from **1,575 to 2,179 unit-weeks**. A planner needs both measures to weigh service against the cost of carrying surplus stock.

[Quick start](#quick-start) · [Notebook](notebooks/experiment.ipynb) · [Data guide](data/README.md) · [Measured results](#measured-results) · [Inventory replay](#inventory-replay) · [Detailed metrics](results/metrics.json)

![Experiment workflow from data to replenishment](results/figures/workflow.png)

## Quick start

Run the following in PowerShell from this experiment directory. Use the existing `.venv` or create one on a fresh checkout with `py -3.11 -m venv .venv`. The verified environment used Python 3.11.2 on Windows. Installing the pinned packages may require internet access. All training, evaluation and forecasting run locally on CPU.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --disable-pip-version-check -r requirements.txt
& $py -m pip check
& $py -m src.run_experiment
& $py -m src.predict --part FILTER-01
& $py -m src.predict --csv examples/parts.csv
```

The experiment recreates the simulated CSV, fits all six families, saves the selected model, and refreshes the report and seven figures. Load only trusted [local models](models/README.md). Use `& $py -m src.data` to generate the CSV alone.

### Forecast one or many parts

The single-part command above forecast **42.1371 units** of FILTER-01 for the week starting **2025-12-29**. The one-week lead time gave estimated lead demand of 42.1371, safety stock of 16, a continuous-review reorder point of 59 and a weekly order-up-to target of 106.

The [batch example](examples/parts.csv) requests four known parts. Both commands print CSV. To save a batch, use a new filename on each run. The command refuses to overwrite an existing file.

```powershell
& $py -m src.predict --csv examples/parts.csv --output .local/forecast.csv
```

### Import weekly demand

Prepare a private CSV with `date,part_id,demand,lead_weeks` following the [data contract](data/README.md#import-contract). Supply at least 286 weekly observations per part. Replace the example part ID with an ID from the file.

```powershell
& $py -m src.run_experiment --csv .local/history.csv
& $py -m src.predict --imported --part FILTER-01
& $py -m src.predict --imported --csv .local/parts.csv
```

Imported runs save the model and reports under `.local/`, separately from the public benchmark. The model stores history. Keep source files, requests and forecasts private. Use `--missing-zero` only if absence definitively means zero orders. Without it, gaps and blank counts stop training. To advance the forecast date, rerun training with updated weekly history.

## Dataset and exploration

Seed 42 produced **3,744 part-weeks** from 2020-01-06 through 2025-12-22. Across 312 weeks, requests totaled 40,827 units. There were **1,779 zero-demand rows (47.52%)**, no duplicate rows and no imputed values. The generator combines order occurrence, variable positive counts, seasonal cycles, growth or decline, and occasional maintenance spikes. Fixed lead times range from one to six weeks.

Both filters had orders every week. PUMP-01 had none in 95.2% of weeks. The difference matters because a small absolute error for a pump can represent many weeks of typical demand.

![Weekly demand for three parts at different volumes](results/figures/history.png)

[Zero-demand frequency by part](results/figures/intermittency.png) · [Simulation parameters](data/README.md#simulation-assumptions)

## Forecasting methodology

Each forecast covers **one week ahead**. Treat the first 52 weeks as history for the seasonal lag. At week *t*, update features with actual requests through *t − 1* only. During a scoring block, fitted tree parameters stay fixed while observed history advances weekly. These scores assume requests become available each week.

| Period | Dates | Weeks | Use |
| --- | --- | ---: | --- |
| Training | 2020-01-06 to 2023-12-25 | 208 | Warm-up, expanding folds and tuning |
| Validation | 2024-01-01 to 2024-12-23 | 52 | Choose method and estimate error spread |
| Test | 2024-12-30 to 2025-12-22 | 52 | Evaluate all fixed configurations and replay stock |

1. **Validate and order.** Preserve identifier strings, remove identical duplicates, reject conflicting keys and verify a complete Monday calendar per part.
2. **Build features.** Within each part, use lags of 1, 2, 4 and 52 weeks. Shift demand before calculating the expanding mean, 4-, 13- and 52-week means, 13-week sample deviation and 52-week order frequency. Add sine and cosine for the 52-week cycle and one-hot part IDs.
3. **Tune within training.** Start with 130 weeks of history, then 156 and 182. For each origin, score the next 26 weeks. Minimize the arithmetic mean of the three fold RMSEs per family.
4. **Select on validation.** Fit each tuned method using training history. Choose the smallest validation RMSE to give large misses more weight. Exact ties follow the configuration order below.
5. **Test and refit.** Use training plus validation to forecast the held-out year. After scoring, refit the selected method on all available history for next-week use. The reported test predictions come from the pre-test fits.

| Method | Forecast or search space |
| --- | --- |
| Historical average | Expanding per-part mean including zero weeks |
| Naive | Last week's demand |
| Seasonal naive | Demand 52 weeks earlier |
| SBA | Croston's smoothed positive size divided by smoothed interarrival time, multiplied by 1 − α/2. Search α = 0.05, 0.10, 0.20. Start at zero until the first order |
| Random Forest | 80 pooled regression trees, 80% feature sampling, minimum leaf sizes 3 or 12 |
| Gradient Boosting | 100 successive regression trees, learning rate 0.06, maximum depths 2 or 3 |

Both tree models share information across parts, use seed 42 and clip negative predictions to zero. SBA updates only when an order arrives. The winning settings within the three tuned families were α = 0.20, minimum leaf size 12 and depth 2.

## Measured results

The test set contains **624 part-weeks** and **7,119 requested units**. CV is the average training-fold RMSE. All columns after validation describe the test window.

| Method | CV RMSE | Validation RMSE | MAE | RMSE | WAPE | Bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical average | 8.455 | 9.383 | 5.212 | 9.814 | 45.684% | −0.555 |
| Naive | 8.400 | 8.757 | 5.026 | 10.145 | 44.051% | +0.032 |
| Seasonal naive | 8.088 | 9.204 | 4.758 | 9.472 | 41.705% | −0.418 |
| SBA | 7.389 | 7.581 | 4.598 | 8.123 | 40.304% | −1.075 |
| Random Forest | 6.591 | 6.682 | **3.977** | 7.216 | **34.860%** | −0.289 |
| **Gradient Boosting** | 6.712 | **6.658** | 4.104 | **7.097** | 35.975% | −0.184 |

For forecast error *e = forecast − demand*, MAE is mean absolute error, RMSE is the square root of mean squared error, and bias is mean *e*. All three are in units per part-week. Negative bias means underforecasting. WAPE divides total absolute error by total demand and multiplies by 100. All metrics retain zero-demand weeks. WAPE is undefined (`null`) for a zero total, as occurred for PUMP-02 on test.

**Gradient Boosting** won by a narrow validation margin. Random Forest had the lowest test MAE and WAPE. The selected model captured the broad seasonal pattern for FILTER-02 but missed some large spikes. Its WAPE for PUMP-01 reached 671.71% because only six units were requested in the test year. Aggregate scores can hide poor service for individual parts.

![Model comparison on the held-out year](results/figures/comparison.png)

[Actual versus forecast](results/figures/forecast.png) · [Signed errors](results/figures/errors.png) · [Fold scores, per-part errors and inventory totals](results/metrics.json)

## Inventory replay

Let *f* be the weekly forecast, *L* the lead time, and *σ* the part's sample standard deviation of selected-model validation errors. Freeze *σ* before test. Both buffered policies use the same *σ* and *z = 1.645*, an approximate one-sided 95% normal quantile. The unbuffered policy sets *z = 0*. Assume a constant rate through replenishment and independent weekly errors.

| Planning quantity | Calculation |
| --- | --- |
| Expected lead-time demand | f × L |
| Safety stock | ceil(z × σ × √L) |
| Continuous-review reorder point | ceil(f × L + safety stock) |
| Weekly review target | ceil(f × (L + 1) + z × σ × √(L + 1)) |

Weekly review protects an extra week. The replay uses the weekly target. The reorder point is a separate reference for continuous review. Each part starts with the ceiling of its pre-test weekly mean times lead time and no open orders.

1. Receive deliveries due at the start of the week.
2. Order `max(0, weekly target − on-hand stock − outstanding orders)`. Delivery takes exactly *L* weeks.
3. Serve demand from stock and record unmet requests as lost sales. Future forecasts still observe all requests.

| Policy | Lost units | Part-weeks with shortage | Fill rate | Mean closing units | Excess unit-weeks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical average | 1,493 | 121 | 79.03% | 81.87 | 93 |
| Average + buffer | 528 | 48 | 92.58% | 207.10 | 1,575 |
| Gradient Boosting + buffer | 219 | 28 | 96.92% | 204.38 | 2,179 |

Fill rate is the share of requested units served immediately, undefined when no units are requested. Mean closing units sums stock across parts before averaging weeks. Excess counts each part's closing units above the ceiling of four weeks of its pre-test mean demand, summed over time. This illustrative threshold is common to all policies. Lower average stock can coexist with more excess when stock concentrates in particular parts or weeks.

![Unfilled units and inventory above the coverage threshold](results/figures/inventory.png)

## Testing and notebook

```powershell
& $py -m pytest -q -W error
& $py -m src.run_notebook
& $py -m pip check
```

The verified run passed 54 tests, executed all eight notebook code cells and found no broken dependencies. Tests cover reproducibility, CSV failures, duplicate handling, missing counts, causal features, chronological splits, forecast selection, zero-demand cases, inventory conservation, model reload and both request modes. The [walkthrough](notebooks/experiment.ipynb) rebuilds the simulated experiment in a fresh kernel. Execution leaves notebook outputs and kernel paths out of version control.

## Project map

| Location | Responsibility |
| --- | --- |
| `src/config.py`, `src/data.py`, `data/` | Settings, simulation, validation and schema |
| `src/features.py`, `src/train.py`, `src/evaluate.py` | Forecast origins, estimators, search and errors |
| `src/inventory.py`, `src/visualization.py` | Policy replay and charts |
| `src/run_experiment.py`, `src/predict.py` | Training and forecasting entry points |
| `models/`, `examples/`, `results/` | Rebuild guide, batch request and simulated benchmark |
| `notebooks/`, `src/run_notebook.py`, `tests/` | Executable walkthrough and verification |

## Limitations and next steps

- The simulated patterns and one held-out year cannot establish performance on operational data. Validate on independent periods, including supplier disruptions and changes to maintenance schedules.
- A single pooled model and a volume-sensitive objective can neglect rarely ordered parts. Compare separate occurrence and order-size models, then assess service by part criticality.
- A flat lead-time rate and normal safety margin can misrepresent intermittent, correlated or seasonal demand. Test multi-week predictive distributions and variable delivery times. The nominal buffer level does not guarantee a particular unit fill rate.
- The replay assumes unlimited supply, no backorders, fixed starting stock and no lot sizes or costs. Measure holding, obsolescence and shortage costs before choosing a policy. Compare coverage thresholds and service targets on validation data.
