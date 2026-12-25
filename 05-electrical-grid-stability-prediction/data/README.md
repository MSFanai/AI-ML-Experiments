# Data source and validation

Vadim Arzamasov (2018). [Electrical Grid Stability Simulated Data](https://doi.org/10.24432/C5PG66). UCI Machine Learning Repository, [dataset 471](https://archive.ics.uci.edu/dataset/471/electrical+grid+stability+simulated+data). Licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

The simulation evaluates local stability in a four-node star with one central producer. Averaging time, coupling strength and damping are fixed. We use the original 10,000 rows in their supplied order. We exclude the augmented 60,000-row variant.

## Obtain the CSV

Run these commands from the experiment folder after [setup](../README.md).

```powershell
.\.venv\Scripts\python.exe -m src.fetch --help
.\.venv\Scripts\python.exe -m src.fetch
```

Training also performs this step automatically. The downloader uses a 30-second network timeout and reads only `Data_for_UCI_named.csv` from the [UCI ZIP](https://archive.ics.uci.edu/static/public/471/electrical+grid+stability+simulated+data.zip). If the network is unavailable, extract that file unchanged to **`data/raw/Data_for_UCI_named.csv`**. The CSV stays local. An explicit path bypasses the download and cache lookup.

```powershell
.\.venv\Scripts\python.exe -m src.fetch --csv .\data\raw\Data_for_UCI_named.csv
```

The measured SHA-256 of the original CSV bytes is `7afc3154fed9cd65258b3403b60381fe6b0d832bf817a1ea4866395d05a84a83`. The [run record](../results/metrics.json) stores the actual input digest. Changing even line endings changes this value.

## Columns and checks

The suffix 1 identifies the producer. Suffixes 2 through 4 identify consumers.

| Fields | Meaning and accepted values |
| --- | --- |
| `tau1` through `tau4` | Reaction times from 0.5 to 10 seconds |
| `p2` through `p4` | Consumer powers from −2 to −0.5 s⁻² |
| `p1` | Positive production equal to `-(p2 + p3 + p4)` |
| `g1` through `g4` | Price response coefficients from 0.05 to 1 s⁻¹ |
| `stab` | Maximum real part of a characteristic root. A positive value reveals instability. |
| `stabf` | Target label, either stable (0) or unstable (1) |

The original file passed all 14-column, row-count, completeness, finite-number, range, power and label checks. There were no duplicate predictor vectors or sign disagreements. The largest absolute power residual was 6.22 × 10⁻¹⁵. The absolute tolerance for bounds and balance is 10⁻⁹.

## Transformations

- Convert numeric fields to floating point and encode `stabf` as above. Keep all rows. Exclude both outcome fields and the redundant `p1` before any feature computation.
- Reserve a stratified 20% test partition. Identical predictor rows would stay together in both partitioning and validation folds. Conflicting labels stop training.
- Standardize the eleven inputs for logistic regression inside each fit. In the boosting comparison, optionally add eight row-level summaries. Compute the mean, population standard deviation, minimum and maximum separately for consumer reaction times and consumer price coefficients. Keep producer inputs separate.
- The [example rows](../examples/grid.csv) illustrate the input format only. They contribute to neither training nor reported metrics.
