# Weekly demand data

The public benchmark uses **simulated requests**. No customer records, transactions or supplier observations are included. Run `python -m src.data` for the CSV alone or `python -m src.run_experiment` for the complete benchmark. Both replace `data/simulated.csv`. Reserve that filename for the generator.

## Simulation assumptions

[Generator and validation](../src/data.py) use NumPy's default random generator with seed 42. The 312 Mondays from 2020-01-06 through 2025-12-22 span six 52-week cycles. Each family has two variants, numbered 01 and 02. Each part-week has an independent chance of an order. Conditional on ordering, demand is one unit plus a Poisson count. The table gives the starting mean of the extra count for variant 01. Variant 02 doubles that mean.

| Family | Weekly chance | Extra units | Seasonal amplitude | Annual change | Lead weeks 01 / 02 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FILTER | 100% | 23 | 48% | +5% | 1 / 2 |
| BELT | 94% | 11 | 15% | −6% | 2 / 3 |
| FUSE | 62% | 4 | 30% | +3% | 1 / 2 |
| BEARING | 36% | 7 | 50% | 0% | 3 / 4 |
| SEAL | 18% | 3 | 10% | +8% | 2 / 3 |
| PUMP | 6% | 1 | 20% | 0% | 5 / 6 |

The Poisson mean varies with a 52-week sine wave and a linear trend relative to the starting level. The phase depends on family and variant. An independent 2.5% weekly maintenance event doubles that week's Poisson mean. Supply never limits observed requests. Inventory starts and thresholds are computed from pre-test demand as described in the [replay](../README.md#inventory-replay).

The generated UTF-8 CSV uses LF line endings. Its verified SHA-256 is `0f1b62e09f84cd01795e83b7ccb434cb7f6ac6f4d6d6b2c32124a772878f2e35`.

## Import contract

Place your file at `.local/history.csv` or another private location. Import with `python -m src.run_experiment --csv .local/history.csv`. The following illustrative rows show the format. A training file needs a longer history.

```csv
date,part_id,demand,lead_weeks
2020-01-06,BEARING-01,0,3
2020-01-06,FILTER-01,39,1
2020-01-13,BEARING-01,4,3
2020-01-13,FILTER-01,35,1
```

- Supply UTF-8, one header with exactly these four names in any order, and one row per part per Monday. Use ISO dates (`YYYY-MM-DD`). Supply at least **286 consecutive weeks** for a common set of parts. This allows a 52-week warm-up, at least 52 initial fitting weeks, three 26-week folds and two 52-week holdouts.
- Use stable, case-sensitive part IDs of 1–64 ASCII characters. Start with a letter or digit, followed by letters, digits, underscores, dots or hyphens. Leading zeros are retained. Surrounding field whitespace is trimmed.
- Demand is an integer from 0 through 1,000,000,000 inclusive. Aggregate requests before exporting. Correct for demand hidden by stockouts when possible. Lead time is a constant integer of 1–52 weeks per part.
- Identical rows count once. Conflicting duplicates, malformed records, inconsistent lead times and invalid values stop the run. Blank demand and missing part-weeks fail by default. Only add `--missing-zero` when missing entries mean confirmed zero demand. This fills gaps from the earliest through the latest date across all parts, including gaps at individual series boundaries. Never use this for unknown measurements or periods before a part launches.
- Check `data.duplicates_removed` and `data.zeros_imputed` in `.local/results/metrics.json`. The imported model contains the full cleaned history. Treat it and all imported reports, figures and predictions as private.

A forecast request is a separate, one-column CSV like [parts.csv](../examples/parts.csv). Request each known part at most once.
