# Local model bundle

After [installing dependencies](../README.md) and [validating the source](../data/README.md), run these commands in the experiment directory.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m src.train
& $python -m src.predict --json examples/single.json
& $python -m src.predict --csv examples/flows.csv --output results/predictions.csv
```

Training runs offline and regenerates `models/flow-v1.joblib`, the aggregate report and eight charts. The bundle contains the fitted preprocessing and estimator, ordered feature names, categorical fields, class order [0, 1], threshold, training index digest, source, seed, model settings and runtime versions. The scorer checks the format and environment. Regenerate the bundle if incompatible. Joblib can execute code during loading. Use only the local bundle you generated in this project.

The [JSON object](../examples/single.json) and [CSV batch](../examples/flows.csv) are hand-constructed examples. Follow the exact [field order](../src/schema.py). Supply all 83 fields once, with no label or identifier. Use finite numeric values, integer ports from 0 through 65535, and nonempty text for `proto` and `service`. Unseen categories are accepted. JSON numbers must be unquoted.

The output gives a one-based input record number, uncalibrated intrusion score, inclusive cutoff and binary decision (0 benign, 1 intrusion). CSV order is preserved. Without `--output`, results go to standard output. For file output choose a new path each time. Existing files are protected against overwrite. Keep private batches and predictions in ignored directories.
