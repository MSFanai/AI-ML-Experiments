# Local model

From the experiment folder, run the [setup](../README.md), then train locally.

```powershell
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.predict --single .\examples\single.json
.\.venv\Scripts\python.exe -m src.predict --batch .\examples\grid.csv
```

Training writes `models/grid.joblib` and `models/grid.sha256`. Git ignores both. The bundle holds the fitted pipeline, ordered input fields, class labels, 0.50 threshold and runtime versions. Training reloads it and checks exact probability equality on the training rows before scoring the final test set.

**Load only a model you trained yourself in this trusted folder.** Joblib deserialization can execute code. The local checksum detects accidental changes. It cannot authenticate an external file, especially if someone also replaced the checksum. If the source is uncertain or versions have changed, train again before predicting.

The [measured run](../results/metrics.json) identifies the selected settings. The [input specification](../data/README.md) describes accepted fields and ranges.
