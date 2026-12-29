# Source data

The **Credit Card Fraud Detection** dataset comes from the collaboration between Worldline and the Machine Learning Group at Université libre de Bruxelles (ULB). This experiment uses the [public CSV](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv) linked in the [TensorFlow imbalanced classification tutorial](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data). No TensorFlow installation, account or API key is needed.

From the experiment directory, run `.\.venv\Scripts\python.exe -m src.data`. The downloader uses certificate verification, a 45-second socket timeout, a 180 MiB limit and at most three attempts for transient failures. It checks a temporary file before publishing it as `data/raw/creditcard.csv`. A verified cache works offline. Training checks the file again.

## Manual recovery

1. Download the linked CSV directly. Keep the original bytes, including line endings. Avoid opening and saving it in a spreadsheet.
2. Create `data/raw/` if needed. If the destination exists, inspect and preserve it separately before placing the verified file there. The downloader refuses to replace an existing file.
3. Check the file in PowerShell.

```powershell
Get-FileHash -Algorithm SHA256 data/raw/creditcard.csv
.\.venv\Scripts\python.exe -m src.data
```

Expected SHA-256 is `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`.

The 31 headers must be `Time`, `V1` through `V28` in order, `Amount` and `Class`. Each row must contain only finite numbers. Time and amount are nonnegative. Class must equal 0 (284,315 legitimate transactions) or 1 (492 frauds). All 284,807 observations remain in the benchmark. Time measures elapsed seconds and controls ordering. The V fields are anonymous components.

Keep the source, derived datasets and any per-row outputs local. The hand-built examples in [examples](../examples/) are independent of the dataset.
