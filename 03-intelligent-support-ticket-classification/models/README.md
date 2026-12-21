# Local inference artifacts

After acquiring the CSV, run `python -m src.train` from the project root to rebuild both classifiers on CPU. Run `python -m src.evaluate` to measure their performance.

- `pipelines.joblib` contains both fitted TF-IDF pipelines with their sigmoid calibrators.
- `manifest.json` records feature settings, label order and mapping, review policy, validation scores, package versions, dataset revision, file size and SHA-256.
- [Validation](../results/validation.json) and [test](../results/test.json) summaries identify the same binary by digest. The comparison table estimates uncompressed fold sizes. The manifest reports the actual compressed file size.

Both local files are ignored by Git. **Only load artifacts you generated in a trusted local directory.** Joblib deserialization can execute code. The loader checks integrity, provenance and environment versions before deserialization. Someone who can replace both files can also replace the checksum. Rebuild from source if the origin is uncertain or your environment changes.

Training checks exact equality of all predicted probabilities on the review validation partition before and after loading. Retraining replaces the local binary and manifest. Regenerate evaluation and figures after retraining.
