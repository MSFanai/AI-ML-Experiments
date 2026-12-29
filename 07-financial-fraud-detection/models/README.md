# Local model bundle

From the experiment directory, run the following after installing [requirements](../requirements.txt).

```powershell
.\.venv\Scripts\python.exe -m src.data
.\.venv\Scripts\python.exe -m src.train
```

Training regenerates `models/review.joblib` locally along with [aggregate results](../results/data.json) and plots. The bundle couples a development-fitted scikit-learn pipeline to the frozen cutoff-window policy. Training writes a temporary file and replaces the bundle atomically. Regenerate the complete run if it is interrupted.

**Trust boundary.** Only load the file generated locally by this code in a trusted directory. Joblib uses pickle and loading an untrusted payload can execute code. Never download or substitute a model. The SHA-256 prefix detects accidental corruption. Anyone able to replace the artifact could also change this checksum.

The file contains a digest, a versioned JSON header and a compressed joblib payload. Use `src.persistence.load_model` to read it. The loader checks the digest, metadata, version compatibility and rule before deserialization, then checks fitted state, class order and feature order. Regenerate on version changes or failed checks.

Inputs are the 29 named predictors only. Scores are uncalibrated. The review rule uses `score >= threshold`. The explicit `no_alert` mode has a null threshold and always returns class 0 and a false review flag. No payment action is taken. Keep artifacts and predictions private.
