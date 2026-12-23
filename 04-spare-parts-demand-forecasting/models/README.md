# Local forecasting artifacts

Run `python -m src.run_experiment` to rebuild `models/weekly.joblib`. The notebook also rebuilds this file. A run with `--csv` writes `.local/weekly.joblib` instead. Each run replaces the previous artifact for the corresponding source.

The compressed joblib bundle contains the source label, the selected forecasting method and parameters, any fitted estimator, the cleaned history and each part's validation error standard deviation. The history supplies lag, rolling and intermittent-demand state. The deployed estimator uses all available rows after warm-up. Test scores come from earlier fits that stop before the test window.

Use `python -m src.predict --part FILTER-01` after the simulated run. Add `--imported` and choose an ID from your own history for an imported run. To advance the forecast origin, import updated history and rerun the experiment.

Only load artifacts you built locally and trust. Joblib deserialization can execute code. Rebuild with the pinned environment after changes to dependencies or model definitions. Keep artifacts out of version control.
