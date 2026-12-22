# Experiment 0 receipt provenance

The JSON files are derived public copies of the original M5 experiment receipts. Only the five absolute home-directory prefixes in path fields were replaced by the literal placeholder `$HOME/`. This preserves the historical paths as descriptive references while avoiding machine-specific directory prefixes. No scores, numeric values, run IDs, checkpoint digests, or other content were changed. The original files remain preserved separately.

| File | Original SHA-256 | Public-copy SHA-256 |
| --- | --- | --- |
| `pretest_summary.json` | `7b6f692854e9da29ffe47cdd9e77efaf5b5ad005c1739d8b778d19b696b84b4a` | `5d2aa7c4e1aebc1baf2149bb45ce8b8830ce87ef825c16d6008e0bf49c685d0c` |
| `holdout_summary.json` | `6d27926cf71e657bfba24f155f274d6036e4b5a3c26906b18e8cf3a86464dc04` | `3898aedcb030cdf15aeb221b2b97cf7997e6db4369819646c2cb499d9349cc90` |
| `holdout_step_diagnostics.csv` (unchanged) | `c9faedce97f6facfa78743879b1c6aa7e88a893b4167a5b23b4f3c3da5f682c0` | `c9faedce97f6facfa78743879b1c6aa7e88a893b4167a5b23b4f3c3da5f682c0` |

Changed JSON fields:

- `pretest_summary.json`: manifest_path, shard_path, checkpoint.checkpoint_path.
- `holdout_summary.json`: checkpoint.checkpoint_path, pretest_drift_source.pretest_json_path.

These digests identify the specific receipt bytes, not the validity of the experiment. If any other artifact is edited, record its own original and released digests separately.
