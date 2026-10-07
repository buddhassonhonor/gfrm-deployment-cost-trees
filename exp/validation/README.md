# Evaluation data and reproduction instructions

This directory contains the executed evaluation, not sample or simulated results.
Nine datasets, twelve configurations, and 15 outer folds give 1,620 outer-test
evaluations. Controlled analyses give 1,630 evaluations; scaling adds 120 fits.
Serial deployment benchmarking uses 27 dataset/model settings, ten refits and
100 warmed latency measurements per setting. Model fitting and numerical results
are executed by the Python libraries; manuscript tables read these saved results.

## Environment and data

Python 3.10.19 was used on Windows with four dataset workers and one computational
thread per worker. `environment.json` records package versions, grids, and system
resources. The root `requirements-validation.txt` pins the actual packages.
No GPU is used. Timings depend on hardware and concurrent load.

Synthetic, Breast cancer, and Wine are generated/loaded by scikit-learn. Obtain
the remaining original public files, preserving the following relative paths
under the data root (default `data/` relative to the repository root):

| Benchmark | Required path | Public source |
|---|---|---|
| Pima Diabetes | `openml/org/openml/www/datasets/37/dataset_37.pq` | https://www.openml.org/d/37 |
| Heart-Statlog | `openml/org/openml/www/datasets/53/dataset_53.pq` | https://www.openml.org/d/53 |
| Adult | `adult/adult.data`, `adult/adult.test` | https://archive.ics.uci.edu/dataset/2/adult |
| German | `german/german.data` | https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data |
| Bank | `bank/bank-full.csv` | https://archive.ics.uci.edu/dataset/222/bank+marketing |
| Car | `car.data` | https://archive.ics.uci.edu/dataset/19/car+evaluation |

The OpenML parquet files must retain original feature names and the categorical
`class` labels. The runner deliberately fails if real data are unavailable; it
does not substitute generated data. Each `splits_*.json` contains raw-file hashes,
the processed dataset hash, original row identities, class counts, outer and
inner partitions, fitted vocabulary widths, and inner selection scores. Adult
and Bank use the fixed seed-42 stratified subsets of 3,000 and 2,000 observations.

## Run from the repository root

Set `GFRM_DATA_ROOT` to an alternate data directory if needed. In PowerShell:

```powershell
$env:GFRM_DATA_ROOT = 'C:/path/to/benchmark-data'
python -m pip install -r requirements-validation.txt
python exp/run_validation.py --mode all --workers 4
python exp/benchmark_deployment.py
python exp/summarize_validation.py
python exp/plot_validation.py
```

The experiment commands overwrite their own `exp/validation` outputs. Preserve
this executed snapshot before rerunning. 
## Evidence and interpretation

`predictions_*.csv` contains held-out labels and predictions. `nested_*.csv`
contains all fold metrics, footprint counts, timing, and selected parameters.
`verification.json` records partition and independent metric checks (maximum
absolute numerical discrepancy 1.11e-16). No overlap between outer train and
test partitions was found. The three reported prediction metrics are accuracy,
balanced accuracy, and true all-class Macro-F1.

`paired_statistics.csv` uses the dependence-corrected repeated-CV standard error
and nine-dataset Holm adjustment separately for each baseline/treatment family.
`across_dataset_statistics.csv` applies signed-rank tests to dataset means with
Holm adjustment across the six families. Fold standard deviations are descriptive
and must not be relabeled as independent-sample confidence intervals.

`condition_results.csv` covers depth, noise, threshold search, hypothetical costs,
gain safeguards, sibling-order shuffling, and the duration-removed Bank condition.
Its repeated holdout standard deviations are descriptive. `tree_*.json` and
`correlation_*.npz` use the predefined seed-zero training split; illustrative cases
must not be substituted for cross-validation means.

Raw variables, encoded columns, and per-path variables are distinct quantities.
Hypothetical weights and smaller descriptor counts do not demonstrate monetary,
energy, or clinical acquisition savings. Car has no raw-variable saving. Strong
ensembles can predict more accurately. The corrected intervals do not establish
universal one-percentage-point accuracy non-inferiority.
