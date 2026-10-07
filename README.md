# Global Feature Reuse Maximization (GFRM)

Code and generated result data supporting **Deployment-Cost-Aware Decision Trees
via Global Feature Reuse Maximization for Interpretable Expert Systems**, by
Zhigao Huang and Pinghui Wu.

## Version

Release v2.0.0 contains the revised nine-benchmark evaluation. Earlier experiments
remain in Git history; use this tagged release to reproduce the revised paper.
The exact published files are covered by `MANIFEST-SHA256.json`.

GFRM is a greedy single-tree method with a shared feature-history set across
branches. Its reuse preference trades predictive performance against input
footprint; compression does not guarantee preserved accuracy. Raw input
variables, encoded columns, and variables queried per path are distinct measures.

## Contents

- `src/`: the evaluation implementation and the historical equivalence harness.
- `exp/`: nested validation, condition analyses, statistics, plotting, and timing.
- `exp/validation/`: saved fold metrics, held-out predictions, split manifests,
  summaries, corrected statistics, illustrative trees, correlations and timings.
- `figures/`: six graphics generated from those saved results.
- `requirements-validation.txt`: pinned dependencies for Python 3.10.

The protocol uses nine datasets, twelve configurations and fifteen outer folds
(three repetitions of five-fold validation), yielding 1,620 outer-test evaluations.
Parameter selection and preprocessing use three-fold inner validation. Condition
analyses use five separate prespecified holdouts. See `exp/validation/README.md`
for benchmark sources, filenames, seeds, result interpretation, and exact commands.

## Reproduce saved statistics and figures

```sh
python -m pip install -r requirements-validation.txt
python exp/summarize_validation.py
python exp/plot_validation.py
```

These commands use the archived predictions and results and do not train models
or require original benchmark files. They overwrite derived summaries and figures.
Keep a copy of the release when comparing regenerated outputs.

## Rerun models

Download the original public data from the sources listed in
`exp/validation/README.md`. The default data root is `data/` in the repository;
set `GFRM_DATA_ROOT` to another directory if needed. Then run:

```sh
python exp/run_validation.py --mode all --workers 4
python exp/benchmark_deployment.py
python exp/summarize_validation.py
python exp/plot_validation.py
```

The runner fails if required original files are absent and never substitutes
synthetic data for an unavailable real benchmark. Software timing depends on
hardware and load. Platform paths in split manifests have been made relative;
original dataset hashes, row identities, partitions and numerical results remain
unchanged. The recorded Python executable path was removed from environment
metadata; library versions and hardware information were retained.

## License and data access

The code is released under the MIT License, as declared in the existing repository.
Original third-party benchmark data are obtained from UCI, OpenML or scikit-learn
and remain subject to their source terms; they are not redistributed here.
The archive provides generated result data, predictions and acquisition instructions.

Manuscript sources, manuscript PDFs, review correspondence, local notes, credentials,
and caches are not part of this artifact release.
