# GFRM: Deployment-Cost-Aware Decision Trees via Global Feature Reuse Maximization

Public artifact repository for the paper:

> **Deployment-Cost-Aware Decision Trees via Global Feature Reuse Maximization for Interpretable Expert Systems**
> Zhigao Huang\*, Quanfa Li\*, Musheng Chen, Pinghui Wu†
> (\* co-first authors; † corresponding author)

## Overview

This repository contains the implementation, experiment scripts, and result files that support all tables and figures in the paper.

**GFRM** is a breadth-first greedy decision tree induction strategy that incentivizes reusing already-selected features across the whole tree, directly reducing the global feature provisioning cost without sacrificing single-tree interpretability.

## Repository Structure

```
exp/            Experiment scripts (main results, cost configs, statistics, ablations)
exp/*.csv       Saved result files for all experiments
src/            Core GFRM implementation and harness utilities
figures/        All figures used in the paper
requirements.txt  Python dependencies
```

## Reproducing Results

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the main experiment (Tables 1–3):

```bash
python exp/01_main_full_experiment_v2.py
```

Run cost configuration experiments (Table 4):

```bash
python exp/02_cost_configurations.py
```

Run statistical significance tests (Table 5):

```bash
python exp/06_wilcoxon_test.py
```

Run bootstrap confidence intervals (Table 6):

```bash
python exp/07_bootstrap_ci.py
```

Run runtime overhead benchmark (Table 8):

```bash
python exp/04_runtime_overhead.py
```

## Requirements

Python 3.9+. See `requirements.txt` for package versions.

## License

Code is released under the MIT License for research reproducibility.
