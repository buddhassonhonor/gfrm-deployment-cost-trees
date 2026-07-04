"""
04_runtime_overhead.py
=======================
Compare CART vs GFRM training and prediction time overhead.

For each dataset, run 20 repeats of fit and predict,
report mean ± std and overhead %.

Outputs:
  exp/results/runtime_comparison.json
  exp/results/runtime_summary.csv
"""

import sys
import time
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = ROOT / "exp" / "results"
EXP_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src" / "harnesses"))
from gfrm_harness import GFRMTreeClassifier

sys.path.insert(0, str(ROOT / "exp"))
from data_loader import (
    load_breast_cancer_data,
    load_diabetes_pima,
    load_heart_statlog,
    load_adult_data,
    load_german_data,
    load_bank_data,
    generate_synthetic
)

if __name__ == "__main__":
    N_REPEATS = 20
    MAX_DEPTH = 4
    SEED = 42

    datasets = {
        "Synthetic":    generate_synthetic(SEED, 1000)[:2],
        "BreastCancer": load_breast_cancer_data()[:2],
        "Diabetes":     load_diabetes_pima(SEED)[:2],
        "Heart":        load_heart_statlog(SEED)[:2],
        "Adult":        load_adult_data(3000, SEED)[:2],
        "German":       load_german_data(1000, SEED)[:2],
        "Bank":         load_bank_data(2000, SEED)[:2],
    }

    all_rows = []
    for ds_name, (X, y) in datasets.items():
        y = np.array(y, dtype=int)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=SEED)

        print(f"\n{ds_name} (n_train={len(X_train)}, d={X.shape[1]})")

        for method_name, model_fn in [
            ("CART", lambda: DecisionTreeClassifier(max_depth=MAX_DEPTH, random_state=SEED)),
            ("GFRM_b2.0", lambda: GFRMTreeClassifier(max_depth=MAX_DEPTH, bonus=2.0)),
        ]:
            fit_times = []
            pred_times = []
            for _ in range(N_REPEATS):
                m = model_fn()
                t0 = time.perf_counter()
                m.fit(X_train, y_train)
                fit_times.append((time.perf_counter() - t0) * 1000)  # ms
                t0 = time.perf_counter()
                m.predict(X_test)
                pred_times.append((time.perf_counter() - t0) * 1000)  # ms

            row = {
                "dataset": ds_name,
                "method": method_name,
                "n_train": len(X_train),
                "n_features": X.shape[1],
                "fit_ms_mean": float(np.mean(fit_times)),
                "fit_ms_std": float(np.std(fit_times)),
                "pred_ms_mean": float(np.mean(pred_times)),
                "pred_ms_std": float(np.std(pred_times)),
            }
            all_rows.append(row)
            print(f"  {method_name:15s}: fit={row['fit_ms_mean']:.2f}±{row['fit_ms_std']:.2f} ms, "
                  f"pred={row['pred_ms_mean']:.2f}±{row['pred_ms_std']:.2f} ms")

    # Compute overhead percentages
    results = []
    ds_names = list({r["dataset"] for r in all_rows})
    for ds in ds_names:
        cart_row = next(r for r in all_rows if r["dataset"]==ds and r["method"]=="CART")
        gfrm_row = next(r for r in all_rows if r["dataset"]==ds and r["method"]=="GFRM_b2.0")
        fit_overhead = 100.0 * (gfrm_row["fit_ms_mean"] - cart_row["fit_ms_mean"]) / max(cart_row["fit_ms_mean"], 1e-6)
        pred_overhead = 100.0 * (gfrm_row["pred_ms_mean"] - cart_row["pred_ms_mean"]) / max(cart_row["pred_ms_mean"], 1e-6)
        results.append({
            "dataset": ds,
            "cart_fit_ms": cart_row["fit_ms_mean"],
            "gfrm_fit_ms": gfrm_row["fit_ms_mean"],
            "fit_overhead_pct": fit_overhead,
            "cart_pred_ms": cart_row["pred_ms_mean"],
            "gfrm_pred_ms": gfrm_row["pred_ms_mean"],
            "pred_overhead_pct": pred_overhead,
            "n_train": cart_row["n_train"],
            "n_features": cart_row["n_features"],
        })

    # Save
    with open(EXP_DIR / "runtime_comparison.json", "w") as f:
        json.dump({"raw": all_rows, "overhead": results}, f, indent=2)
    pd.DataFrame(results).to_csv(EXP_DIR / "runtime_summary.csv", index=False)

    # Print table
    print("\n--- Runtime Overhead Table ---")
    print(f"{'Dataset':15s} | {'CART fit':10s} | {'GFRM fit':10s} | {'Fit OH%':8s} | {'Pred OH%':8s}")
    print("-" * 65)
    for r in results:
        print(f"{r['dataset']:15s} | {r['cart_fit_ms']:8.2f}ms | {r['gfrm_fit_ms']:8.2f}ms | "
              f"{r['fit_overhead_pct']:+7.1f}% | {r['pred_overhead_pct']:+7.1f}%")

    print(f"\nResults saved to {EXP_DIR}")
