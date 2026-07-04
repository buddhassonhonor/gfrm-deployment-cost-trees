"""
07_bootstrap_ci.py
==================
Computes paired bootstrap 95% CI for GFRM_b2.0 vs CART accuracy difference,
using the per-seed data from main_results.json.
"""
import json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = ROOT / "exp" / "results"

with open(EXP_DIR / "main_results.json") as f:
    rows = json.load(f)

import pandas as pd
df = pd.DataFrame(rows)

datasets = ['Synthetic','BreastCancer','Diabetes','Heart','Adult','German','Bank']
NON_INF_MARGIN = 0.01
N_BOOT = 10000
rng = np.random.default_rng(42)

print("=" * 80)
print("Paired bootstrap 95% CI for Delta = Acc_GFRM_b2.0 - Acc_CART")
print(f"(n=30 seeds, {N_BOOT} bootstrap resamples, non-inferiority margin delta={NON_INF_MARGIN})")
print("=" * 80)

rows_out = []
for ds in datasets:
    cart = df[(df.dataset==ds) & (df.method=='CART')].sort_values('seed')['accuracy'].values
    gfrm = df[(df.dataset==ds) & (df.method=='GFRM_b2.0')].sort_values('seed')['accuracy'].values
    if len(cart) == 0 or len(gfrm) == 0:
        print(f"  {ds}: MISSING DATA")
        continue
    n = min(len(cart), len(gfrm))
    cart, gfrm = cart[:n], gfrm[:n]
    diffs = gfrm - cart
    delta_mean = np.mean(diffs)
    
    # Paired bootstrap
    boot_deltas = np.zeros(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, n, size=n)
        boot_deltas[i] = np.mean(diffs[idx])
    ci_low = np.percentile(boot_deltas, 2.5)
    ci_high = np.percentile(boot_deltas, 97.5)
    non_inf = (ci_low >= -NON_INF_MARGIN)
    
    rows_out.append({
        'dataset': ds, 'cart': np.mean(cart), 'gfrm': np.mean(gfrm),
        'delta': delta_mean, 'ci_low': ci_low, 'ci_high': ci_high,
        'non_inf': non_inf
    })
    symbol = r'\checkmark' if non_inf else r'\texttimes'
    print(f"  {ds:13s}: CART={np.mean(cart):.3f}, GFRM={np.mean(gfrm):.3f}, "
          f"Delta={delta_mean:+.3f}, 95% CI=[{ci_low:+.3f}, {ci_high:+.3f}], "
          f"Non-Inf: {'YES' if non_inf else 'NO'}")

print("\n--- LaTeX Table Rows ---")
for r in rows_out:
    symbol = r'\checkmark' if r['non_inf'] else r'\texttimes'
    print(f"  {r['dataset']:<13s} & {r['cart']:.3f} & {r['gfrm']:.3f} & "
          f"${r['delta']:+.3f}$ & $[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]$ & "
          f"{symbol} \\\\")

out = pd.DataFrame(rows_out)
out.to_csv(EXP_DIR / "bootstrap_ci.csv", index=False)
print(f"\nSaved to {EXP_DIR/'bootstrap_ci.csv'}")
