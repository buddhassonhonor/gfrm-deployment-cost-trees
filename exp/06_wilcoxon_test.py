"""
06_wilcoxon_test.py
====================
Re-run Wilcoxon signed-rank tests using the per-seed data from main_results.json.
Produces worktodo-compatible Wilcoxon table for paper/main.tex.
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = ROOT / "exp" / "results"

with open(EXP_DIR / "main_results.json") as f:
    rows = json.load(f)

df = pd.DataFrame(rows)
datasets = ['Synthetic','BreastCancer','Diabetes','Heart','Adult','German','Bank']

# Gather per-seed feature counts for GFRM_b2.0 vs CART
print("=" * 70)
print("Wilcoxon signed-rank test: CART features > GFRM_b2.0 features")
print("(One-sided, Holm–Bonferroni corrected)")
print("=" * 70)

results = []
for ds in datasets:
    cart = df[(df.dataset==ds) & (df.method=='CART')].sort_values('seed')['unique_features'].values
    gfrm = df[(df.dataset==ds) & (df.method=='GFRM_b2.0')].sort_values('seed')['unique_features'].values
    if len(cart) == 0 or len(gfrm) == 0:
        print(f"  {ds}: MISSING DATA")
        continue
    n = min(len(cart), len(gfrm))
    cart, gfrm = cart[:n], gfrm[:n]
    diff = cart - gfrm  # positive = CART has more features
    
    # Wilcoxon signed-rank test (one-sided: alternative = CART > GFRM)
    stat, p_raw = stats.wilcoxon(diff, alternative='greater')
    
    # Rank-biserial correlation
    # r_rb = 1 - 2*W_neg / (n*(n+1)/2)  where W_neg is the sum of negative ranks
    # For one-sided (CART > GFRM), most diffs are positive
    n_nonzero = np.sum(diff != 0)
    if n_nonzero > 0:
        ranks = stats.rankdata(np.abs(diff[diff != 0]))
        w_pos = np.sum(ranks[diff[diff != 0] > 0])
        w_neg = np.sum(ranks[diff[diff != 0] < 0])
        r_rb = (w_pos - w_neg) / (w_pos + w_neg) if (w_pos + w_neg) > 0 else 0.0
    else:
        r_rb = 0.0
    
    mean_red = np.mean(diff)
    results.append({
        'dataset': ds, 'W': stat, 'p_raw': p_raw, 'r_rb': r_rb,
        'mean_red': mean_red, 'n_seeds': n
    })

# Holm-Bonferroni correction
p_vals = [r['p_raw'] for r in results]
n_tests = len(p_vals)
sorted_idx = np.argsort(p_vals)
p_holm = np.zeros(n_tests)
for rank, idx in enumerate(sorted_idx):
    p_holm[idx] = min(1.0, p_vals[idx] * (n_tests - rank))
# Ensure monotonicity
for rank in range(1, n_tests):
    idx = sorted_idx[rank]
    prev_idx = sorted_idx[rank-1]
    p_holm[idx] = max(p_holm[idx], p_holm[prev_idx])

for i, r in enumerate(results):
    r['p_holm'] = p_holm[i]

print(f"\n{'Dataset':15s}  {'W':7s}  {'p_raw':10s}  {'p_Holm':10s}  {'r_rb':6s}  {'Mean Red.':10s}  {'n':4s}")
print("-"*70)
for r in results:
    p_holm_str = f"<0.001" if r['p_holm'] < 0.001 else f"{r['p_holm']:.4f}"
    p_raw_str = f"<0.001" if r['p_raw'] < 0.001 else f"{r['p_raw']:.4f}"
    print(f"  {r['dataset']:13s}  {r['W']:7.1f}  {p_raw_str:10s}  {p_holm_str:10s}  {r['r_rb']:+6.2f}  {r['mean_red']:8.2f}f  {r['n_seeds']:4d}")

print("\n--- LaTeX Table Rows ---")
for r in results:
    p_holm_str = r"$<0.001$" if r['p_holm'] < 0.001 else f"${r['p_holm']:.4f}$"
    p_raw_str = r"$<0.001$" if r['p_raw'] < 0.001 else f"${r['p_raw']:.4f}$"
    r_rb_str = f"${r['r_rb']:+.2f}$"
    print(f"  {r['dataset']:<13s} & {r['W']:7.1f} & {p_raw_str} & {p_holm_str} & {r_rb_str} & {r['mean_red']:.1f} feats \\\\")

# Save to file
out = pd.DataFrame(results)
out.to_csv(EXP_DIR / "wilcoxon_results.csv", index=False)
print(f"\nSaved to {EXP_DIR/'wilcoxon_results.csv'}")
