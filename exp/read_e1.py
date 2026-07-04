import pandas as pd
import numpy as np
from pathlib import Path
EXP = Path(__file__).parent

# E1 summary
df = pd.read_csv(EXP / "E1_eswa_main.csv")
print(f"E1 shape: {df.shape}")
print(f"Datasets: {sorted(df.dataset.unique())}")
print(f"Methods:  {sorted(df.method.unique())}")
print(f"Seeds:    {len(df.seed.unique())}")
print()

key_methods = ["CART", "BFS-GFRM_b2.0", "DFS-GFRM_b2", "PathLocal_a2.0", "SelectKBest+CART", "CCP-CART"]
print(f"{'Dataset':<14} {'Method':<22} {'Acc':>7} {'BA':>7} {'F1':>7} {'AUC':>7} {'Feats':>7} {'Red%':>7}")
print("-"*82)
for ds in sorted(df.dataset.unique()):
    cart_feats = df[(df.dataset==ds) & (df.method=="CART")]["n_global_feats"].mean()
    for m in key_methods:
        r = df[(df.dataset==ds) & (df.method==m)]
        if r.empty: continue
        acc = r.accuracy.mean()
        ba  = r.balanced_acc.mean()
        f1  = r.f1.mean()
        auc = r.auc.mean() if not r.auc.isna().all() else float('nan')
        gf  = r.n_global_feats.mean()
        red = (1 - gf/cart_feats)*100 if cart_feats > 0 else 0
        print(f"{ds:<14} {m:<22} {acc:>7.4f} {ba:>7.4f} {f1:>7.4f} {auc:>7.4f} {gf:>7.1f} {red:>7.1f}%")
    print()

# Check which ESWA CSVs exist
print("\nExisting ESWA output files:")
for f in sorted(EXP.glob("E*eswa*.csv")):
    size = f.stat().st_size
    print(f"  {f.name:45s}  {size:>8} bytes")

print("\nDone.")
