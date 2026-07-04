import pandas as pd
import numpy as np

# Load main results
df = pd.read_csv("exp/E1_eswa_main.csv")

# Define target datasets in LaTeX order
latex_order = [
    ("Synthetic", "Synthetic\\\\($n$=1000,~$d$=20)"),
    ("BreastCancer", "BreastCancer\\\\($n$=569,~$d$=30)"),
    ("Diabetes", "Diabetes\\\\($n$=768,~$d$=8)"),
    ("Heart", "Heart\\\\($n$=303,~$d$=13)"),
    ("Adult", "Adult\\\\($n$=3000,~$d$=108)"),
    ("German", "German$^*$\\\\($n$=600,~$d$=61)"),
    ("Bank", "Bank\\\\($n$=2000,~$d$=51)")
]

# We need to map method names in CSV to LaTeX names
method_mapping = [
    ("CART", "CART"),
    ("BFS-GFRM_b0.0", "BFS-CART ($\\\\beta=0.0$)"),
    ("BFS-GFRM_b0.5", "GFRM $\\\\beta=0.5$"),
    ("BFS-GFRM_b1.0", "GFRM $\\\\beta=1.0$"),
    ("BFS-GFRM_b2.0", "\\\\textbf{GFRM $\\\\beta=2.0$}"),
    ("DFS-GFRM_b2", "DFS-GFRM $\\\\beta=2.0$"),
    ("PathLocal_tuned", "PathLocal(tuned)"),
    ("SelectKBest+CART", "Oracle-$k$ SKB+CART"),
    ("CCP-CART", "CCP-CART"),
    ("CostGain", "CostGain")
]

for ds, ds_label in latex_order:
    ds_df = df[df.dataset == ds]
    if ds_df.empty:
        print(f"% Missing data for {ds}")
        continue
    
    # Calculate cart baseline features mean
    cart_feats = ds_df[ds_df.method == "CART"]["n_global_feats"].mean()
    
    # Compute averages per method
    method_data = {}
    for csv_method, latex_name in method_mapping:
        if csv_method == "PathLocal_tuned":
            # Combine all PathLocal_a* records
            r = ds_df[ds_df.method.str.startswith("PathLocal_")]
        elif csv_method == "CostGain":
            # Identical to BFS-GFRM_b0.0 under uniform costs
            r = ds_df[ds_df.method == "BFS-GFRM_b0.0"]
        else:
            r = ds_df[ds_df.method == csv_method]
            
        if r.empty:
            continue
            
        acc = r.accuracy.mean()
        ba = r.balanced_acc.mean()
        f1 = r.f1.mean()
        feats = r.n_global_feats.mean()
        red = (1 - feats / cart_feats) * 100 if cart_feats > 0 else 0.0
        
        method_data[latex_name] = {
            "acc": acc,
            "ba": ba,
            "f1": f1,
            "feats": feats,
            "red": red
        }
    
    # Find best values per column to bold them
    # best for acc, ba, f1 is max. best for feats is min. best for red is max.
    best_acc = max(m["acc"] for m in method_data.values())
    best_ba = max(m["ba"] for m in method_data.values())
    best_f1 = max(m["f1"] for m in method_data.values())
    best_feats = min(m["feats"] for m in method_data.values())
    best_red = max(m["red"] for m in method_data.values())
    
    print(f"% --- {ds} ---")
    is_first = True
    for csv_method, latex_name in method_mapping:
        if latex_name not in method_data:
            continue
        data = method_data[latex_name]
        
        # Helper to format and bold if best
        def fmt(val, best, is_min=False):
            if is_min:
                cond = abs(val - best) < 1e-9
            else:
                cond = abs(val - best) < 1e-9
            s = f"{val:.3f}"
            return f"\\textbf{{{s}}}" if cond else s
            
        def fmt_feat(val, best):
            cond = abs(val - best) < 1e-9
            s = f"{val:.1f}"
            return f"\\textbf{{{s}}}" if cond else s
            
        def fmt_red(val, best, latex_name):
            if "CART" in latex_name and "SKB" not in latex_name and "BFS-CART" not in latex_name:
                return "---"
            cond = abs(val - best) < 1e-9
            # Formats reduction as percentage
            s = f"{val:.1f}\\%"
            if val < 0:
                s = f"{val:.1f}\\%"
            return f"\\textbf{{{s}}}" if cond else s
            
        acc_s = fmt(data["acc"], best_acc)
        ba_s = fmt(data["ba"], best_ba)
        f1_s = fmt(data["f1"], best_f1)
        feats_s = fmt_feat(data["feats"], best_feats)
        red_s = fmt_red(data["red"], best_red, latex_name)
        
        prefix = f"\\multirow{{10}}{{*}}{{\\shortstack{{{ds_label}}}}}" if is_first else ""
        print(f"  {prefix:<45} & {latex_name:<30} & {acc_s} & {ba_s} & {f1_s} & {feats_s} & {red_s} \\\\")
        is_first = False
    print("  \\midrule")
