import pandas as pd
import numpy as np

# Load cost experiment data
df = pd.read_csv("exp/E2_eswa_costs.csv")

# LaTeX dataset order
latex_order = [
    ("Synthetic", "Synthetic"),
    ("BreastCancer", "BreastCancer"),
    ("Diabetes", "Diabetes"),
    ("Heart", "Heart"),
    ("Adult", "Adult"),
    ("German", "German$^*$"),
    ("Bank", "Bank")
]

# Config mapping
config_mapping = [
    ("uniform", "Uniform"),
    ("domain", "Domain"),
    ("random", "Log-normal")
]

for ds, ds_label in latex_order:
    ds_df = df[df.dataset == ds]
    if ds_df.empty:
        print(f"% Missing data for {ds}")
        continue
    
    print(f"% --- {ds} ---")
    is_first = True
    
    for csv_conf, latex_conf in config_mapping:
        # Find rows for this config and method
        r_gfrm = ds_df[(ds_df.cost_mode == csv_conf) & (ds_df.beta == 2.0)]
        r_cart = ds_df[(ds_df.cost_mode == csv_conf) & (ds_df.beta == 0.0)]
        
        if r_gfrm.empty or r_cart.empty:
            continue
            
        # Cost reduction
        cost_gfrm = r_gfrm["prov_cost"].mean()
        cost_cart = r_cart["prov_cost"].mean()
        cost_red = (1 - cost_gfrm / cost_cart) * 100 if cost_cart > 0 else 0.0
        
        # Feature count reduction
        feat_gfrm = r_gfrm["n_global_feats"].mean()
        feat_cart = r_cart["n_global_feats"].mean()
        feat_red = (1 - feat_gfrm / feat_cart) * 100 if feat_cart > 0 else 0.0
        
        # Accuracy difference
        acc_gfrm = r_gfrm["accuracy"].mean()
        acc_cart = r_cart["accuracy"].mean()
        acc_diff = acc_gfrm - acc_cart
        
        prefix_latex = f"\\multirow{{3}}{{*}}{{{ds_label}}}" if is_first else ""
        
        # Format acc_diff with sign
        acc_diff_s = f"{acc_diff:+.3f}"
        if abs(acc_diff) < 1e-9:
            acc_diff_s = "+0.000"
        acc_diff_s = acc_diff_s.replace("-", "$-$")
        
        print(f"  {prefix_latex:<25} & {latex_conf:<10} & {cost_red:>6.1f}\\% & {feat_red:>6.1f}\\% & {acc_diff_s} \\\\")
        is_first = False
    print("  \\midrule")
