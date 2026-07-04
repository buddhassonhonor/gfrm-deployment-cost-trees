import pandas as pd

df = pd.read_csv("exp/E8_eswa_deployment_case.csv")

for _, r in df.iterrows():
    ds = r["dataset"]
    # CART
    cart_acc = r["cart_accuracy"]
    cart_cost = r["cart_prov_cost"]
    cart_feats = r["cart_features"].replace("; ", "; ").replace("_", "\\_")
    
    # GFRM
    gfrm_acc = r["gfrm_accuracy"]
    gfrm_cost = r["gfrm_prov_cost"]
    gfrm_feats = r["gfrm_features"].replace("; ", "; ").replace("_", "\\_")
    
    # Cost saving
    saving = r["cost_saved"] / cart_cost * 100
    
    # Formatting
    acc_cart_s = f"{cart_acc:.3f}"
    acc_gfrm_s = f"{gfrm_acc:.3f}"
    
    # Bold the higher accuracy
    if cart_acc > gfrm_acc:
        acc_cart_s = f"\\textbf{{{acc_cart_s}}}"
    else:
        acc_gfrm_s = f"\\textbf{{{acc_gfrm_s}}}"
        
    print(f"% --- {ds} ---")
    print(f"\\multirow{{2}}{{*}}{{{ds}}}")
    print(f"& CART")
    print(f"& {acc_cart_s}")
    print(f"& {cart_cost:.1f}")
    print(f"& --")
    print(f"& {cart_feats} \\\\")
    print()
    print(f"& GFRM ($\\beta=2.0$)")
    print(f"& {acc_gfrm_s}")
    print(f"& \\textbf{{{gfrm_cost:.1f}}}")
    print(f"& \\textbf{{{saving:.1f}\\%}}")
    print(f"& {gfrm_feats} \\\\")
    print("\\midrule")
