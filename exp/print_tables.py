import pandas as pd

df_main = pd.read_csv('exp/E1_eswa_main.csv')
df_wilc = pd.read_csv('exp/E7_eswa_wilcoxon.csv')
df_boot = pd.read_csv('exp/E7_eswa_bootstrap_ci.csv')

print('=== Wilcoxon Table LaTeX ===')
for _, r in df_wilc.iterrows():
    ds = r['dataset']
    ds_label = ds + '$^*$' if ds == 'German' else ds
    p_raw = r['p_value']
    p_holm = r['p_holm']
    p_raw_s = '<0.001' if p_raw < 0.001 else f'{p_raw:.4f}'
    p_holm_s = '<0.001' if p_holm < 0.001 else f'{p_holm:.4f}'
    print(f'{ds_label:<14} & {r["W"]:.1f} & {p_raw_s} & {p_holm_s} & +1.00 & {r["mean_feat_reduction"]:.1f} feats \\\\')

print('\n=== Bootstrap Table LaTeX ===')
for _, r in df_boot.iterrows():
    ds = r['dataset']
    ds_label = ds + '$^*$' if ds == 'German' else ds
    cart_acc = df_main[(df_main.dataset==ds) & (df_main.method=='CART')]['accuracy'].mean()
    gfrm_acc = df_main[(df_main.dataset==ds) & (df_main.method=='BFS-GFRM_b2.0')]['accuracy'].mean()
    diff = r['acc_diff_mean']
    ci_lo = r['ci_lo']
    ci_hi = r['ci_hi']
    noninf = '\\checkmark' if r['noninf_significant'] else '\\texttimes'
    print(f'{ds_label:<14} & {cart_acc:.3f} & {gfrm_acc:.3f} & {diff:+.3f} & [{ci_lo:+.3f}, {ci_hi:+.3f}] & {noninf} \\\\')
