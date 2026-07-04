import pandas as pd
df = pd.read_csv('exp/results/main_summary.csv')
methods = ['CART','GFRM_b0.5','GFRM_b1.0','GFRM_b2.0','PathLocal(tuned)','OracleK_SKB+CART','CCP_CART','CostGain']
datasets = ['Synthetic','BreastCancer','Diabetes','Heart','Adult','German','Bank']
for ds in datasets:
    print(f'\n=== {ds} ===')
    sub = df[df.dataset==ds]
    for m in methods:
        row = sub[sub.method==m]
        if len(row)>0:
            r = row.iloc[0]
            print(f'  {m:25s}: acc={r.acc_mean:.3f}, bal={r.bal_acc_mean:.3f}, f1={r.f1_mean:.3f}, feat={r.feat_mean:.1f}, red={r.red_pct_mean:.1f}%')
