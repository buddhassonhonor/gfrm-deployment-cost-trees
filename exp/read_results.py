import pandas as pd, numpy as np

df = pd.read_csv('exp/E1_results.csv')
gfrm = df[df['model']=='GFRM']
cart = df[df['model']=='sklearn_CART']
pcost= df[df['model']=='PathCost_CART']

print('=== E1 GFRM Summary (mean+-std over 10 seeds) ===')
for ds in ['Synthetic','Adult','German','Bank']:
    print(f'\n  {ds}:')
    for b in [0.0, 0.5, 1.0, 2.0]:
        sub = gfrm[(gfrm['dataset']==ds)&(gfrm['bonus']==b)]
        print(f'    beta={b}: acc={sub.accuracy.mean():.4f}+-{sub.accuracy.std():.4f}  feats={sub.n_feats.mean():.1f}+-{sub.n_feats.std():.1f}  eff={sub.eff.mean():.4f}+-{sub.eff.std():.4f}')

print('\n=== Baselines ===')
for ds in ['Synthetic','Adult','German','Bank']:
    s = cart[cart['dataset']==ds]
    p = pcost[pcost['dataset']==ds]
    print(f'  {ds}: CART acc={s.accuracy.mean():.4f} feats={s.n_feats.mean():.1f} eff={s.eff.mean():.4f}  PathCost acc={p.accuracy.mean():.4f} feats={p.n_feats.mean():.1f} eff={p.eff.mean():.4f}')

sig = pd.read_csv('exp/E6_significance.csv')
print('\n=== E6 Significance ===')
print(sig.to_string(index=False))

sc = pd.read_csv('exp/E3_scalability.csv')
print('\n=== E3 Scalability (N) ===')
print(sc[sc['vary']=='N'].to_string(index=False))
print('\n=== E3 Scalability (feats) ===')
print(sc[sc['vary']=='n_feats'].to_string(index=False))

e5 = pd.read_csv('exp/E5_robustness.csv')
print('\n=== E5 Noise Robustness (Synthetic, acc) ===')
for noise in [0.01, 0.05, 0.10, 0.20]:
    for bonus in [0.0, 2.0]:
        sub = e5[(e5['flip_y']==noise)&(e5['bonus']==bonus)]
        print(f'  noise={noise:.0%}, beta={bonus}: acc={sub.accuracy.mean():.4f}  feats={sub.n_feats.mean():.1f}')
