"""
ESWA Figure Generation Script
Reads E1–E8 ESWA CSVs and generates publication-quality figures.
Run AFTER run_eswa_experiments.py completes.
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent.parent
EXP_DIR = PKG_DIR / "exp"
FIG_DIR = PKG_DIR / "paper" / "figures"
FIG_DIR.mkdir(exist_ok=True)

BASE_FONT = 14
plt.rcParams.update({
    "font.size": BASE_FONT, "axes.labelsize": BASE_FONT,
    "axes.titlesize": BASE_FONT, "xtick.labelsize": BASE_FONT-2,
    "ytick.labelsize": BASE_FONT-2, "legend.fontsize": BASE_FONT-2,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "DejaVu Sans",
})

PALETTE = {
    "CART":            "#5B6EAE",
    "BFS-GFRM_b2.0":  "#E07B39",
    "DFS-GFRM_b2":    "#D4A017",
    "PathLocal_a2.0": "#6CA86C",
    "SelectKBest+CART": "#9B59B6",
    "CCP-CART":        "#E74C3C",
}
DS_ORDER = ["Synthetic", "BreastCancer", "Diabetes", "Heart", "Adult", "German", "Bank"]
DS_LABELS = {
    "Synthetic": "Synthetic", "BreastCancer": "Breast\nCancer",
    "Diabetes": "Diabetes", "Heart": "Heart",
    "Adult": "Adult", "German": "German", "Bank": "Bank",
}
METHOD_LABELS = {
    "CART": "CART",
    "BFS-GFRM_b2.0": "GFRM β=2",
    "DFS-GFRM_b2": "DFS-GFRM β=2",
    "PathLocal_a2.0": "PathLocal(tuned)",
    "SelectKBest+CART": "Oracle-k SelectKBest+CART",
    "CCP-CART": "CCP-CART",
}

# ─── helper ──────────────────────────────────────────────────────────────────
def savefig(name):
    path = FIG_DIR / name
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def method_label(method):
    return METHOD_LABELS.get(
        method,
        method.replace("_b2.0","").replace("_b2","").replace("_a2.0",""),
    )


# ─── Fig 1: Feature reduction by dataset and method ──────────────────────────
def fig1_feature_reduction(df):
    print("Fig 1: feature reduction bar chart")
    methods_plot = ["CART","BFS-GFRM_b2.0","DFS-GFRM_b2","PathLocal_a2.0","SelectKBest+CART","CCP-CART"]
    datasets = [d for d in DS_ORDER if d in df.dataset.unique()]
    n_ds = len(datasets)
    n_m  = len(methods_plot)
    bar_w = 0.12
    x = np.arange(n_ds)

    fig, ax = plt.subplots(figsize=(13, 4.5))
    for i, m in enumerate(methods_plot):
        vals = []
        for ds in datasets:
            r = df[(df.dataset==ds) & (df.method==m)]
            vals.append(r.n_global_feats.mean() if not r.empty else np.nan)
        ax.bar(x + (i - n_m/2 + 0.5)*bar_w, vals, bar_w*0.92,
               label=method_label(m),
               color=PALETTE.get(m, "#888"), alpha=0.88)

    ax.set_xticks(x)
    ax.set_xticklabels([DS_LABELS.get(d,d) for d in datasets])
    ax.set_ylabel("Mean global unique features")
    ax.set_title("Global feature count: GFRM vs. baselines (30 seeds)")
    ax.legend(loc="upper right", ncol=2, fontsize=BASE_FONT-3)
    ax.set_ylim(0, ax.get_ylim()[1]*1.2)
    plt.tight_layout()
    savefig("fig_eswa1_feature_count.png")


# ─── Fig 2: Accuracy vs global feature count scatter ─────────────────────────
def fig2_acc_scatter(df):
    print("Fig 2: accuracy vs global feature count scatter")
    datasets = [d for d in DS_ORDER if d in df.dataset.unique()]
    methods_plot = ["CART","BFS-GFRM_b2.0","DFS-GFRM_b2","PathLocal_a2.0","SelectKBest+CART","CCP-CART"]
    markers = {"CART":"o","BFS-GFRM_b2.0":"*","DFS-GFRM_b2":"^",
               "PathLocal_a2.0":"s","SelectKBest+CART":"D","CCP-CART":"v"}

    fig, axes = plt.subplots(4, 2, figsize=(11, 14))
    axes = axes.flatten()
    for i, ds in enumerate(datasets):
        ax = axes[i]
        for m in methods_plot:
            r = df[(df.dataset==ds)&(df.method==m)]
            if r.empty: continue
            gf  = r.n_global_feats.mean()
            acc = r.accuracy.mean()
            ax.scatter(gf, acc, color=PALETTE.get(m,"#888"),
                       marker=markers[m], s=120, zorder=5,
                       label=method_label(m))
        ax.set_title(ds, fontsize=BASE_FONT-1)
        ax.set_xlabel("Global unique feature count")
        ax.set_ylabel("Accuracy")
    
    # Hide empty subplots
    for j in range(len(datasets), len(axes)):
        axes[j].axis("off")
        
    handles, labels = axes[0].get_legend_handles_labels()
    axes[7].legend(handles, labels, loc="center", ncol=1, fontsize=BASE_FONT-2)
    plt.suptitle("Accuracy–feature-count trade-off per dataset", fontsize=BASE_FONT+1, y=1.01)
    plt.tight_layout()
    savefig("fig_eswa2_acc_scatter.png")


# ─── Fig 3: β sensitivity (BFS-GFRM, all datasets) ───────────────────────────
def fig3_beta_sensitivity(df):
    print("Fig 3: beta sensitivity")
    datasets = [d for d in DS_ORDER if d in df.dataset.unique()]
    betas = [0.0, 0.5, 1.0, 2.0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    cmap = plt.cm.Blues(np.linspace(0.4, 0.95, len(datasets)))
    for color, ds in zip(cmap, datasets):
        accs, feats = [], []
        for b in betas:
            r = df[(df.dataset==ds)&(df.method==f"BFS-GFRM_b{b}")]
            accs.append(r.accuracy.mean() if not r.empty else np.nan)
            feats.append(r.n_global_feats.mean() if not r.empty else np.nan)
        ax1.plot(betas, accs, marker="o", color=color, label=ds)
        ax2.plot(betas, feats, marker="s", color=color, label=ds)
    ax1.set_xlabel("β"); ax1.set_ylabel("Accuracy"); ax1.set_title("Accuracy vs. β")
    ax2.set_xlabel("β"); ax2.set_ylabel("Global features"); ax2.set_title("Feature count vs. β")
    ax2.legend(fontsize=BASE_FONT-3, bbox_to_anchor=(1,1))
    plt.tight_layout()
    savefig("fig_eswa3_beta_sensitivity.png")


# ─── Fig 4: DFS vs BFS comparison (feature count and accuracy) ───────────────
def fig4_dfs_vs_bfs(df3):
    if df3 is None: return
    print("Fig 4: DFS vs BFS comparison")
    datasets = [d for d in DS_ORDER if d in df3.dataset.unique()]
    bfs = df3[(df3.method=="BFS-GFRM")&(df3.beta==2.0)]
    dfs = df3[(df3.method=="DFS-GFRM")&(df3.beta==2.0)]
    cart= df3[(df3.method=="CART")&(df3.beta==2.0)]

    x = np.arange(len(datasets))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    bw = 0.25

    # Left: Feature Count Boxplots
    for i, ds in enumerate(datasets):
        for j, (sub, label, color) in enumerate([
            (cart,"CART","#5B6EAE"), (dfs,"DFS-GFRM","#D4A017"), (bfs,"BFS-GFRM","#E07B39")
        ]):
            vals = sub[sub.dataset==ds].n_global_feats.values
            if len(vals)==0: continue
            ax1.boxplot(vals, positions=[i + (j-1)*bw], widths=bw*0.8,
                       patch_artist=True,
                       boxprops=dict(facecolor=color, alpha=0.7),
                       medianprops=dict(color="black"),
                       whiskerprops=dict(color=color),
                       capprops=dict(color=color),
                       flierprops=dict(marker="x",color=color,markersize=4))

    # Right: Accuracy Boxplots
    for i, ds in enumerate(datasets):
        for j, (sub, label, color) in enumerate([
            (cart,"CART","#5B6EAE"), (dfs,"DFS-GFRM","#D4A017"), (bfs,"BFS-GFRM","#E07B39")
        ]):
            vals = sub[sub.dataset==ds].accuracy.values
            if len(vals)==0: continue
            ax2.boxplot(vals, positions=[i + (j-1)*bw], widths=bw*0.8,
                       patch_artist=True,
                       boxprops=dict(facecolor=color, alpha=0.7),
                       medianprops=dict(color="black"),
                       whiskerprops=dict(color=color),
                       capprops=dict(color=color),
                       flierprops=dict(marker="x",color=color,markersize=4))

    for ax in [ax1, ax2]:
        ax.set_xticks(x)
        ax.set_xticklabels([DS_LABELS.get(d,d) for d in datasets])

    ax1.set_ylabel("Global unique features")
    ax1.set_title("Global unique feature count (30 seeds)")
    
    ax2.set_ylabel("Test accuracy")
    ax2.set_title("Test accuracy (30 seeds)")

    # Unified Legend placed below the subplots
    patches = [mpatches.Patch(color=c, label=l, alpha=0.7)
               for c,l in [("#5B6EAE","CART"),("#D4A017","DFS-GFRM β=2"),("#E07B39","BFS-GFRM β=2")]]
    fig.legend(handles=patches, loc="lower center", ncol=3, fontsize=BASE_FONT-2, bbox_to_anchor=(0.5, -0.05))
    
    plt.tight_layout()
    # Adjust spacing to avoid overlap with legend
    plt.subplots_adjust(bottom=0.18)
    savefig("fig_eswa4_dfs_bfs.png")



# ─── Fig 5: Clinical feature cost reduction (E8) ─────────────────────────────
def fig5_cost_reduction(df8):
    if df8 is None: return
    print("Fig 5: clinical feature cost reduction")
    datasets = [d for d in ["BreastCancer", "Diabetes", "Heart"] if d in df8.dataset.unique()]
    if not datasets: return
    sub = df8.set_index("dataset").loc[datasets].reset_index()
    x = np.arange(len(datasets))
    bw = 0.34

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(x - bw/2, sub.cart_prov_cost, bw, color="#5B6EAE", alpha=0.85, label="CART")
    axes[0].bar(x + bw/2, sub.gfrm_prov_cost, bw, color="#E07B39", alpha=0.85, label="GFRM β=2")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([DS_LABELS.get(d, d) for d in datasets])
    axes[0].set_ylabel("Provisioning cost")
    axes[0].set_title("Clinical feature provisioning cost")
    axes[0].legend(fontsize=BASE_FONT-3)

    saving = 100 * (sub.cart_prov_cost - sub.gfrm_prov_cost) / sub.cart_prov_cost
    axes[1].bar(x, saving, 0.55, color="#6CA86C", alpha=0.9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([DS_LABELS.get(d, d) for d in datasets])
    axes[1].set_ylabel("Cost reduction (%)")
    axes[1].set_title("Reduction relative to CART")
    for i, val in enumerate(saving):
        axes[1].text(i, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=BASE_FONT-3)

    plt.tight_layout()
    savefig("fig_eswa5_feature_cost.png")


# ─── Fig 6: Depth ablation ────────────────────────────────────────────────────
def fig6_depth_ablation(df5):
    if df5 is None: return
    print("Fig 6: depth ablation")
    datasets = [d for d in DS_ORDER if d in df5.dataset.unique()]
    depths = sorted(df5.depth.unique())
    fig, axes = plt.subplots(4, 2, figsize=(11, 14))
    axes = axes.flatten()
    for i, ds in enumerate(datasets):
        ax = axes[i]
        for b, color, ls in [(0.0,"#5B6EAE","-"),(2.0,"#E07B39","--")]:
            acc_m, acc_s, gf_m = [], [], []
            for d in depths:
                r = df5[(df5.dataset==ds)&(df5.depth==d)&(df5.beta==b)]
                acc_m.append(r.accuracy.mean() if not r.empty else np.nan)
                acc_s.append(r.accuracy.std() if not r.empty else np.nan)
                gf_m.append(r.n_global_feats.mean() if not r.empty else np.nan)
            lab = "CART" if b==0 else "GFRM β=2"
            ax.plot(depths, acc_m, color=color, ls=ls, marker="o", label=lab)
            ax.fill_between(depths,
                            np.array(acc_m)-np.array(acc_s),
                            np.array(acc_m)+np.array(acc_s),
                            color=color, alpha=0.15)
        ax.set_title(ds, fontsize=BASE_FONT-1)
        ax.set_xlabel("Max depth"); ax.set_ylabel("Accuracy")
        
    # Hide empty subplots
    for j in range(len(datasets), len(axes)):
        axes[j].axis("off")
        
    handles, labels = axes[0].get_legend_handles_labels()
    axes[7].legend(handles, labels, loc="center", ncol=1, fontsize=BASE_FONT-1)
    plt.suptitle("Depth ablation: accuracy across all datasets", fontsize=BASE_FONT+1, y=1.01)
    plt.tight_layout()
    savefig("fig_eswa6_depth_ablation.png")


# ─── Fig 7: Multi-metric comparison bar chart ────────────────────────────────
def fig7_multimetric(df):
    print("Fig 7: multi-metric comparison")
    datasets = [d for d in DS_ORDER if d in df.dataset.unique()]
    methods_plot = ["CART","BFS-GFRM_b2.0","PathLocal_a2.0","SelectKBest+CART","CCP-CART"]
    metrics = ["accuracy","balanced_acc","f1"]
    metric_labels = ["Accuracy","Balanced\nAccuracy","Macro-F1"]
    n_m = len(methods_plot)
    bw = 0.15
    x = np.arange(len(metrics))

    n_ds = len(datasets[:4])
    fig, axes = plt.subplots(1, n_ds, figsize=(14, 4.5), sharey=False)
    for ax, ds in zip(axes, datasets[:4]):
        for j, m in enumerate(methods_plot):
            r = df[(df.dataset==ds)&(df.method==m)]
            if r.empty: continue
            vals = [r[mt].mean() for mt in metrics]
            ax.bar(x + (j - n_m/2 + 0.5)*bw, vals, bw*0.85,
                   label=method_label(m),
                   color=list(PALETTE.values())[j % len(PALETTE)], alpha=0.85)
        ax.set_title(ds, fontsize=BASE_FONT-1)
        ax.set_xticks(x); ax.set_xticklabels(metric_labels)
        ax.set_ylim(0.5, 1.0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=n_m,
               fontsize=BASE_FONT-3, bbox_to_anchor=(0.5,-0.05))
    plt.suptitle("Multi-metric comparison across datasets", fontsize=BASE_FONT+1, y=1.02)
    plt.tight_layout()
    savefig("fig_eswa7_multimetric.png")


# ─── Fig 8: Accuracy–feature-count trade-off curves (NOT Pareto) ─────────────
def fig8_tradeoff_curves(df):
    print("Fig 8: accuracy-feature-count trade-off curves")
    datasets = [d for d in DS_ORDER if d in df.dataset.unique()]
    betas = [0.0, 0.5, 1.0, 2.0]
    methods_compare = ["CART","BFS-GFRM_b2.0","DFS-GFRM_b2","PathLocal_a2.0","SelectKBest+CART","CCP-CART"]
    markers = {"CART":"o","BFS-GFRM_b2.0":"*","DFS-GFRM_b2":"^",
               "PathLocal_a2.0":"s","SelectKBest+CART":"D","CCP-CART":"v"}

    fig, axes = plt.subplots(4, 2, figsize=(11, 14))
    axes = axes.flatten()
    for i, ds in enumerate(datasets):
        ax = axes[i]
        # BFS-GFRM beta curve
        gf_bfs, acc_bfs = [], []
        for b in betas:
            r = df[(df.dataset==ds)&(df.method==f"BFS-GFRM_b{b}")]
            if not r.empty:
                gf_bfs.append(r.n_global_feats.mean())
                acc_bfs.append(r.accuracy.mean())
        ax.plot(gf_bfs, acc_bfs, "-", color="#E07B39", linewidth=2,
                label="BFS-GFRM β sweep", zorder=3)
        # Baseline points (grey scatter for non-dominated)
        for m in methods_compare:
            r = df[(df.dataset==ds)&(df.method==m)]
            if r.empty: continue
            ax.scatter(r.n_global_feats.mean(), r.accuracy.mean(),
                       marker=markers.get(m,"x"),
                       color=PALETTE.get(m,"#888"),
                       s=100, zorder=5,
                       label=method_label(m))
        ax.set_xlabel("Global feature count")
        ax.set_ylabel("Accuracy")
        ax.set_title(ds, fontsize=BASE_FONT-1)
        
    # Hide empty subplots
    for j in range(len(datasets), len(axes)):
        axes[j].axis("off")
        
    handles, labels = axes[0].get_legend_handles_labels()
    axes[7].legend(handles, labels, loc="center", ncol=1, fontsize=BASE_FONT-2)
    plt.suptitle("Accuracy–feature-count trade-off curves\n(BFS-GFRM β sweep + baseline comparisons)",
                 fontsize=BASE_FONT+1, y=1.02)
    plt.tight_layout()
    savefig("fig_eswa8_tradeoff_curves.png")


# ─── Fig 9: Within-level order sensitivity (E4) ──────────────────────────────
def fig9_order_sensitivity(df4_detail, df4_summary):
    if df4_detail is None and df4_summary is None: return
    print("Fig 9: within-level order sensitivity")
    datasets = [d for d in DS_ORDER if (
        (df4_detail is not None and d in df4_detail.dataset.unique()) or
        (df4_summary is not None and d in df4_summary.dataset.unique())
    )]
    if not datasets: return

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    if df4_detail is not None and "n_global_feats" in df4_detail.columns:
        vals = [
            df4_detail[df4_detail.dataset == ds].n_global_feats.values
            for ds in datasets
        ]
        axes[0].boxplot(vals, labels=[DS_LABELS.get(d, d) for d in datasets],
                        patch_artist=True,
                        boxprops=dict(facecolor="#E07B39", alpha=0.65),
                        medianprops=dict(color="black"),
                        flierprops=dict(marker="x", markersize=4, markeredgecolor="#777"))
        axes[0].set_ylabel("Global unique features")
        axes[0].set_title("Distribution over seeds and within-level shuffles")
    else:
        vals = [
            df4_summary[df4_summary.dataset == ds].gf_mean.values
            for ds in datasets
        ]
        axes[0].boxplot(vals, labels=[DS_LABELS.get(d, d) for d in datasets],
                        patch_artist=True,
                        boxprops=dict(facecolor="#E07B39", alpha=0.65),
                        medianprops=dict(color="black"))
        axes[0].set_ylabel("Mean global unique features")
        axes[0].set_title("Per-seed mean over within-level shuffles")

    summary = df4_summary
    if summary is None and df4_detail is not None:
        summary = (df4_detail.groupby(["dataset", "seed"])["n_global_feats"]
                   .agg(gf_std="std").reset_index())
    std_vals = [
        summary[summary.dataset == ds].gf_std.mean()
        for ds in datasets
    ]
    max_vals = [
        summary[summary.dataset == ds].gf_std.max()
        for ds in datasets
    ]
    x = np.arange(len(datasets))
    axes[1].bar(x, std_vals, 0.55, color="#5B6EAE", alpha=0.85, label="Mean per-seed SD")
    axes[1].scatter(x, max_vals, color="#E07B39", zorder=4, label="Max per-seed SD")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([DS_LABELS.get(d, d) for d in datasets])
    axes[1].set_ylabel("SD across 20 shuffles")
    axes[1].set_title("Order-induced variation")
    axes[1].legend(fontsize=BASE_FONT-3)
    plt.tight_layout()
    savefig("fig_eswa9_order_sensitivity.png")


# ─── MAIN ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading ESWA experiment data...")

    def load_or_none(path):
        try:
            return pd.read_csv(path)
        except Exception as e:
            print(f"  [SKIP] {path.name}: {e}")
            return None

    df1  = load_or_none(EXP_DIR / "E1_eswa_main.csv")
    df2  = load_or_none(EXP_DIR / "E2_eswa_costs.csv")
    df3  = load_or_none(EXP_DIR / "E3_eswa_dfs_bfs.csv")
    df4  = load_or_none(EXP_DIR / "E4_eswa_order_sensitivity.csv")
    df4d = load_or_none(EXP_DIR / "E4_eswa_order_sensitivity_detail.csv")
    df5  = load_or_none(EXP_DIR / "E5_eswa_depth_ablation.csv")
    wdf  = load_or_none(EXP_DIR / "E7_eswa_wilcoxon.csv")
    bdf  = load_or_none(EXP_DIR / "E7_eswa_bootstrap_ci.csv")
    df8  = load_or_none(EXP_DIR / "E8_eswa_deployment_case.csv")

    if df1 is not None:
        fig1_feature_reduction(df1)
        fig2_acc_scatter(df1)
        fig3_beta_sensitivity(df1)
        fig7_multimetric(df1)
        fig8_tradeoff_curves(df1)

    fig4_dfs_vs_bfs(df3)
    fig5_cost_reduction(df8)
    fig6_depth_ablation(df5)
    fig9_order_sensitivity(df4d, df4)

    print("\nAll ESWA figures generated in:", FIG_DIR)
