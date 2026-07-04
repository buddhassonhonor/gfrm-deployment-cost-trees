"""
Plot all paper figures for GFRM paper (SCI Q1).
Reads CSV files from exp/ and writes PNGs to figures/.
Run AFTER run_full_experiments.py.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent.parent
EXP_DIR = PKG_DIR / "exp"
FIG_DIR = PKG_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

# ─── Global style ──────────────────────────────────────────────────────────────
BASE_FONT = 18
plt.rcParams.update({
    "font.size": BASE_FONT,
    "axes.labelsize": BASE_FONT,
    "axes.titlesize": BASE_FONT,
    "xtick.labelsize": BASE_FONT - 2,
    "ytick.labelsize": BASE_FONT - 2,
    "legend.fontsize": BASE_FONT - 2,
    "figure.titlesize": BASE_FONT + 2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = {
    "Synthetic":    "#1f77b4",
    "Adult":        "#ff7f0e",
    "German":       "#2ca02c",
    "Bank":         "#d62728",
}
BONUS_COLORS = ["#aec7e8", "#6baed6", "#3182bd", "#08519c"]

# ─── Fig 1: Main accuracy vs bonus (multi-dataset) ────────────────────────────
def fig_main_accuracy_features():
    df   = pd.read_csv(EXP_DIR / "E1_results.csv")
    gfrm = df[df["model"] == "GFRM"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    bonuses = [0.0, 0.5, 1.0, 2.0]

    for ds, color in COLORS.items():
        sub = gfrm[gfrm["dataset"] == ds]
        acc_means = [sub[sub["bonus"] == b]["accuracy"].mean() for b in bonuses]
        acc_stds  = [sub[sub["bonus"] == b]["accuracy"].std()  for b in bonuses]
        nf_means  = [sub[sub["bonus"] == b]["n_feats"].mean()  for b in bonuses]
        nf_stds   = [sub[sub["bonus"] == b]["n_feats"].std()   for b in bonuses]

        axes[0].errorbar(bonuses, acc_means, yerr=acc_stds,
                         fmt="o-", color=color, label=ds, linewidth=2,
                         markersize=8, capsize=4)
        axes[1].errorbar(bonuses, nf_means, yerr=nf_stds,
                         fmt="s-", color=color, label=ds, linewidth=2,
                         markersize=8, capsize=4)

    axes[0].set_title("Test Accuracy vs. Reuse Bonus")
    axes[0].set_xlabel("Reuse Bonus (β)")
    axes[0].set_ylabel("Mean Test Accuracy")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].set_title("Unique Feature Count vs. Reuse Bonus")
    axes[1].set_xlabel("Reuse Bonus (β)")
    axes[1].set_ylabel("Mean Unique Feature Count")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_main_accuracy_features.png", dpi=150)
    plt.close()
    print("  fig1_main_accuracy_features.png")

# ─── Fig 2: Efficiency (acc/feature) comparison bar chart ─────────────────────
def fig_efficiency_comparison():
    df  = pd.read_csv(EXP_DIR / "E1_results.csv")
    datasets = list(COLORS.keys())
    models   = ["sklearn_CART", "PathCost_CART", "GFRM"]
    labels   = ["CART", "PathCost", "GFRM (β=2)"]
    bar_colors = ["#aec7e8", "#fdae6b", "#74c476"]

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(datasets))
    width = 0.25

    for i, (model, label, color) in enumerate(zip(models, labels, bar_colors)):
        if model == "GFRM":
            sub = df[(df["model"] == model) & (df["bonus"] == 2.0)]
        else:
            sub = df[df["model"] == model]
        means = [sub[sub["dataset"] == ds]["eff"].mean() for ds in datasets]
        stds  = [sub[sub["dataset"] == ds]["eff"].std()  for ds in datasets]
        ax.bar(x + i*width, means, width, yerr=stds, label=label,
               color=color, capsize=5, alpha=0.85, edgecolor="gray", linewidth=0.5)

    ax.set_xticks(x + width)
    ax.set_xticklabels(datasets)
    ax.set_title("Information Efficiency (Accuracy / Unique Features)")
    ax.set_ylabel("Accuracy per Unique Feature")
    ax.legend()
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_efficiency_comparison.png", dpi=150)
    plt.close()
    print("  fig2_efficiency_comparison.png")

# ─── Fig 3: Stability boxplot ──────────────────────────────────────────────────
def fig_stability_boxplot():
    df   = pd.read_csv(EXP_DIR / "E1_results.csv")
    gfrm = df[df["model"] == "GFRM"]
    datasets = list(COLORS.keys())

    fig, axes = plt.subplots(1, len(datasets), figsize=(16, 6), sharey=False)
    bonuses = [0.0, 0.5, 1.0, 2.0]
    bonus_labels = ["β=0.0", "β=0.5", "β=1.0", "β=2.0"]

    for ax, ds in zip(axes, datasets):
        data = [gfrm[(gfrm["dataset"] == ds) & (gfrm["bonus"] == b)]["n_feats"].values
                for b in bonuses]
        bp = ax.boxplot(data, tick_labels=bonus_labels, patch_artist=True,
                        medianprops=dict(color="black", linewidth=2))
        for patch, color in zip(bp["boxes"], BONUS_COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.8)
        ax.set_title(ds, fontsize=BASE_FONT - 2)
        ax.set_xlabel("Reuse Bonus")
        ax.set_ylabel("Unique Feature Count" if ds == datasets[0] else "")
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        ax.tick_params(axis="x", labelrotation=30)

    plt.suptitle("Unique Feature Count Distribution Across 10 Seeds", fontsize=BASE_FONT)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_stability_boxplot.png", dpi=150)
    plt.close()
    print("  fig3_stability_boxplot.png")

# ─── Fig 4: Depth ablation ────────────────────────────────────────────────────
def fig_depth_ablation():
    df = pd.read_csv(EXP_DIR / "E2_results.csv")
    depths = sorted(df["depth"].unique()) if "depth" in df.columns else sorted(df["max_depth"].unique())
    d_col  = "depth" if "depth" in df.columns else "max_depth"

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for bonus, color, label in [(0.0, "#aec7e8", "CART (β=0.0)"), (2.0, "#08519c", "GFRM (β=2.0)")]:
        sub  = df[df["bonus"] == bonus]
        acc_m = [sub[sub[d_col] == d]["accuracy"].mean() for d in depths]
        acc_s = [sub[sub[d_col] == d]["accuracy"].std()  for d in depths]
        nf_m  = [sub[sub[d_col] == d]["n_feats"].mean()  for d in depths]
        nf_s  = [sub[sub[d_col] == d]["n_feats"].std()   for d in depths]
        axes[0].errorbar(depths, acc_m, yerr=acc_s, fmt="o-", color=color, label=label,
                         linewidth=2, markersize=8, capsize=4)
        axes[1].errorbar(depths, nf_m,  yerr=nf_s,  fmt="s-", color=color, label=label,
                         linewidth=2, markersize=8, capsize=4)

    axes[0].set_title("Accuracy vs. Tree Depth")
    axes[0].set_xlabel("Max Depth")
    axes[0].set_ylabel("Mean Test Accuracy")
    axes[0].legend(); axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[1].set_title("Feature Count vs. Tree Depth")
    axes[1].set_xlabel("Max Depth")
    axes[1].set_ylabel("Mean Unique Feature Count")
    axes[1].legend(); axes[1].grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_depth_ablation.png", dpi=150)
    plt.close()
    print("  fig4_depth_ablation.png")

# ─── Fig 5: Scalability ────────────────────────────────────────────────────────
def fig_scalability():
    df = pd.read_csv(EXP_DIR / "E3_scalability.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    sub_n = df[df["vary"] == "N"]
    axes[0].errorbar(sub_n["value"], sub_n["mean_time"]*1000,
                     yerr=sub_n["std_time"]*1000,
                     fmt="o-", color="#1f77b4", linewidth=2, markersize=8, capsize=4,
                     label="GFRM (β=2.0, depth=4)")
    axes[0].set_title("Runtime vs. Sample Size N")
    axes[0].set_xlabel("Number of Samples (N)")
    axes[0].set_ylabel("Mean Fit Time (ms)")
    axes[0].legend(); axes[0].grid(True, linestyle="--", alpha=0.4)

    sub_f = df[df["vary"] == "n_feats"]
    axes[1].errorbar(sub_f["value"], sub_f["mean_time"]*1000,
                     yerr=sub_f["std_time"]*1000,
                     fmt="s-", color="#ff7f0e", linewidth=2, markersize=8, capsize=4,
                     label="GFRM (β=2.0, depth=4)")
    axes[1].set_title("Runtime vs. Feature Dimensionality")
    axes[1].set_xlabel("Number of Features (d)")
    axes[1].set_ylabel("Mean Fit Time (ms)")
    axes[1].legend(); axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig5_scalability.png", dpi=150)
    plt.close()
    print("  fig5_scalability.png")

# ─── Fig 6: Fine bonus sensitivity heat ───────────────────────────────────────
def fig_sensitivity():
    df = pd.read_csv(EXP_DIR / "E4_sensitivity.csv")
    bonuses = sorted(df["bonus"].unique())

    acc_m = [df[df["bonus"] == b]["accuracy"].mean() for b in bonuses]
    acc_s = [df[df["bonus"] == b]["accuracy"].std()  for b in bonuses]
    nf_m  = [df[df["bonus"] == b]["n_feats"].mean()  for b in bonuses]
    nf_s  = [df[df["bonus"] == b]["n_feats"].std()   for b in bonuses]

    fig, ax1 = plt.subplots(figsize=(10, 6))
    color1, color2 = "#1f77b4", "#d62728"
    ax1.errorbar(bonuses, acc_m, yerr=acc_s, fmt="o-", color=color1,
                 linewidth=2, markersize=7, capsize=4, label="Accuracy")
    ax1.set_xlabel("Reuse Bonus (β)")
    ax1.set_ylabel("Mean Test Accuracy", color=color1)
    ax1.tick_params(axis="y", labelcolor=color1)
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2 = ax1.twinx()
    ax2.errorbar(bonuses, nf_m, yerr=nf_s, fmt="s--", color=color2,
                 linewidth=2, markersize=7, capsize=4, label="Feature Count")
    ax2.set_ylabel("Mean Unique Feature Count", color=color2)
    ax2.tick_params(axis="y", labelcolor=color2)

    lines1, labs1 = ax1.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labs1 + labs2, loc="upper right")
    plt.title("Sensitivity: Accuracy and Feature Count vs. β (Synthetic, 10 seeds)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig6_sensitivity.png", dpi=150)
    plt.close()
    print("  fig6_sensitivity.png")

# ─── Fig 7: Noise robustness ───────────────────────────────────────────────────
def fig_noise_robustness():
    df = pd.read_csv(EXP_DIR / "E5_robustness.csv")
    noises = sorted(df["flip_y"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for bonus, color, label in [(0.0, "#aec7e8", "CART (β=0.0)"), (2.0, "#08519c", "GFRM (β=2.0)")]:
        sub  = df[df["bonus"] == bonus]
        acc_m = [sub[sub["flip_y"] == n]["accuracy"].mean() for n in noises]
        acc_s = [sub[sub["flip_y"] == n]["accuracy"].std()  for n in noises]
        nf_m  = [sub[sub["flip_y"] == n]["n_feats"].mean()  for n in noises]
        nf_s  = [sub[sub["flip_y"] == n]["n_feats"].std()   for n in noises]
        axes[0].errorbar([n*100 for n in noises], acc_m, yerr=acc_s,
                         fmt="o-", color=color, label=label, linewidth=2, markersize=8, capsize=4)
        axes[1].errorbar([n*100 for n in noises], nf_m, yerr=nf_s,
                         fmt="s-", color=color, label=label, linewidth=2, markersize=8, capsize=4)

    axes[0].set_title("Accuracy vs. Label Noise Level")
    axes[0].set_xlabel("Label Noise (%)")
    axes[0].set_ylabel("Mean Test Accuracy")
    axes[0].legend(); axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[1].set_title("Feature Count vs. Label Noise Level")
    axes[1].set_xlabel("Label Noise (%)")
    axes[1].set_ylabel("Mean Unique Feature Count")
    axes[1].legend(); axes[1].grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig7_noise_robustness.png", dpi=150)
    plt.close()
    print("  fig7_noise_robustness.png")

# ─── Fig 8: Pareto frontier ────────────────────────────────────────────────────
def fig_pareto():
    df   = pd.read_csv(EXP_DIR / "E1_results.csv")
    gfrm = df[df["model"] == "GFRM"]
    datasets = list(COLORS.keys())
    bonuses  = [0.0, 0.5, 1.0, 2.0]

    fig, ax = plt.subplots(figsize=(10, 7))
    markers = ["o", "s", "^", "D"]

    for ds, color in COLORS.items():
        sub = gfrm[gfrm["dataset"] == ds]
        xs  = [sub[sub["bonus"] == b]["n_feats"].mean()  for b in bonuses]
        ys  = [sub[sub["bonus"] == b]["accuracy"].mean() for b in bonuses]
        ax.plot(xs, ys, "-", color=color, linewidth=2, alpha=0.5)
        for x, y, b, m in zip(xs, ys, bonuses, markers):
            ax.scatter(x, y, color=color, marker=m, s=120, zorder=5,
                       label=f"{ds} (β={b})" if b == 2.0 else None)
        # annotate bonus
        for x, y, b in zip(xs, ys, bonuses):
            ax.annotate(f"β={b}", (x, y), textcoords="offset points",
                        xytext=(4, 4), fontsize=10, color=color)

    patches = [mpatches.Patch(color=c, label=ds) for ds, c in COLORS.items()]
    ax.legend(handles=patches, loc="lower left")
    ax.set_title("Pareto Frontier: Accuracy vs. Feature Count")
    ax.set_xlabel("Mean Unique Feature Count (↓ better)")
    ax.set_ylabel("Mean Test Accuracy (↑ better)")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig8_pareto_frontier.png", dpi=150)
    plt.close()
    print("  fig8_pareto_frontier.png")


if __name__ == "__main__":
    print("=" * 50)
    print("Plotting all GFRM paper figures")
    print("=" * 50)
    fig_main_accuracy_features()
    fig_efficiency_comparison()
    fig_stability_boxplot()
    fig_depth_ablation()
    fig_scalability()
    fig_sensitivity()
    fig_noise_robustness()
    fig_pareto()
    print(f"\n✓ All figures saved to {FIG_DIR}/")
