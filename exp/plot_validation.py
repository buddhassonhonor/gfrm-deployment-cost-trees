"""Vector figures from archived validation results only."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "exp" / "validation"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 20, "axes.labelsize": 20, "axes.titlesize": 20, "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 18, "pdf.fonttype": 42, "ps.fonttype": 42})
NAMES = ["Synthetic", "BreastCancer", "Diabetes", "Heart", "Adult", "German", "Bank", "Wine", "Car"]
LABELS = ["Synthetic", "Breast cancer", "Diabetes", "Heart-Statlog", "Adult", "German", "Bank", "Wine", "Car"]
COLORS = {"CART": "#444444", "BFS0": "#377eb8", "BFS1": "#4daf4a", "BFS2": "#e41a1c", "GFRM": "#984ea3", "FIGS": "#ff7f00", "RF": "#a65628", "XGB": "#f781bf"}
DISPLAY = {"BFS0": r"Matched BFS, $\beta=0$", "BFS1": r"GFRM, $\beta=1$", "BFS2": r"GFRM, $\beta=2$", "GFRM": r"GFRM, selected $\beta$", "RF": "Random forest", "XGB": "XGBoost"}


def save(fig, name, rect=None):
    fig.tight_layout(rect=rect)
    fig.savefig(FIG / (name + ".pdf"), bbox_inches="tight")
    fig.savefig(FIG / (name + ".png"), dpi=100, bbox_inches="tight")
    plt.close(fig)


def main():
    raw = pd.read_csv(OUT / "nested_results.csv")
    cond = pd.read_csv(OUT / "condition_results.csv")
    summary = pd.read_csv(OUT / "nested_summary.csv")
    fig, axes = plt.subplots(2, 1, figsize=(10, 9), sharex=True)
    reductions, changes = [], []
    for name in NAMES:
        d = raw[raw.dataset == name]
        a = d[d.method == "CART"].sort_values(["repeat", "fold"])
        b = d[d.method == "BFS2"].sort_values(["repeat", "fold"])
        reductions.append(100 * (a.raw_sources.values - b.raw_sources.values) / a.raw_sources.values)
        changes.append(100 * (b.accuracy.values - a.accuracy.values))
    axes[0].boxplot(reductions, tick_labels=LABELS, showmeans=True)
    axes[1].boxplot(changes, tick_labels=LABELS, showmeans=True)
    axes[0].set_ylabel("Raw-variable\nreduction (%)", fontsize=18)
    axes[1].set_ylabel("Accuracy\ndifference (pp)", fontsize=18)
    for ax in axes:
        ax.axhline(0, color="gray", linestyle="--")
        ax.grid(axis="y", alpha=.25)
    axes[1].tick_params(axis="x", rotation=35)
    save(fig, "validation_distributions")

    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    for ax, name, label in zip(axes.ravel(), NAMES, LABELS):
        d = summary[summary.dataset == name]
        for method in COLORS:
            r = d[d.method == method].iloc[0]
            legend_names = {"BFS0": "BFS0", "BFS1": "GFRM1", "BFS2": "GFRM2", "GFRM": "Selected", "RF": "RF", "XGB": "XGB"}
            ax.scatter(r.raw_sources_mean, r.bal_accuracy_mean, color=COLORS[method], s=85, label=legend_names.get(method, method))
        ax.set_title(label)
        ax.set_xlabel("Raw variables")
        ax.set_ylabel("Balanced acc.")
        ax.grid(alpha=.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(.5, .005))
    save(fig, "validation_tradeoff", rect=(0, .09, 1, 1))

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, name, title in zip(axes, ["BreastCancer", "Diabetes"], ["Breast cancer", "Diabetes"]):
        source = np.load(OUT / f"correlation_{name}.npz", allow_pickle=True)
        im = ax.imshow(source["correlation"], vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_title(title + ": train-fold Spearman r")
        names = source["columns"].astype(str)
        if name == "BreastCancer":
            # Numbered axis indexes are mapped in the reproducibility artifact;
            # distinguish mean/error/worst feature blocks at readable size.
            ticks = [4.5, 14.5, 24.5]
            ax.set_xticks(ticks, ["Mean", "SE", "Worst"], rotation=45, ha="right")
            ax.set_yticks(ticks, ["Mean", "SE", "Worst"])
            for boundary in [9.5, 19.5]:
                ax.axhline(boundary, color="gray", linewidth=.7)
                ax.axvline(boundary, color="gray", linewidth=.7)
        else:
            friendly = ["Pregnancies", "Glucose", "Pressure", "Skinfold", "Insulin", "BMI", "Pedigree", "Age"]
            ax.set_xticks(range(len(names)), friendly, rotation=60, ha="right")
            ax.set_yticks(range(len(names)), friendly)
        fig.colorbar(im, ax=ax, fraction=.045, pad=.04)
    save(fig, "feature_correlations")

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    for ax, key in zip(axes, ["accuracy", "raw_sources"]):
        for method, beta in [("BFS0", 0), ("BFS2", 2)]:
            s = cond[(cond.condition == "noise") & (cond.dataset == "Synthetic") & (cond.beta == beta)].copy()
            s["value"] = s.value.astype(float)
            g = s.groupby("value")[key].agg(["mean", "std"])
            ax.errorbar(100 * g.index, g["mean"], yerr=g["std"], marker="o", capsize=4, color=COLORS[method], label=DISPLAY[method])
        ax.set_xlabel("Training labels corrupted (%)")
        ax.set_ylabel("Test accuracy" if key == "accuracy" else "Raw variables")
        ax.legend()
        ax.grid(alpha=.25)
    save(fig, "training_noise")

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    for ax, key in zip(axes, ["accuracy", "raw_sources"]):
        for method, beta in [("BFS0", 0), ("BFS1", 1), ("BFS2", 2)]:
            s = cond[(cond.condition == "depth") & (cond.beta == beta)].copy()
            s["value"] = s.value.astype(int)
            # Give each dataset equal weight.
            g = s.groupby(["dataset", "value"])[key].mean().groupby("value").agg(["mean", "std"])
            ax.errorbar(g.index, g["mean"], yerr=g["std"], marker="o", capsize=4, color=COLORS[method], label=DISPLAY[method])
        ax.set_xticks([2, 4, 6])
        ax.set_xlabel("Maximum depth")
        ax.set_ylabel("Mean test accuracy" if key == "accuracy" else "Mean raw variables")
        ax.legend()
        ax.grid(alpha=.25)
    save(fig, "depth_conditions")

    scale = pd.read_csv(OUT / "scalability.csv")
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    for ax, dimension in zip(axes, ["n", "d"]):
        for method in ["CART", "BFS0", "BFS2"]:
            g = scale[(scale.axis == dimension) & (scale.method == method)].groupby("value").fit_s.agg(["mean", "std"])
            ax.errorbar(g.index, 1000 * g["mean"], yerr=1000 * g["std"], marker="o", capsize=4, color=COLORS[method], label=DISPLAY.get(method, method))
        ax.set_xlabel("Training rows N" if dimension == "n" else "Encoded features d")
        ax.set_ylabel("Fit time (ms)")
        ax.legend(); ax.grid(alpha=.25)
    save(fig, "validation_scalability")


if __name__ == "__main__":
    main()
