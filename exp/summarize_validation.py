"""Audit saved predictions and produce statistics; never trains models."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "exp" / "validation"
NAMES = ["Synthetic", "BreastCancer", "Diabetes", "Heart", "Adult", "German", "Bank", "Wine", "Car"]


def holm(values):
    order = np.argsort(values)
    corrected = np.empty(len(values))
    highest = 0
    for rank, i in enumerate(order):
        highest = max(highest, min(1, (len(values) - rank) * values[i]))
        corrected[i] = highest
    return corrected


def corrected_ci(delta, ratios):
    n = len(delta)
    se = np.sqrt((1 / n + np.mean(ratios)) * np.var(delta, ddof=1))
    mean = np.mean(delta)
    radius = stats.t.ppf(.975, n - 1) * se
    p = stats.t.sf(mean / se, n - 1) if se > 0 else (0.0 if mean > 0 else 1.0)
    return mean, mean - radius, mean + radius, p


def main():
    raw = pd.concat([pd.read_csv(OUT / f"nested_{name}.csv") for name in NAMES], ignore_index=True)
    assert len(raw) == 9 * 15 * 12
    assert not raw.duplicated(["dataset", "repeat", "fold", "method"]).any()
    audits = []
    for name in NAMES:
        pred = pd.read_csv(OUT / f"predictions_{name}.csv")
        spec = json.loads((OUT / f"splits_{name}.json").read_text())
        for split in spec["splits"]:
            assert not set(split["train"]) & set(split["test"])
        for repeat in range(3):
            ss = [s for s in spec["splits"] if s["repeat"] == repeat]
            assert sorted(i for s in ss for i in s["test"]) == list(range(spec["metadata"]["n"]))
        max_error = 0
        for (rep, fold, method), p in pred.groupby(["repeat", "fold", "method"]):
            r = raw[(raw.dataset == name) & (raw.repeat == rep) & (raw.fold == fold) & (raw.method == method)].iloc[0]
            for key, score in [("accuracy", accuracy_score(p.y, p.prediction)), ("bal_accuracy", balanced_accuracy_score(p.y, p.prediction)), ("f1_macro", f1_score(p.y, p.prediction, average="macro", zero_division=0))]:
                max_error = max(max_error, abs(score - r[key]))
        assert max_error < 1e-12
        audits.append({"dataset": name, "metric_max_absolute_error": max_error, "partition_verified": True, "folds": 15, "models_per_fold": 12})
    (OUT / "verification.json").write_text(json.dumps(audits, indent=2), encoding="utf-8")
    raw.to_csv(OUT / "nested_results.csv", index=False)
    cols = ["accuracy", "bal_accuracy", "f1_macro", "unique_features", "raw_sources", "path_sources", "fit_s", "tune_s", "predict_us_per_row", "end_to_end_us_per_row", "rss_mb"]
    agg = raw.groupby(["dataset", "method"])[cols].agg(["mean", "std"])
    agg.columns = ["_".join(c) for c in agg.columns]
    agg.reset_index().to_csv(OUT / "nested_summary.csv", index=False)
    paired = []
    for baseline in ["CART", "BFS0", "PathLocal", "CCP-CART", "FIGS"]:
        for treatment in ["BFS1", "BFS2", "GFRM"]:
            family = []
            for name in NAMES:
                ds = raw[raw.dataset == name]
                a = ds[ds.method == baseline].sort_values(["repeat", "fold"])
                b = ds[ds.method == treatment].sort_values(["repeat", "fold"])
                difference = a.raw_sources.values - b.raw_sources.values
                mean, low, high, p = corrected_ci(difference, a.n_test.values / a.n_train.values)
                da, al, ah, _ = corrected_ci(b.accuracy.values - a.accuracy.values, a.n_test.values / a.n_train.values)
                db, bl, bh, _ = corrected_ci(b.bal_accuracy.values - a.bal_accuracy.values, a.n_test.values / a.n_train.values)
                family.append({"dataset": name, "baseline": baseline, "treatment": treatment, "source_reduction": mean, "source_reduction_pct": 100 * mean / a.raw_sources.mean(), "reduction_ci_low": low, "reduction_ci_high": high, "p_raw": p, "accuracy_delta": da, "accuracy_ci_low": al, "accuracy_ci_high": ah, "balanced_delta": db, "balanced_ci_low": bl, "balanced_ci_high": bh, "positive_folds": int((difference > 0).sum()), "ties": int((difference == 0).sum()), "negative_folds": int((difference < 0).sum())})
            for row, corrected in zip(family, holm([r["p_raw"] for r in family])):
                row["p_holm"] = corrected
            paired.extend(family)
    pd.DataFrame(paired).to_csv(OUT / "paired_statistics.csv", index=False)
    across = []
    for baseline in ["CART", "BFS0"]:
        for treatment in ["BFS1", "BFS2", "GFRM"]:
            diffs = np.array([r["source_reduction"] for r in paired if r["baseline"] == baseline and r["treatment"] == treatment])
            test = stats.wilcoxon(diffs, alternative="greater", method="auto")
            ranks = stats.rankdata(abs(diffs[diffs != 0]))
            nonzero = diffs[diffs != 0]
            effect = (ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / ranks.sum()
            across.append({"baseline": baseline, "treatment": treatment, "datasets": 9, "wilcoxon_W": test.statistic, "p_raw": test.pvalue, "rank_biserial": effect})
    for row, corrected in zip(across, holm([r["p_raw"] for r in across])):
        row["p_holm"] = corrected
    pd.DataFrame(across).to_csv(OUT / "across_dataset_statistics.csv", index=False)
    conditions = pd.concat([pd.read_csv(OUT / f"conditions_{n}.csv") for n in NAMES], ignore_index=True)
    assert len(conditions) == 9 * 5 * 36 + 10
    conditions.to_csv(OUT / "condition_results.csv", index=False)
    cs = conditions.groupby(["dataset", "condition", "value", "beta"])[["accuracy", "bal_accuracy", "f1_macro", "unique_features", "raw_sources", "global_cost", "fit_s"]].agg(["mean", "std"])
    cs.columns = ["_".join(c) for c in cs.columns]
    cs.reset_index().to_csv(OUT / "condition_summary.csv", index=False)
    print("Audited", len(raw), "nested model evaluations and", len(conditions), "condition evaluations")
    print(pd.DataFrame(paired).query("baseline == 'CART' and treatment == 'BFS2'")[["dataset", "source_reduction_pct", "accuracy_delta", "balanced_delta", "p_holm"]].round(4).to_string(index=False))
    print(pd.DataFrame(across).to_string(index=False))


if __name__ == "__main__":
    main()
