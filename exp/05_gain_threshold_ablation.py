"""
05_gain_threshold_ablation.py
==============================
Ablation: minimum gain threshold ρ safeguard.
When raw Gain(f) < ρ * max_gain at the node, the reuse bonus is withheld.

ρ ∈ {0.0, 0.2, 0.5, 0.8, 1.0} × Synthetic + Heart datasets × 10 seeds

Outputs:
  exp/results/gain_threshold_ablation.json
  exp/results/gain_threshold_summary.csv
"""

import sys
import json
from pathlib import Path
from collections import deque

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = ROOT / "exp" / "results"
EXP_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "exp"))
from data_loader import (
    load_heart_statlog,
    generate_synthetic
)


# ── GFRM with gain threshold safeguard ─────────────────────────────────────
class GFRMThresholdClassifier:
    """
    GFRM with minimum gain threshold ρ:
    Reuse bonus applied only when Gain(f) >= ρ * max_gain_at_node.
    """
    def __init__(self, max_depth=4, bonus=2.0, rho=0.0, min_samples_split=2):
        self.max_depth = max_depth
        self.bonus = bonus
        self.rho = rho  # 0.0 = always apply bonus; 1.0 = apply only to best-gain feature
        self.min_samples_split = min_samples_split
        self.root = None
        self.global_used = set()

    def _gini(self, y):
        if len(y) == 0:
            return 0.0
        p = np.bincount(y) / len(y)
        return 1.0 - np.sum(p ** 2)

    def fit(self, X, y):
        n_features = X.shape[1]
        self.global_used = set()
        # Store as dicts for simplicity
        nodes = [{"depth":0, "is_leaf":False, "value":None,
                  "feature":None, "threshold":None, "left":None, "right":None}]
        queue = deque([(0, np.arange(len(X)))])
        while queue:
            nid, indices = queue.popleft()
            node = nodes[nid]
            y_node = y[indices]
            if (node["depth"] >= self.max_depth or len(np.unique(y_node)) <= 1
                    or len(indices) < self.min_samples_split):
                node["is_leaf"] = True
                node["value"] = int(np.argmax(np.bincount(y_node))) if len(y_node)>0 else 0
                continue
            X_node = X[indices]
            cg = self._gini(y_node)
            # First pass: compute raw gains
            raw_gains = {}
            best_splits = {}
            for f in range(n_features):
                thresholds = np.unique(X_node[:, f])
                if len(thresholds) > 10:
                    thresholds = np.percentile(thresholds, np.linspace(0,100,11))
                best_gain_f = -1.0
                best_split_f = None
                for t in thresholds:
                    mask = X_node[:,f] <= t
                    if mask.sum()==0 or (~mask).sum()==0:
                        continue
                    y_l, y_r = y_node[mask], y_node[~mask]
                    gain = cg - (len(y_l)/len(y_node)*self._gini(y_l)
                                 + len(y_r)/len(y_node)*self._gini(y_r))
                    if gain > best_gain_f:
                        best_gain_f, best_split_f = gain, (f, t, mask)
                if best_split_f is not None:
                    raw_gains[f] = best_gain_f
                    best_splits[f] = best_split_f

            if not raw_gains:
                node["is_leaf"] = True
                node["value"] = int(np.argmax(np.bincount(y_node))) if len(y_node)>0 else 0
                continue

            max_gain = max(raw_gains.values())
            gain_threshold = self.rho * max_gain

            # Second pass: apply bonus with threshold
            best_score, best_split = -1.0, None
            for f, raw_gain in raw_gains.items():
                eligible_for_bonus = (f in self.global_used) and (raw_gain >= gain_threshold)
                score = raw_gain * (1.0 + self.bonus) if eligible_for_bonus else raw_gain
                if score > best_score:
                    best_score, best_split = score, best_splits[f]

            if best_split is None or best_score <= 0:
                node["is_leaf"] = True
                node["value"] = int(np.argmax(np.bincount(y_node))) if len(y_node)>0 else 0
                continue

            f, t, mask = best_split
            node["feature"], node["threshold"] = f, t
            self.global_used.add(f)
            for side, sub_idx in [("left", indices[mask]), ("right", indices[~mask])]:
                child_id = len(nodes)
                nodes.append({"depth": node["depth"]+1, "is_leaf":False,
                               "value":None, "feature":None, "threshold":None,
                               "left":None, "right":None})
                node[side] = child_id
                queue.append((child_id, sub_idx))
        self._nodes = nodes
        return self

    def _predict_one(self, x, nid):
        n = self._nodes[nid]
        if n["is_leaf"]:
            return n["value"]
        return self._predict_one(x, n["left"] if x[n["feature"]] <= n["threshold"] else n["right"])

    def predict(self, X):
        return np.array([self._predict_one(x, 0) for x in X])

    def get_unique_features(self):
        return set(n["feature"] for n in self._nodes
                   if not n["is_leaf"] and n["feature"] is not None)


if __name__ == "__main__":
    SEEDS = list(range(10))
    MAX_DEPTH = 4
    RHO_VALUES = [0.0, 0.2, 0.5, 0.8, 1.0]

    datasets = {
        "Synthetic": lambda s: generate_synthetic(s, 1000)[:2],
        "Heart":     lambda s: load_heart_statlog(s)[:2],
    }

    all_rows = []
    for ds_name, loader in datasets.items():
        print(f"\n=== {ds_name} ===")
        for seed in SEEDS:
            X, y = loader(seed)
            y = np.array(y, dtype=int)
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=seed)

            for rho in RHO_VALUES:
                m = GFRMThresholdClassifier(max_depth=MAX_DEPTH, bonus=2.0, rho=rho)
                m.fit(X_train, y_train)
                acc = accuracy_score(y_test, m.predict(X_test))
                feat_count = len(m.get_unique_features())
                all_rows.append({
                    "dataset": ds_name, "seed": seed, "rho": rho,
                    "accuracy": acc, "unique_features": feat_count,
                })
                print(f"  seed={seed} rho={rho}: acc={acc:.4f}, feats={feat_count}")

    # Save
    with open(EXP_DIR / "gain_threshold_ablation.json", "w") as f:
        json.dump(all_rows, f, indent=2)

    df = pd.DataFrame(all_rows)
    summary = (df.groupby(["dataset", "rho"])
                 .agg(acc_mean=("accuracy","mean"), acc_std=("accuracy","std"),
                      feat_mean=("unique_features","mean"), feat_std=("unique_features","std"))
                 .reset_index())
    summary.to_csv(EXP_DIR / "gain_threshold_summary.csv", index=False)

    print("\n--- Gain Threshold Ablation Summary ---")
    for ds in ["Synthetic", "Heart"]:
        print(f"\n{ds}:")
        sub = summary[summary.dataset == ds]
        for _, row in sub.iterrows():
            print(f"  ρ={row.rho:.1f}: acc={row.acc_mean:.4f}±{row.acc_std:.4f}, "
                  f"feats={row.feat_mean:.1f}±{row.feat_std:.1f}")

    print(f"\nSaved to {EXP_DIR}")
