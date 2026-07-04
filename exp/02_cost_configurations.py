"""
02_cost_configurations.py
==========================
Three cost configurations × 7 datasets × 10 seeds.

Cost settings:
  1. Uniform:      c_f = 1.0 for all f
  2. Domain/Ordinal: domain-inspired realistic costs per dataset
  3. Random log-normal: c_f ~ LogNormal(0, 0.5), seed-fixed per dataset

Outputs:
  exp/results/cost_config_results.json
  exp/results/cost_config_summary.csv   (Table 5 data)
"""

import sys
import json
import time
from pathlib import Path
from collections import deque

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = ROOT / "exp" / "results"
EXP_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src" / "harnesses"))
from gfrm_harness import GFRMTreeClassifier

sys.path.insert(0, str(ROOT / "exp"))
from data_loader import (
    load_breast_cancer_data,
    load_diabetes_pima,
    load_heart_statlog,
    load_adult_data,
    load_german_data,
    load_bank_data,
    generate_synthetic
)

# ── Same CART baseline using sklearn (for cost comparison) ──────────────────
from sklearn.tree import DecisionTreeClassifier

def get_unique_features_cart(clf):
    tree = clf.tree_
    return set(tree.feature[tree.feature >= 0])

# ── GFRM with cost-aware extension ─────────────────────────────────────────
class CostAwareGFRMClassifier:
    """
    Score(f) = Gain(f) * (1 + β * I[f ∈ S_global]) / (c_f + ε)^λ
    BFS order.
    """
    from collections import deque

    def __init__(self, max_depth=4, bonus=2.0, costs=None, lam=1.0,
                 min_samples_split=2):
        self.max_depth = max_depth
        self.bonus = bonus
        self.costs = costs
        self.lam = lam
        self.min_samples_split = min_samples_split
        self.root = None
        self.global_used = set()

    def _gini(self, y):
        if len(y) == 0:
            return 0.0
        p = np.bincount(y) / len(y)
        return 1.0 - np.sum(p ** 2)

    def fit(self, X, y):
        from collections import deque as dq
        n_features = X.shape[1]
        costs = self.costs if self.costs is not None else np.ones(n_features)
        self.global_used = set()
        # node store: list of (depth, is_leaf, value, feature, threshold, left_id, right_id)
        nodes = [{"depth": 0, "is_leaf": False, "value": None,
                  "feature": None, "threshold": None, "left": None, "right": None}]
        queue = dq([(0, np.arange(len(X)))])
        while queue:
            nid, indices = queue.popleft()
            node = nodes[nid]
            y_node = y[indices]
            if (node["depth"] >= self.max_depth or len(np.unique(y_node)) <= 1
                    or len(indices) < self.min_samples_split):
                node["is_leaf"] = True
                node["value"] = int(np.argmax(np.bincount(y_node))) if len(y_node) > 0 else 0
                continue
            X_node = X[indices]
            cg = self._gini(y_node)
            best_score, best_split = -1.0, None
            for f in range(n_features):
                thresholds = np.unique(X_node[:, f])
                if len(thresholds) > 10:
                    thresholds = np.percentile(thresholds, np.linspace(0, 100, 11))
                for t in thresholds:
                    mask = X_node[:, f] <= t
                    if mask.sum() == 0 or (~mask).sum() == 0:
                        continue
                    y_l, y_r = y_node[mask], y_node[~mask]
                    gain = cg - (len(y_l)/len(y_node)*self._gini(y_l)
                                 + len(y_r)/len(y_node)*self._gini(y_r))
                    bonus_mult = (1.0 + self.bonus) if f in self.global_used else 1.0
                    score = gain * bonus_mult / (costs[f] + 1e-8) ** self.lam
                    if score > best_score:
                        best_score, best_split = score, (f, t, mask)
            if best_split is None or best_score <= 0:
                node["is_leaf"] = True
                node["value"] = int(np.argmax(np.bincount(y_node))) if len(y_node) > 0 else 0
                continue
            f, t, mask = best_split
            node["feature"], node["threshold"] = f, t
            self.global_used.add(f)
            for side, sub_idx in [("left", indices[mask]), ("right", indices[~mask])]:
                child_id = len(nodes)
                nodes.append({"depth": node["depth"]+1, "is_leaf": False,
                               "value": None, "feature": None, "threshold": None,
                               "left": None, "right": None})
                node[side] = child_id
                queue.append((child_id, sub_idx))
        self._nodes = nodes
        return self

    def _predict_one(self, x, nid):
        n = self._nodes[nid]
        if n["is_leaf"]:
            return n["value"]
        if x[n["feature"]] <= n["threshold"]:
            return self._predict_one(x, n["left"])
        return self._predict_one(x, n["right"])

    def predict(self, X):
        return np.array([self._predict_one(x, 0) for x in X])

    def get_unique_features(self):
        return set(n["feature"] for n in self._nodes
                   if not n["is_leaf"] and n["feature"] is not None)

    def global_cost(self, costs):
        return sum(costs[f] for f in self.get_unique_features())


# ── Domain cost tables ──────────────────────────────────────────────────────
# For each dataset, assign domain-inspired costs per feature index.
# Synthetic: features 0-4 informative (cost 3), 5-14 redundant (cost 1), 15-19 noise (cost 2)
# BreastCancer: imaging measurements — ordinal 1-5
# Diabetes: clinical tests — ordinal 1-5
# Heart: 13 features with clinical costs
# Adult: 14 features — mixed complexity
# German: 20 features — loan application
# Bank: 16 features — telemarketing

def domain_costs(ds_name, feature_names):
    n_features = len(feature_names)
    if ds_name == "Synthetic":
        costs = np.ones(n_features)
        costs[:5] = 3.0   # informative
        costs[5:15] = 1.0 # redundant
        costs[15:] = 2.0  # noise
    elif ds_name == "BreastCancer":
        costs = np.array([1]*10 + [2]*10 + [3]*10, dtype=float)
    elif ds_name == "Diabetes":
        base = np.array([1, 3, 2, 1, 3, 2, 1, 1], dtype=float)
        costs = base[:n_features] if n_features <= 8 else np.ones(n_features)
    elif ds_name == "Heart":
        base = np.array([1,1,2,2,3,2,2,2,1,2,1,4,4], dtype=float)
        costs = base[:n_features] if n_features <= 13 else np.ones(n_features)
    elif ds_name == "Adult":
        parent_costs = {
            "age": 1.0, "workclass": 2.0, "fnlwgt": 1.0, "education": 2.0, "education-num": 1.0,
            "marital-status": 2.0, "occupation": 2.0, "relationship": 2.0, "race": 1.0, "sex": 1.0,
            "capital-gain": 3.0, "capital-loss": 3.0, "hours-per-week": 1.0, "native-country": 1.0
        }
        costs = []
        for name in feature_names:
            cost = 1.0
            for parent, val in parent_costs.items():
                if name.startswith(parent):
                    cost = val
                    break
            costs.append(cost)
        costs = np.array(costs, dtype=float)
    elif ds_name == "German":
        parent_costs = {}
        for col_idx in range(20):
            parent_costs[str(col_idx)] = 3.0 if col_idx % 3 == 0 else (2.0 if col_idx % 3 == 1 else 1.0)
        costs = []
        for name in feature_names:
            parts = str(name).split("_")
            parent_idx = parts[0]
            cost = parent_costs.get(parent_idx, 1.0)
            costs.append(cost)
        costs = np.array(costs, dtype=float)
    elif ds_name == "Bank":
        parent_costs = {
            "age": 3.0, "job": 1.0, "marital": 2.0, "education": 2.0,
            "default": 3.0, "balance": 1.0, "housing": 2.0, "loan": 2.0,
            "contact": 3.0, "day": 1.0, "month": 2.0, "duration": 2.0,
            "campaign": 3.0, "pdays": 1.0, "previous": 2.0, "poutcome": 2.0
        }
        costs = []
        for name in feature_names:
            cost = 1.0
            for parent, val in parent_costs.items():
                if name.startswith(parent):
                    cost = val
                    break
            costs.append(cost)
        costs = np.array(costs, dtype=float)
    else:
        costs = np.ones(n_features)
    return costs

def random_lognormal_costs(n_features, seed=0):
    rng = np.random.default_rng(seed + 100)
    return np.exp(rng.normal(0, 0.5, n_features))


# ── Main ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    SEEDS = list(range(10))
    MAX_DEPTH = 4

    datasets = {
        "Synthetic":    lambda s: generate_synthetic(s, 1000),
        "BreastCancer": lambda s: load_breast_cancer_data(),
        "Diabetes":     lambda s: load_diabetes_pima(s),
        "Heart":        lambda s: load_heart_statlog(s),
        "Adult":        lambda s: load_adult_data(3000, s),
        "German":       lambda s: load_german_data(600, s),
        "Bank":         lambda s: load_bank_data(2000, s),
    }
    cost_configs = ["Uniform", "Domain", "LogNormal"]
    all_rows = []

    for ds_name, loader in datasets.items():
        print(f"\n=== {ds_name} ===")
        for seed in SEEDS:
            print(f"  seed {seed}", end=" ", flush=True)
            try:
                X, y, feature_names = loader(seed)
                y = np.array(y, dtype=int)
                n_features = X.shape[1]
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=seed)

                cost_arrays = {
                    "Uniform":   np.ones(n_features),
                    "Domain":    domain_costs(ds_name, feature_names),
                    "LogNormal": random_lognormal_costs(n_features, seed),
                }

                for cost_name, costs in cost_arrays.items():
                    # CART (sklearn, uniform cost reference)
                    cart = DecisionTreeClassifier(max_depth=MAX_DEPTH, random_state=seed)
                    cart.fit(X_train, y_train)
                    cart_feats = get_unique_features_cart(cart)
                    cart_global_cost = float(sum(costs[f] for f in cart_feats))
                    cart_acc = accuracy_score(y_test, cart.predict(X_test))

                    # GFRM cost-aware
                    gfrm = CostAwareGFRMClassifier(
                        max_depth=MAX_DEPTH, bonus=2.0, costs=costs, lam=1.0)
                    gfrm.fit(X_train, y_train)
                    gfrm_feats = gfrm.get_unique_features()
                    gfrm_global_cost = gfrm.global_cost(costs)
                    gfrm_acc = accuracy_score(y_test, gfrm.predict(X_test))

                    cost_reduction_pct = (
                        100.0 * (cart_global_cost - gfrm_global_cost) / cart_global_cost
                        if cart_global_cost > 0 else 0.0)
                    feat_reduction_pct = (
                        100.0 * (len(cart_feats) - len(gfrm_feats)) / len(cart_feats)
                        if len(cart_feats) > 0 else 0.0)

                    all_rows.append({
                        "dataset": ds_name,
                        "seed": seed,
                        "cost_config": cost_name,
                        "cart_acc": cart_acc,
                        "gfrm_acc": gfrm_acc,
                        "acc_diff": gfrm_acc - cart_acc,
                        "cart_unique_feats": len(cart_feats),
                        "gfrm_unique_feats": len(gfrm_feats),
                        "feat_reduction_pct": feat_reduction_pct,
                        "cart_global_cost": cart_global_cost,
                        "gfrm_global_cost": gfrm_global_cost,
                        "cost_reduction_pct": cost_reduction_pct,
                    })
                print("OK")
            except Exception as e:
                print(f"FAILED: {e}")

    # Save raw
    raw_path = EXP_DIR / "cost_config_results.json"
    with open(raw_path, "w") as f:
        json.dump(all_rows, f, indent=2)
    print(f"\nRaw results saved to {raw_path}")

    # Summary
    df = pd.DataFrame(all_rows)
    summary = (df.groupby(["dataset", "cost_config"])
                 .agg(
                     cart_acc_mean=("cart_acc", "mean"),
                     gfrm_acc_mean=("gfrm_acc", "mean"),
                     acc_diff_mean=("acc_diff", "mean"),
                     feat_red_mean=("feat_reduction_pct", "mean"),
                     feat_red_std=("feat_reduction_pct", "std"),
                     cost_red_mean=("cost_reduction_pct", "mean"),
                     cost_red_std=("cost_reduction_pct", "std"),
                     cart_cost_mean=("cart_global_cost", "mean"),
                     gfrm_cost_mean=("gfrm_global_cost", "mean"),
                 )
                 .reset_index())
    csv_path = EXP_DIR / "cost_config_summary.csv"
    summary.to_csv(csv_path, index=False)
    print(f"Summary saved to {csv_path}")

    # Print Table 5 draft
    print("\n--- Table 5 Draft (Cost Reduction across configurations) ---")
    for ds in ["Synthetic","BreastCancer","Diabetes","Heart","Adult","German","Bank"]:
        for cc in ["Uniform","Domain","LogNormal"]:
            row = summary[(summary.dataset==ds) & (summary.cost_config==cc)]
            if len(row) > 0:
                r = row.iloc[0]
                print(f"  {ds:15s} | {cc:10s} | Cost Red: {r.cost_red_mean:5.1f}% "
                      f"| Feat Red: {r.feat_red_mean:5.1f}% | ΔAcc: {r.acc_diff_mean:+.4f}")
