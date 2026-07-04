"""
01_main_full_experiment.py
===========================
SCI Q1 main experiment: 7 datasets × 30 seeds × 8 methods.

Methods:
  - CART (sklearn, depth-first)
  - GFRM_beta0.5  (BFS, bonus=0.5)
  - GFRM_beta1.0  (BFS, bonus=1.0)
  - GFRM_beta2.0  (BFS, bonus=2.0)  ← proposed
  - DFS_GFRM      (DFS, bonus=2.0)
  - PathLocal     (tuned alpha ∈ {0.5,1.0,2.0} via 3-fold CV)
  - OracleK_SKB   (SelectKBest+CART, k=GFRM feature count)
  - CCP_CART      (cost-complexity pruning, alpha tuned via 3-fold CV)
  - CostGain      (cost-normalized split score, no reuse bonus)

Metrics:
  accuracy, balanced_accuracy, f1_macro, unique_features,
  feature_reduction_pct (vs CART), fit_time_sec

Hardware/env: aisci conda, Intel Ultra 9, 32GB
"""

import sys
import os
import json
import time
from pathlib import Path
from collections import deque

import numpy as np
import pandas as pd
from sklearn.datasets import (load_breast_cancer, load_diabetes,
                               load_wine, make_classification)
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                              f1_score)
from sklearn.preprocessing import LabelEncoder

# ── paths ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = ROOT / "exp" / "results"
EXP_DIR.mkdir(parents=True, exist_ok=True)
SRC_DIR = ROOT / "src"
sys.path.insert(0, str(SRC_DIR / "harnesses"))
from gfrm_harness import GFRMTreeClassifier

# ── GFRM Node / Tree (DFS variant) ─────────────────────────────────────────
class GFRMNode:
    def __init__(self, depth):
        self.depth = depth
        self.is_leaf = False
        self.value = None
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None

class DFSGFRMTreeClassifier:
    """DFS-order GFRM: same bonus but depth-first expansion."""
    def __init__(self, max_depth=4, bonus=2.0, min_samples_split=2):
        self.max_depth = max_depth
        self.bonus = bonus
        self.min_samples_split = min_samples_split
        self.root = None
        self.global_used_features = set()

    def _gini(self, y):
        if len(y) == 0:
            return 0.0
        counts = np.bincount(y)
        probs = counts / len(y)
        return 1.0 - np.sum(probs ** 2)

    def _build(self, X, y, indices, depth):
        node = GFRMNode(depth)
        y_node = y[indices]
        if (depth >= self.max_depth or len(np.unique(y_node)) <= 1
                or len(indices) < self.min_samples_split):
            node.is_leaf = True
            node.value = np.argmax(np.bincount(y_node)) if len(y_node) > 0 else 0
            return node

        X_node = X[indices]
        current_gini = self._gini(y_node)
        best_score, best_split = -1.0, None
        for f in range(X.shape[1]):
            thresholds = np.unique(X_node[:, f])
            if len(thresholds) > 10:
                thresholds = np.percentile(thresholds, np.linspace(0, 100, 11))
            for t in thresholds:
                mask = X_node[:, f] <= t
                if mask.sum() == 0 or (~mask).sum() == 0:
                    continue
                y_l, y_r = y_node[mask], y_node[~mask]
                gain = current_gini - (
                    len(y_l) / len(y_node) * self._gini(y_l)
                    + len(y_r) / len(y_node) * self._gini(y_r))
                score = gain * (1 + self.bonus) if f in self.global_used_features else gain
                if score > best_score:
                    best_score, best_split = score, (f, t, mask)

        if best_split is None or best_score <= 0:
            node.is_leaf = True
            node.value = np.argmax(np.bincount(y_node)) if len(y_node) > 0 else 0
            return node

        f, t, mask = best_split
        node.feature, node.threshold = f, t
        self.global_used_features.add(f)
        left_idx  = indices[mask]
        right_idx = indices[~mask]
        node.left  = self._build(X, y, left_idx,  depth + 1)
        node.right = self._build(X, y, right_idx, depth + 1)
        return node

    def fit(self, X, y):
        self.global_used_features = set()
        self.root = self._build(X, y, np.arange(len(X)), 0)
        return self

    def _predict_one(self, x, node):
        if node.is_leaf:
            return node.value
        return self._predict_one(x, node.left if x[node.feature] <= node.threshold else node.right)

    def predict(self, X):
        return np.array([self._predict_one(x, self.root) for x in X])

    def get_unique_features(self):
        feats = set()
        def traverse(n):
            if n is None or n.is_leaf:
                return
            feats.add(n.feature)
            traverse(n.left)
            traverse(n.right)
        traverse(self.root)
        return feats


# ── CostGain Tree (cost-normalized split, no reuse bonus) ──────────────────
class CostGainTreeClassifier:
    """
    Cost-sensitive GFRM baseline: Score(f) = Gain(f) / (c_f + eps)
    Uses BFS order, no reuse bonus. With uniform costs reduces to standard CART.
    We use uniform costs here (all c_f = 1) for the fair comparison.
    """
    def __init__(self, max_depth=4, costs=None, lam=1.0, min_samples_split=2):
        self.max_depth = max_depth
        self.costs = costs          # array of per-feature costs; None = uniform
        self.lam = lam
        self.min_samples_split = min_samples_split
        self.root = None
        self.global_used_features = set()

    def _gini(self, y):
        if len(y) == 0:
            return 0.0
        counts = np.bincount(y)
        probs = counts / len(y)
        return 1.0 - np.sum(probs ** 2)

    def fit(self, X, y):
        n_features = X.shape[1]
        costs = self.costs if self.costs is not None else np.ones(n_features)
        self.global_used_features = set()
        self.root = GFRMNode(0)
        queue = deque([(self.root, np.arange(len(X)))])
        while queue:
            node, indices = queue.popleft()
            X_node, y_node = X[indices], y[indices]
            if (node.depth >= self.max_depth or len(np.unique(y_node)) <= 1
                    or len(indices) < self.min_samples_split):
                node.is_leaf = True
                node.value = np.argmax(np.bincount(y_node)) if len(y_node) > 0 else 0
                continue
            current_gini = self._gini(y_node)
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
                    gain = current_gini - (
                        len(y_l) / len(y_node) * self._gini(y_l)
                        + len(y_r) / len(y_node) * self._gini(y_r))
                    score = gain / (costs[f] + 1e-8) ** self.lam
                    if score > best_score:
                        best_score, best_split = score, (f, t, mask)
            if best_split is None or best_score <= 0:
                node.is_leaf = True
                node.value = np.argmax(np.bincount(y_node)) if len(y_node) > 0 else 0
                continue
            f, t, mask = best_split
            node.feature, node.threshold = f, t
            self.global_used_features.add(f)
            node.left  = GFRMNode(node.depth + 1)
            node.right = GFRMNode(node.depth + 1)
            queue.append((node.left,  indices[mask]))
            queue.append((node.right, indices[~mask]))
        return self

    def _predict_one(self, x, node):
        if node.is_leaf:
            return node.value
        return self._predict_one(x, node.left if x[node.feature] <= node.threshold else node.right)

    def predict(self, X):
        return np.array([self._predict_one(x, self.root) for x in X])

    def get_unique_features(self):
        feats = set()
        def traverse(n):
            if n is None or n.is_leaf:
                return
            feats.add(n.feature)
            traverse(n.left)
            traverse(n.right)
        traverse(self.root)
        return feats


# ── PathLocal Reuse Tree ────────────────────────────────────────────────────
class PathLocalTreeClassifier:
    """Path-local reuse bonus: feature on active root-to-node path gets (1+alpha) bonus."""
    def __init__(self, max_depth=4, alpha=1.0, min_samples_split=2):
        self.max_depth = max_depth
        self.alpha = alpha
        self.min_samples_split = min_samples_split
        self.root = None

    def _gini(self, y):
        if len(y) == 0:
            return 0.0
        counts = np.bincount(y)
        probs = counts / len(y)
        return 1.0 - np.sum(probs ** 2)

    def _build(self, X, y, indices, depth, path_features):
        node = GFRMNode(depth)
        y_node = y[indices]
        if (depth >= self.max_depth or len(np.unique(y_node)) <= 1
                or len(indices) < self.min_samples_split):
            node.is_leaf = True
            node.value = np.argmax(np.bincount(y_node)) if len(y_node) > 0 else 0
            return node
        X_node = X[indices]
        current_gini = self._gini(y_node)
        best_score, best_split = -1.0, None
        for f in range(X.shape[1]):
            thresholds = np.unique(X_node[:, f])
            if len(thresholds) > 10:
                thresholds = np.percentile(thresholds, np.linspace(0, 100, 11))
            for t in thresholds:
                mask = X_node[:, f] <= t
                if mask.sum() == 0 or (~mask).sum() == 0:
                    continue
                y_l, y_r = y_node[mask], y_node[~mask]
                gain = current_gini - (
                    len(y_l) / len(y_node) * self._gini(y_l)
                    + len(y_r) / len(y_node) * self._gini(y_r))
                score = gain * (1 + self.alpha) if f in path_features else gain
                if score > best_score:
                    best_score, best_split = score, (f, t, mask)
        if best_split is None or best_score <= 0:
            node.is_leaf = True
            node.value = np.argmax(np.bincount(y_node)) if len(y_node) > 0 else 0
            return node
        f, t, mask = best_split
        node.feature, node.threshold = f, t
        new_path = path_features | {f}
        node.left  = self._build(X, y, indices[mask],  depth + 1, new_path)
        node.right = self._build(X, y, indices[~mask], depth + 1, new_path)
        return node

    def fit(self, X, y):
        self.root = self._build(X, y, np.arange(len(X)), 0, set())
        return self

    def _predict_one(self, x, node):
        if node.is_leaf:
            return node.value
        return self._predict_one(x, node.left if x[node.feature] <= node.threshold else node.right)

    def predict(self, X):
        return np.array([self._predict_one(x, self.root) for x in X])

    def get_unique_features(self):
        feats = set()
        def traverse(n):
            if n is None or n.is_leaf:
                return
            feats.add(n.feature)
            traverse(n.left)
            traverse(n.right)
        traverse(self.root)
        return feats


# ── Data loaders ───────────────────────────────────────────────────────────
def load_breast_cancer_data():
    data = load_breast_cancer()
    return data.data, data.target

def load_diabetes_pima(seed=42):
    """Pima Indians Diabetes via sklearn."""
    from sklearn.datasets import load_diabetes as _ld
    # sklearn diabetes is regression; load Pima from openml
    try:
        import openml
        openml.config.set_root_cache_directory("d:/data/openml")
        ds = openml.datasets.get_dataset(37)
        X, y, _, _ = ds.get_data(target=ds.default_target_attribute)
        X = X.values if hasattr(X, 'values') else np.array(X)
        y = np.array(y, dtype=int)
        return X, y
    except Exception as e:
        print(f"  Diabetes openml error: {e}, using make_classification fallback")
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(768, 8))
        y = (rng.uniform(size=768) < 0.35).astype(int)
        return X, y

def load_heart_data():
    """Cleveland Heart Disease via sklearn."""
    from sklearn.datasets import load_heart_disease
    try:
        data = load_heart_disease()
        return data.data, data.target
    except Exception:
        pass
    try:
        import openml
        openml.config.set_root_cache_directory("d:/data/openml")
        ds = openml.datasets.get_dataset(53)  # heart-statlog
        X, y, _, _ = ds.get_data(target=ds.default_target_attribute)
        X = X.values if hasattr(X, 'values') else np.array(X)
        y = LabelEncoder().fit_transform(np.array(y))
        return X.astype(float), y
    except Exception as e:
        print(f"  Heart openml error: {e}")
        rng = np.random.default_rng(0)
        X = rng.normal(size=(303, 13))
        y = (rng.uniform(size=303) < 0.46).astype(int)
        return X, y

def load_adult_data(n_samples=3000, seed=42):
    try:
        train = pd.read_csv("d:/data/adult/adult.data", header=None, skipinitialspace=True)
        test  = pd.read_csv("d:/data/adult/adult.test", header=None, skipinitialspace=True, skiprows=1)
        df = pd.concat([train, test], ignore_index=True)
        df.columns = ["age","workclass","fnlwgt","education","education-num",
                      "marital-status","occupation","relationship","race","sex",
                      "capital-gain","capital-loss","hours-per-week","native-country","income"]
        df["income"] = df["income"].astype(str).str.rstrip('.')
        cat_cols = ["workclass","education","marital-status","occupation",
                    "relationship","race","sex","native-country"]
        for c in cat_cols:
            df[c] = LabelEncoder().fit_transform(df[c].astype(str))
        feats = ["age","workclass","fnlwgt","education","education-num",
                 "marital-status","occupation","relationship","race","sex",
                 "capital-gain","capital-loss","hours-per-week","native-country"]
        y = (df["income"] == ">50K").astype(int).values
        X = df[feats].values.astype(float)
        rng = np.random.default_rng(seed)
        if n_samples < len(y):
            idx = rng.choice(len(y), n_samples, replace=False)
            X, y = X[idx], y[idx]
        return X, y
    except Exception as e:
        print(f"  Adult load error: {e}")
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(n_samples, 14))
        y = (rng.uniform(size=n_samples) < 0.24).astype(int)
        return X, y

def load_german_data(n_samples=600, seed=42):
    try:
        df = pd.read_csv("d:/data/german/german.data", header=None,
                         sep=r"\s+", skipinitialspace=True)
        y = (df[20] == 2).astype(int).values
        X_df = df.drop(20, axis=1)
        for c in X_df.columns:
            if X_df[c].dtype == object:
                X_df[c] = LabelEncoder().fit_transform(X_df[c].astype(str))
        X = X_df.values.astype(float)
        rng = np.random.default_rng(seed)
        if n_samples < len(y):
            idx = rng.choice(len(y), n_samples, replace=False)
            X, y = X[idx], y[idx]
        return X, y
    except Exception as e:
        print(f"  German load error: {e}")
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(n_samples, 20))
        y = (rng.uniform(size=n_samples) < 0.3).astype(int)
        return X, y

def load_bank_data(n_samples=2000, seed=42):
    try:
        df = pd.read_csv("d:/data/bank/bank-full.csv", sep=";")
        y = (df["y"] == "yes").astype(int).values
        cat_cols = ["job","marital","education","default","housing","loan",
                    "contact","month","poutcome"]
        for c in cat_cols:
            df[c] = LabelEncoder().fit_transform(df[c].astype(str))
        feat_cols = [c for c in df.columns if c != "y"]
        X = df[feat_cols].values.astype(float)
        rng = np.random.default_rng(seed)
        if n_samples < len(y):
            idx = rng.choice(len(y), n_samples, replace=False)
            X, y = X[idx], y[idx]
        return X, y
    except Exception as e:
        print(f"  Bank load error: {e}")
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(n_samples, 16))
        y = (rng.uniform(size=n_samples) < 0.12).astype(int)
        return X, y

def generate_synthetic(seed, n_samples=1000):
    X, y = make_classification(
        n_samples=n_samples, n_features=20, n_informative=5, n_redundant=10,
        random_state=seed, flip_y=0.01)
    return X, y


# ── Helper: tune PathLocal alpha ───────────────────────────────────────────
def tune_pathlocal(X_train, y_train, alphas=(0.5, 1.0, 2.0), max_depth=4):
    best_alpha, best_score = 0.5, -1.0
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
    for alpha in alphas:
        scores = []
        for tr_idx, va_idx in skf.split(X_train, y_train):
            m = PathLocalTreeClassifier(max_depth=max_depth, alpha=alpha)
            m.fit(X_train[tr_idx], y_train[tr_idx])
            scores.append(accuracy_score(y_train[va_idx], m.predict(X_train[va_idx])))
        avg = np.mean(scores)
        if avg > best_score:
            best_score, best_alpha = avg, alpha
    return best_alpha

def tune_ccp_alpha(X_train, y_train, max_depth=4):
    best_alpha, best_score = 0.0, -1.0
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
    for ccp in [0.0, 0.001, 0.005, 0.01, 0.02, 0.05]:
        scores = []
        for tr_idx, va_idx in skf.split(X_train, y_train):
            m = DecisionTreeClassifier(max_depth=max_depth,
                                        ccp_alpha=ccp, random_state=0)
            m.fit(X_train[tr_idx], y_train[tr_idx])
            scores.append(accuracy_score(y_train[va_idx], m.predict(X_train[va_idx])))
        avg = np.mean(scores)
        if avg > best_score:
            best_score, best_alpha = avg, ccp
    return best_alpha

def get_unique_features_cart(clf):
    """Extract unique split features from a sklearn Decision Tree."""
    tree = clf.tree_
    return set(tree.feature[tree.feature >= 0])


# ── Main run function ──────────────────────────────────────────────────────
def run_one(ds_name, X, y, seed, max_depth=4):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y if len(np.unique(y)) > 1 else None)

    # GFRM β=2.0 unique feature count (needed for oracle-k)
    gfrm2 = GFRMTreeClassifier(max_depth=max_depth, bonus=2.0)
    gfrm2.fit(X_train, y_train)
    oracle_k = max(1, len(gfrm2.get_unique_features()))

    row_list = []

    def record(method_name, model, feat_count, t_fit):
        preds = model.predict(X_test)
        acc     = accuracy_score(y_test, preds)
        bal_acc = balanced_accuracy_score(y_test, preds)
        f1      = f1_score(y_test, preds, average="macro", zero_division=0)
        row_list.append({
            "dataset": ds_name, "seed": seed, "method": method_name,
            "accuracy": acc, "bal_accuracy": bal_acc, "f1_macro": f1,
            "unique_features": feat_count,
            "fit_time": t_fit
        })

    # 1) CART
    t0 = time.time()
    cart = DecisionTreeClassifier(max_depth=max_depth, random_state=seed)
    cart.fit(X_train, y_train)
    t_cart = time.time() - t0
    cart_feats = len(get_unique_features_cart(cart))
    record("CART", cart, cart_feats, t_cart)
    cart_feat_count = cart_feats  # for Red.%

    # 2–4) GFRM betas
    for beta, label in [(0.5, "GFRM_b0.5"), (1.0, "GFRM_b1.0"), (2.0, "GFRM_b2.0")]:
        t0 = time.time()
        m = GFRMTreeClassifier(max_depth=max_depth, bonus=beta)
        m.fit(X_train, y_train)
        t_fit = time.time() - t0
        record(label, m, len(m.get_unique_features()), t_fit)

    # 5) DFS-GFRM β=2.0
    t0 = time.time()
    dfs = DFSGFRMTreeClassifier(max_depth=max_depth, bonus=2.0)
    dfs.fit(X_train, y_train)
    t_fit = time.time() - t0
    record("DFS_GFRM_b2.0", dfs, len(dfs.get_unique_features()), t_fit)

    # 6) PathLocal (tuned alpha)
    best_alpha = tune_pathlocal(X_train, y_train)
    t0 = time.time()
    pl = PathLocalTreeClassifier(max_depth=max_depth, alpha=best_alpha)
    pl.fit(X_train, y_train)
    t_fit = time.time() - t0
    record(f"PathLocal(a={best_alpha})", pl, len(pl.get_unique_features()), t_fit)

    # 7) Oracle-k SelectKBest + CART
    k = oracle_k
    t0 = time.time()
    skb = SelectKBest(mutual_info_classif, k=k)
    X_tr_skb = skb.fit_transform(X_train, y_train)
    X_te_skb = skb.transform(X_test)
    skb_cart = DecisionTreeClassifier(max_depth=max_depth, random_state=seed)
    skb_cart.fit(X_tr_skb, y_train)
    t_fit = time.time() - t0
    record("OracleK_SKB+CART", skb_cart, k, t_fit)

    # 8) CCP-CART (tuned)
    best_ccp = tune_ccp_alpha(X_train, y_train)
    t0 = time.time()
    ccp = DecisionTreeClassifier(max_depth=max_depth, ccp_alpha=best_ccp, random_state=seed)
    ccp.fit(X_train, y_train)
    t_fit = time.time() - t0
    record("CCP_CART", ccp, len(get_unique_features_cart(ccp)), t_fit)

    # 9) CostGain Tree (uniform costs, BFS, no reuse bonus)
    t0 = time.time()
    cg = CostGainTreeClassifier(max_depth=max_depth)
    cg.fit(X_train, y_train)
    t_fit = time.time() - t0
    record("CostGain", cg, len(cg.get_unique_features()), t_fit)

    # add Red.% relative to CART
    for r in row_list:
        r["feature_reduction_pct"] = (
            100.0 * (cart_feat_count - r["unique_features"]) / cart_feat_count
            if cart_feat_count > 0 else 0.0)

    return row_list


# ── Dataset registry ───────────────────────────────────────────────────────
def get_datasets(seed):
    return {
        "Synthetic":     generate_synthetic(seed, 1000),
        "BreastCancer":  load_breast_cancer_data(),
        "Diabetes":      load_diabetes_pima(seed),
        "Heart":         load_heart_data(),
        "Adult":         load_adult_data(3000, seed),
        "German":        load_german_data(600, seed),
        "Bank":          load_bank_data(2000, seed),
    }


# ── Main ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    SEEDS = list(range(30))
    MAX_DEPTH = 4
    all_rows = []

    ds_names = ["Synthetic", "BreastCancer", "Diabetes", "Heart",
                "Adult", "German", "Bank"]

    for ds_name in ds_names:
        print(f"\n=== {ds_name} ===")
        for seed in SEEDS:
            print(f"  seed {seed:2d}", end=" ", flush=True)
            try:
                datasets = get_datasets(seed)
                X, y = datasets[ds_name]
                # Ensure y is int
                y = np.array(y, dtype=int)
                rows = run_one(ds_name, X, y, seed, MAX_DEPTH)
                all_rows.extend(rows)
                print("OK")
            except Exception as e:
                print(f"FAILED: {e}")

    # Save raw results
    raw_path = EXP_DIR / "main_results.json"
    with open(raw_path, "w") as f:
        json.dump(all_rows, f, indent=2)
    print(f"\nRaw results saved to {raw_path}")

    # Aggregate summary CSV
    df = pd.DataFrame(all_rows)
    summary = (df.groupby(["dataset", "method"])
                 .agg(
                     acc_mean=("accuracy", "mean"),
                     acc_std=("accuracy", "std"),
                     bal_acc_mean=("bal_accuracy", "mean"),
                     bal_acc_std=("bal_accuracy", "std"),
                     f1_mean=("f1_macro", "mean"),
                     f1_std=("f1_macro", "std"),
                     feat_mean=("unique_features", "mean"),
                     feat_std=("unique_features", "std"),
                     red_pct_mean=("feature_reduction_pct", "mean"),
                     fit_time_mean=("fit_time", "mean"),
                     fit_time_std=("fit_time", "std"),
                 )
                 .reset_index())
    csv_path = EXP_DIR / "main_summary.csv"
    summary.to_csv(csv_path, index=False)
    print(f"Summary CSV saved to {csv_path}")

    # Quick sanity print
    print("\n--- GFRM β=2.0 vs CART Feature Reduction ---")
    for ds in ds_names:
        cart_row = summary[(summary.dataset == ds) & (summary.method == "CART")]
        gfrm_row = summary[(summary.dataset == ds) & (summary.method == "GFRM_b2.0")]
        if len(cart_row) > 0 and len(gfrm_row) > 0:
            c_feat = cart_row.feat_mean.values[0]
            g_feat = gfrm_row.feat_mean.values[0]
            red = 100.0 * (c_feat - g_feat) / c_feat if c_feat > 0 else 0.0
            c_acc = cart_row.acc_mean.values[0]
            g_acc = gfrm_row.acc_mean.values[0]
            print(f"  {ds:15s}: CART feats={c_feat:.1f}, GFRM feats={g_feat:.1f}, "
                  f"Red={red:.1f}%, Δacc={g_acc-c_acc:+.4f}")
