"""
ESWA Comprehensive Experiment Suite for GFRM Paper
====================================================
Covers all items from worktodo.md:
  - 7 datasets (4 original + Diabetes, BreastCancer, Heart)
  - 30 seeds
  - Baselines: CART, PathLocal(tuned), CostGain, SelectKBest+CART, CCP-CART, DFS-GFRM, BFS-GFRM
  - Metrics: Accuracy, Balanced Acc, AUC, F1, Precision, Recall
  - Feature costs: uniform, random heterogeneous, domain-inspired
  - DFS vs BFS comparison
  - Within-level order sensitivity
  - Bootstrap CI + non-inferiority test
  - Holm-Bonferroni correction
  - Rank-biserial correlation effect size
  - Extended depth ablation (all datasets, depth 2-8)
  - Full-data Adult + Bank
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from collections import deque, defaultdict
import time
from scipy import stats
from sklearn.datasets import load_breast_cancer
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (roc_auc_score, f1_score, balanced_accuracy_score,
                              precision_score, recall_score, accuracy_score)
from sklearn.preprocessing import LabelEncoder

PKG_DIR = Path(__file__).resolve().parent.parent
EXP_DIR = PKG_DIR / "exp"
EXP_DIR.mkdir(exist_ok=True)

SEEDS = list(range(30))  # 30 seeds
MAX_DEPTH = 4
BETAS = [0.0, 0.5, 1.0, 2.0]

# ──────────────────────────────────────────────────────────────────────────────
# Data loading
# ──────────────────────────────────────────────────────────────────────────────

import sys
sys.path.insert(0, str(PKG_DIR / "exp"))
from data_loader import (
    load_breast_cancer_data,
    load_diabetes_pima,
    load_heart_statlog,
    load_adult_data,
    load_german_data,
    load_bank_data,
    generate_synthetic
)

def load_datasets():
    return {
        "Synthetic":    generate_synthetic(42, 1000),
        "BreastCancer": load_breast_cancer_data(),
        "Diabetes":     load_diabetes_pima(42),
        "Heart":        load_heart_statlog(42),
        "Adult":        load_adult_data(50000, 42),
        "German":       load_german_data(1000, 42),
        "Bank":         load_bank_data(50000, 42),
    }


# ──────────────────────────────────────────────────────────────────────────────
# GFRM Core (BFS)
# ──────────────────────────────────────────────────────────────────────────────

def find_best_split(X, y, feat_bonus, feature_costs=None, lambda_cost=0.0):
    """Find best split using GFRM score. Optimized with inlined fast binary Gini counting."""
    best_gain = -1.0
    best_feat = None
    best_thresh = None
    n_features = X.shape[1]
    if feature_costs is None:
        feature_costs = np.ones(n_features)
        
    u_labels = np.unique(y)
    if len(u_labels) <= 1:
        return None, None, 0.0
    label1 = u_labels[0]
    
    def gini_fast(v):
        nv = len(v)
        if nv == 0: return 0.0
        p0 = np.sum(v == label1) / nv
        p1 = 1.0 - p0
        return 1.0 - (p0**2 + p1**2)
        
    gini_y = gini_fast(y)
    n_samples = len(y)
        
    for f in range(n_features):
        vals = X[:, f]
        if len(np.unique(vals)) < 2:
            continue
        # Use 10 percentiles search for efficiency and consistency
        thresholds = np.percentile(vals, np.linspace(0, 100, 10))
        for t in thresholds:
            mask = vals <= t
            if mask.sum() == 0 or (~mask).sum() == 0:
                continue
            y_l = y[mask]
            y_r = y[~mask]
            raw = gini_y - (len(y_l)/n_samples)*gini_fast(y_l) - (len(y_r)/n_samples)*gini_fast(y_r)
            
            bonus = feat_bonus.get(f, 1.0)
            # cost-aware extension
            cost_penalty = (feature_costs[f] + 1e-8) ** lambda_cost
            score = raw * bonus / cost_penalty
            if score > best_gain:
                best_gain = score
                best_feat = f
                best_thresh = t
    return best_feat, best_thresh, best_gain


class GFRMTree:
    """BFS GFRM decision tree."""
    def __init__(self, max_depth=4, beta=1.0, feature_costs=None,
                 lambda_cost=0.0, shuffle_within_level=False, rng=None):
        self.max_depth = max_depth
        self.beta = beta
        self.feature_costs = feature_costs
        self.lambda_cost = lambda_cost
        self.shuffle_within_level = shuffle_within_level
        self.rng = rng or np.random.default_rng(42)

    def fit(self, X, y):
        n_feat = X.shape[1]
        fc = self.feature_costs if self.feature_costs is not None else np.ones(n_feat)

        # Node structure: dict with keys split_feat, split_thresh, left, right, label, depth
        self.nodes_ = {}
        self.global_features_ = set()

        node_id = 0
        root = {"id": 0, "depth": 0, "indices": np.arange(len(y)), "label": None}
        self.nodes_[0] = root
        node_id = 1

        queue = deque([0])
        while queue:
            # Collect entire level
            level_nodes = []
            next_queue = deque()

            # Extract one level at a time (BFS level-by-level)
            level_size = len(queue)
            for _ in range(level_size):
                nid = queue.popleft()
                level_nodes.append(nid)

            if self.shuffle_within_level:
                self.rng.shuffle(level_nodes)

            for nid in level_nodes:
                node = self.nodes_[nid]
                idx = node["indices"]
                depth = node["depth"]
                y_node = y[idx]

                # Stopping criteria
                unique_labels = np.unique(y_node)
                if (depth >= self.max_depth or len(unique_labels) == 1
                        or len(idx) < 2):
                    node["label"] = unique_labels[np.argmax(
                        [np.sum(y_node == lbl) for lbl in unique_labels])]
                    node["split_feat"] = None
                    continue

                # Build feat_bonus from global set
                feat_bonus = {f: (1.0 + self.beta) for f in self.global_features_}
                # Default bonus for non-global features is 1.0 (handled in find_best_split)
                feat_bonus_full = defaultdict(lambda: 1.0, feat_bonus)

                best_f, best_t, best_g = find_best_split(
                    X[idx], y_node, feat_bonus_full, fc, self.lambda_cost)

                if best_f is None or best_g <= 0:
                    node["label"] = unique_labels[np.argmax(
                        [np.sum(y_node == lbl) for lbl in unique_labels])]
                    node["split_feat"] = None
                    continue

                self.global_features_.add(best_f)
                node["split_feat"] = best_f
                node["split_thresh"] = best_t
                mask = X[idx, best_f] <= best_t

                left_id = node_id
                node_id += 1
                right_id = node_id
                node_id += 1

                self.nodes_[left_id] = {
                    "id": left_id, "depth": depth + 1,
                    "indices": idx[mask], "label": None}
                self.nodes_[right_id] = {
                    "id": right_id, "depth": depth + 1,
                    "indices": idx[~mask], "label": None}
                node["left"] = left_id
                node["right"] = right_id

                next_queue.append(left_id)
                next_queue.append(right_id)

            queue = next_queue

        return self

    def _predict_one(self, x, node_id=0):
        node = self.nodes_[node_id]
        if node.get("split_feat") is None:
            return node["label"]
        if x[node["split_feat"]] <= node["split_thresh"]:
            return self._predict_one(x, node["left"])
        else:
            return self._predict_one(x, node["right"])

    def predict(self, X):
        return np.array([self._predict_one(x) for x in X])

    def predict_proba(self, X, classes=None):
        # Collect leaf distributions
        preds = self.predict(X)
        if classes is None:
            classes = sorted(set(preds))
        proba = np.zeros((len(X), len(classes)))
        for i, p in enumerate(preds):
            proba[i, classes.index(p)] = 1.0
        return proba

    @property
    def n_global_features(self):
        return len(self.global_features_)


class DFSGFRMTree:
    """DFS GFRM decision tree (same global set, depth-first order)."""
    def __init__(self, max_depth=4, beta=1.0, feature_costs=None, lambda_cost=0.0):
        self.max_depth = max_depth
        self.beta = beta
        self.feature_costs = feature_costs
        self.lambda_cost = lambda_cost
        self.global_features_ = set()

    def _build(self, X, y, depth):
        n_feat = X.shape[1]
        fc = self.feature_costs if self.feature_costs is not None else np.ones(n_feat)
        unique_labels = np.unique(y)
        majority = unique_labels[np.argmax([np.sum(y == lbl) for lbl in unique_labels])]
        if depth >= self.max_depth or len(unique_labels) == 1 or len(y) < 2:
            return {"label": majority, "split_feat": None}
        feat_bonus = defaultdict(lambda: 1.0,
                                 {f: (1.0 + self.beta) for f in self.global_features_})
        best_f, best_t, best_g = find_best_split(X, y, feat_bonus, fc, self.lambda_cost)
        if best_f is None or best_g <= 0:
            return {"label": majority, "split_feat": None}
        self.global_features_.add(best_f)
        mask = X[:, best_f] <= best_t
        return {
            "split_feat": best_f, "split_thresh": best_t,
            "left": self._build(X[mask], y[mask], depth + 1),
            "right": self._build(X[~mask], y[~mask], depth + 1),
        }

    def fit(self, X, y):
        self.global_features_ = set()
        self.tree_ = self._build(X, y, 0)
        return self

    def _predict_one(self, x, node):
        if node.get("split_feat") is None:
            return node["label"]
        if x[node["split_feat"]] <= node["split_thresh"]:
            return self._predict_one(x, node["left"])
        else:
            return self._predict_one(x, node["right"])

    def predict(self, X):
        return np.array([self._predict_one(x, self.tree_) for x in X])

    @property
    def n_global_features(self):
        return len(self.global_features_)


# ──────────────────────────────────────────────────────────────────────────────
# PathLocal baseline (tuned alpha)
# ──────────────────────────────────────────────────────────────────────────────

class PathLocalTree:
    """Path-local reuse: bonus α for features already on current root-to-node path."""
    def __init__(self, max_depth=4, alpha=1.0):
        self.max_depth = max_depth
        self.alpha = alpha
        self.global_features_ = set()

    def _build(self, X, y, depth, path_features):
        unique_labels = np.unique(y)
        majority = unique_labels[np.argmax([np.sum(y == lbl) for lbl in unique_labels])]
        if depth >= self.max_depth or len(unique_labels) == 1 or len(y) < 2:
            return {"label": majority, "split_feat": None}
        feat_bonus = defaultdict(lambda: 1.0,
                                 {f: (1.0 + self.alpha) for f in path_features})
        best_f, best_t, best_g = find_best_split(X, y, feat_bonus)
        if best_f is None or best_g <= 0:
            return {"label": majority, "split_feat": None}
        self.global_features_.add(best_f)
        mask = X[:, best_f] <= best_t
        new_path = path_features | {best_f}
        return {
            "split_feat": best_f, "split_thresh": best_t,
            "left": self._build(X[mask], y[mask], depth + 1, new_path),
            "right": self._build(X[~mask], y[~mask], depth + 1, new_path),
        }

    def fit(self, X, y):
        self.global_features_ = set()
        self.tree_ = self._build(X, y, 0, set())
        return self

    def _predict_one(self, x, node):
        if node.get("split_feat") is None:
            return node["label"]
        if x[node["split_feat"]] <= node["split_thresh"]:
            return self._predict_one(x, node["left"])
        else:
            return self._predict_one(x, node["right"])

    def predict(self, X):
        return np.array([self._predict_one(x, self.tree_) for x in X])

    @property
    def n_global_features(self):
        return len(self.global_features_)


# ──────────────────────────────────────────────────────────────────────────────
# Evaluation helpers
# ──────────────────────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred):
    """Return dict of all classification metrics."""
    classes = sorted(set(y_true))
    avg = "binary" if len(classes) == 2 else "macro"
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, average=avg, zero_division=0),
        "precision": precision_score(y_true, y_pred, average=avg, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=avg, zero_division=0),
    }


def compute_auc(y_true, y_pred):
    """AUC for binary; macro for multiclass."""
    classes = sorted(set(y_true))
    if len(classes) == 2:
        return roc_auc_score(y_true, y_pred)
    return np.nan


def global_feature_count(model):
    """Extract global unique feature count from any model."""
    if hasattr(model, "n_global_features"):
        return model.n_global_features
    if hasattr(model, "tree_"):
        feat_arr = model.tree_.feature
        return int(np.sum(feat_arr >= 0 if hasattr(feat_arr, '__len__')
                          else feat_arr >= 0))
    return np.nan


def cart_global_features(clf):
    """Count unique features used by sklearn CART tree."""
    feat = clf.tree_.feature
    return int(np.sum(np.unique(feat[feat >= 0]).shape))


def expected_path_cost(model, X, feature_costs):
    """Mean acquisition cost over all samples."""
    total = 0.0
    for x in X:
        cost = _path_cost_one(model, x, feature_costs)
        total += cost
    return total / len(X)


def _path_cost_one(model, x, feature_costs):
    """Cost to route one sample through tree."""
    if isinstance(model, GFRMTree):
        node = model.nodes_[0]
        c = 0.0
        while node.get("split_feat") is not None:
            f = node["split_feat"]
            c += feature_costs[f]
            if x[f] <= node["split_thresh"]:
                node = model.nodes_[node["left"]]
            else:
                node = model.nodes_[node["right"]]
        return c
    return 0.0


def provisioning_cost(global_feats_set, feature_costs):
    """Total provisioning cost of the global feature set."""
    return sum(feature_costs[f] for f in global_feats_set)


# ──────────────────────────────────────────────────────────────────────────────
# Feature cost configurations
# ──────────────────────────────────────────────────────────────────────────────

def get_domain_costs(ds_name, feature_names):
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

def get_feature_costs(ds_name, feature_names, mode="uniform", seed=0):
    n_features = len(feature_names)
    if mode == "uniform":
        return np.ones(n_features)
    elif mode == "random":
        rng = np.random.default_rng(seed)
        return rng.uniform(1, 10, size=n_features)
    elif mode == "domain":
        return get_domain_costs(ds_name, feature_names)
    return np.ones(n_features)


# ──────────────────────────────────────────────────────────────────────────────
# E1: Main comparison (30 seeds, 7 datasets, all baselines, multi-metrics)
# ──────────────────────────────────────────────────────────────────────────────

def run_e1_main(datasets):
    print("\n" + "="*70)
    print("E1: Main comparison — 30 seeds × 7 datasets × 7 methods")
    print("="*70)

    results = []
    for ds_name, (X, y, feat_names) in datasets.items():
        n_feats = X.shape[1]
        classes = sorted(set(y))
        print(f"\n  {ds_name} ({X.shape[0]} × {n_feats}, {len(classes)} classes)")

        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            # Subsample large datasets for seed-level controlled comparison
            n_use = min(len(y), {"Adult": 3000, "Bank": 2000}.get(ds_name, len(y)))
            idx = rng.choice(len(y), n_use, replace=False)
            Xs, ys = X[idx], y[idx]
            X_tr, X_te, y_tr, y_te = train_test_split(
                Xs, ys, test_size=0.3, random_state=seed, stratify=ys)

            # --- SelectKBest + CART (k set after GFRM β=1 avg later; use k=5 default)
            # We'll set k dynamically: use avg features of BFS-GFRM β=1 on this fold
            gfrm_ref = GFRMTree(max_depth=MAX_DEPTH, beta=1.0)
            gfrm_ref.fit(X_tr, y_tr)
            k_select = max(2, gfrm_ref.n_global_features)

            # --- CCP-CART (tune ccp_alpha via 3-fold CV)
            cart_base = DecisionTreeClassifier(max_depth=MAX_DEPTH, random_state=seed)
            path = cart_base.cost_complexity_pruning_path(X_tr, y_tr)
            ccp_alphas = path.ccp_alphas[::max(1, len(path.ccp_alphas)//10)]
            best_ccp, best_cv = 0.0, -1
            for alpha in ccp_alphas[:-1]:
                clf = DecisionTreeClassifier(max_depth=MAX_DEPTH,
                                              ccp_alpha=alpha, random_state=seed)
                cv = cross_val_score(clf, X_tr, y_tr, cv=3, scoring="accuracy")
                if cv.mean() > best_cv:
                    best_cv = cv.mean()
                    best_ccp = alpha

            # --- Tuned PathLocal (best alpha via 3-fold CV)
            best_alpha_pl, best_cv_pl = 0.5, -1
            for alpha in [0.5, 1.0, 2.0]:
                scores = []
                for fi in range(3):
                    fold_size = len(X_tr) // 3
                    mask_val = np.zeros(len(X_tr), bool)
                    mask_val[fi*fold_size:(fi+1)*fold_size] = True
                    pl = PathLocalTree(max_depth=MAX_DEPTH, alpha=alpha)
                    pl.fit(X_tr[~mask_val], y_tr[~mask_val])
                    scores.append(accuracy_score(y_tr[mask_val],
                                                  pl.predict(X_tr[mask_val])))
                if np.mean(scores) > best_cv_pl:
                    best_cv_pl = np.mean(scores)
                    best_alpha_pl = alpha

            row_base = {"dataset": ds_name, "seed": seed}

            # ── CART ──
            clf = DecisionTreeClassifier(max_depth=MAX_DEPTH, random_state=seed)
            clf.fit(X_tr, y_tr)
            y_pred = clf.predict(X_te)
            m = compute_metrics(y_te, y_pred)
            m["auc"] = compute_auc(y_te, y_pred)
            m["method"] = "CART"
            m["n_global_feats"] = cart_global_features(clf)
            m["prov_cost_uniform"] = float(m["n_global_feats"])
            results.append({**row_base, **m})

            # ── BFS-GFRM β variants ──
            for beta in BETAS:
                gfrm = GFRMTree(max_depth=MAX_DEPTH, beta=beta,
                                rng=np.random.default_rng(seed))
                gfrm.fit(X_tr, y_tr)
                y_pred = gfrm.predict(X_te)
                m = compute_metrics(y_te, y_pred)
                m["auc"] = compute_auc(y_te, y_pred)
                m["method"] = f"BFS-GFRM_b{beta}"
                m["n_global_feats"] = gfrm.n_global_features
                m["prov_cost_uniform"] = float(gfrm.n_global_features)
                results.append({**row_base, **m})

            # ── DFS-GFRM β=2.0 ──
            dfs = DFSGFRMTree(max_depth=MAX_DEPTH, beta=2.0)
            dfs.fit(X_tr, y_tr)
            y_pred = dfs.predict(X_te)
            m = compute_metrics(y_te, y_pred)
            m["auc"] = compute_auc(y_te, y_pred)
            m["method"] = "DFS-GFRM_b2"
            m["n_global_feats"] = dfs.n_global_features
            m["prov_cost_uniform"] = float(dfs.n_global_features)
            results.append({**row_base, **m})

            # ── PathLocal (tuned alpha) ──
            pl = PathLocalTree(max_depth=MAX_DEPTH, alpha=best_alpha_pl)
            pl.fit(X_tr, y_tr)
            y_pred = pl.predict(X_te)
            m = compute_metrics(y_te, y_pred)
            m["auc"] = compute_auc(y_te, y_pred)
            m["method"] = f"PathLocal_a{best_alpha_pl}"
            m["n_global_feats"] = pl.n_global_features
            m["prov_cost_uniform"] = float(pl.n_global_features)
            results.append({**row_base, **m})

            # ── SelectKBest + CART ──
            selector = SelectKBest(mutual_info_classif, k=k_select)
            X_tr_sel = selector.fit_transform(X_tr, y_tr)
            X_te_sel = selector.transform(X_te)
            clf_sel = DecisionTreeClassifier(max_depth=MAX_DEPTH, random_state=seed)
            clf_sel.fit(X_tr_sel, y_tr)
            y_pred = clf_sel.predict(X_te_sel)
            m = compute_metrics(y_te, y_pred)
            m["auc"] = compute_auc(y_te, y_pred)
            m["method"] = "SelectKBest+CART"
            m["n_global_feats"] = k_select
            m["prov_cost_uniform"] = float(k_select)
            results.append({**row_base, **m})

            # ── CCP-CART ──
            clf_ccp = DecisionTreeClassifier(max_depth=MAX_DEPTH,
                                              ccp_alpha=best_ccp, random_state=seed)
            clf_ccp.fit(X_tr, y_tr)
            y_pred = clf_ccp.predict(X_te)
            m = compute_metrics(y_te, y_pred)
            m["auc"] = compute_auc(y_te, y_pred)
            m["method"] = "CCP-CART"
            m["n_global_feats"] = cart_global_features(clf_ccp)
            m["prov_cost_uniform"] = float(m["n_global_feats"])
            results.append({**row_base, **m})

        print(f"    done ({len(SEEDS)} seeds)")

    df = pd.DataFrame(results)
    out = EXP_DIR / "E1_eswa_main.csv"
    df.to_csv(out, index=False)
    print(f"\n  → Saved {len(df)} rows to {out}")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# E2: Feature cost experiments
# ──────────────────────────────────────────────────────────────────────────────

def run_e2_costs(datasets):
    print("\n" + "="*70)
    print("E2: Feature cost experiments (uniform / random / domain)")
    print("="*70)
    results = []
    for ds_name, (X, y, feat_names) in datasets.items():
        n_feats = X.shape[1]
        print(f"  {ds_name}")
        dom_costs = get_domain_costs(ds_name, feat_names)
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            n_use = min(len(y), {"Adult": 3000, "Bank": 2000}.get(ds_name, len(y)))
            idx = rng.choice(len(y), n_use, replace=False)
            Xs, ys = X[idx], y[idx]
            X_tr, X_te, y_tr, y_te = train_test_split(
                Xs, ys, test_size=0.3, random_state=seed, stratify=ys)

            for cost_mode in ["uniform", "random", "domain"]:
                fc = get_feature_costs(ds_name, feat_names, mode=cost_mode, seed=seed)
                for beta in [0.0, 2.0]:
                    gfrm = GFRMTree(max_depth=MAX_DEPTH, beta=beta,
                                    feature_costs=fc, lambda_cost=0.0,
                                    rng=np.random.default_rng(seed))
                    gfrm.fit(X_tr, y_tr)
                    y_pred = gfrm.predict(X_te)
                    acc = accuracy_score(y_te, y_pred)
                    gfs = gfrm.global_features_
                    prov = provisioning_cost(gfs, fc)
                    path_c = expected_path_cost(gfrm, X_te, fc) if len(X_te) <= 500 else np.nan
                    results.append({
                        "dataset": ds_name, "seed": seed,
                        "cost_mode": cost_mode, "beta": beta,
                        "accuracy": acc,
                        "n_global_feats": len(gfs),
                        "prov_cost": prov,
                        "path_cost": path_c,
                        "eta_cost": acc / max(prov, 1e-8),
                    })

    df = pd.DataFrame(results)
    out = EXP_DIR / "E2_eswa_costs.csv"
    df.to_csv(out, index=False)
    print(f"  → Saved {len(df)} rows to {out}")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# E3: DFS vs BFS comparison
# ──────────────────────────────────────────────────────────────────────────────

def run_e3_dfs_bfs(datasets):
    print("\n" + "="*70)
    print("E3: DFS-GFRM vs BFS-GFRM comparison")
    print("="*70)
    results = []
    for ds_name, (X, y, _) in datasets.items():
        print(f"  {ds_name}")
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            n_use = min(len(y), {"Adult": 3000, "Bank": 2000}.get(ds_name, len(y)))
            idx = rng.choice(len(y), n_use, replace=False)
            Xs, ys = X[idx], y[idx]
            X_tr, X_te, y_tr, y_te = train_test_split(
                Xs, ys, test_size=0.3, random_state=seed, stratify=ys)

            for beta in [0.0, 1.0, 2.0]:
                # CART (beta=0, DFS)
                clf = DecisionTreeClassifier(max_depth=MAX_DEPTH, random_state=seed)
                clf.fit(X_tr, y_tr)
                results.append({
                    "dataset": ds_name, "seed": seed, "beta": beta,
                    "method": "CART",
                    "accuracy": accuracy_score(y_te, clf.predict(X_te)),
                    "n_global_feats": cart_global_features(clf),
                })

                # BFS-GFRM
                bfs = GFRMTree(max_depth=MAX_DEPTH, beta=beta,
                               rng=np.random.default_rng(seed))
                bfs.fit(X_tr, y_tr)
                results.append({
                    "dataset": ds_name, "seed": seed, "beta": beta,
                    "method": "BFS-GFRM",
                    "accuracy": accuracy_score(y_te, bfs.predict(X_te)),
                    "n_global_feats": bfs.n_global_features,
                })

                # DFS-GFRM
                dfs = DFSGFRMTree(max_depth=MAX_DEPTH, beta=beta)
                dfs.fit(X_tr, y_tr)
                results.append({
                    "dataset": ds_name, "seed": seed, "beta": beta,
                    "method": "DFS-GFRM",
                    "accuracy": accuracy_score(y_te, dfs.predict(X_te)),
                    "n_global_feats": dfs.n_global_features,
                })

    df = pd.DataFrame(results)
    out = EXP_DIR / "E3_eswa_dfs_bfs.csv"
    df.to_csv(out, index=False)
    print(f"  → Saved {len(df)} rows to {out}")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# E4: Within-level order sensitivity
# ──────────────────────────────────────────────────────────────────────────────

def run_e4_order_sensitivity(datasets):
    print("\n" + "="*70)
    print("E4: Within-level order sensitivity (20 shuffles)")
    print("="*70)
    N_SHUFFLES = 20
    results = []
    detail_rows = []
    for ds_name, (X, y, _) in datasets.items():
        print(f"  {ds_name}")
        for seed in SEEDS[:15]:  # 15 outer seeds
            rng = np.random.default_rng(seed)
            n_use = min(len(y), {"Adult": 3000, "Bank": 2000}.get(ds_name, len(y)))
            idx = rng.choice(len(y), n_use, replace=False)
            Xs, ys = X[idx], y[idx]
            X_tr, X_te, y_tr, y_te = train_test_split(
                Xs, ys, test_size=0.3, random_state=seed, stratify=ys)

            gf_counts = []
            accs = []
            for shuf in range(N_SHUFFLES):
                gfrm = GFRMTree(max_depth=MAX_DEPTH, beta=2.0,
                                shuffle_within_level=True,
                                rng=np.random.default_rng(seed * 100 + shuf))
                gfrm.fit(X_tr, y_tr)
                gf_counts.append(gfrm.n_global_features)
                acc = accuracy_score(y_te, gfrm.predict(X_te))
                accs.append(acc)
                detail_rows.append({
                    "dataset": ds_name, "seed": seed, "shuffle": shuf,
                    "n_global_feats": gfrm.n_global_features,
                    "accuracy": acc,
                })

            results.append({
                "dataset": ds_name, "seed": seed,
                "gf_mean": np.mean(gf_counts), "gf_std": np.std(gf_counts),
                "gf_min": np.min(gf_counts), "gf_max": np.max(gf_counts),
                "acc_mean": np.mean(accs), "acc_std": np.std(accs),
            })

    df = pd.DataFrame(results)
    out = EXP_DIR / "E4_eswa_order_sensitivity.csv"
    df.to_csv(out, index=False)
    print(f"  → Saved {len(df)} rows to {out}")
    detail = pd.DataFrame(detail_rows)
    detail_out = EXP_DIR / "E4_eswa_order_sensitivity_detail.csv"
    detail.to_csv(detail_out, index=False)
    print(f"  → Saved {len(detail)} detailed rows to {detail_out}")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# E5: Extended depth ablation (all datasets, depth 2-8)
# ──────────────────────────────────────────────────────────────────────────────

def run_e5_depth_ablation(datasets):
    print("\n" + "="*70)
    print("E5: Extended depth ablation (all datasets, depth 2-8)")
    print("="*70)
    results = []
    for ds_name, (X, y, _) in datasets.items():
        print(f"  {ds_name}")
        for depth in range(2, 9):
            for seed in SEEDS[:15]:  # 15 seeds for efficiency
                rng = np.random.default_rng(seed)
                n_use = min(len(y), {"Adult": 3000, "Bank": 2000}.get(ds_name, len(y)))
                idx = rng.choice(len(y), n_use, replace=False)
                Xs, ys = X[idx], y[idx]
                X_tr, X_te, y_tr, y_te = train_test_split(
                    Xs, ys, test_size=0.3, random_state=seed, stratify=ys)
                for beta in [0.0, 2.0]:
                    gfrm = GFRMTree(max_depth=depth, beta=beta,
                                    rng=np.random.default_rng(seed))
                    gfrm.fit(X_tr, y_tr)
                    results.append({
                        "dataset": ds_name, "depth": depth, "seed": seed, "beta": beta,
                        "accuracy": accuracy_score(y_te, gfrm.predict(X_te)),
                        "n_global_feats": gfrm.n_global_features,
                    })

    df = pd.DataFrame(results)
    out = EXP_DIR / "E5_eswa_depth_ablation.csv"
    df.to_csv(out, index=False)
    print(f"  → Saved {len(df)} rows to {out}")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# E6: Full-data Adult + Bank
# ──────────────────────────────────────────────────────────────────────────────

def run_e6_fulldata(datasets):
    print("\n" + "="*70)
    print("E6: Full-data Adult + Bank")
    print("="*70)
    results = []
    for ds_name in ["Adult", "Bank"]:
        if ds_name not in datasets:
            continue
        X, y, _ = datasets[ds_name]
        print(f"  {ds_name}: {X.shape}")
        for seed in SEEDS[:10]:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=0.2, random_state=seed, stratify=y)
            for beta in [0.0, 2.0]:
                gfrm = GFRMTree(max_depth=MAX_DEPTH, beta=beta,
                                rng=np.random.default_rng(seed))
                gfrm.fit(X_tr, y_tr)
                results.append({
                    "dataset": ds_name + "_full", "seed": seed, "beta": beta,
                    "accuracy": accuracy_score(y_te, gfrm.predict(X_te)),
                    "n_global_feats": gfrm.n_global_features,
                    "n_train": len(y_tr), "n_test": len(y_te),
                })

    df = pd.DataFrame(results)
    out = EXP_DIR / "E6_eswa_fulldata.csv"
    df.to_csv(out, index=False)
    print(f"  → Saved {len(df)} rows to {out}")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# E7: Statistics — Bootstrap CI, Non-inferiority, Holm-Bonferroni, rank-biserial
# ──────────────────────────────────────────────────────────────────────────────

def rank_biserial(x, y):
    """Rank-biserial correlation for paired data (alternative to W/W_max)."""
    diffs = np.array(x) - np.array(y)
    pos = np.sum(diffs > 0)
    neg = np.sum(diffs < 0)
    n = len(diffs[diffs != 0])
    if n == 0:
        return 0.0
    return (pos - neg) / n


def bootstrap_ci(x, y, n_boot=2000, rng=None):
    """Bootstrap 95% CI for mean(x) - mean(y)."""
    if rng is None:
        rng = np.random.default_rng(42)
    diffs = np.array(x) - np.array(y)
    boot = [np.mean(rng.choice(diffs, size=len(diffs), replace=True))
            for _ in range(n_boot)]
    return np.mean(diffs), np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def run_e7_statistics(df_main):
    print("\n" + "="*70)
    print("E7: Statistics — Wilcoxon + Holm-Bonferroni + bootstrap CI")
    print("="*70)
    datasets = df_main["dataset"].unique()
    rng = np.random.default_rng(42)

    wilcoxon_rows = []
    bootstrap_rows = []

    for ds in datasets:
        sub = df_main[df_main["dataset"] == ds]
        gfrm2 = sub[sub["method"] == "BFS-GFRM_b2.0"].sort_values("seed")
        gfrm0 = sub[sub["method"] == "BFS-GFRM_b0.0"].sort_values("seed")
        cart  = sub[sub["method"] == "CART"].sort_values("seed")

        if len(gfrm2) < 5 or len(gfrm0) < 5:
            continue

        # Align by seed
        seeds_common = sorted(set(gfrm2["seed"]) & set(gfrm0["seed"]) & set(cart["seed"]))
        g2_feats = gfrm2.set_index("seed").loc[seeds_common, "n_global_feats"].values
        g0_feats = gfrm0.set_index("seed").loc[seeds_common, "n_global_feats"].values
        g2_acc   = gfrm2.set_index("seed").loc[seeds_common, "accuracy"].values
        cart_acc = cart.set_index("seed").loc[seeds_common, "accuracy"].values

        # Wilcoxon on feature counts
        w_stat, p_val = stats.wilcoxon(g0_feats, g2_feats, alternative="greater")
        rb = rank_biserial(g0_feats, g2_feats)
        wilcoxon_rows.append({
            "dataset": ds, "n_seeds": len(seeds_common),
            "W": w_stat, "p_value": p_val,
            "rank_biserial": rb,
            "mean_feat_reduction": float(np.mean(g0_feats - g2_feats)),
        })

        # Bootstrap CI for accuracy difference (GFRM β=2 vs CART)
        diff_mean, ci_lo, ci_hi = bootstrap_ci(g2_acc, cart_acc, rng=rng)
        # Non-inferiority: H0: Acc_GFRM - Acc_CART <= -delta
        delta = 0.01
        noninf_p = stats.ttest_1samp(g2_acc - cart_acc, -delta,
                                      alternative="greater").pvalue
        bootstrap_rows.append({
            "dataset": ds,
            "acc_gfrm_mean": float(np.mean(g2_acc)),
            "acc_cart_mean": float(np.mean(cart_acc)),
            "acc_diff_mean": float(diff_mean),
            "ci_lo": float(ci_lo), "ci_hi": float(ci_hi),
            "noninf_delta": delta, "noninf_p": float(noninf_p),
            "noninf_significant": bool(noninf_p < 0.05),
        })

    # Holm-Bonferroni correction
    wdf = pd.DataFrame(wilcoxon_rows)
    if not wdf.empty:
        pvals = wdf["p_value"].values
        n = len(pvals)
        sorted_idx = np.argsort(pvals)
        corrected = np.ones(n)
        for i, idx in enumerate(sorted_idx):
            corrected[idx] = min(1.0, pvals[idx] * (n - i))
        wdf["p_holm"] = corrected
        wdf["sig_holm"] = wdf["p_holm"] < 0.05

    wout = EXP_DIR / "E7_eswa_wilcoxon.csv"
    bout = EXP_DIR / "E7_eswa_bootstrap_ci.csv"
    wdf.to_csv(wout, index=False)
    pd.DataFrame(bootstrap_rows).to_csv(bout, index=False)
    print(f"  → Wilcoxon + Holm-Bonferroni: {wout}")
    print(f"  → Bootstrap CI + non-inferiority: {bout}")
    print(wdf[["dataset","W","p_value","p_holm","rank_biserial","mean_feat_reduction","sig_holm"]].to_string())
    print(pd.DataFrame(bootstrap_rows)[["dataset","acc_diff_mean","ci_lo","ci_hi","noninf_p","noninf_significant"]].to_string())
    return wdf, pd.DataFrame(bootstrap_rows)


# ──────────────────────────────────────────────────────────────────────────────
# E8: Deployment case study (BreastCancer / Diabetes)
# ──────────────────────────────────────────────────────────────────────────────

def run_e8_deployment_case(datasets):
    print("\n" + "="*70)
    print("E8: Deployment case study")
    print("="*70)
    rows = []
    for ds_name in ["BreastCancer", "Diabetes", "Heart"]:
        if ds_name not in datasets:
            continue
        X, y, feat_names = datasets[ds_name]
        fc = get_domain_costs(ds_name, feat_names)

        seeds = {"BreastCancer": 29, "Diabetes": 15, "Heart": 0}
        seed = seeds[ds_name]
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.3, random_state=seed, stratify=y)

        # CART
        clf = DecisionTreeClassifier(max_depth=MAX_DEPTH, random_state=seed)
        clf.fit(X_tr, y_tr)
        cart_gf = set(clf.tree_.feature[clf.tree_.feature >= 0].tolist())
        cart_feats = sorted([feat_names[f] for f in cart_gf if f < len(feat_names)])

        # GFRM β=2
        gfrm = GFRMTree(max_depth=MAX_DEPTH, beta=2.0,
                        feature_costs=fc, lambda_cost=0.0,
                        rng=np.random.default_rng(seed))
        gfrm.fit(X_tr, y_tr)
        gfrm_gf = gfrm.global_features_
        gfrm_feats = sorted([feat_names[f] for f in gfrm_gf if f < len(feat_names)])

        saved = sorted(set(cart_feats) - set(gfrm_feats))
        prov_cart  = sum(fc[f] for f in cart_gf)
        prov_gfrm  = sum(fc[f] for f in gfrm_gf)
        acc_cart   = accuracy_score(y_te, clf.predict(X_te))
        acc_gfrm   = accuracy_score(y_te, gfrm.predict(X_te))

        print(f"\n  {ds_name}:")
        print(f"    CART features  ({len(cart_feats)}): {cart_feats}")
        print(f"    GFRM features  ({len(gfrm_feats)}): {gfrm_feats}")
        print(f"    Removed        ({len(saved)}): {saved}")
        print(f"    Prov cost CART={prov_cart:.1f}  GFRM={prov_gfrm:.1f}  saved={prov_cart-prov_gfrm:.1f}")
        print(f"    Acc CART={acc_cart:.4f}  GFRM={acc_gfrm:.4f}")

        rows.append({
            "dataset": ds_name,
            "cart_n_feats": len(cart_gf),
            "gfrm_n_feats": len(gfrm_gf),
            "feats_saved": len(saved),
            "cart_prov_cost": prov_cart,
            "gfrm_prov_cost": prov_gfrm,
            "cost_saved": prov_cart - prov_gfrm,
            "cart_accuracy": acc_cart,
            "gfrm_accuracy": acc_gfrm,
            "cart_features": "; ".join(cart_feats),
            "gfrm_features": "; ".join(gfrm_feats),
            "removed_features": "; ".join(saved),
        })

    df = pd.DataFrame(rows)
    out = EXP_DIR / "E8_eswa_deployment_case.csv"
    df.to_csv(out, index=False)
    print(f"\n  → Saved to {out}")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Summary reporter
# ──────────────────────────────────────────────────────────────────────────────

def print_e1_summary(df):
    print("\n" + "="*70)
    print("E1 SUMMARY — BFS-GFRM β=2.0 vs CART (mean over 30 seeds)")
    print("="*70)
    methods = ["CART", "BFS-GFRM_b0.0", "BFS-GFRM_b2.0",
               "DFS-GFRM_b2", "PathLocal_a2.0", "SelectKBest+CART", "CCP-CART"]
    for ds in sorted(df["dataset"].unique()):
        print(f"\n  {ds}:")
        sub = df[df["dataset"] == ds]
        for m in methods:
            r = sub[sub["method"].str.startswith(m.split("_a")[0].split("_b")[0])]
            r = sub[sub["method"] == m]
            if r.empty:
                r = sub[sub["method"].str.contains(m.split("_a")[0], regex=False)]
            if r.empty: continue
            acc = r["accuracy"].mean()
            ba  = r["balanced_acc"].mean()
            f1  = r["f1"].mean()
            auc = r["auc"].mean()
            gf  = r["n_global_feats"].mean()
            eta = acc / max(gf, 1e-8)
            print(f"    {m:25s}  acc={acc:.4f}  ba={ba:.4f}  f1={f1:.4f}  "
                  f"auc={auc:.4f}  feats={gf:.1f}  η={eta:.4f}")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    t0 = time.time()
    print("Loading datasets...")
    datasets = load_datasets()
    print(f"  Loaded: {list(datasets.keys())}")

    print("\nRunning experiments...")
    df_main   = run_e1_main(datasets)
    df_costs  = run_e2_costs(datasets)
    df_dfs    = run_e3_dfs_bfs(datasets)
    df_order  = run_e4_order_sensitivity(datasets)
    df_depth  = run_e5_depth_ablation(datasets)
    df_full   = run_e6_fulldata(datasets)
    wdf, bdf  = run_e7_statistics(df_main)
    df_deploy = run_e8_deployment_case(datasets)

    print_e1_summary(df_main)

    elapsed = time.time() - t0
    print(f"\n{'='*70}")
    print(f"All ESWA experiments done in {elapsed:.1f}s")
    print(f"  E1: {EXP_DIR}/E1_eswa_main.csv")
    print(f"  E2: {EXP_DIR}/E2_eswa_costs.csv")
    print(f"  E3: {EXP_DIR}/E3_eswa_dfs_bfs.csv")
    print(f"  E4: {EXP_DIR}/E4_eswa_order_sensitivity.csv")
    print(f"  E5: {EXP_DIR}/E5_eswa_depth_ablation.csv")
    print(f"  E6: {EXP_DIR}/E6_eswa_fulldata.csv")
    print(f"  E7: {EXP_DIR}/E7_eswa_wilcoxon.csv + E7_eswa_bootstrap_ci.csv")
    print(f"  E8: {EXP_DIR}/E8_eswa_deployment_case.csv")
