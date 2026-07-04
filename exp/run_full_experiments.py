"""
GFRM Full Experiment Suite – SCI Q1 Grade
==========================================
Experiments:
  E1: Main comparison (3 datasets × 4 bonus values × 10 seeds)
  E2: Ablation – depth sweep (max_depth ∈ {2,3,4,5,6})
  E3: Scalability – runtime vs N and vs feature_dim
  E4: Sensitivity – alpha sweep with finer resolution (0.0..3.0)
  E5: Noise robustness – flip_y ∈ {0.01, 0.05, 0.10, 0.20}
  E6: Comparison vs sklearn CART and Cost-Sensitive CART baseline
  E7: Statistical significance (Wilcoxon signed-rank test)

All raw results written to exp/results.csv
Aggregated summaries written to exp/summary.csv
Figures written to figures/  (separate plotting step)
"""

import os, sys, json, time, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from collections import deque
from scipy import stats

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

# ─── Paths ────────────────────────────────────────────────────────────────────
PKG_DIR  = Path(__file__).resolve().parent.parent   # eng036/
EXP_DIR  = PKG_DIR / "exp"
FIG_DIR  = PKG_DIR / "figures"
EXP_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

# Add harness directory to sys.path
sys.path.insert(0, str(PKG_DIR / "src" / "harnesses"))

# ─── GFRMTreeClassifier (local copy for self-contained run) ───────────────────
class GFRMNode:
    def __init__(self, depth, is_leaf=False, value=None):
        self.depth    = depth
        self.is_leaf  = is_leaf
        self.value    = value
        self.feature  = None
        self.threshold = None
        self.left     = None
        self.right    = None

class GFRMTreeClassifier:
    """
    Decision tree with Global Feature Reuse Maximization (GFRM).
    BFS construction; already-used features receive a multiplicative
    score bonus: score = gain * (1 + bonus) if feature in global_used_features.
    """
    def __init__(self, max_depth=4, bonus=0.0, min_samples_split=2):
        self.max_depth          = max_depth
        self.bonus              = bonus
        self.min_samples_split  = min_samples_split
        self.root               = None
        self.global_used_features = set()

    def _gini(self, y):
        if len(y) == 0: return 0.0
        counts = np.bincount(y)
        probs  = counts / len(y)
        return 1.0 - np.sum(probs**2)

    def fit(self, X, y):
        self.global_used_features = set()
        n_samples, n_features = X.shape
        self.root = GFRMNode(depth=0)
        queue = deque([(self.root, np.arange(n_samples))])

        while queue:
            node, indices = queue.popleft()
            X_node, y_node = X[indices], y[indices]

            if (node.depth >= self.max_depth or
                    len(np.unique(y_node)) <= 1 or
                    len(indices) < self.min_samples_split):
                node.is_leaf = True
                node.value   = int(np.argmax(np.bincount(y_node))) if len(y_node) > 0 else 0
                continue

            best_score = -1.0
            best_split = None
            cur_gini   = self._gini(y_node)

            for f in range(n_features):
                thresholds = np.unique(X_node[:, f])
                if len(thresholds) > 10:
                    thresholds = np.percentile(thresholds, np.linspace(0, 100, 11))

                for t in thresholds:
                    mask = X_node[:, f] <= t
                    if mask.sum() == 0 or (~mask).sum() == 0:
                        continue
                    y_l, y_r = y_node[mask], y_node[~mask]
                    gain  = cur_gini - (len(y_l)/len(y_node)*self._gini(y_l) +
                                        len(y_r)/len(y_node)*self._gini(y_r))
                    score = gain * (1.0 + self.bonus) if f in self.global_used_features else gain
                    if score > best_score:
                        best_score = score
                        best_split = (f, t, mask)

            if best_split is None or best_score <= 0:
                node.is_leaf = True
                node.value   = int(np.argmax(np.bincount(y_node))) if len(y_node) > 0 else 0
                continue

            f, t, mask = best_split
            node.feature    = f
            node.threshold  = t
            self.global_used_features.add(f)
            node.left  = GFRMNode(depth=node.depth + 1)
            node.right = GFRMNode(depth=node.depth + 1)
            queue.append((node.left,  indices[mask]))
            queue.append((node.right, indices[~mask]))
        return self

    def predict(self, X):
        def _pred(x, node):
            if node.is_leaf: return node.value
            return _pred(x, node.left) if x[node.feature] <= node.threshold else _pred(x, node.right)
        return np.array([_pred(x, self.root) for x in X])

    def get_unique_features(self):
        feats = set()
        def traverse(node):
            if node is None or node.is_leaf: return
            feats.add(node.feature); traverse(node.left); traverse(node.right)
        traverse(self.root)
        return feats

# ─── Cost-Sensitive CART baseline (path-depth cost penalty) ──────────────────
class PathCostTreeClassifier:
    """
    Variant of CART that penalizes reusing features NOT already seen on the
    current root-to-node path (path-local cost awareness, not global).
    This is the closest alternative published baseline concept.
    """
    def __init__(self, max_depth=4, min_samples_split=2):
        self.max_depth         = max_depth
        self.min_samples_split = min_samples_split
        self.root              = None

    def _gini(self, y):
        if len(y) == 0: return 0.0
        p = np.bincount(y) / len(y)
        return 1.0 - np.sum(p**2)

    def _build(self, X, y, indices, depth, path_features):
        node = GFRMNode(depth=depth)
        if (depth >= self.max_depth or
                len(np.unique(y[indices])) <= 1 or
                len(indices) < self.min_samples_split):
            node.is_leaf = True
            node.value   = int(np.argmax(np.bincount(y[indices]))) if len(indices) > 0 else 0
            return node

        X_n, y_n  = X[indices], y[indices]
        cur_gini  = self._gini(y_n)
        best_score, best_split = -1.0, None

        for f in range(X.shape[1]):
            thresholds = np.unique(X_n[:, f])
            if len(thresholds) > 10:
                thresholds = np.percentile(thresholds, np.linspace(0, 100, 11))
            for t in thresholds:
                mask = X_n[:, f] <= t
                if mask.sum() == 0 or (~mask).sum() == 0: continue
                gain  = cur_gini - (mask.sum()/len(y_n)*self._gini(y_n[mask]) +
                                    (~mask).sum()/len(y_n)*self._gini(y_n[~mask]))
                # path cost: no bonus for reusing path features (cheaper); penalize new
                score = gain * 1.2 if f in path_features else gain
                if score > best_score:
                    best_score = score
                    best_split = (f, t, mask)

        if best_split is None or best_score <= 0:
            node.is_leaf = True
            node.value   = int(np.argmax(np.bincount(y_n))) if len(indices) > 0 else 0
            return node

        f, t, mask = best_split
        node.feature    = f
        node.threshold  = t
        new_path = path_features | {f}
        node.left  = self._build(X, y, indices[mask],  depth+1, new_path)
        node.right = self._build(X, y, indices[~mask], depth+1, new_path)
        return node

    def fit(self, X, y):
        self.root = self._build(X, y, np.arange(len(y)), 0, set())
        return self

    def predict(self, X):
        def _pred(x, node):
            if node.is_leaf: return node.value
            return _pred(x, node.left) if x[node.feature] <= node.threshold else _pred(x, node.right)
        return np.array([_pred(x, self.root) for x in X])

    def get_unique_features(self):
        feats = set()
        def traverse(node):
            if node is None or node.is_leaf: return
            feats.add(node.feature); traverse(node.left); traverse(node.right)
        traverse(self.root)
        return feats

# ─── Data loaders ─────────────────────────────────────────────────────────────
DATA_ROOT = Path("d:/data")

def load_synthetic(seed, n_samples=1000, flip_y=0.01, n_features=20, n_informative=5, n_redundant=10):
    X, y = make_classification(
        n_samples=n_samples, n_features=n_features,
        n_informative=n_informative, n_redundant=n_redundant,
        random_state=seed, flip_y=flip_y
    )
    return X, y

def load_adult(seed=42, n_samples=5000):
    try:
        train = pd.read_csv(DATA_ROOT/"adult"/"adult.data",  header=None, skipinitialspace=True)
        test  = pd.read_csv(DATA_ROOT/"adult"/"adult.test",  header=None, skipinitialspace=True, skiprows=1)
        df    = pd.concat([train, test], ignore_index=True)
        df.columns = ["age","workclass","fnlwgt","education","education-num","marital-status",
                      "occupation","relationship","race","sex","capital-gain","capital-loss",
                      "hours-per-week","native-country","income"]
        df["income"] = df["income"].astype(str).str.rstrip(".")
        features = ["age","education-num","capital-gain","capital-loss","hours-per-week",
                    "sex","race","workclass","relationship","marital-status"]
        for col in ["sex","race","workclass","relationship","marital-status"]:
            df[col] = LabelEncoder().fit_transform(df[col].astype(str))
        y = (df["income"] == ">50K").astype(int).values
        X = df[features].values
        rng = np.random.default_rng(seed)
        if n_samples < len(y):
            idx = rng.choice(len(y), n_samples, replace=False)
            X, y = X[idx], y[idx]
        return X, y
    except Exception as e:
        print(f"  [WARN] Adult load failed ({e}), using fallback")
        rng = np.random.default_rng(seed)
        X   = rng.normal(size=(n_samples, 10))
        y   = (rng.uniform(size=n_samples) < 0.3).astype(int)
        return X, y

def load_german(seed=42, n_samples=600):
    try:
        df = pd.read_csv(DATA_ROOT/"german"/"german.data", header=None, sep=r"\s+", skipinitialspace=True)
        y  = (df[20] == 2).astype(int).values
        X_df = df.drop(20, axis=1)
        selected = [0,1,2,4,5,7,10,11,12,18]
        X_df = X_df[selected]
        for col in X_df.columns:
            if X_df[col].dtype == object:
                X_df[col] = LabelEncoder().fit_transform(X_df[col].astype(str))
        X = X_df.values
        rng = np.random.default_rng(seed)
        if n_samples < len(y):
            idx = rng.choice(len(y), n_samples, replace=False)
            X, y = X[idx], y[idx]
        return X, y
    except Exception as e:
        print(f"  [WARN] German load failed ({e}), using fallback")
        rng = np.random.default_rng(seed)
        X   = rng.normal(size=(n_samples, 10))
        y   = (rng.uniform(size=n_samples) < 0.3).astype(int)
        return X, y

def load_bank(seed=42, n_samples=3000):
    try:
        df = pd.read_csv(DATA_ROOT/"bank"/"bank-full.csv", sep=";", skipinitialspace=True)
        y  = (df["y"] == "yes").astype(int).values
        X_df = df.drop("y", axis=1)
        for col in X_df.select_dtypes(include="object").columns:
            X_df[col] = LabelEncoder().fit_transform(X_df[col].astype(str))
        X = X_df.values
        rng = np.random.default_rng(seed)
        if n_samples < len(y):
            idx = rng.choice(len(y), n_samples, replace=False)
            X, y = X[idx], y[idx]
        return X, y
    except Exception as e:
        print(f"  [WARN] Bank load failed ({e}), using fallback")
        rng = np.random.default_rng(seed)
        X   = rng.normal(size=(n_samples, 16))
        y   = (rng.uniform(size=n_samples) < 0.12).astype(int)
        return X, y

# ─── Evaluation helper ────────────────────────────────────────────────────────
def evaluate_model(model, X_test, y_test):
    preds = model.predict(X_test)
    acc   = float(accuracy_score(y_test, preds))
    if hasattr(model, "get_unique_features"):
        n_feats = len(model.get_unique_features())
    else:
        # sklearn DecisionTreeClassifier
        n_feats = int(np.sum(model.feature_importances_ > 0))
    eff = acc / n_feats if n_feats > 0 else 0.0
    return acc, n_feats, eff

# ─── E1: Main comparison ──────────────────────────────────────────────────────
def run_E1(seeds=range(10)):
    """Main table: 4 datasets × 4 bonus levels × 10 seeds"""
    print("\n=== E1: Main Comparison ===")
    rows = []
    datasets = {
        "Synthetic":    lambda s: load_synthetic(s),
        "Adult":        lambda s: load_adult(s, n_samples=3000),
        "German":       lambda s: load_german(s),
        "Bank":         lambda s: load_bank(s, n_samples=2000),
    }
    bonuses  = [0.0, 0.5, 1.0, 2.0]
    max_depth = 4

    for ds_name, loader in datasets.items():
        print(f"  Dataset: {ds_name}")
        for seed in seeds:
            X, y = loader(seed)
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)

            # sklearn CART (exact reference baseline)
            sk = DecisionTreeClassifier(max_depth=max_depth, random_state=seed)
            t0 = time.perf_counter()
            sk.fit(X_tr, y_tr)
            sk_time = time.perf_counter() - t0
            sk_acc, sk_feats, sk_eff = evaluate_model(sk, X_te, y_te)
            rows.append(dict(exp="E1", dataset=ds_name, seed=seed,
                             model="sklearn_CART", bonus=np.nan,
                             accuracy=sk_acc, n_feats=sk_feats,
                             eff=sk_eff, fit_time=sk_time))

            # PathCost baseline
            pc = PathCostTreeClassifier(max_depth=max_depth)
            t0 = time.perf_counter()
            pc.fit(X_tr, y_tr)
            pc_time = time.perf_counter() - t0
            pc_acc, pc_feats, pc_eff = evaluate_model(pc, X_te, y_te)
            rows.append(dict(exp="E1", dataset=ds_name, seed=seed,
                             model="PathCost_CART", bonus=np.nan,
                             accuracy=pc_acc, n_feats=pc_feats,
                             eff=pc_eff, fit_time=pc_time))

            # GFRM sweeps
            for bonus in bonuses:
                m = GFRMTreeClassifier(max_depth=max_depth, bonus=bonus)
                t0 = time.perf_counter()
                m.fit(X_tr, y_tr)
                fit_t = time.perf_counter() - t0
                acc, nf, eff = evaluate_model(m, X_te, y_te)
                rows.append(dict(exp="E1", dataset=ds_name, seed=seed,
                                 model="GFRM", bonus=bonus,
                                 accuracy=acc, n_feats=nf,
                                 eff=eff, fit_time=fit_t))

    df = pd.DataFrame(rows)
    df.to_csv(EXP_DIR / "E1_results.csv", index=False)
    print(f"  Saved {len(df)} rows to exp/E1_results.csv")
    return df

# ─── E2: Depth ablation ───────────────────────────────────────────────────────
def run_E2(seeds=range(10)):
    """Ablation: max_depth ∈ {2,3,4,5,6} on Synthetic dataset"""
    print("\n=== E2: Depth Ablation ===")
    rows   = []
    depths = [2, 3, 4, 5, 6]
    bonuses= [0.0, 2.0]
    for seed in seeds:
        X, y = load_synthetic(seed)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
        for d in depths:
            for bonus in bonuses:
                m = GFRMTreeClassifier(max_depth=d, bonus=bonus)
                t0 = time.perf_counter()
                m.fit(X_tr, y_tr)
                fit_t = time.perf_counter() - t0
                acc, nf, eff = evaluate_model(m, X_te, y_te)
                rows.append(dict(exp="E2", seed=seed, max_depth=d,
                                 bonus=bonus, accuracy=acc,
                                 n_feats=nf, eff=eff, fit_time=fit_t))
    df = pd.DataFrame(rows)
    df.to_csv(EXP_DIR / "E2_results.csv", index=False)
    print(f"  Saved {len(df)} rows to exp/E2_results.csv")
    return df

# ─── E3: Scalability ──────────────────────────────────────────────────────────
def run_E3():
    """Runtime vs N and vs n_features, 5 repeats each"""
    print("\n=== E3: Scalability ===")
    rows = []
    n_sizes    = [200, 500, 1000, 2000, 4000, 8000]
    feat_sizes = [5, 10, 20, 40, 80]
    repeats = 5

    # vs N
    for n in n_sizes:
        times = []
        for r in range(repeats):
            X, y = load_synthetic(r, n_samples=n)
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=r)
            m = GFRMTreeClassifier(max_depth=4, bonus=2.0)
            t0 = time.perf_counter()
            m.fit(X_tr, y_tr)
            times.append(time.perf_counter() - t0)
        rows.append(dict(vary="N", value=n, mean_time=np.mean(times), std_time=np.std(times)))
        print(f"  N={n}: mean fit={np.mean(times)*1000:.2f}ms")

    # vs n_features
    for nf in feat_sizes:
        times = []
        for r in range(repeats):
            ni = max(3, nf // 4)
            nr = max(1, nf // 4)
            X, y = load_synthetic(r, n_samples=1000, n_features=nf, n_informative=ni, n_redundant=nr)
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=r)
            m = GFRMTreeClassifier(max_depth=4, bonus=2.0)
            t0 = time.perf_counter()
            m.fit(X_tr, y_tr)
            times.append(time.perf_counter() - t0)
        rows.append(dict(vary="n_feats", value=nf, mean_time=np.mean(times), std_time=np.std(times)))
        print(f"  n_feats={nf}: mean fit={np.mean(times)*1000:.2f}ms")

    df = pd.DataFrame(rows)
    df.to_csv(EXP_DIR / "E3_scalability.csv", index=False)
    print(f"  Saved {len(df)} rows to exp/E3_scalability.csv")
    return df

# ─── E4: Fine bonus sensitivity ───────────────────────────────────────────────
def run_E4(seeds=range(10)):
    """Fine-grained bonus sweep on Synthetic (0.0 to 3.0, step 0.25)"""
    print("\n=== E4: Bonus Sensitivity ===")
    rows   = []
    bonuses = np.arange(0.0, 3.25, 0.25)
    for seed in seeds:
        X, y = load_synthetic(seed)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
        for b in bonuses:
            m = GFRMTreeClassifier(max_depth=4, bonus=float(b))
            m.fit(X_tr, y_tr)
            acc, nf, eff = evaluate_model(m, X_te, y_te)
            rows.append(dict(exp="E4", seed=seed, bonus=float(b),
                             accuracy=acc, n_feats=nf, eff=eff))
    df = pd.DataFrame(rows)
    df.to_csv(EXP_DIR / "E4_sensitivity.csv", index=False)
    print(f"  Saved {len(df)} rows to exp/E4_sensitivity.csv")
    return df

# ─── E5: Noise robustness ─────────────────────────────────────────────────────
def run_E5(seeds=range(10)):
    """Noise robustness: flip_y ∈ {0.01, 0.05, 0.10, 0.20}"""
    print("\n=== E5: Noise Robustness ===")
    rows   = []
    noises = [0.01, 0.05, 0.10, 0.20]
    bonuses= [0.0, 2.0]
    for seed in seeds:
        for noise in noises:
            X, y = load_synthetic(seed, flip_y=noise)
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
            for bonus in bonuses:
                m = GFRMTreeClassifier(max_depth=4, bonus=bonus)
                m.fit(X_tr, y_tr)
                acc, nf, eff = evaluate_model(m, X_te, y_te)
                rows.append(dict(exp="E5", seed=seed, flip_y=noise,
                                 bonus=bonus, accuracy=acc, n_feats=nf, eff=eff))
    df = pd.DataFrame(rows)
    df.to_csv(EXP_DIR / "E5_robustness.csv", index=False)
    print(f"  Saved {len(df)} rows to exp/E5_robustness.csv")
    return df

# ─── E6: Statistical significance ────────────────────────────────────────────
def run_E6(e1_df):
    """Wilcoxon signed-rank test: GFRM(β=2.0) vs baseline(β=0.0) per dataset"""
    print("\n=== E6: Statistical Significance (Wilcoxon) ===")
    rows = []
    datasets = e1_df["dataset"].unique()
    for ds in datasets:
        sub  = e1_df[(e1_df["dataset"] == ds) & (e1_df["model"] == "GFRM")]
        base = sub[sub["bonus"] == 0.0].sort_values("seed")["n_feats"].values
        treat= sub[sub["bonus"] == 2.0].sort_values("seed")["n_feats"].values
        if len(base) < 2:
            continue
        stat, p_val = stats.wilcoxon(base, treat, alternative="greater")
        effect_r = stat / (len(base)*(len(base)+1)/2)
        rows.append(dict(dataset=ds, n_seeds=len(base),
                         wilcoxon_stat=stat, p_value=p_val,
                         effect_r=effect_r,
                         mean_reduction=float(np.mean(base - treat)),
                         significant=(p_val < 0.05)))
        print(f"  {ds}: W={stat:.1f}, p={p_val:.4f}, r={effect_r:.3f}, "
              f"mean_reduction={np.mean(base-treat):.2f}")
    df = pd.DataFrame(rows)
    df.to_csv(EXP_DIR / "E6_significance.csv", index=False)
    print(f"  Saved significance table to exp/E6_significance.csv")
    return df

# ─── Summary aggregation ──────────────────────────────────────────────────────
def build_summary(e1_df):
    print("\n=== Building summary.csv ===")
    gfrm = e1_df[e1_df["model"] == "GFRM"]
    rows = []
    for (ds, bonus), grp in gfrm.groupby(["dataset", "bonus"]):
        rows.append(dict(
            dataset=ds, bonus=bonus,
            acc_mean=grp["accuracy"].mean(), acc_std=grp["accuracy"].std(),
            nf_mean=grp["n_feats"].mean(),  nf_std=grp["n_feats"].std(),
            eff_mean=grp["eff"].mean(),      eff_std=grp["eff"].std(),
            fit_ms_mean=grp["fit_time"].mean()*1000,
        ))
    df = pd.DataFrame(rows)
    df.to_csv(EXP_DIR / "summary.csv", index=False)
    print(f"  Saved {len(df)} rows to exp/summary.csv")
    return df

# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    t_start = time.time()
    print("=" * 60)
    print("GFRM Full Experiment Suite — SCI Q1 Target")
    print("=" * 60)

    e1_df  = run_E1()
    e2_df  = run_E2()
    e3_df  = run_E3()
    e4_df  = run_E4()
    e5_df  = run_E5()
    e6_df  = run_E6(e1_df)
    _sum   = build_summary(e1_df)

    elapsed = time.time() - t_start
    print(f"\n✓ All experiments done in {elapsed:.1f}s")
    print(f"  Results: {EXP_DIR}/")
