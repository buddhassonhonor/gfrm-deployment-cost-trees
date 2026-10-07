import argparse
import json
import os
import time
from collections import deque
from pathlib import Path

import numpy as np
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

class GFRMNode:
    def __init__(self, depth, is_leaf=False, value=None):
        self.depth = depth
        self.is_leaf = is_leaf
        self.value = value
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None

class GFRMTreeClassifier:
    def __init__(self, max_depth=3, bonus=0.0, min_samples_split=2):
        self.max_depth = max_depth
        self.bonus = bonus
        self.min_samples_split = min_samples_split
        self.root = None
        self.global_used_features = set()

    def _gini(self, y):
        if len(y) == 0: return 0.0
        counts = np.bincount(y)
        probs = counts / len(y)
        return 1.0 - np.sum(probs**2)

    def fit(self, X, y):
        self.global_used_features = set()
        n_samples, n_features = X.shape
        self.root = GFRMNode(depth=0)
        
        # Queue for BFS: (node, indices)
        queue = deque([(self.root, np.arange(n_samples))])
        
        while queue:
            node, indices = queue.popleft()
            X_node, y_node = X[indices], y[indices]
            
            # Stopping criteria
            if (node.depth >= self.max_depth or 
                len(np.unique(y_node)) <= 1 or 
                len(indices) < self.min_samples_split):
                node.is_leaf = True
                node.value = np.argmax(np.bincount(y_node)) if len(y_node) > 0 else 0
                continue
            
            best_score = -1.0
            best_split = None
            current_gini = self._gini(y_node)
            
            for f in range(n_features):
                thresholds = np.unique(X_node[:, f])
                if len(thresholds) > 10:
                    thresholds = np.percentile(thresholds, np.linspace(0, 100, 11))
                
                for t in thresholds:
                    mask = X_node[:, f] <= t
                    if np.sum(mask) == 0 or np.sum(~mask) == 0:
                        continue
                    
                    y_l, y_r = y_node[mask], y_node[~mask]
                    gain = current_gini - (len(y_l)/len(y_node) * self._gini(y_l) + 
                                          len(y_r)/len(y_node) * self._gini(y_r))
                    
                    # Apply GFR bonus
                    score = gain
                    if f in self.global_used_features:
                        score *= (1.0 + self.bonus)
                    
                    if score > best_score:
                        best_score = score
                        best_split = (f, t, mask)
            
            if best_split is None or best_score <= 0:
                node.is_leaf = True
                node.value = np.argmax(np.bincount(y_node)) if len(y_node) > 0 else 0
                continue
            
            f, t, mask = best_split
            node.feature = f
            node.threshold = t
            self.global_used_features.add(f)
            
            node.left = GFRMNode(depth=node.depth + 1)
            node.right = GFRMNode(depth=node.depth + 1)
            
            queue.append((node.left, indices[mask]))
            queue.append((node.right, indices[~mask]))
            
        return self

    def _predict_one(self, x, node):
        if node.is_leaf:
            return node.value
        if x[node.feature] <= node.threshold:
            return self._predict_one(x, node.left)
        else:
            return self._predict_one(x, node.right)

    def predict(self, X):
        return np.array([self._predict_one(x, self.root) for x in X])

    def get_unique_features(self):
        features = set()
        def traverse(node):
            if node is None or node.is_leaf:
                return
            features.add(node.feature)
            traverse(node.left)
            traverse(node.right)
        traverse(self.root)
        return features

def run_experiment(seed, mode, run_dir):
    rng = np.random.RandomState(seed)
    n_samples = 2000 if mode == "expanded" else 1000
    
    # Generate data with redundancy
    X, y = make_classification(
        n_samples=n_samples, n_features=20, n_informative=5, n_redundant=10,
        random_state=seed, flip_y=0.01
    )
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
    
    max_depth = 4
    
    # Baseline: No bonus
    model_base = GFRMTreeClassifier(max_depth=max_depth, bonus=0.0)
    model_base.fit(X_train, y_train)
    y_pred_base = model_base.predict(X_test)
    acc_base = accuracy_score(y_test, y_pred_base)
    feat_base = len(model_base.get_unique_features())
    
    # Treatment: GFR bonus
    model_treat = GFRMTreeClassifier(max_depth=max_depth, bonus=2.0)
    model_treat.fit(X_train, y_train)
    y_pred_treat = model_treat.predict(X_test)
    acc_treat = accuracy_score(y_test, y_pred_treat)
    feat_treat = len(model_treat.get_unique_features())
    
    feat_reduction = feat_base - feat_treat
    feat_reduction_ratio = feat_reduction / feat_base if feat_base > 0 else 0
    acc_delta = acc_treat - acc_base
    
    # Efficiency: Acc / Features
    eff_base = acc_base / feat_base if feat_base > 0 else 0
    eff_treat = acc_treat / feat_treat if feat_treat > 0 else 0
    eff_delta = eff_treat - eff_base
    
    decision = "weak"
    if feat_reduction_ratio >= 0.20 and acc_delta >= -0.03:
        decision = "promising"
    elif feat_reduction_ratio < 0:
        decision = "negative"
        
    metrics = [
        ("global_feature_count_reduction", feat_reduction, feat_base, feat_treat, True),
        ("accuracy_delta", acc_delta, acc_base, acc_treat, False),
        ("unique_features_baseline", feat_base, feat_base, feat_base, False),
        ("unique_features_treatment", feat_treat, feat_treat, feat_treat, False),
        ("accuracy_per_feature_delta", eff_delta, eff_base, eff_treat, False)
    ]
    
    with open(os.path.join(run_dir, "metrics.jsonl"), "a") as f:
        for m_name, m_val, base, treat, is_primary in metrics:
            row = {
                "seed": seed, "mode": mode, "metric_name": m_name, "metric_value": float(m_val),
                "baseline": float(base), "treatment": float(treat), "decision_hint": decision, "primary": is_primary
            }
            f.write(json.dumps(row) + "\n")
            
    # Artifacts
    artifact = {
        "seed": seed,
        "base_features": list(model_base.get_unique_features()),
        "treat_features": list(model_treat.get_unique_features()),
        "acc_base": acc_base,
        "acc_treat": acc_treat
    }
    with open(os.path.join(run_dir, "artifacts", f"summary_{seed}.json"), "w") as f:
        json.dump(artifact, f, indent=2)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--mode", default="quick")
    parser.add_argument("--config", default="")
    args = parser.parse_args()
    
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "artifacts").mkdir(exist_ok=True)
    
    run_experiment(args.seed, args.mode, args.run_dir)
