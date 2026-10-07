"""Deterministic reuse-aware tree used by the validation experiments.

All ablations share this splitter. Thresholds are fitted at the current node;
the historical harness uses the same unique-value percentile rule.
"""
from collections import deque
import numpy as np


class ReuseTree:
    def __init__(self, max_depth=4, beta=0.0, scope="global", order="bfs",
                 threshold_mode="percentile", min_samples_leaf=1,
                 costs=None, lambda_cost=0.0, rho=0.0, shuffle_seed=None):
        self.max_depth, self.beta = max_depth, beta
        self.scope, self.order = scope, order
        self.threshold_mode = threshold_mode
        self.min_samples_leaf = min_samples_leaf
        self.costs, self.lambda_cost, self.rho = costs, lambda_cost, rho
        self.shuffle_seed = shuffle_seed

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, y = np.unique(y, return_inverse=True)
        self.global_features_ = set()
        self.nodes_ = []
        self.n_features_in_ = X.shape[1]
        costs = np.ones(X.shape[1]) if self.costs is None else np.asarray(self.costs)
        if not np.isfinite(X).all() or not np.isfinite(costs).all() or (costs < 0).any():
            raise ValueError("Features must be finite and costs nonnegative")
        rng = np.random.default_rng(self.shuffle_seed)

        def node(depth):
            self.nodes_.append({"depth": depth, "feature": -1})
            return len(self.nodes_) - 1

        queue = deque([(node(0), np.arange(len(y)), frozenset())])
        while queue:
            if self.order == "dfs":
                pending = [queue.pop()]
            else:
                pending = [queue.popleft() for _ in range(len(queue))]
                if self.shuffle_seed is not None:
                    rng.shuffle(pending)
            for nid, idx, path in pending:
                n = self.nodes_[nid]
                yi = y[idx]
                counts = np.bincount(yi, minlength=len(self.classes_))
                n["label"] = int(counts.argmax())
                if n["depth"] >= self.max_depth or np.count_nonzero(counts) == 1 or len(idx) < 2 * self.min_samples_leaf:
                    continue
                gini = 1 - np.sum((counts / len(yi)) ** 2)
                candidates = []
                # Sorting + cumulative class counts computes every valid gain.
                for f in range(X.shape[1]):
                    vals = X[idx, f]
                    u = np.unique(vals)
                    if len(u) < 2:
                        continue
                    if self.threshold_mode == "exact":
                        thresholds = u[:-1] + (u[1:] - u[:-1]) / 2
                    else:
                        thresholds = u if len(u) <= 10 else np.percentile(u, np.linspace(0, 100, 11))
                    perm = np.argsort(vals, kind="stable")
                    v = vals[perm]
                    nl = np.searchsorted(v, thresholds, side="right")
                    valid = (nl >= self.min_samples_leaf) & (len(yi) - nl >= self.min_samples_leaf)
                    nl, thresholds = nl[valid], thresholds[valid]
                    if not len(nl):
                        continue
                    cumulative = np.cumsum(np.eye(len(self.classes_), dtype=np.int64)[yi[perm]], axis=0)
                    left = cumulative[nl - 1]
                    right = counts - left
                    nr = len(yi) - nl
                    gain = gini - ((nl / len(yi)) * (1 - np.sum((left / nl[:, None]) ** 2, axis=1)) + (nr / len(yi)) * (1 - np.sum((right / nr[:, None]) ** 2, axis=1)))
                    k = int(np.argmax(gain))
                    candidates.append((float(gain[k]), f, float(thresholds[k])))
                if not candidates:
                    continue
                max_gain = max(c[0] for c in candidates)
                used = self.global_features_ if self.scope == "global" else path
                best, score_best = None, -np.inf
                for gain, f, threshold in candidates:
                    multiplier = 1 + self.beta if f in used and gain >= self.rho * max_gain else 1
                    score = gain * multiplier / (costs[f] + 1e-8) ** self.lambda_cost
                    # Deterministic first-feature tie rule.
                    if score > score_best:
                        best, score_best = (gain, f, threshold), score
                if best[0] <= 0:
                    continue
                _, f, threshold = best
                n["feature"], n["threshold"] = f, threshold
                self.global_features_.add(f)
                left_idx = idx[X[idx, f] <= threshold]
                right_idx = idx[X[idx, f] > threshold]
                n["left"], n["right"] = node(n["depth"] + 1), node(n["depth"] + 1)
                next_path = path | {f}
                if self.order == "dfs":
                    queue.append((n["right"], right_idx, next_path))
                    queue.append((n["left"], left_idx, next_path))
                else:
                    queue.append((n["left"], left_idx, next_path))
                    queue.append((n["right"], right_idx, next_path))
        return self

    def predict(self, X):
        answer = np.empty(len(X), dtype=self.classes_.dtype)
        for i, x in enumerate(X):
            nid = 0
            while self.nodes_[nid]["feature"] >= 0:
                n = self.nodes_[nid]
                nid = n["left"] if x[n["feature"]] <= n["threshold"] else n["right"]
            answer[i] = self.classes_[self.nodes_[nid]["label"]]
        return answer

    def path_features(self, X):
        paths = []
        for x in X:
            nid, used = 0, set()
            while self.nodes_[nid]["feature"] >= 0:
                n = self.nodes_[nid]
                used.add(n["feature"])
                nid = n["left"] if x[n["feature"]] <= n["threshold"] else n["right"]
            paths.append(used)
        return paths
