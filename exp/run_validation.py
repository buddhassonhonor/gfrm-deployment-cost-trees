"""Nested validation, controlled ablations, and deployment measurements.

Run with the iml_solvers Python environment. No synthetic fallback is permitted.
Results are checkpointed per dataset and analysis; plotting is separate.
"""
import os
for _key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_key] = "1"
import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
import psutil
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification, load_breast_cancer, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from imodels import FIGSClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gfrm_validation import ReuseTree
OUT = ROOT / "exp" / "validation"
OUT.mkdir(parents=True, exist_ok=True)
DATA = Path(os.environ.get("GFRM_DATA_ROOT", str(ROOT / "data")))
DATASETS = ["Synthetic", "BreastCancer", "Diabetes", "Heart", "Adult", "German", "Bank", "Wine", "Car"]
GRIDS = {
    "CART": [{"min_samples_leaf": v} for v in [1, 5, 10]],
    "CCP-CART": [{"ccp_alpha": v} for v in [0.0, .001, .005, .01, .02]],
    "MI-CART": [{"k": v} for v in [3, 5, 8, 12]],
    "PathLocal": [{"beta": v} for v in [0, .5, 1, 2]],
    "FIGS": [{"max_rules": v} for v in [5, 10, 15]],
    "RF": [{"max_depth": v} for v in [4, 8, None]],
    "XGB": [{"max_depth": v, "learning_rate": r} for v, r in [(3, .05), (3, .1), (6, .1)]],
    "GFRM": [{"beta": v} for v in [0, .5, 1, 2]],
}


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def dataset(name):
    files, cat = [], []
    if name == "Synthetic":
        X, y = make_classification(n_samples=1000, n_features=20, n_informative=5, n_redundant=10, flip_y=.01, random_state=42)
        frame = pd.DataFrame(X, columns=[f"x{i}" for i in range(20)])
    elif name in ["BreastCancer", "Wine"]:
        bunch = load_breast_cancer() if name == "BreastCancer" else load_wine()
        frame = pd.DataFrame(bunch.data, columns=bunch.feature_names)
        y = 1 - bunch.target if name == "BreastCancer" else bunch.target
    elif name in ["Diabetes", "Heart"]:
        did = 37 if name == "Diabetes" else 53
        path = DATA / f"openml/org/openml/www/datasets/{did}/dataset_{did}.pq"
        files = [path]
        df = pd.read_parquet(path)
        target = df.pop("class").astype(str)
        y = (target == ("tested_positive" if name == "Diabetes" else "present")).astype(int).values
        frame = df.astype(float)
        if name == "Diabetes":
            # Physiologically invalid zeros: train-fold imputation only.
            cols = ["plas", "pres", "skin", "insu", "mass"]
            frame[cols] = frame[cols].replace(0, np.nan)
    elif name == "Adult":
        files = [DATA / "adult/adult.data", DATA / "adult/adult.test"]
        cols = ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status", "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"]
        df = pd.concat([pd.read_csv(files[0], header=None, names=cols, skipinitialspace=True, na_values="?"), pd.read_csv(files[1], header=None, names=cols, skipinitialspace=True, skiprows=1, na_values="?")], ignore_index=True)
        y = (df.pop("income").str.rstrip(".") == ">50K").astype(int).values
        frame = df
        cat = list(frame.select_dtypes(include="object").columns)
    elif name == "German":
        files = [DATA / "german/german.data"]
        df = pd.read_csv(files[0], header=None, sep=r"\s+")
        y = (df.pop(20) == 2).astype(int).values
        df.columns = [f"source_{i}" for i in range(20)]
        frame = df
        cat = list(frame.select_dtypes(include="object").columns)
    elif name == "Bank":
        files = [DATA / "bank/bank-full.csv"]
        df = pd.read_csv(files[0], sep=";")
        y = (df.pop("y") == "yes").astype(int).values
        frame = df
        cat = list(frame.select_dtypes(include="object").columns)
    elif name == "Car":
        files = [DATA / "car.data"]
        df = pd.read_csv(files[0], header=None, names=["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"])
        labels = {"unacc": 0, "acc": 1, "good": 2, "vgood": 3}
        y = df.pop("class").map(labels).values
        frame, cat = df, list(df.columns)
    else:
        raise ValueError(name)
    y = np.asarray(y, dtype=int)
    ids = np.arange(len(y))
    original_n = len(y)
    if name in ["Adult", "Bank"]:
        n = 3000 if name == "Adult" else 2000
        ids, _ = train_test_split(ids, train_size=n, stratify=y, random_state=42)
        frame, y = frame.iloc[ids].reset_index(drop=True), y[ids]
    meta = {"dataset": name, "n": len(y), "original_n": original_n, "raw_sources": frame.shape[1], "classes": np.bincount(y).tolist(), "row_ids": ids.tolist(), "files": [{"path": str(p), "sha256": digest(p)} for p in files], "missing_cells": int(frame.isna().sum().sum())}
    meta["data_sha256"] = hashlib.sha256(pd.util.hash_pandas_object(frame, index=True).values.tobytes() + y.tobytes()).hexdigest()
    return frame, y, cat, meta


def preprocess(frame, cat):
    numeric = [c for c in frame.columns if c not in cat]
    transformers = []
    if numeric:
        transformers.append(("numeric", SimpleImputer(strategy="median", keep_empty_features=True), numeric))
    if cat:
        transformers.append(("categorical", Pipeline([("missing", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat))
    return ColumnTransformer(transformers, sparse_threshold=0, verbose_feature_names_out=False)


def sources(prep, frame, cat):
    numeric = [c for c in frame.columns if c not in cat]
    mapping = list(numeric)
    if cat:
        categories = prep.named_transformers_["categorical"].named_steps["onehot"].categories_
        mapping += [c for c, values in zip(cat, categories) for _ in values]
    return np.array(mapping, dtype=str)


def mutual_info(X, y):
    return mutual_info_classif(X, y, random_state=0)


def model(method, params, seed, d):
    if method in ["GFRM", "BFS0", "BFS1", "BFS2", "DFS2", "PathLocal"]:
        return ReuseTree(max_depth=4, beta=params.get("beta", {"BFS0": 0, "BFS1": 1, "BFS2": 2, "DFS2": 2}.get(method, 0)), scope="path" if method == "PathLocal" else "global", order="dfs" if method == "DFS2" else "bfs")
    if method == "MI-CART":
        return Pipeline([("select", SelectKBest(mutual_info, k=min(params["k"], d))), ("tree", DecisionTreeClassifier(max_depth=4, random_state=seed))])
    if method in ["CART", "CCP-CART"]:
        return DecisionTreeClassifier(max_depth=4, random_state=seed, **params)
    if method == "FIGS":
        return FIGSClassifier(max_depth=4, random_state=seed, **params)
    if method == "RF":
        return RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=seed, **params)
    if method == "XGB":
        return XGBClassifier(n_estimators=200, n_jobs=1, tree_method="hist", random_state=seed, verbosity=0, **params)
    raise ValueError(method)


def features(m):
    if isinstance(m, ReuseTree):
        return set(m.global_features_)
    if isinstance(m, Pipeline):
        chosen = m.named_steps["select"].get_support(indices=True)
        tree = m.named_steps["tree"].tree_
        return set(int(chosen[f]) for f in tree.feature if f >= 0)
    if isinstance(m, DecisionTreeClassifier):
        return set(int(f) for f in m.tree_.feature if f >= 0)
    if isinstance(m, RandomForestClassifier):
        return set(int(f) for t in m.estimators_ for f in t.tree_.feature if f >= 0)
    if isinstance(m, FIGSClassifier):
        selected = set()
        def visit(n):
            if n is None:
                return
            if n.left is not None:
                selected.add(int(n.feature))
                visit(n.left)
                visit(n.right)
        for root in m.trees_:
            visit(root)
        return selected
    if isinstance(m, XGBClassifier):
        return {int(f[1:]) for f in m.get_booster().get_score(importance_type="weight")}
    raise TypeError(type(m))


def metrics(y, pred):
    return {"accuracy": accuracy_score(y, pred), "bal_accuracy": balanced_accuracy_score(y, pred), "f1_macro": f1_score(y, pred, average="macro", zero_division=0)}


def tune(method, inner, seed):
    results = []
    for params in GRIDS[method]:
        scores, counts = [], []
        for Xtr, Xva, ytr, yva in inner:
            m = model(method, params, seed, Xtr.shape[1])
            m.fit(Xtr, ytr)
            scores.append(balanced_accuracy_score(yva, m.predict(Xva)))
            counts.append(len(features(m)))
        results.append({"params": params, "bal_accuracy": float(np.mean(scores)), "features": float(np.mean(counts))})
    if method == "GFRM":
        best = max(r["bal_accuracy"] for r in results)
        eligible = [r for r in results if r["bal_accuracy"] >= best - .01]
        winner = min(eligible, key=lambda r: (r["features"], -r["bal_accuracy"], r["params"]["beta"]))
    else:
        winner = max(results, key=lambda r: r["bal_accuracy"])
    return winner["params"], results


def run_nested(name):
    frame, y, cat, metadata = dataset(name)
    rows, predictions, splits, selections = [], [], [], []
    started = time.perf_counter()
    for repeat, random_seed in enumerate([17, 29, 43]):
        outer = StratifiedKFold(5, shuffle=True, random_state=random_seed)
        for fold, (tr, te) in enumerate(outer.split(frame, y)):
            seed = random_seed * 10 + fold
            splits.append({"repeat": repeat, "fold": fold, "train": tr.tolist(), "test": te.tolist()})
            train, test = frame.iloc[tr], frame.iloc[te]
            pp = preprocess(train, cat)
            t0 = time.perf_counter()
            Xtr, Xte = pp.fit_transform(train), pp.transform(test)
            pp_time = time.perf_counter() - t0
            mapping = sources(pp, train, cat)
            inner = []
            splits[-1].update({"inner_seed": seed, "encoded_dim": Xtr.shape[1], "inner": []})
            for it, iv in StratifiedKFold(3, shuffle=True, random_state=seed).split(train, y[tr]):
                ipp = preprocess(train, cat)
                ia, ib = ipp.fit_transform(train.iloc[it]), ipp.transform(train.iloc[iv])
                inner.append((ia, ib, y[tr][it], y[tr][iv]))
                splits[-1]["inner"].append({"train": tr[it].tolist(), "validation": tr[iv].tolist(), "encoded_dim": ia.shape[1]})
            for method in list(GRIDS) + ["BFS0", "BFS1", "BFS2", "DFS2"]:
                t0 = time.perf_counter()
                params, scores = tune(method, inner, seed) if method in GRIDS else ({}, [])
                tuning = time.perf_counter() - t0
                m = model(method, params, seed, Xtr.shape[1])
                t0 = time.perf_counter()
                m.fit(Xtr, y[tr])
                fit_time = time.perf_counter() - t0
                pred = m.predict(Xte)
                # Warmed medians: batch includes all held-out rows.
                latencies, complete = [], []
                for _ in range(10):
                    t0 = time.perf_counter(); m.predict(Xte); latencies.append(time.perf_counter() - t0)
                    t0 = time.perf_counter(); m.predict(pp.transform(test)); complete.append(time.perf_counter() - t0)
                feat = features(m)
                raw = set(mapping[list(feat)]) if feat else set()
                paths = np.nan
                if isinstance(m, ReuseTree):
                    paths = np.mean([len(set(mapping[list(p)])) if p else 0 for p in m.path_features(Xte)])
                elif isinstance(m, DecisionTreeClassifier):
                    ind = m.decision_path(Xte)
                    paths = np.mean([len(set(mapping[m.tree_.feature[ind.indices[ind.indptr[i]:ind.indptr[i + 1]]][m.tree_.feature[ind.indices[ind.indptr[i]:ind.indptr[i + 1]]] >= 0]])) for i in range(len(Xte))])
                row = {"dataset": name, "repeat": repeat, "fold": fold, "method": method, "n_train": len(tr), "n_test": len(te), "encoded_dim": Xtr.shape[1], **metrics(y[te], pred), "unique_features": len(feat), "raw_sources": len(raw), "path_sources": paths, "fit_s": fit_time, "preprocess_s": pp_time, "tune_s": tuning, "predict_us_per_row": 1e6 * np.median(latencies) / len(te), "end_to_end_us_per_row": 1e6 * np.median(complete) / len(te), "params": json.dumps(params, sort_keys=True), "selected_sources": json.dumps(sorted(raw)), "rss_mb": psutil.Process().memory_info().rss / 2**20}
                rows.append(row)
                predictions.extend({"dataset": name, "repeat": repeat, "fold": fold, "method": method, "row_id": int(i), "y": int(a), "prediction": int(b)} for i, a, b in zip(te, y[te], pred))
                selections.append({"repeat": repeat, "fold": fold, "method": method, "selected": params, "inner_scores": scores})
            pd.DataFrame(rows).to_csv(OUT / f"nested_{name}.csv", index=False)
            print(f"nested {name} repeat={repeat} fold={fold} elapsed={time.perf_counter()-started:.1f}s", flush=True)
    pd.DataFrame(predictions).to_csv(OUT / f"predictions_{name}.csv", index=False)
    (OUT / f"splits_{name}.json").write_text(json.dumps({"metadata": metadata, "splits": splits, "selections": selections}, indent=2), encoding="utf-8")
    return name, len(rows)


def conditions(name):
    frame, y, cat, _ = dataset(name)
    rows = []
    for seed in range(5):
        tr, te = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=seed)
        pp = preprocess(frame, cat)
        Xtr, Xte = pp.fit_transform(frame.iloc[tr]), pp.transform(frame.iloc[te])
        mapping = sources(pp, frame, cat)
        configs = []
        for depth in [2, 4, 6]:
            for beta in [0, 1, 2]:
                configs.append(("depth", str(depth), {"max_depth": depth, "beta": beta}, y[tr], beta))
        for noise in [0, .1, .2]:
            yn = y[tr].copy()
            rng = np.random.default_rng(seed + 100)
            corrupted = rng.choice(len(yn), round(noise * len(yn)), replace=False)
            yn[corrupted] = (yn[corrupted] + rng.integers(1, len(np.unique(y)), len(corrupted))) % len(np.unique(y))
            for beta in [0, 2]:
                configs.append(("noise", str(noise), {"beta": beta}, yn, beta))
        raw_cost = dict(zip(sorted(set(mapping)), np.exp(np.random.default_rng(seed + 200).normal(0, .8, len(set(mapping))))))
        costs = np.array([raw_cost[c] for c in mapping])
        for lam in [0, .5, 1]:
            configs.append(("cost", str(lam), {"beta": 2, "costs": costs, "lambda_cost": lam}, y[tr], 2))
        for mode in ["percentile", "exact"]:
            for beta in [0, 2]:
                configs.append(("threshold", mode, {"beta": beta, "threshold_mode": mode}, y[tr], beta))
        for rho in [0, .5, .8, 1]:
            configs.append(("safeguard", str(rho), {"beta": 2, "rho": rho}, y[tr], 2))
        for shuffle in range(10):
            configs.append(("order", str(shuffle), {"beta": 2, "shuffle_seed": seed * 100 + shuffle}, y[tr], 2))
        for kind, value, params, yn, beta in configs:
            m = ReuseTree(**params)
            t0 = time.perf_counter(); m.fit(Xtr, yn); fit_s = time.perf_counter() - t0
            feat = features(m)
            raw = set(mapping[list(feat)]) if feat else set()
            rows.append({"dataset": name, "seed": seed, "condition": kind, "value": value, "beta": beta, **metrics(y[te], m.predict(Xte)), "unique_features": len(feat), "raw_sources": len(raw), "global_cost": sum(raw_cost[f] for f in raw), "fit_s": fit_s})
        # Case study is predesignated seed=0, not selected for attractive results.
        if seed == 0:
            for beta in [0, 2]:
                m = ReuseTree(beta=beta).fit(Xtr, y[tr])
                serialized = {"dataset": name, "seed": seed, "beta": beta, "classes": m.classes_.tolist(), "columns": pp.get_feature_names_out().tolist(), "source_mapping": mapping.tolist(), "nodes": m.nodes_, "metrics": metrics(y[te], m.predict(Xte))}
                (OUT / f"tree_{name}_b{beta}.json").write_text(json.dumps(serialized, indent=2), encoding="utf-8")
            np.savez_compressed(OUT / f"correlation_{name}.npz", correlation=pd.DataFrame(Xtr).corr(method="spearman").fillna(0).values, columns=pp.get_feature_names_out())
        if name == "Bank":
            f = frame.drop(columns="duration")
            prep = preprocess(f, cat)
            a, b = prep.fit_transform(f.iloc[tr]), prep.transform(f.iloc[te])
            mp = sources(prep, f, cat)
            for beta in [0, 2]:
                m = ReuseTree(beta=beta).fit(a, y[tr]); feat = features(m)
                rows.append({"dataset": name, "seed": seed, "condition": "precall", "value": "duration_removed", "beta": beta, **metrics(y[te], m.predict(b)), "unique_features": len(feat), "raw_sources": len(set(mp[list(feat)])), "global_cost": np.nan, "fit_s": np.nan})
    pd.DataFrame(rows).to_csv(OUT / f"conditions_{name}.csv", index=False)
    return name, len(rows)


def scalability():
    rows = []
    for axis, values in [("n", [250, 1000, 2000, 8000]), ("d", [10, 20, 40, 80])]:
        for value in values:
            for seed in range(5):
                n, d = (value, 20) if axis == "n" else (1000, value)
                X, y = make_classification(n_samples=n, n_features=d, n_informative=5, n_redundant=min(5, d-5), random_state=seed)
                for method in ["CART", "BFS0", "BFS2"]:
                    m = model(method, {}, seed, d)
                    t0 = time.perf_counter(); m.fit(X, y); fit_s = time.perf_counter() - t0
                    rows.append({"axis": axis, "value": value, "seed": seed, "method": method, "fit_s": fit_s, "unique_features": len(features(m))})
    pd.DataFrame(rows).to_csv(OUT / "scalability.csv", index=False)
    return "scalability", len(rows)


def equivalence():
    sys.path.insert(0, str(ROOT / "src" / "harnesses"))
    from gfrm_harness import GFRMTreeClassifier
    evidence = []
    for seed in range(5):
        X, y = make_classification(n_samples=400, n_features=10, n_informative=5, random_state=seed)
        for beta in [0, .5, 1, 2]:
            a = GFRMTreeClassifier(max_depth=4, bonus=beta).fit(X, y)
            b = ReuseTree(beta=beta).fit(X, y)
            # Floating point ties may choose a numerically equivalent split;
            # record rather than conceal any disagreement.
            evidence.append({"seed": seed, "beta": beta, "prediction_disagreements": int(np.sum(a.predict(X) != b.predict(X))), "same_features": a.get_unique_features() == b.global_features_})
    (OUT / "equivalence.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    if any(r["prediction_disagreements"] or not r["same_features"] for r in evidence):
        raise RuntimeError("Historical harness equivalence check failed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mode", choices=["all", "nested", "conditions", "check"], default="all")
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    args = parser.parse_args()
    env = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(), "cpu": platform.processor(), "logical_cpus": psutil.cpu_count(), "ram_gb": psutil.virtual_memory().total / 2**30, "workers": args.workers, "cpu_only": True, "libraries": {n: importlib.metadata.version(n) for n in ["numpy", "pandas", "scipy", "scikit-learn", "xgboost", "imodels", "psutil"]}, "grids": GRIDS, "repeats": [17, 29, 43], "outer_folds": 5, "inner_folds": 3}
    (OUT / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    equivalence()
    print("Historical harness equivalence passed", flush=True)
    if args.mode == "check":
        for name in args.datasets:
            frame, y, cat, meta = dataset(name)
            p = preprocess(frame, cat); X = p.fit_transform(frame)
            print(name, meta["n"], X.shape, meta["classes"], flush=True)
        return
    jobs = []
    if args.mode in ["all", "nested"]:
        jobs += [(run_nested, name) for name in args.datasets]
    if args.mode in ["all", "conditions"]:
        jobs += [(conditions, name) for name in args.datasets]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fn, name) for fn, name in jobs]
        if args.mode == "all":
            futures.append(pool.submit(scalability))
        for future in as_completed(futures):
            print("Finished", future.result(), flush=True)


if __name__ == "__main__":
    main()
