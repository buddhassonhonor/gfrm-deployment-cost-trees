"""
01_main_full_experiment_v2.py
==============================
Fixed data loaders (no openml, no sklearn load_heart_disease).
Uses local files for all datasets.
"""

import sys
import os
import json
import time
from pathlib import Path
from collections import deque

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                              f1_score)

ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = ROOT / "exp" / "results"
EXP_DIR.mkdir(parents=True, exist_ok=True)
SRC_DIR = ROOT / "src"
sys.path.insert(0, str(SRC_DIR / "harnesses"))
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


# ── GFRM Node (reused in DFS/CostGain) ────────────────────────────────────
class _Node:
    __slots__ = ["depth","is_leaf","value","feature","threshold","left","right"]
    def __init__(self, depth):
        self.depth = depth
        self.is_leaf = False
        self.value = None
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None


# ── DFS-GFRM ──────────────────────────────────────────────────────────────
class DFSGFRMTreeClassifier:
    def __init__(self, max_depth=4, bonus=2.0, min_samples_split=2):
        self.max_depth = max_depth; self.bonus = bonus
        self.min_samples_split = min_samples_split
        self.root = None; self.global_used_features = set()

    def _gini(self, y):
        if len(y)==0: return 0.0
        p = np.bincount(y)/len(y)
        return 1.0-np.sum(p**2)

    def _build(self, X, y, indices, depth):
        node = _Node(depth)
        y_node = y[indices]
        if depth>=self.max_depth or len(np.unique(y_node))<=1 or len(indices)<self.min_samples_split:
            node.is_leaf=True; node.value=int(np.argmax(np.bincount(y_node))) if len(y_node)>0 else 0
            return node
        X_node = X[indices]; cg = self._gini(y_node)
        best_score, best_split = -1.0, None
        for f in range(X.shape[1]):
            thrs = np.unique(X_node[:,f])
            if len(thrs)>10: thrs = np.percentile(thrs, np.linspace(0,100,11))
            for t in thrs:
                mask = X_node[:,f]<=t
                if mask.sum()==0 or (~mask).sum()==0: continue
                y_l,y_r = y_node[mask],y_node[~mask]
                gain = cg-(len(y_l)/len(y_node)*self._gini(y_l)+len(y_r)/len(y_node)*self._gini(y_r))
                score = gain*(1+self.bonus) if f in self.global_used_features else gain
                if score>best_score: best_score,best_split = score,(f,t,mask)
        if best_split is None or best_score<=0:
            node.is_leaf=True; node.value=int(np.argmax(np.bincount(y_node))) if len(y_node)>0 else 0
            return node
        f,t,mask = best_split; node.feature,node.threshold = f,t
        self.global_used_features.add(f)
        node.left  = self._build(X,y,indices[mask],depth+1)
        node.right = self._build(X,y,indices[~mask],depth+1)
        return node

    def fit(self, X, y):
        self.global_used_features=set()
        self.root=self._build(X,y,np.arange(len(X)),0); return self

    def _pred1(self,x,n):
        if n.is_leaf: return n.value
        return self._pred1(x,n.left if x[n.feature]<=n.threshold else n.right)

    def predict(self, X): return np.array([self._pred1(x,self.root) for x in X])

    def get_unique_features(self):
        feats=set()
        def t(n):
            if n is None or n.is_leaf: return
            feats.add(n.feature); t(n.left); t(n.right)
        t(self.root); return feats


# ── CostGain Tree ──────────────────────────────────────────────────────────
class CostGainTreeClassifier:
    def __init__(self, max_depth=4, min_samples_split=2):
        self.max_depth=max_depth; self.min_samples_split=min_samples_split
        self.root=None; self.global_used_features=set()

    def _gini(self, y):
        if len(y)==0: return 0.0
        p = np.bincount(y)/len(y)
        return 1.0-np.sum(p**2)

    def fit(self, X, y):
        costs = np.ones(X.shape[1])  # uniform costs for fair comparison
        self.global_used_features=set()
        self.root=_Node(0)
        q=deque([(self.root,np.arange(len(X)))])
        while q:
            node,indices=q.popleft()
            y_node=y[indices]
            if node.depth>=self.max_depth or len(np.unique(y_node))<=1 or len(indices)<self.min_samples_split:
                node.is_leaf=True; node.value=int(np.argmax(np.bincount(y_node))) if len(y_node)>0 else 0; continue
            X_node=X[indices]; cg=self._gini(y_node)
            best_score,best_split=-1.0,None
            for f in range(X.shape[1]):
                thrs=np.unique(X_node[:,f])
                if len(thrs)>10: thrs=np.percentile(thrs,np.linspace(0,100,11))
                for t in thrs:
                    mask=X_node[:,f]<=t
                    if mask.sum()==0 or (~mask).sum()==0: continue
                    y_l,y_r=y_node[mask],y_node[~mask]
                    gain=cg-(len(y_l)/len(y_node)*self._gini(y_l)+len(y_r)/len(y_node)*self._gini(y_r))
                    score=gain/(costs[f]+1e-8)
                    if score>best_score: best_score,best_split=score,(f,t,mask)
            if best_split is None or best_score<=0:
                node.is_leaf=True; node.value=int(np.argmax(np.bincount(y_node))) if len(y_node)>0 else 0; continue
            f,t,mask=best_split; node.feature,node.threshold=f,t
            self.global_used_features.add(f)
            node.left=_Node(node.depth+1); node.right=_Node(node.depth+1)
            q.append((node.left,indices[mask])); q.append((node.right,indices[~mask]))
        return self

    def _pred1(self,x,n):
        if n.is_leaf: return n.value
        return self._pred1(x,n.left if x[n.feature]<=n.threshold else n.right)

    def predict(self, X): return np.array([self._pred1(x,self.root) for x in X])

    def get_unique_features(self):
        feats=set()
        def t(n):
            if n is None or n.is_leaf: return
            feats.add(n.feature); t(n.left); t(n.right)
        t(self.root); return feats


# ── PathLocal ──────────────────────────────────────────────────────────────
class PathLocalTreeClassifier:
    def __init__(self, max_depth=4, alpha=1.0, min_samples_split=2):
        self.max_depth=max_depth; self.alpha=alpha
        self.min_samples_split=min_samples_split; self.root=None

    def _gini(self, y):
        if len(y)==0: return 0.0
        p = np.bincount(y)/len(y); return 1.0-np.sum(p**2)

    def _build(self, X, y, indices, depth, path_feats):
        node=_Node(depth); y_node=y[indices]
        if depth>=self.max_depth or len(np.unique(y_node))<=1 or len(indices)<self.min_samples_split:
            node.is_leaf=True; node.value=int(np.argmax(np.bincount(y_node))) if len(y_node)>0 else 0
            return node
        X_node=X[indices]; cg=self._gini(y_node)
        best_score,best_split=-1.0,None
        for f in range(X.shape[1]):
            thrs=np.unique(X_node[:,f])
            if len(thrs)>10: thrs=np.percentile(thrs,np.linspace(0,100,11))
            for t in thrs:
                mask=X_node[:,f]<=t
                if mask.sum()==0 or (~mask).sum()==0: continue
                y_l,y_r=y_node[mask],y_node[~mask]
                gain=cg-(len(y_l)/len(y_node)*self._gini(y_l)+len(y_r)/len(y_node)*self._gini(y_r))
                score=gain*(1+self.alpha) if f in path_feats else gain
                if score>best_score: best_score,best_split=score,(f,t,mask)
        if best_split is None or best_score<=0:
            node.is_leaf=True; node.value=int(np.argmax(np.bincount(y_node))) if len(y_node)>0 else 0
            return node
        f,t,mask=best_split; node.feature,node.threshold=f,t
        new_path=path_feats|{f}
        node.left=self._build(X,y,indices[mask],depth+1,new_path)
        node.right=self._build(X,y,indices[~mask],depth+1,new_path)
        return node

    def fit(self, X, y):
        self.root=self._build(X,y,np.arange(len(X)),0,set()); return self

    def _pred1(self,x,n):
        if n.is_leaf: return n.value
        return self._pred1(x,n.left if x[n.feature]<=n.threshold else n.right)

    def predict(self, X): return np.array([self._pred1(x,self.root) for x in X])

    def get_unique_features(self):
        feats=set()
        def t(n):
            if n is None or n.is_leaf: return
            feats.add(n.feature); t(n.left); t(n.right)
        t(self.root); return feats


# ── Helper tuning ──────────────────────────────────────────────────────────
def tune_pathlocal(X_train, y_train, max_depth=4):
    best_alpha,best_score=0.5,-1.0
    skf=StratifiedKFold(n_splits=3,shuffle=True,random_state=0)
    for alpha in [0.5,1.0,2.0]:
        scores=[]
        for ti,vi in skf.split(X_train,y_train):
            m=PathLocalTreeClassifier(max_depth=max_depth,alpha=alpha)
            m.fit(X_train[ti],y_train[ti])
            scores.append(accuracy_score(y_train[vi],m.predict(X_train[vi])))
        if np.mean(scores)>best_score:
            best_score,best_alpha=np.mean(scores),alpha
    return best_alpha

def tune_ccp(X_train, y_train, max_depth=4):
    best_ccp,best_score=0.0,-1.0
    skf=StratifiedKFold(n_splits=3,shuffle=True,random_state=0)
    for ccp in [0.0,0.001,0.005,0.01,0.02,0.05]:
        scores=[]
        for ti,vi in skf.split(X_train,y_train):
            m=DecisionTreeClassifier(max_depth=max_depth,ccp_alpha=ccp,random_state=0)
            m.fit(X_train[ti],y_train[ti])
            scores.append(accuracy_score(y_train[vi],m.predict(X_train[vi])))
        if np.mean(scores)>best_score:
            best_score,best_ccp=np.mean(scores),ccp
    return best_ccp

def unique_feats_cart(clf):
    t=clf.tree_; return set(t.feature[t.feature>=0])


# ── Main run ───────────────────────────────────────────────────────────────
def run_one(ds_name, X, y, seed, max_depth=4):
    y=np.array(y,dtype=int)
    # Use stratify only when possible
    unique_classes = np.unique(y)
    strat = y if len(unique_classes)>1 and all(np.bincount(y)>1) else None
    try:
        X_train,X_test,y_train,y_test = train_test_split(
            X,y,test_size=0.2,random_state=seed,stratify=strat)
    except:
        X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=seed)

    # oracle k = GFRM β=2.0 feature count
    g2=GFRMTreeClassifier(max_depth=max_depth,bonus=2.0)
    g2.fit(X_train,y_train)
    oracle_k=max(1,len(g2.get_unique_features()))

    rows=[]
    def record(method, model, feat_count, t_fit, X_eval=None):
        X_ev = X_eval if X_eval is not None else X_test
        preds=model.predict(X_ev)
        rows.append({
            "dataset":ds_name,"seed":seed,"method":method,
            "accuracy":accuracy_score(y_test,preds),
            "bal_accuracy":balanced_accuracy_score(y_test,preds),
            "f1_macro":f1_score(y_test,preds,average="macro",zero_division=0),
            "unique_features":feat_count,"fit_time":t_fit,
        })

    # CART
    t0=time.time()
    cart=DecisionTreeClassifier(max_depth=max_depth,random_state=seed)
    cart.fit(X_train,y_train)
    t_cart=time.time()-t0
    cart_feats=len(unique_feats_cart(cart))
    record("CART",cart,cart_feats,t_cart)

    # GFRM betas (including GFRM_b0.0 i.e. BFS-CART)
    for beta,label in [(0.0,"GFRM_b0.0"),(0.5,"GFRM_b0.5"),(1.0,"GFRM_b1.0"),(2.0,"GFRM_b2.0")]:
        t0=time.time()
        m=GFRMTreeClassifier(max_depth=max_depth,bonus=beta)
        m.fit(X_train,y_train)
        record(label,m,len(m.get_unique_features()),time.time()-t0)

    # DFS-GFRM
    t0=time.time()
    dfs=DFSGFRMTreeClassifier(max_depth=max_depth,bonus=2.0)
    dfs.fit(X_train,y_train)
    record("DFS_GFRM_b2.0",dfs,len(dfs.get_unique_features()),time.time()-t0)

    # PathLocal tuned
    ba=tune_pathlocal(X_train,y_train)
    t0=time.time()
    pl=PathLocalTreeClassifier(max_depth=max_depth,alpha=ba)
    pl.fit(X_train,y_train)
    record(f"PathLocal(tuned)",pl,len(pl.get_unique_features()),time.time()-t0)

    # Oracle-k SKB+CART -- pass Xte_s (SKB-transformed) to avoid feature count mismatch
    t0=time.time()
    skb=SelectKBest(mutual_info_classif,k=oracle_k)
    Xtr_s=skb.fit_transform(X_train,y_train); Xte_s=skb.transform(X_test)
    skb_c=DecisionTreeClassifier(max_depth=max_depth,random_state=seed)
    skb_c.fit(Xtr_s,y_train)
    record("OracleK_SKB+CART",skb_c,oracle_k,time.time()-t0, X_eval=Xte_s)

    # CCP-CART
    bc=tune_ccp(X_train,y_train)
    t0=time.time()
    ccp=DecisionTreeClassifier(max_depth=max_depth,ccp_alpha=bc,random_state=seed)
    ccp.fit(X_train,y_train)
    record("CCP_CART",ccp,len(unique_feats_cart(ccp)),time.time()-t0)

    # CostGain
    t0=time.time()
    cg=CostGainTreeClassifier(max_depth=max_depth)
    cg.fit(X_train,y_train)
    record("CostGain",cg,len(cg.get_unique_features()),time.time()-t0)

    for r in rows:
        r["feature_reduction_pct"]=(100.0*(cart_feats-r["unique_features"])/cart_feats
                                    if cart_feats>0 else 0.0)
    return rows


# ── Dataset registry ───────────────────────────────────────────────────────
_diabetes_cache = None
_heart_cache = None

def get_datasets(seed):
    global _diabetes_cache, _heart_cache
    if _diabetes_cache is None:
        _diabetes_cache = load_diabetes_pima(seed)
    if _heart_cache is None:
        _heart_cache = load_heart_statlog(seed)
    return {
        "Synthetic":    generate_synthetic(seed,1000)[:2],
        "BreastCancer": load_breast_cancer_data()[:2],
        "Diabetes":     _diabetes_cache[:2],
        "Heart":        _heart_cache[:2],
        "Adult":        load_adult_data(3000,seed)[:2],
        "German":       load_german_data(600,seed)[:2],
        "Bank":         load_bank_data(2000,seed)[:2],
    }


# ── Main ───────────────────────────────────────────────────────────────────
if __name__=="__main__":
    SEEDS=list(range(30))
    MAX_DEPTH=4
    DS_NAMES=["Synthetic","BreastCancer","Diabetes","Heart","Adult","German","Bank"]

    all_rows=[]
    for ds_name in DS_NAMES:
        print(f"\n=== {ds_name} ===")
        for seed in SEEDS:
            print(f"  seed {seed:2d}",end=" ",flush=True)
            try:
                datasets=get_datasets(seed)
                X,y=datasets[ds_name]
                rows=run_one(ds_name,X,y,seed,MAX_DEPTH)
                all_rows.extend(rows)
                print("OK")
            except Exception as e:
                import traceback
                print(f"FAILED: {e}")
                traceback.print_exc()

    # Save raw
    with open(EXP_DIR/"main_results.json","w") as f:
        json.dump(all_rows,f,indent=2)
    print(f"\nRaw results → {EXP_DIR/'main_results.json'}")

    # Summary
    df=pd.DataFrame(all_rows)
    if len(df)==0:
        print("ERROR: No rows collected!")
        sys.exit(1)

    summary=(df.groupby(["dataset","method"])
              .agg(acc_mean=("accuracy","mean"),acc_std=("accuracy","std"),
                   bal_acc_mean=("bal_accuracy","mean"),bal_acc_std=("bal_accuracy","std"),
                   f1_mean=("f1_macro","mean"),f1_std=("f1_macro","std"),
                   feat_mean=("unique_features","mean"),feat_std=("unique_features","std"),
                   red_pct_mean=("feature_reduction_pct","mean"),
                   fit_time_mean=("fit_time","mean"),fit_time_std=("fit_time","std"))
              .reset_index())
    summary.to_csv(EXP_DIR/"main_summary.csv",index=False)
    print(f"Summary → {EXP_DIR/'main_summary.csv'}")

    print("\n--- GFRM β=2.0 vs CART ---")
    for ds in DS_NAMES:
        cart=summary[(summary.dataset==ds)&(summary.method=="CART")]
        bfs_cart=summary[(summary.dataset==ds)&(summary.method=="GFRM_b0.0")]
        gfrm=summary[(summary.dataset==ds)&(summary.method=="GFRM_b2.0")]
        cg=summary[(summary.dataset==ds)&(summary.method=="CostGain")]
        if len(cart)>0 and len(gfrm)>0:
            cf=cart.feat_mean.values[0]; gf=gfrm.feat_mean.values[0]
            red=100*(cf-gf)/cf if cf>0 else 0
            da=gfrm.acc_mean.values[0]-cart.acc_mean.values[0]
            cgf=cg.feat_mean.values[0] if len(cg)>0 else float('nan')
            bfs_f=bfs_cart.feat_mean.values[0] if len(bfs_cart)>0 else float('nan')
            print(f"  {ds:15s}: CART={cf:.1f}f, BFS-CART={bfs_f:.1f}f, GFRM={gf:.1f}f, Red={red:.1f}%, ΔAcc={da:+.4f}, CostGain={cgf:.1f}f")
