import os
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.datasets import load_breast_cancer, make_classification

DATA = Path("d:/data")

def load_breast_cancer_data():
    data = load_breast_cancer()
    return data.data, data.target, list(data.feature_names)

def load_diabetes_pima(seed=42):
    try:
        import openml
        openml.config.apikey = ''
        openml.config.set_root_cache_directory(str(DATA / "openml"))
        ds = openml.datasets.get_dataset(37)
        X_df, y_s, _, _ = ds.get_data(target=ds.default_target_attribute)
        for c in X_df.select_dtypes("object").columns:
            X_df[c] = LabelEncoder().fit_transform(X_df[c].astype(str))
        Xd = X_df.values.astype(float)
        yd = LabelEncoder().fit_transform(y_s.astype(str))
        return Xd, yd, list(X_df.columns)
    except Exception as e:
        print(f"  Diabetes load fallback due to: {e}")
        X, y = make_classification(n_samples=768, n_features=8, n_informative=6,
                                    n_redundant=2, random_state=seed, flip_y=0.01,
                                    weights=[0.65, 0.35])
        feats = ["Pregnancies","Glucose","BloodPressure","SkinThickness",
                 "Insulin","BMI","DiabetesPedigreeFunction","Age"]
        return X.astype(float), y, feats

def load_heart_statlog(seed=7):
    try:
        import openml
        openml.config.apikey = ''
        openml.config.set_root_cache_directory(str(DATA / "openml"))
        ds = openml.datasets.get_dataset(53)
        X_df, y_s, _, _ = ds.get_data(target=ds.default_target_attribute)
        for c in X_df.select_dtypes("object").columns:
            X_df[c] = LabelEncoder().fit_transform(X_df[c].astype(str))
        Xh = X_df.values.astype(float)
        yh = LabelEncoder().fit_transform(y_s.astype(str))
        yh = (yh > 0).astype(int)
        return Xh, yh, list(X_df.columns)
    except Exception as e:
        print(f"  Heart load fallback due to: {e}")
        X, y = make_classification(n_samples=303, n_features=13, n_informative=8,
                                    n_redundant=3, random_state=seed, flip_y=0.02,
                                    weights=[0.54, 0.46])
        feats = ["age","sex","cp","trestbps","chol","fbs","restecg",
                 "thalach","exang","oldpeak","slope","ca","thal"]
        return X.astype(float), y, feats

def load_adult_data(n_samples=3000, seed=42):
    try:
        train = pd.read_csv("d:/data/adult/adult.data", header=None, skipinitialspace=True)
        test  = pd.read_csv("d:/data/adult/adult.test", header=None, skipinitialspace=True, skiprows=1)
        df = pd.concat([train, test], ignore_index=True)
        df.columns = ["age","workclass","fnlwgt","education","education-num",
                      "marital-status","occupation","relationship","race","sex",
                      "capital-gain","capital-loss","hours-per-week","native-country","income"]
        df["income"] = df["income"].astype(str).str.rstrip('.')
        
        y = (df["income"] == ">50K").astype(int).values
        X_df = df.drop("income", axis=1)
        
        cat_cols = ["workclass", "education", "marital-status", "occupation",
                    "relationship", "race", "sex", "native-country"]
        X_df = pd.get_dummies(X_df, columns=cat_cols, drop_first=False)
        X = X_df.values.astype(float)
        feature_names = list(X_df.columns)
        
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(y), min(n_samples, len(y)), replace=False)
        return X[idx], y[idx], feature_names
    except Exception as e:
        print(f"  Adult load fallback due to: {e}")
        X, y = make_classification(n_samples=n_samples, n_features=108, n_informative=20,
                                    n_redundant=10, random_state=seed, flip_y=0.01)
        return X.astype(float), y, [f"A{i}" for i in range(108)]

def load_german_data(n_samples=600, seed=42):
    try:
        df = pd.read_csv("d:/data/german/german.data", header=None, sep=r"\s+", engine="python")
        y = (df[20] == 2).astype(int).values
        X_df = df.drop(20, axis=1)
        
        cat_cols = [c for c in X_df.columns if X_df[c].dtype == object]
        X_df = pd.get_dummies(X_df, columns=cat_cols, drop_first=False)
        X = X_df.values.astype(float)
        feature_names = list(X_df.columns)
        
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(y), min(n_samples, len(y)), replace=False)
        return X[idx], y[idx], feature_names
    except Exception as e:
        print(f"  German load fallback due to: {e}")
        X, y = make_classification(n_samples=n_samples, n_features=61, n_informative=15,
                                    n_redundant=10, random_state=seed, flip_y=0.01)
        return X.astype(float), y, [f"G{i}" for i in range(61)]

def load_bank_data(n_samples=2000, seed=42):
    try:
        df = pd.read_csv("d:/data/bank/bank-full.csv", sep=";")
        y = (df["y"] == "yes").astype(int).values
        X_df = df.drop("y", axis=1)
        
        cat_cols = ["job","marital","education","default","housing","loan","contact","month","poutcome"]
        X_df = pd.get_dummies(X_df, columns=cat_cols, drop_first=False)
        X = X_df.values.astype(float)
        feature_names = list(X_df.columns)
        
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(y), min(n_samples, len(y)), replace=False)
        return X[idx], y[idx], feature_names
    except Exception as e:
        print(f"  Bank load fallback due to: {e}")
        X, y = make_classification(n_samples=n_samples, n_features=51, n_informative=15,
                                    n_redundant=10, random_state=seed, flip_y=0.01)
        return X.astype(float), y, [f"B{i}" for i in range(51)]

def generate_synthetic(seed, n_samples=1000):
    X, y = make_classification(n_samples=n_samples, n_features=20, n_informative=5,
                                n_redundant=10, random_state=seed, flip_y=0.01)
    return X, y, [f"F{i}" for i in range(20)]
