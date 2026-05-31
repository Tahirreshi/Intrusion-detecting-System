import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.inspection import permutation_importance


# ------------------ HELPERS ------------------

def normalize_columns(df):
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df


def find_label_column(df):
    candidates = ["label", "attack", "class", "target"]
    for c in df.columns:
        if c.lower() in candidates:
            return c
    return None


def map_labels(val):
    val = str(val).lower()
    if "benign" in val or "normal" in val:
        return "Normal"
    return "Intrusion"


def compute_risk(conf):
    if conf > 0.75:
        return "High"
    elif conf > 0.4:
        return "Medium"
    return "Low"


# ------------------ CLEANING ------------------

def clean_numeric(df):
    df = df.replace([np.inf, -np.inf], np.nan)

    # fill safely
    for col in df.columns:
        if df[col].isna().all():
            df[col] = 0
        else:
            df[col] = df[col].fillna(df[col].median())

    # clip extreme
    df = df.clip(-1e9, 1e9)

    return df


# ------------------ MAIN ------------------

import os
import joblib

MODEL_PATH = "model/model.pkl"
SCALER_PATH = "model/scaler.pkl"

def detect_intrusion(df, mode="auto"):
    df = df.copy()
    df = normalize_columns(df)

    label_col = find_label_column(df)

    # ---------- MODE 1: SUPERVISED RANDOM FOREST ----------
    if mode == "supervised" or (mode == "auto" and not label_col):
        if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
            try:
                model = joblib.load(MODEL_PATH)
                scaler = joblib.load(SCALER_PATH)

                from utils.feature_mapper import map_features
                X = map_features(df)
                X_scaled = scaler.transform(X)

                preds = model.predict(X_scaled)
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(X_scaled)[:, 1]
                else:
                    probs = np.ones(len(preds)) * 0.9

                df["result"] = ["Intrusion" if p == 1 else "Normal" for p in preds]
                # If label exists, keep original attack details, otherwise match result
                df["attack_type"] = df[label_col] if label_col else df["result"]
                df["confidence"] = probs
                df["risk"] = df["confidence"].apply(compute_risk)

                return df, "supervised-rf"
            except Exception as e:
                print("Supervised model prediction failed, falling back to Auto-ML:", e)

    # ---------- MODE 2: LABEL ----------
    if mode == "label" and label_col:
        df["result"] = df[label_col].apply(map_labels)
        df["attack_type"] = df[label_col]

        counts = df[label_col].value_counts(normalize=True).to_dict()
        df["confidence"] = df[label_col].apply(lambda x: 1 - counts.get(x, 0.5))
        df["risk"] = df["confidence"].apply(compute_risk)

        return df, "dataset-label"

    # ---------- MODE 3: AUTO ML (Isolation Forest) ----------
    numeric_df = df.select_dtypes(include=np.number)

    if numeric_df.shape[1] < 3:
        # fallback mode
        df["result"] = "Normal"
        df["attack_type"] = "Unknown"
        df["confidence"] = 0.1
        df["risk"] = "Low"
        return df, "fallback-safe"

    numeric_df = clean_numeric(numeric_df)

    scaler = StandardScaler()
    X = scaler.fit_transform(numeric_df)

    model = IsolationForest(
        n_estimators=120,
        contamination=0.25,
        random_state=42
    )

    preds = model.fit_predict(X)
    scores = -model.decision_function(X)

    df["result"] = ["Intrusion" if p == -1 else "Normal" for p in preds]
    df["attack_type"] = df[label_col] if label_col else df["result"]

    # normalize scores
    scores_norm = (scores - scores.min()) / (scores.max() - scores.min() + 1e-6)

    df["confidence"] = scores_norm
    df["risk"] = df["confidence"].apply(compute_risk)

    return df, "unsupervised-if"


# ------------------ FEATURE IMPORTANCE ------------------

def get_top_features(df, mode="unsupervised-if"):
    try:
        # If supervised RF was used, we can get exact feature importances directly from the model
        if "supervised" in mode and os.path.exists(MODEL_PATH):
            try:
                model = joblib.load(MODEL_PATH)
                importances = model.feature_importances_
                cols = ["duration", "count", "dst_port"]
                return dict(sorted(zip(cols, importances), key=lambda x: x[1], reverse=True))
            except Exception as e:
                print("Supervised feature importance error:", e)

        numeric_df = df.select_dtypes(include=np.number)

        # Exclude prediction columns and labels to prevent circular dependency
        exclude_cols = ["confidence", "risk", "result", "label"]
        cols_to_use = [c for c in numeric_df.columns if c not in exclude_cols]
        
        if len(cols_to_use) < 3:
            return {}

        numeric_df = numeric_df[cols_to_use]
        numeric_df = clean_numeric(numeric_df)

        scaler = StandardScaler()
        X = scaler.fit_transform(numeric_df)

        # Downsample to maximum 1000 rows to prevent huge performance bottleneck
        n_samples = X.shape[0]
        if n_samples > 1000:
            indices = np.random.choice(n_samples, 1000, replace=False)
            X_sample = X[indices]
        else:
            X_sample = X

        model = IsolationForest(contamination=0.25, random_state=42)
        model.fit(X_sample)

        try:
            y_pred = model.predict(X_sample)
            
            # Custom accuracy-based scorer since IsolationForest lacks a standard score() method
            def accuracy_scorer(estimator, X_val, y_val):
                preds = estimator.predict(X_val)
                return np.mean(preds == y_val)

            r = permutation_importance(model, X_sample, y_pred, scoring=accuracy_scorer, n_repeats=3, random_state=42)
            importance = dict(zip(numeric_df.columns, r.importances_mean))
        except Exception as e:
            print("Permutation importance inner error:", e)
            importance = {}

        # fallback if weak
        if not importance or all(v == 0 for v in importance.values()):
            importance = numeric_df.var().to_dict()

        return dict(sorted(importance.items(), key=lambda x: x[1], reverse=True)[:8])

    except Exception as e:
        print("Feature importance error:", e)

        # final fallback
        numeric_df = df.select_dtypes(include=np.number)
        importance = numeric_df.var().to_dict()

        return dict(sorted(importance.items(), key=lambda x: x[1], reverse=True)[:8])