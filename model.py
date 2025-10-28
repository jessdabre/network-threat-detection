#!/usr/bin/env python3
"""
train_xgb_multiclass_fixed.py
"""

import os
import hashlib
import argparse
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import xgboost as xgb
import joblib

# -----------------------
# Config
# -----------------------
CSV_PATH = "network_data.csv"
MODEL_OUT = "xgb_model.json"
ARTIFACTS_OUT = "artifacts.joblib"
SEED = 42

# 🟢 CHANGE THIS depending on your target column
# Use "attack_cat" for multiclass (DoS, Normal, etc.)
# Use "Label" for binary classification (0/1)
target_col = "attack_cat"

# -----------------------
# Helpers
# -----------------------
def hash_to_int(x, mod=2**31 - 1):
    if pd.isna(x):
        x = "missing"
    h = hashlib.md5(str(x).encode("utf8")).hexdigest()
    return int(h[:15], 16) % mod


# -----------------------
# 1. Load CSV
# -----------------------
print(f"Reading CSV from {CSV_PATH} ...")
df = pd.read_csv(CSV_PATH)
print(f"Loaded shape: {df.shape}")
print("Columns:", list(df.columns))

if target_col not in df.columns:
    raise SystemExit(f"Target column '{target_col}' not found. Choose one from: {list(df.columns)}")

# -----------------------
# 2. Encode target
# -----------------------
le = LabelEncoder()
df[target_col] = df[target_col].astype(str)
y = le.fit_transform(df[target_col])
print(f"Classes ({len(le.classes_)}): {list(le.classes_)}")

# -----------------------
# 3. Feature preparation
# -----------------------
if "timestamp" in df.columns:
    print("Dropping 'timestamp' column.")
    df = df.drop(columns=["timestamp"])

X = df.drop(columns=[target_col])

# Hash IP columns
for ipcol in ["srcip", "dstip"]:
    if ipcol in X.columns:
        print(f"Hashing IP column: {ipcol}")
        X[ipcol + "_hash"] = X[ipcol].apply(hash_to_int)
        X = X.drop(columns=[ipcol])

# Encode categorical columns
obj_cols = X.select_dtypes(include=["object"]).columns.tolist()
if obj_cols:
    print("Encoding object columns:", obj_cols)
    X[obj_cols] = X[obj_cols].fillna("missing")
    ord_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X[obj_cols] = ord_enc.fit_transform(X[obj_cols])
else:
    ord_enc = None

# Impute numeric NAs
num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
for c in num_cols:
    if X[c].isna().any():
        X[c].fillna(X[c].median(), inplace=True)

# -----------------------
# 4. Train/Test Split
# -----------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

dtrain = xgb.DMatrix(X_train, label=y_train)
dtest = xgb.DMatrix(X_test, label=y_test)

num_classes = len(np.unique(y))
print("Num classes:", num_classes)

# -----------------------
# 5. Train XGBoost
# -----------------------
params = {
    "objective": "multi:softmax" if num_classes > 2 else "binary:logistic",
    "num_class": num_classes if num_classes > 2 else None,
    "eval_metric": "mlogloss",
    "eta": 0.1,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "seed": SEED,
}

print("Training model...")
model = xgb.train(
    params,
    dtrain,
    num_boost_round=200,
    evals=[(dtest, "test")],
    early_stopping_rounds=10,
    verbose_eval=True,
)

# -----------------------
# 6. Evaluate
# -----------------------
print("Predicting...")
y_pred = model.predict(dtest)
y_pred = (y_pred > 0.5).astype(int) if num_classes == 2 else y_pred

acc = accuracy_score(y_test, y_pred)
print(f"\n✅ Accuracy: {acc * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# -----------------------
# 7. Save model
# -----------------------
model.save_model(MODEL_OUT)
joblib.dump({"label_encoder": le, "ordinal_encoder": ord_enc}, ARTIFACTS_OUT)
print(f"\nModel saved to {MODEL_OUT}")
print(f"Encoders saved to {ARTIFACTS_OUT}")
