#!/usr/bin/env python3
"""
simulate_and_monitor.py - FIXED & COMPATIBLE VERSION

- Simulates network flows (benign + attack) in a background thread.
- Loads an XGBoost model + encoders (xgb_model.json, artifacts.joblib) if present.
- Compatible with the training script's artifact format.
- Continuously consumes simulated flows, preprocesses them, predicts attack/normal,
  and prints alerts in real-time.

Usage:
    python simulate_and_monitor.py

Requirements:
    pip install pandas numpy scikit-learn xgboost joblib faker tqdm
"""

import os
import time
import threading
import queue
import hashlib
import random
import numpy as np
import pandas as pd
import joblib
from faker import Faker

# try import xgboost
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.model_selection import train_test_split

fake = Faker()
random.seed(42)
np.random.seed(42)

# -----------------------
# Config
# -----------------------
MODEL_PATH = "xgb_model.json"
ARTIFACTS_PATH = "artifacts.joblib"
SIMULATED_BATCH_SIZE = 32      # how many flows to produce before consumer predicts
PRODUCER_SLEEP = 0.02         # seconds between producing individual flows
PREDICT_BATCH_INTERVAL = 0.5  # seconds between prediction cycles if queue isn't full
SIM_DURATION = None           # seconds to run simulation; None = infinite until Ctrl+C
VERBOSE = True

# -----------------------
# Helpers (must match training preprocessing)
# -----------------------
def hash_to_int(x, mod=2**31 - 1):
    if pd.isna(x):
        x = "missing"
    h = hashlib.md5(str(x).encode("utf8")).hexdigest()
    return int(h[:15], 16) % mod

def generate_flow(attack_type=None):
    """
    Return a dict representing one flow. If attack_type is None -> benign flow.
    attack_type may be one of ["DDoS","PortScan","SQLi","BruteForce","XSS"].
    """
    ts = pd.Timestamp.now().isoformat()
    srcip = fake.ipv4_private()
    dstip = fake.ipv4_public()
    sport = random.randint(1024, 65535)
    dsport = random.choice([80, 443, 53, 22, 3389, random.randint(1024, 65535)])
    proto = random.choice(["tcp", "udp", "icmp"])
    service = "http" if dsport in (80, 8080) else ("dns" if dsport==53 else random.choice(["other","ssh","ftp","smtp"]))
    state = random.choice(["CON","FIN","INT","REQ","RST","TIME_WAIT"])

    # base benign stats
    dur = max(0.0001, np.random.exponential(scale=1.0))
    sbytes = int(np.random.lognormal(mean=7.2, sigma=1.1))
    dbytes = int(np.random.lognormal(mean=6.8, sigma=1.2))
    spkts = max(1, int(np.random.poisson(8)))
    dpkts = max(0, int(np.random.poisson(6)))
    pkts = spkts + dpkts
    sload = round(sbytes / max(1e-6, dur), 3)
    dload = round(dbytes / max(1e-6, dur), 3)
    mean_pkt_size = round((sbytes + dbytes) / max(1, pkts), 3)
    stdpkt = round(np.random.uniform(0, mean_pkt_size*0.6), 3)
    sttl = random.randint(30,128)
    dttl = random.randint(30,128)
    tcprtt = round(np.random.exponential(scale=0.02), 6)
    synack = int(random.random() < 0.2)
    ackdat = int(random.random() < 0.9)
    flags = random.choice(["SYN","SYN-ACK","ACK","PSH-ACK","RST","FIN","NONE"])
    trans_depth = random.randint(1,6)
    res_bdy_len = max(0, int(np.random.normal(loc=mean_pkt_size*2, scale=50)))
    is_sm_ips_ports = int(random.random() < 0.01)
    Sjit = round(np.random.uniform(0,1),3)
    Djit = round(np.random.uniform(0,1),3)
    Stime = round(np.random.uniform(0,10),4)
    Ltime = round(np.random.uniform(0,10),4)
    Sintpkt = round(np.random.uniform(0,0.1),6)
    Dintpkt = round(np.random.uniform(0,0.1),6)
    ct_srv_src = random.randint(0,50)
    ct_dst_ltm = random.randint(0,200)
    ct_src_dport_ltm = random.randint(0,200)
    ct_dst_sport_ltm = random.randint(0,200)
    ct_dst_src_ltm = random.randint(0,200)
    ct_srv_dst = random.randint(0,100)
    ct_src_ltm = random.randint(0,100)
    is_ftp_login = int(random.random() < 0.001)
    bytes_ratio = round(sbytes / (dbytes + 1.0), 3)
    pkt_ratio = round(spkts / (dpkts + 1.0), 3)
    sbytes_per_pkt = round(sbytes / max(1,spkts), 3)
    dbytes_per_pkt = round(dbytes / max(1,dpkts), 3)

    flow = {
        "timestamp": ts,
        "srcip": srcip, "dstip": dstip, "sport": sport, "dsport": dsport,
        "proto": proto, "service": service, "state": state,
        "dur": dur, "sbytes": sbytes, "dbytes": dbytes,
        "spkts": spkts, "dpkts": dpkts, "pkts": pkts,
        "sload": sload, "dload": dload, "mean_pkt_size": mean_pkt_size,
        "stdpkt": stdpkt, "sttl": sttl, "dttl": dttl, "tcprtt": tcprtt,
        "synack": synack, "ackdat": ackdat, "flags": flags,
        "trans_depth": trans_depth, "res_bdy_len": res_bdy_len,
        "is_sm_ips_ports": is_sm_ips_ports, "Sjit": Sjit, "Djit": Djit,
        "Stime": Stime, "Ltime": Ltime, "Sintpkt": Sintpkt, "Dintpkt": Dintpkt,
        "ct_srv_src": ct_srv_src, "ct_dst_ltm": ct_dst_ltm, "ct_src_dport_ltm": ct_src_dport_ltm,
        "ct_dst_sport_ltm": ct_dst_sport_ltm, "ct_dst_src_ltm": ct_dst_src_ltm,
        "ct_srv_dst": ct_srv_dst, "ct_src_ltm": ct_src_ltm, "is_ftp_login": is_ftp_login,
        "bytes_ratio": bytes_ratio, "pkt_ratio": pkt_ratio, "sbytes_per_pkt": sbytes_per_pkt,
        "dbytes_per_pkt": dbytes_per_pkt,
        "attack_cat": "Normal",
        "Label": 0
    }

    if attack_type:
        flow["attack_cat"] = attack_type
        flow["Label"] = 1
        if attack_type == "DDoS":
            # Extreme high volume
            flow["sbytes"] = int(np.random.uniform(5e5, 2e6))
            flow["spkts"] = int(np.random.uniform(2000, 10000))
            flow["pkts"] = flow["spkts"] + flow["dpkts"]
            flow["dur"] = round(np.random.uniform(0.01, 1.0), 6)
            flow["sload"] = round(flow["sbytes"] / max(1e-6, flow["dur"]), 3)
            flow["mean_pkt_size"] = round((flow["sbytes"] + flow["dbytes"]) / max(1, flow["pkts"]), 3)
            flow["flags"] = "SYN"
            flow["state"] = "INT"
            flow["ct_srv_src"] = int(np.random.uniform(100, 500))
            flow["ct_dst_ltm"] = int(np.random.uniform(500, 2000))
        elif attack_type == "PortScan":
            # Very short connections to many ports
            flow["dsport"] = random.choice([22,23,25,80,443,445,3306,3389])
            flow["dur"] = round(np.random.uniform(0.0001, 0.01), 6)
            flow["spkts"] = int(np.random.uniform(1, 3))
            flow["dpkts"] = 0
            flow["pkts"] = flow["spkts"]
            flow["sbytes"] = int(np.random.uniform(40, 200))
            flow["dbytes"] = 0
            flow["is_sm_ips_ports"] = 1
            flow["flags"] = "SYN"
            flow["state"] = "INT"
            flow["sload"] = round(flow["sbytes"] / max(1e-6, flow["dur"]), 3)
            flow["ct_dst_sport_ltm"] = int(np.random.uniform(50, 200))
        elif attack_type == "SQLi":
            # Large request payloads
            flow["service"] = "http"
            flow["dsport"] = 80
            flow["trans_depth"] = random.randint(5,15)
            flow["res_bdy_len"] = int(np.random.uniform(5000, 50000))
            flow["sbytes"] = int(np.random.uniform(2000, 20000))
            flow["spkts"] = int(np.random.uniform(50, 200))
            flow["pkts"] = flow["spkts"] + flow["dpkts"]
            flow["flags"] = "PSH-ACK"
            flow["state"] = "CON"
        elif attack_type == "BruteForce":
            # Many authentication attempts
            flow["service"] = random.choice(["ssh","ftp"])
            flow["dsport"] = 22 if flow["service"] == "ssh" else 21
            flow["spkts"] = int(np.random.uniform(100, 1000))
            flow["dpkts"] = int(np.random.uniform(50, 500))
            flow["pkts"] = flow["spkts"] + flow["dpkts"]
            flow["sbytes"] = int(np.random.uniform(5000, 50000))
            flow["dbytes"] = int(np.random.uniform(2000, 20000))
            flow["flags"] = "ACK"
            flow["state"] = "CON"
            flow["ct_srv_src"] = int(np.random.uniform(20, 100))
        elif attack_type == "XSS":
            # HTTP with suspicious patterns
            flow["service"] = "http"
            flow["dsport"] = 80
            flow["dbytes"] = int(np.random.uniform(1000, 20000))
            flow["sbytes"] = int(np.random.uniform(500, 5000))
            flow["trans_depth"] = random.randint(3,10)
            flow["flags"] = "PSH-ACK"
            flow["state"] = "CON"

    return flow

ATTACK_TYPES = ["DDoS", "PortScan", "SQLi", "BruteForce", "XSS"]

# -----------------------
# Model loading / fallback training
# -----------------------
def load_model_and_artifacts():
    """
    Try to load an XGBoost model and artifacts from MODEL_PATH and ARTIFACTS_PATH.
    Returns (model_booster or None, artifacts dict or None).
    """
    if os.path.exists(MODEL_PATH) and os.path.exists(ARTIFACTS_PATH):
        try:
            booster = xgb.Booster()
            booster.load_model(MODEL_PATH)
            artifacts = joblib.load(ARTIFACTS_PATH)
            if VERBOSE:
                print(f"[+] Loaded model {MODEL_PATH} and artifacts {ARTIFACTS_PATH}")
            
            # Normalize artifacts format (handle both old and new formats)
            if "label_encoder" in artifacts:
                # Old format from training script
                le = artifacts["label_encoder"]
                artifacts["label_encoder_classes"] = list(le.classes_)
            
            return booster, artifacts
        except Exception as e:
            print("[!] Failed to load model/artifacts:", e)
            return None, None
    return None, None

def train_fallback_model(save=True):
    """
    Train a quick fallback model on a small synthetic dataset and save it.
    Returns (booster, artifacts)
    """
    if VERBOSE:
        print("[*] Training fallback XGBoost model on small synthetic dataset...")

    rows = []
    N_BENIGN = 2000
    N_ATTACK = 800
    for _ in range(N_BENIGN):
        rows.append(generate_flow(attack_type=None))
    for _ in range(N_ATTACK):
        rows.append(generate_flow(attack_type=random.choice(ATTACK_TYPES)))

    df = pd.DataFrame(rows)
    target_col = "attack_cat"

    if "timestamp" in df.columns:
        df = df.drop(columns=["timestamp"])

    X = df.drop(columns=[target_col]).copy()
    for ipcol in ["srcip","dstip"]:
        if ipcol in X.columns:
            X[ipcol + "_hash"] = X[ipcol].apply(hash_to_int)
            X = X.drop(columns=[ipcol])

    obj_cols = X.select_dtypes(include=["object"]).columns.tolist()
    ord_enc = None
    if obj_cols:
        X[obj_cols] = X[obj_cols].fillna("missing")
        ord_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X[obj_cols] = ord_enc.fit_transform(X[obj_cols])

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    for c in num_cols:
        if X[c].isna().any():
            X[c].fillna(X[c].median(), inplace=True)

    le = LabelEncoder()
    y = le.fit_transform(df[target_col].astype(str))

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)

    num_classes = len(np.unique(y))
    params = {
        "objective": "multi:softprob" if num_classes > 2 else "binary:logistic",
        "num_class": num_classes if num_classes > 2 else None,
        "eval_metric": "mlogloss",
        "eta": 0.1,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "seed": 42
    }
    watchlist = [(dtrain, "train"), (dval, "val")]
    bst = xgb.train(params, dtrain, num_boost_round=100, evals=watchlist, early_stopping_rounds=10, verbose_eval=False)

    artifacts = {
        "label_encoder": le,
        "ordinal_encoder": ord_enc,
        "label_encoder_classes": list(le.classes_),
        "feature_names": list(X.columns)
    }

    if save:
        try:
            bst.save_model(MODEL_PATH)
            joblib.dump(artifacts, ARTIFACTS_PATH)
            if VERBOSE:
                print(f"[+] Saved fallback model to {MODEL_PATH} and artifacts to {ARTIFACTS_PATH}")
        except Exception as e:
            print("[!] Failed to save fallback model/artifacts:", e)

    return bst, artifacts

# -----------------------
# Producer thread
# -----------------------
def producer(q, stop_event, attack_rate=0.05):
    """Generate simulated network flows"""
    while not stop_event.is_set():
        if random.random() < attack_rate:
            attack_type = random.choice(ATTACK_TYPES)
        else:
            attack_type = None
        flow = generate_flow(attack_type=attack_type)
        q.put(flow)
        time.sleep(PRODUCER_SLEEP)

# -----------------------
# Consumer thread
# -----------------------
def consumer(q, stop_event, booster, artifacts):
    """
    Continuously read from queue, batch flows, preprocess, and predict.
    """
    buffer = []
    
    # Extract artifacts
    ord_enc = artifacts.get("ordinal_encoder") if artifacts else None
    label_classes = artifacts.get("label_encoder_classes") if artifacts else None
    feature_names = artifacts.get("feature_names") if artifacts else None
    
    # Get feature names from the booster if not in artifacts
    if feature_names is None and booster is not None:
        feature_names = booster.feature_names
    
    last_predict_time = time.time()
    
    while not stop_event.is_set():
        try:
            item = q.get(timeout=PREDICT_BATCH_INTERVAL)
            buffer.append(item)
            if len(buffer) >= SIMULATED_BATCH_SIZE:
                df = pd.DataFrame(buffer)
                buffer.clear()
            else:
                if (time.time() - last_predict_time) < PREDICT_BATCH_INTERVAL:
                    continue
                if len(buffer) == 0:
                    continue
                df = pd.DataFrame(buffer)
                buffer.clear()
        except queue.Empty:
            if len(buffer) == 0:
                continue
            df = pd.DataFrame(buffer)
            buffer.clear()

        last_predict_time = time.time()

        # Preprocess (match training script exactly)
        if "timestamp" in df.columns:
            df = df.drop(columns=["timestamp"])
        
        # Drop target columns (these shouldn't be features)
        for col in ["attack_cat", "Label"]:
            if col in df.columns:
                df = df.drop(columns=[col])
        
        # Hash IPs
        for ipcol in ["srcip","dstip"]:
            if ipcol in df.columns:
                df[ipcol + "_hash"] = df[ipcol].apply(hash_to_int)
                df = df.drop(columns=[ipcol])

        # Encode object columns
        obj_cols = df.select_dtypes(include=["object"]).columns.tolist()
        if len(obj_cols) > 0:
            df[obj_cols] = df[obj_cols].fillna("missing")
            if ord_enc is not None:
                try:
                    df[obj_cols] = ord_enc.transform(df[obj_cols])
                except Exception as e:
                    if VERBOSE:
                        print(f"[!] Encoder transform failed, using fallback: {e}")
                    for col in obj_cols:
                        df[col] = df[col].astype('category').cat.codes
            else:
                for col in obj_cols:
                    df[col] = df[col].astype('category').cat.codes

        # Impute numeric NAs
        for c in df.select_dtypes(include=[np.number]).columns:
            if df[c].isna().any():
                df[c].fillna(df[c].median(), inplace=True)

        # Align with expected features
        if feature_names is not None:
            # Add missing columns
            for col in feature_names:
                if col not in df.columns:
                    df[col] = 0
            # Select only expected columns in correct order
            df = df[feature_names]

        # Predict
        try:
            dmat = xgb.DMatrix(df)
            preds = booster.predict(dmat)
        except Exception as e:
            print(f"[!] Prediction failed: {e}")
            continue

        # Interpret predictions
        alerts = []
        if label_classes is not None:
            if len(label_classes) == 2:
                # Binary classification
                if preds.ndim == 1:
                    pred_labels = (preds > 0.5).astype(int)
                else:
                    pred_labels = preds.argmax(axis=1)
                for i, lab in enumerate(pred_labels):
                    if lab == 1:
                        alerts.append((i, df.iloc[i].to_dict(), label_classes[lab]))
            else:
                # Multiclass
                if preds.ndim == 2:
                    pred_idx = preds.argmax(axis=1)
                else:
                    pred_idx = preds.astype(int)
                for i, lab in enumerate(pred_idx):
                    if lab < len(label_classes):
                        label_name = label_classes[lab]
                        if label_name.lower() not in ["normal", "benign"]:
                            alerts.append((i, df.iloc[i].to_dict(), label_name))

        # Print alerts
        for (i, rec, label_name) in alerts:
            print(f"\n🚨 [ALERT] Detected attack: {label_name}")
            summary_keys = ["srcip_hash","dstip_hash","sport","dsport","proto","service","sbytes","dbytes","dur"]
            sum_parts = [f"{k}={rec.get(k, 'N/A')}" for k in summary_keys if k in rec]
            print("  " + ", ".join(sum_parts))
        
        if VERBOSE and len(df) > 0:
            # Show prediction distribution for debugging
            if label_classes is not None:
                if len(label_classes) == 2:
                    if preds.ndim == 1:
                        pred_labels = (preds > 0.5).astype(int)
                    else:
                        pred_labels = preds.argmax(axis=1)
                    unique, counts = np.unique(pred_labels, return_counts=True)
                    pred_dist = dict(zip([label_classes[u] if u < len(label_classes) else str(u) for u in unique], counts))
                else:
                    if preds.ndim == 2:
                        pred_idx = preds.argmax(axis=1)
                    else:
                        pred_idx = preds.astype(int)
                    unique, counts = np.unique(pred_idx, return_counts=True)
                    pred_dist = dict(zip([label_classes[u] if u < len(label_classes) else str(u) for u in unique], counts))
                print(f"[monitor] batch={len(df)} flows | predictions: {pred_dist} | alerts: {len(alerts)}")

# -----------------------
# Main
# -----------------------
def main():
    booster, artifacts = load_model_and_artifacts()
    if booster is None:
        booster, artifacts = train_fallback_model(save=True)

    q = queue.Queue(maxsize=10000)
    stop_event = threading.Event()
    prod_thread = threading.Thread(target=producer, args=(q, stop_event, 0.20), daemon=True)  # 20% attack rate for testing
    cons_thread = threading.Thread(target=consumer, args=(q, stop_event, booster, artifacts), daemon=True)

    print("[*] Starting producer and consumer threads. Press Ctrl+C to stop.")
    prod_thread.start()
    cons_thread.start()

    start = time.time()
    try:
        while SIM_DURATION is None or (time.time() - start) < SIM_DURATION:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[!] Interrupted by user — stopping...")
    finally:
        stop_event.set()
        prod_thread.join(timeout=2.0)
        cons_thread.join(timeout=2.0)
        print("[*] Stopped.")

if __name__ == "__main__":
    main()