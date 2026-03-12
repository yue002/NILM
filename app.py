# app.py — NILM Flask Server (10s steady-core, Hysteresis, Power & Current Budgets)
# -*- coding: utf-8 -*-

import sys, json, collections
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from flask import Flask, request, jsonify

# ==== 1) Paths & settings ====
BEST_DIR = Path("saved_models/best")
BEST_INFO = BEST_DIR / "best_model.json"
WEIGHTS  = BEST_DIR / "model_best.weights.h5"
THR_PATH = BEST_DIR / "thresholds.json"
SCALERS  = Path("saved_models/scalers.pkl")
MANIFEST = Path("prep_out/manifest_plus.jsonl")

# --- Inference window (match Data Preparation) ---
WINDOW = 10
SAMPLES_PER_SECOND = 1.0

# --- Online smoothing & decisioning ---
PROB_EMA_ALPHA = 0.25    # lighter EMA for faster response on 10s
HYST_DELTA = 0.10        # hysteresis: thr_off = thr_on - 0.10

# --- Anomaly guard ---
ANOMALY_POWER_THRESHOLD = 20.0
ANOMALY_CURRENT_THRESHOLD = 0.10
ANOMALY_CONFIDENCE_THRESHOLD = 0.60

app = Flask(__name__)
print("[INFO] NILM Server booting...")

# ==== 2) Load artifacts ====
for p, name in [(BEST_INFO,"best_model.json"), (WEIGHTS,"weights"),
                (THR_PATH,"thresholds"), (SCALERS,"scalers.pkl"),
                (MANIFEST,"manifest_plus.jsonl")]:
    if not p.exists():
        print(f"[FATAL] Missing {name}: {p}"); sys.exit(1)

best = json.loads(BEST_INFO.read_text(encoding="utf-8"))
tuned_thresholds = json.loads(THR_PATH.read_text(encoding="utf-8"))
manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
scalers = joblib.load(SCALERS)
scaler_X, scaler_Y = scalers["X"], scalers["Y"]

MODEL_NAME = best["model_name"]
print(f"[INFO] Best model: {MODEL_NAME}")

# Inputs/targets
input_cols  = [c["col"] for c in manifest["inputs"]]
status_cols = [c["col"] for c in manifest["targets"] if c["col"].startswith("y_status__")]
power_cols  = [c["col"] for c in manifest["targets"] if c["col"].startswith("y_power__")]
device_names = [c.replace("y_status__","") for c in status_cols]

# map device -> index within power head
power_index_by_device = { col.replace("y_power__",""): i for i, col in enumerate(power_cols) }

# ==== 3) Model builder (covers common names) ====
from tensorflow.keras import Model, Input
from tensorflow.keras.layers import Dense, Dropout, GRU, LSTM, Bidirectional, Conv1D, Reshape
from tensorflow.keras.layers import LayerNormalization, Add, MultiHeadAttention, GlobalAveragePooling1D

def _heads(h, n_out):
    st = Dense(n_out['status'],  name='status',  activation='sigmoid')(h)
    pw = Dense(n_out['power'],   name='power',   activation='linear')(h)
    cu = Dense(n_out['current'], name='current', activation='linear')(h)
    vo = Dense(n_out['voltage'], name='voltage', activation='linear')(h)
    return [st, pw, cu, vo]

def build_cnn_gru(nf, no):
    inp = Input(shape=(nf,))
    x = Reshape((nf,1))(inp)
    x = Conv1D(32,5,activation='relu',padding='same')(x)
    x = Conv1D(64,5,activation='relu',padding='same')(x)
    x = GRU(128)(x); x = Dropout(0.3)(x)
    return Model(inp, _heads(x, no))

def build_hybrid_encoder(nf, no):
    inp = Input(shape=(nf,))
    x = Reshape((nf,1))(inp)
    x = Conv1D(32,7,activation='relu',padding='same')(x)
    x = Conv1D(64,5,activation='relu',padding='same')(x)
    x = LayerNormalization(epsilon=1e-6)(x)
    a = MultiHeadAttention(num_heads=4, key_dim=64)(x, x)
    x = Add()([x, a])
    x = GlobalAveragePooling1D()(x); x = Dropout(0.3)(x)
    return Model(inp, _heads(x, no))

builders = {
    "cnn_gru": build_cnn_gru,
    "hybrid_encoder_model": build_hybrid_encoder,
    "encoder_decoder": build_hybrid_encoder,
    "maed_net": build_hybrid_encoder,
    "gru": lambda nf,no: (lambda inp=Input(shape=(nf,)), x=Bidirectional(GRU(64))(Reshape((nf,1))(Input(shape=(nf,)))): Model(inp, _heads(Dropout(0.3)(x), no)))(),
    "lstm": lambda nf,no: (lambda inp=Input(shape=(nf,)), x=LSTM(128)(Reshape((nf,1))(Input(shape=(nf,)))): Model(inp, _heads(Dropout(0.3)(x), no)))(),
    "bilstm": lambda nf,no: (lambda inp=Input(shape=(nf,)), x=Bidirectional(LSTM(64))(Reshape((nf,1))(Input(shape=(nf,)))): Model(inp, _heads(Dropout(0.3)(x), no)))(),
    "cnn": lambda nf,no: (lambda inp=Input(shape=(nf,)), x=Reshape((nf,1))(Input(shape=(nf,))): (lambda x2=Conv1D(64,3,activation='relu',padding='same')(Conv1D(32,3,activation='relu',padding='same')(x)): Model(inp, _heads(GlobalAveragePooling1D()(x2), no)))()),
}

n_features = len(input_cols)
n_outs = {h: len([c for c in manifest["targets"] if c["col"].startswith(f"y_{h}__")]) for h in ["status","power","current","voltage"]}

build_fn = builders.get(MODEL_NAME, build_hybrid_encoder)
model = build_fn(n_features, n_outs)
model.load_weights(WEIGHTS)
print(f"[OK] Weights loaded: {WEIGHTS}")

# ==== 4) Online feature engineering (match Data Preparation steady-core) ====
def _trimmed_mean(x, lo=0.10, hi=0.90):
    x = np.asarray(x, dtype=float)
    if x.size == 0: return 0.0
    ql, qh = np.quantile(x, [lo, hi])
    sel = (x>=ql)&(x<=qh)
    return float(np.mean(x[sel])) if np.any(sel) else float(np.mean(x))

def _stable_subset(x, k=3.0):
    x = np.asarray(x, dtype=float)
    if x.size == 0: return x, 0.0
    med = np.median(x); mad = np.median(np.abs(x - med)) + 1e-9
    mask = np.abs(x - med) <= k * mad
    return x[mask], float(np.mean(mask))

def feature_engineer(win_df: pd.DataFrame) -> dict:
    """
    Steady-core features (keep names aligned with Data Preparation):
      - c_mean/std/rms/max/min/range  (robust via stable subset)
      - p_mean/rms/max                 (robust via stable subset)
      - pf_mean/pf_std
      - c_crest_factor
      - c_slope_mean/c_slope_max
      - c_thd (0.0 in 10s mode)
      - stability_c / stability_p
    """
    v = win_df["voltage"].astype(float).to_numpy()
    c = win_df["current"].astype(float).to_numpy()
    p = win_df["power"].astype(float).to_numpy()

    c_core, sc = _stable_subset(c, k=3.0)
    p_core, sp = _stable_subset(p, k=3.0)

    feats = {}
    c_max = float(np.max(c)) if c.size else 0.0
    c_min = float(np.min(c)) if c.size else 0.0

    feats.update({
        "c_mean": _trimmed_mean(c, 0.10, 0.90) if c.size else 0.0,
        "c_std":  float(np.std(c_core, ddof=1)) if c_core.size>1 else (float(np.std(c, ddof=1)) if c.size>1 else 0.0),
        "c_rms":  float(np.sqrt(np.mean(c_core**2))) if c_core.size else (float(np.sqrt(np.mean(c**2))) if c.size else 0.0),
        "c_max":  c_max,
        "c_min":  c_min,
        "c_range": c_max - c_min,

        "p_mean": _trimmed_mean(p, 0.10, 0.90) if p.size else 0.0,
        "p_rms":  float(np.sqrt(np.mean(p_core**2))) if p_core.size else (float(np.sqrt(np.mean(p**2))) if p.size else 0.0),
        "p_max":  float(np.max(p)) if p.size else 0.0,
    })

    denom = np.maximum(v*c, 1e-9)
    pf = np.clip(p/denom, 0.0, 1.0) if v.size and c.size and p.size else np.array([0.0])
    feats["pf_mean"] = float(np.mean(pf))
    feats["pf_std"]  = float(np.std(pf, ddof=1)) if pf.size>1 else 0.0

    feats["c_crest_factor"] = float((c_max/feats["c_rms"]) if feats["c_rms"]>1e-12 else 0.0)
    dc = np.diff(c) if c.size>1 else np.array([0.0])
    feats["c_slope_mean"] = float(np.mean(dc))
    feats["c_slope_max"]  = float(np.max(dc)) if dc.size else 0.0

    feats["c_thd"] = 0.0  # disabled at 10s

    feats["stability_c"] = sc
    feats["stability_p"] = sp

    return feats

# Self-check: ensure our online features cover manifest inputs
_needed = set(input_cols)
_have = set(feature_engineer(pd.DataFrame({"voltage":[220]*WINDOW,"current":[0.1]*WINDOW,"power":[20]*WINDOW})).keys())
missing_at_boot = list(_needed - _have)
if missing_at_boot:
    print("[FATAL] Online features missing these inputs from manifest:")
    for k in missing_at_boot: print("  -", k)
    sys.exit(1)

# ==== 5) State ====
data_buffer = collections.deque(maxlen=WINDOW)
prob_ema = None
energy_Wh_total = 0.0
last_on = set()  # hysteresis memory

# ==== 6) Routes ====
@app.get("/healthz")
def healthz():
    return jsonify({"status":"ok","model":MODEL_NAME,"devices":device_names,"window":WINDOW})

@app.get("/info")
def info():
    return jsonify({"inputs_expected": input_cols, "power_head_order": power_cols})

@app.post("/predict")
def predict():
    global prob_ema, energy_Wh_total, last_on

    payload = request.get_json(force=True, silent=True) or {}
    if all(k in payload for k in ("voltage","current","power")):
        rec = {"voltage":float(payload["voltage"]), "current":float(payload["current"]), "power":float(payload["power"])}
    elif all(k in payload for k in ("Voltage","Current","Power")):
        rec = {"voltage":float(payload["Voltage"]), "current":float(payload["Current"]), "power":float(payload["Power"])}
    else:
        return jsonify({"error":"Missing fields: voltage/current/power"}), 400

    data_buffer.append(rec)
    if len(data_buffer) < WINDOW:
        return jsonify({"status":"buffering","progress":f"{len(data_buffer)}/{WINDOW}"}), 202

    win = pd.DataFrame(list(data_buffer))
    feats = feature_engineer(win)

    try:
        x = np.array([feats[c] for c in input_cols], dtype=np.float32).reshape(1,-1)
    except KeyError as e:
        return jsonify({"error":f"Missing feature: {e.args[0]}", "have": list(feats.keys()), "need": input_cols}), 500

    x_scaled = scaler_X.transform(x)
    y = model.predict(x_scaled, verbose=0)
    p_status, p_power, _, _ = y  # shapes: (1, n_dev)

    # EMA
    prob_ema = p_status[0].copy() if prob_ema is None else (PROB_EMA_ALPHA*p_status[0] + (1-PROB_EMA_ALPHA)*prob_ema)
    probs = prob_ema

    # aggregates from window
    agg_p = float(feats["p_mean"])              # W
    agg_c = float(feats["c_mean"])              # A
    v_mean = float(np.mean(win["voltage"])) if "voltage" in win else 220.0

    # energy accumulation (approx. 1 second per call at 1 Hz)
    energy_Wh_total += max(0.0, agg_p) / 3600.0

    # anomaly guard
    max_prob = float(np.max(probs))
    if (agg_p > ANOMALY_POWER_THRESHOLD or agg_c > ANOMALY_CURRENT_THRESHOLD) and max_prob < ANOMALY_CONFIDENCE_THRESHOLD:
        return jsonify({
            "status":"anomaly_detected",
            "device":"Unknown Device",
            "power":round(agg_p,2),
            "current":round(agg_c,3),
            "voltage":round(v_mean,1),
            "energy_Wh_total":round(energy_Wh_total,4),
            "confidence_percent":round(max_prob*100,1)
        })

    # decisions with hysteresis
    on_list = []
    for i, dev in enumerate(device_names):
        thr_on = float(tuned_thresholds.get(f"y_status__{dev}", tuned_thresholds.get(dev, 0.50)))
        thr_off = max(0.3, thr_on - HYST_DELTA)
        p = probs[i]
        was_on = (dev in last_on)
        is_on = (p > thr_off) if was_on else (p > thr_on)

        if is_on:
            last_on.add(dev)
            # power inverse-transform using correct head index
            power_col = f"y_power__{dev}"
            pow_w = 0.0
            if dev in power_index_by_device:
                idx = power_index_by_device[dev]
                raw = p_power[:, idx].reshape(-1,1)
                if power_col in scaler_Y:
                    pow_w = float(scaler_Y[power_col].inverse_transform(raw).ravel()[0])
                else:
                    pow_w = float(raw.ravel()[0])
            if pow_w < 0: pow_w = 0.0
            on_list.append({"device":dev, "status":"ON", "prob":round(float(p),3), "power":round(pow_w,4)})
        else:
            last_on.discard(dev)

    # ====== START: Power budget & superlabel handling ======
    def is_superlabel(name: str) -> bool:
        return name.startswith("SuperLabel__")

    def family_from_super(name: str) -> str:
        return name.split("__", 1)[1] if is_superlabel(name) else name

    children = [d for d in on_list if not is_superlabel(d["device"])]
    supers   = [d for d in on_list if is_superlabel(d["device"])]

    if not children and supers:
        for s in supers:
            children.append({
                "device": family_from_super(s["device"]),
                "status": s.get("status", "ON"),
                "prob":   s.get("prob"),
                "power":  float(s.get("power", 0.0))
            })

    agg_p = max(0.0, agg_p)
    pred_sum = float(sum(float(d["power"]) for d in children))

    normalized = []
    if agg_p == 0.0:
        normalized = [{"device": d["device"], "status": d.get("status","ON"),
                        "prob": d.get("prob"), "power": 0.0} for d in children]
    else:
        if pred_sum <= 1e-9:
            normalized = [{"device": "Unknown Load", "status": "ON", "prob": None, "power": round(agg_p, 2)}]
        else:
            scale = agg_p / pred_sum
            for d in children:
                normalized.append({**d, "power": float(d["power"]) * scale})
            # rounding fix
            ps = [round(x["power"], 2) for x in normalized]
            dp = round(agg_p - round(sum(ps), 2), 2)
            if ps and abs(dp) >= 0.01:
                ps[-1] = round(ps[-1] + dp, 2)
                for k, d in enumerate(normalized): d["power"] = ps[k]

    # ====== CURRENT budget (I ≈ P/V, then scale to match aggregate current) ======
    eps_v = 1e-6 if v_mean == 0 else 0.0
    for d in normalized:
        d["current_est"] = float(d["power"]) / max(v_mean, eps_v)

    pred_sum_c = float(sum(d["current_est"] for d in normalized))
    norm_pc = []
    agg_c = max(0.0, agg_c)
    if agg_c == 0.0:
        norm_pc = [{**d, "current": 0.0} for d in normalized]
    elif pred_sum_c <= 1e-9:
        norm_pc = [{"device":"Unknown Load","status":"ON","prob":None,
                    "power": round(agg_p, 2), "current": round(agg_c, 3)}]
    else:
        scale_c = agg_c / pred_sum_c
        for d in normalized:
            curr = d["current_est"] * scale_c
            norm_pc.append({**d, "current": curr})
        # rounding fix for current
        cs = [round(x["current"], 3) for x in norm_pc]
        dc = round(agg_c - round(sum(cs), 3), 3)
        if cs and abs(dc) >= 0.001:
            cs[-1] = round(cs[-1] + dc, 3)
            for k, d in enumerate(norm_pc): d["current"] = cs[k]
    for d in norm_pc:
        d.pop("current_est", None)

    # shares from power
    total_power = round(sum(x["power"] for x in norm_pc), 2)
    for d in norm_pc:
        d["share_percent"] = round((d["power"] / total_power * 100.0) if total_power > 0 else 0.0, 1)

    resp = {
        "status": "success",
        "window_sec": WINDOW,
        "voltage": round(v_mean, 1),
        "total_current": round(agg_c, 3),
        "total_power": total_power,
        "energy_Wh_total": round(energy_Wh_total, 4),
        "predictions": norm_pc if norm_pc else [{"device":"All Off","power":0.0,"current":0.0,"prob":1.0,"share_percent":0.0}]
    }
    return jsonify(resp)
    # ====== END: Power & Current budget handling ======

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
