# train_from_manifest.py
# -*- coding: utf-8 -*-


import os, sys, json, math, warnings, shutil, random, re
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd

# --- Console / Progress friendliness (Windows-safe) ---
try:
    from colorama import just_fix_windows_console
    just_fix_windows_console()
except Exception:
    pass

from tqdm.auto import tqdm
from tqdm.keras import TqdmCallback

import tensorflow as tf
from tensorflow.keras import Model, Input
from tensorflow.keras.layers import (
    Dense, Dropout, GRU, LSTM, Bidirectional, Conv1D,
    MultiHeadAttention, LayerNormalization, GlobalAveragePooling1D,
    Add, Reshape
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import BinaryCrossentropy, Huber

from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import (
    f1_score, precision_score, recall_score, classification_report,
    mean_absolute_error, confusion_matrix, accuracy_score
)
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.multioutput import MultiOutputClassifier

import joblib

# --- Force non-GUI backend to avoid tkinter/thread issues ---
import os as _os_for_mpl
_os_for_mpl.environ["MPLBACKEND"] = "Agg"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.ioff()

import seaborn as sns


warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
tf.random.set_seed(42); np.random.seed(42); random.seed(42)

# ========================= CONFIGURATION =========================
config = {
    # --- Paths & Directories ---
    'paths': {
        'manifest_path': "prep_out/manifest_plus.jsonl",
        'saved_model_dir': "saved_models",
        'plot_dir': "training_plots",   # legacy flat plot dir (still saved)
        'runs_root': "runs"
    },
    # --- Main Controls ---
    'main_controls': {
        'run_training': True,
        'run_knn_eval': True,
        'run_infer_demo': True
    },
    # --- Optimization & Performance ---
    'optimization': {
        'fast_mode': False,
        'training_data_fraction': 1.0,
        'jit_compile': True  # Enable XLA when GPU exists
    },
    # --- Model Selection ---
    'models_to_run': [
        'dnn','maed_net','hybrid_encoder_model','gru_bilstm',
        'cnn_gru','bilstm','gru','lstm','gru_lstm','cnn','attention'
    ],
    'fast_mode_models': ['cnn_gru','gru','dnn'],

    # --- Training ---
    'training': {
        'n_splits': 5,
        'epochs': 60,
        'batch_size': 256
    },

    # --- Optimizer & Loss ---
    'optimizer': {
        'learning_rate': 1e-3,
        'loss_weights': {'status': 10.0, 'power': 1.0, 'current': 2.0, 'voltage': 0.5},
        'es_patience': 10,
        'plateau_patience': 4
    },

    # --- Resume (optional) ---
    'resume': {
        'enabled': False,
        'model_name': 'gru',    # which model to resume
        'from_fold': 1,
        'from_epoch': 0
    },

    # --- Progress ---
    'progress': {
        'use_tqdm_epoch_batch': False,  # True to show tqdm per-batch
        'tqdm_leave_epoch': True,
        'tqdm_leave_batch': False,
        'tqdm_ascii': True,
        'tqdm_dynamic_ncols': True
    },

    # --- Inference demo / anomaly ---
    'anomaly_detection': {
        'power_threshold': 2000.0,
        'current_threshold': 10.0,
        'confidence_threshold': 0.4
    },

    # --- Visualization / Logging ---
    'viz': {
        'max_reg_plots_per_head': 12,
        'scatter_sample': 1000,
        'draw_identity_line': True
    }
}

SAVED_MODEL_DIR = Path(config['paths']['saved_model_dir']); SAVED_MODEL_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR = Path(config['paths']['plot_dir']); PLOT_DIR.mkdir(exist_ok=True)
RUNS_ROOT = Path(config['paths']['runs_root']); RUNS_ROOT.mkdir(parents=True, exist_ok=True)

# ========================= Utilities =========================
def _strip_bom(text: str) -> str:
    return text.lstrip('\ufeff')

def _remove_json_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"(^|\s)//.*?$", r"\1", text, flags=re.MULTILINE)
    text = re.sub(r"(^|\s)#.*?$", r"\1", text, flags=re.MULTILINE)
    return text

def _json5ish_to_json(text: str) -> str:
    s = text
    s = re.sub(r"(?<!\\)\'([^\'\\]*(?:\\.[^\'\\]*)*)\'", r'"\1"', s)
    s = re.sub(r'(?m)^\s*([A-Za-z_][A-Za-z0-9_\-]*)\s*:', r'"\1":', s)
    s = re.sub(r'([{,]\s*)([A-Za-z_][A-Za-z0-9_\-]*)\s*:', r'\1"\2":', s)
    s = re.sub(r",\s*([\]}])", r"\1", s)
    return s

def _try_parse_manifest(raw: str) -> dict:
    try:
        return json.loads(raw)
    except Exception:
        pass
    for ln in [l for l in raw.splitlines() if l.strip()]:
        try:
            return json.loads(ln)
        except Exception:
            continue
    no_c = _remove_json_comments(raw)
    try:
        return json.loads(no_c)
    except Exception:
        pass
    j5 = _json5ish_to_json(no_c)
    try:
        return json.loads(j5)
    except Exception:
        pass
    for ln in [l for l in j5.splitlines() if l.strip()]:
        try:
            return json.loads(ln)
        except Exception:
            continue
    raise ValueError("Cannot parse manifest. Please check JSON/JSONL format.")

def resolve_manifest_path(preferred: str) -> Path:
    p = Path(preferred)
    if p.exists():
        return p.resolve()
    prep = Path("prep_out")
    if prep.exists():
        cands = list(prep.glob("*manifest*.*")) or list(prep.glob("*.jsonl")) or list(prep.glob("*.json"))
        if cands:
            return cands[0].resolve()
    hits = list(Path(".").glob("**/*manifest*.*"))
    if hits:
        return hits[0].resolve()
    raise FileNotFoundError(f"Manifest not found (looked for '{preferred}'). Run Data Preparation.")

def load_data(manifest_path: Path, fast_mode=False, frac=1.0):
    with open(manifest_path, "r", encoding="utf-8", errors="ignore") as f:
        raw = _strip_bom(f.read())
    manifest = _try_parse_manifest(raw)

    raw_sample = manifest.get('sample_file', None)
    candidates = []
    if raw_sample:
        candidates += [Path(raw_sample), manifest_path.parent / Path(raw_sample).name]
    candidates.append(Path('prep_out') / 'samples.csv')
    hits = [c for c in candidates if c.exists()]
    if not hits:
        glob_hits = list(Path('.').glob('**/samples.csv'))
        hits = [glob_hits[0]] if glob_hits else []
    if not hits:
        raise FileNotFoundError("samples.csv not found. Please run Data Preparation.")
    manifest['sample_file'] = str(hits[0].resolve())

    df = pd.read_csv(manifest["sample_file"])
    if fast_mode and 0 < frac < 1.0:
        df = df.sample(frac=frac, random_state=42).reset_index(drop=True)

    input_cols = [c['col'] if isinstance(c, dict) else c for c in manifest['inputs']]
    Y_cols = [c['col'] if isinstance(c, dict) else c for c in manifest['targets']]
    # สมมติว่ามีรายการคอลัมน์เป้าหมายทั้งหมดชื่อ Y_cols
    Y_status_cols = [c for c in Y_cols if c.startswith("y_status__")]

    # สร้างกลุ่มจากชื่อคอลัมน์ (รองรับหลายยี่ห้อ หลายรุ่น ถ้ามี)
    FAN_GROUPS = _build_fan_groups_from_cols(Y_status_cols)
    print(f"[post] fan groups detected: { {k: len(v) for k, v in FAN_GROUPS.items()} }")

    X = df[input_cols].values.astype(np.float32)
    Y = df[Y_cols].copy()

    meta_df = df[['k_active']].copy() if 'k_active' in df.columns else pd.DataFrame({'k_active': np.zeros(len(df), dtype=np.int32)})

    scaler_X = RobustScaler().fit(X)
    Xs = scaler_X.transform(X)
    scalers_Y = {}
    for col in Y_cols:
        if col.startswith('y_power__') or col.startswith('y_current__') or col.startswith('y_voltage__'):
            y = Y[col].values.reshape(-1,1).astype(np.float32)
            nz = (np.abs(y[:,0]) > 1e-9)
            fit_data = y[nz] if nz.any() else y
            sc = StandardScaler().fit(fit_data)
            scalers_Y[col] = sc
            Y[col] = sc.transform(y).ravel().astype(np.float32)
        else:
            Y[col] = Y[col].astype(np.float32)

    joblib.dump({'X': scaler_X, 'Y': scalers_Y}, SAVED_MODEL_DIR / "scalers.pkl")
    print(f"[info] X: {X.shape} | Y: {Y.shape} | inputs: {len(input_cols)} | targets: {len(Y_cols)}")
    return Xs, Y, Y.copy(), meta_df, manifest

# ======== One-speed-per-group + Hysteresis (post-process) ========
import re
from collections import defaultdict

def _build_fan_groups_from_cols(status_cols):
    """
    รวมคอลัมน์สถานะที่เป็น speed ของ 'พัดลมตัวเดียวกัน' เข้ากลุ่มเดียว
    จับแพทเทิร์น y_status__<BASE>_FAN_<SPEED>  เช่น
       y_status__HATARI_HE_S8M1_FAN_1, _2, _3  -> กลุ่มเดียวกัน
       y_status__SHARP_PJ_SL_182_FAN_1..3      -> อีกกลุ่มหนึ่ง
    """
    buckets = defaultdict(list)
    pat = re.compile(r'^(y_status__.+?_FAN_)([0-9]+)$')  # เก็บ base=กลุ่ม, เลขเป็น speed
    for c in status_cols:
        m = pat.match(c)
        if m:
            base = m.group(1)  # เช่น y_status__HATARI_HE_S8M1_FAN_
            buckets[base].append(c)
    # sort ตามเลขสปีด เพื่อความนิ่ง
    groups = { base: sorted(cols, key=lambda x: int(re.search(r'(\d+)$', x).group(1))) 
               for base, cols in buckets.items() if len(cols) >= 2 }
    return groups  # dict: base -> [col1, col2, col3]

def _apply_groupwise_argmax_hysteresis(proba_df: "pd.DataFrame", groups: dict, delta: float = 0.10, min_hold: float = 0.50):
    """
    บังคับ 'หนึ่งสปีดต่อกลุ่ม' ทีละ timestep พร้อม hysteresis:
      - ในแต่ละกลุ่ม เลือกสมาชิกที่มี prob สูงสุดเป็นผู้ชนะ (argmax)
      - ถ้าจะสลับจาก last -> best ใหม่ ต้องชนะด้วย margin >= delta
      - ถ้าไม่มีสมาชิกคนไหนมี prob >= min_hold จะคงค่า last (กันเด้งไปมา)
    NOTE: ทำบน DataFrame ของ probabilities (ยังไม่ threshold) แล้วค่อยไปทำ threshold ต่อได้
    """
    out = proba_df.copy()
    for base, members in groups.items():
        last = None
        for t in range(len(out)):
            row = out.loc[out.index[t], members]
            best = row.idxmax()
            best_val = row[best]
            if last is not None and best != last:
                # ต้องชนะด้วย margin ถึงจะเปลี่ยนสปีด
                if best_val < out.loc[out.index[t], last] + delta:
                    best, best_val = last, out.loc[out.index[t], last]
            # ถ้าความมั่นใจยังต่ำมาก ให้คงสปีดเดิม
            if last is not None and best_val < min_hold:
                best = last
                best_val = out.loc[out.index[t], last]
            # ปิดสมาชิกอื่นในกลุ่ม
            out.loc[out.index[t], members] = 0.0
            out.loc[out.index[t], best] = float(best_val)
            # อัปเดต last เฉพาะเมื่อเชื่อมั่นพอ
            if best_val >= min_hold:
                last = best
    return out
# ================================================================

# ========================= Model Builders =========================
def _build_heads(h, n_outs):
    outs = []
    if n_outs.get('status', 0)  > 0: outs.append(Dense(n_outs['status'],  activation='sigmoid', name='status')(h))
    if n_outs.get('power', 0)   > 0: outs.append(Dense(n_outs['power'],   activation='linear',  name='power')(h))
    if n_outs.get('current',0)  > 0: outs.append(Dense(n_outs['current'], activation='linear',  name='current')(h))
    if n_outs.get('voltage',0)  > 0: outs.append(Dense(n_outs['voltage'], activation='linear',  name='voltage')(h))
    return outs

def build_dnn_model(n_features, n_outs):
    inp = Input(shape=(n_features,))
    x = Dense(128, activation='relu')(inp); x = Dropout(0.3)(x)
    x = Dense(64, activation='relu')(x); x = Dense(50, activation='relu')(x)
    return Model(inp, _build_heads(x, n_outs))

def build_gru_model(n_features, n_outs):
    inp = Input(shape=(n_features,))
    x = Reshape((n_features,1))(inp)
    x = GRU(128, return_sequences=True)(x); x = Dropout(0.2)(x)
    x = GRU(128)(x); x = Dropout(0.2)(x)
    x = Dense(50, activation='relu')(x)
    return Model(inp, _build_heads(x, n_outs))

def build_lstm_model(n_features, n_outs):
    inp = Input(shape=(n_features,))
    x = Reshape((n_features,1))(inp)
    x = LSTM(128, return_sequences=True)(x); x = Dropout(0.2)(x)
    x = LSTM(128)(x); x = Dropout(0.2)(x)
    x = Dense(50, activation='relu')(x)
    return Model(inp, _build_heads(x, n_outs))

def build_bilstm_model(n_features, n_outs):
    inp = Input(shape=(n_features,))
    x = Reshape((n_features,1))(inp)
    x = Bidirectional(LSTM(128, return_sequences=True))(x); x = Dropout(0.2)(x)
    x = Bidirectional(LSTM(128))(x); x = Dropout(0.2)(x)
    x = Dense(50, activation='relu')(x)
    return Model(inp, _build_heads(x, n_outs))

def build_gru_lstm_model(n_features, n_outs):
    inp = Input(shape=(n_features,))
    x = Reshape((n_features,1))(inp)
    x = GRU(128, return_sequences=True)(x); x = Dropout(0.2)(x)
    x = LSTM(128)(x); x = Dropout(0.2)(x)
    x = Dense(50, activation='relu')(x)
    return Model(inp, _build_heads(x, n_outs))

def build_gru_bilstm_model(n_features, n_outs):
    inp = Input(shape=(n_features,))
    x = Reshape((n_features,1))(inp)
    x = GRU(128, return_sequences=True)(x); x = Dropout(0.2)(x)
    x = Bidirectional(LSTM(128))(x); x = Dropout(0.2)(x)
    x = Dense(50, activation='relu')(x)
    return Model(inp, _build_heads(x, n_outs))

def build_cnn_model(n_features, n_outs):
    inp = Input(shape=(n_features,))
    x = Reshape((n_features,1))(inp)
    x = Conv1D(32, 3, activation='relu', padding='same')(x)
    x = Conv1D(64, 3, activation='relu', padding='same')(x)
    x = GlobalAveragePooling1D()(x); x = Dropout(0.3)(x)
    x = Dense(50, activation='relu')(x)
    return Model(inp, _build_heads(x, n_outs))

def build_attention_model(n_features, n_outs):
    inp = Input(shape=(n_features,))
    x = Reshape((n_features,1))(inp)
    a = MultiHeadAttention(num_heads=8, key_dim=64)(x, x)
    x = LayerNormalization()(a)
    x = GlobalAveragePooling1D()(x)
    x = Dropout(0.5)(x); x = Dense(50, activation='relu')(x)
    return Model(inp, _build_heads(x, n_outs))

def build_transformer_model(n_features, n_outs):
    inp = Input(shape=(n_features,))
    x = Reshape((n_features,1))(inp)
    a = MultiHeadAttention(num_heads=4, key_dim=64)(x, x)
    r = Add()([x, a]); r = LayerNormalization()(r)
    ff = Dense(128, activation='relu')(r); ff = Dense(64)(ff)
    x = Add()([r, ff])
    x = GlobalAveragePooling1D()(x); x = Dropout(0.3)(x)
    x = Dense(50, activation='relu')(x)
    return Model(inp, _build_heads(x, n_outs))

def build_cnn_gru_model(n_features, n_outs):
    inp = Input(shape=(n_features,))
    x = Reshape((n_features,1))(inp)
    x = Conv1D(32, 5, activation='relu', padding='same')(x)
    x = Conv1D(64, 5, activation='relu', padding='same')(x)
    x = GRU(128)(x); x = Dropout(0.3)(x)
    x = Dense(50, activation='relu')(x)
    return Model(inp, _build_heads(x, n_outs))

def build_maed_net_model(n_features, n_outs):
    inputs = Input(shape=(n_features,))
    x = Reshape((n_features, 1))(inputs)
    x = Dense(64, activation="relu")(x)
    attn_output_1 = MultiHeadAttention(num_heads=4, key_dim=64)(x, x)
    x = LayerNormalization(epsilon=1e-6)(Add()([x, attn_output_1]))
    ff_x = Dense(128, activation="relu")(x); ff_x = Dense(64)(ff_x)
    x = LayerNormalization(epsilon=1e-6)(Add()([x, ff_x]))
    attn_output_2 = MultiHeadAttention(num_heads=4, key_dim=64)(x, x)
    x = LayerNormalization(epsilon=1e-6)(Add()([x, attn_output_2]))
    shared = GlobalAveragePooling1D()(x); shared = Dropout(0.3)(shared)
    return Model(inputs=inputs, outputs=_build_heads(shared, n_outs))

def build_hybrid_encoder_model(n_features, n_outs):
    inputs = Input(shape=(n_features,))
    x = Reshape((n_features, 1))(inputs)
    x = Conv1D(32, 7, padding="same", activation="relu")(x)
    x = Conv1D(64, 5, padding="same", activation="relu")(x)
    x = LayerNormalization(epsilon=1e-6)(x)
    attn_output = MultiHeadAttention(num_heads=4, key_dim=64)(x, x)
    x = Add()([attn_output, x])
    ff_x = Dense(128, activation="relu")(x); ff_x = Dense(64)(ff_x)
    x = Add()([ff_x, x])
    shared = GlobalAveragePooling1D()(x); shared = Dropout(0.3)(shared)
    return Model(inputs=inputs, outputs=_build_heads(shared, n_outs))

build_encoder_decoder_model = build_hybrid_encoder_model

# ========================= Helpers & Plots =========================
def ensure_model_dirs(model_name: str) -> Dict[str, Path]:
    base = RUNS_ROOT / model_name
    paths = {
        "base": base,
        "plots": base / "plots",
        "reports": base / "reports",
        "preds": base / "preds",
    }
    for v in paths.values():
        v.mkdir(parents=True, exist_ok=True)
    return paths

def save_history_logs(history, fold, model_name, model_dirs):
    hist = history.history or {}
    dfh = pd.DataFrame(hist)
    csv_path = model_dirs["reports"] / f"fold_{fold+1}_{model_name}_history.csv"
    json_path = model_dirs["reports"] / f"fold_{fold+1}_{model_name}_history.json"
    dfh.to_csv(csv_path, index_label="epoch")
    with open(json_path, "w") as f:
        json.dump(hist, f, indent=2)

def plot_and_save_history(history, fold, model_name, model_dirs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    ax1.plot(history.history.get('loss', []), label='Train Loss')
    if 'val_loss' in history.history: ax1.plot(history.history['val_loss'], label='Val Loss')
    ax1.set_title(f'Fold {fold+1} Loss ({model_name})'); ax1.set_xlabel('Epoch'); ax1.legend(); ax1.grid(True)
    if 'status_accuracy' in history.history:
        ax2.plot(history.history['status_accuracy'], label='Train Acc')
        if 'val_status_accuracy' in history.history: ax2.plot(history.history['val_status_accuracy'], label='Val Acc')
        ax2.set_title(f'Fold {fold+1} Accuracy ({model_name})'); ax2.set_xlabel('Epoch'); ax2.legend(); ax2.grid(True)
    plot_path_flat = PLOT_DIR / f"fold_{fold+1}_{model_name}_history.png"
    plot_path_model = model_dirs["plots"] / f"fold_{fold+1}_{model_name}_history.png"
    plt.savefig(plot_path_flat, bbox_inches='tight')
    plt.savefig(plot_path_model, bbox_inches='tight')
    plt.close(fig)
    save_history_logs(history, fold, model_name, model_dirs)

def plot_cv_summary(df_summary, model_name, model_dirs):
    fold_results = df_summary.drop(['mean','std'])
    mean_f1 = df_summary.loc['mean', 'f1_macro_tuned']
    plt.figure(figsize=(10,6))
    sns.barplot(x=[f"Fold {i+1}" for i in fold_results.index], y=fold_results['f1_macro_tuned'])
    plt.axhline(y=mean_f1, color='r', linestyle='--', label=f'Mean F1: {mean_f1:.4f}')
    plt.title(f'Cross-Validation F1-Scores ({model_name})'); plt.ylabel('F1-score (Tuned)'); plt.xlabel('Folds'); plt.ylim(0,1); plt.legend()
    plot_path_flat = PLOT_DIR / f"final_{model_name}_cv_summary.png"
    plot_path_model = model_dirs["plots"] / f"final_{model_name}_cv_summary.png"
    plt.savefig(plot_path_flat, bbox_inches='tight')
    plt.savefig(plot_path_model, bbox_inches='tight')
    plt.close()

def plot_confusion_matrices(y_true: np.ndarray, y_pred: np.ndarray, status_cols: List[str], fold: int, model_name: str, model_dirs):
    for i, dev in enumerate(status_cols):
        cm = confusion_matrix(y_true[:, i], y_pred[:, i])
        plt.figure(figsize=(6,5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Pred OFF','Pred ON'], yticklabels=['Actual OFF','Actual ON'])
        plt.title(f'Fold {fold+1} CM: {dev} ({model_name})')
        plt.tight_layout()
        out = model_dirs["plots"] / f"fold_{fold+1}_{model_name}_cm_{dev.replace('y_status__','')}.png"
        plt.savefig(out); plt.close()

def _scatter_true_vs_pred(y_true: np.ndarray, y_pred: np.ndarray, title: str, out_path: Path, sample: int = 1000, draw_identity=True):
    n = y_true.shape[0]
    if n == 0:
        return
    if sample and n > sample:
        rng = np.random.default_rng(42)
        idx = rng.choice(n, size=sample, replace=False)
        yt = y_true[idx]; yp = y_pred[idx]
    else:
        yt, yp = y_true, y_pred
    plt.figure(figsize=(6,6))
    plt.scatter(yt, yp, s=6, alpha=0.5)
    if draw_identity:
        mn = float(min(np.min(yt), np.min(yp)))
        mx = float(max(np.max(yt), np.max(yp)))
        plt.plot([mn, mx], [mn, mx], linestyle='--')
    plt.xlabel('True'); plt.ylabel('Pred'); plt.title(title); plt.tight_layout()
    plt.savefig(out_path, bbox_inches='tight'); plt.close()

def plot_regression_per_device(Y_val_raw: pd.DataFrame, preds_inv_map: Dict[str, Tuple[np.ndarray, List[str]]],
                               fold: int, model_name: str, model_dirs, cfg_viz: dict):
    max_plots = int(cfg_viz.get('max_reg_plots_per_head', 12))
    sample = int(cfg_viz.get('scatter_sample', 1000))
    draw_id = bool(cfg_viz.get('draw_identity_line', True))
    for head, pack in preds_inv_map.items():
        preds_inv, cols = pack
        if preds_inv is None or not cols:
            continue
        for j, col in enumerate(cols[:max_plots]):
            yt = Y_val_raw[col].values
            yp = preds_inv[:, j]
            out = model_dirs["plots"] / f"fold_{fold+1}_{model_name}_{head}_{col.replace('y_'+head+'__','')}_scatter.png"
            _scatter_true_vs_pred(yt, yp, f"{head.upper()} True vs Pred: {col}", out, sample, draw_id)

def plot_regression_timeseries(Y_val_raw: pd.DataFrame,
                               preds_inv_map: Dict[str, Tuple[np.ndarray, List[str]]],
                               fold: int, model_name: str, model_dirs,
                               max_points: int = 600_000):
    for head, (preds_inv, cols) in preds_inv_map.items():
        if preds_inv is None or not cols:
            continue
        for j, col in enumerate(cols):
            yt = Y_val_raw[col].values
            yp = preds_inv[:, j]
            n = len(yt)
            if n == 0:
                continue
            # downsample เพื่อป้องกันไฟล์ใหญ่เกิน
            stride = max(1, math.ceil(n / max_points)) if max_points else 1
            xs = np.arange(0, n, stride)
            yt_ds = yt[::stride]
            yp_ds = yp[::stride]

            plt.figure(figsize=(16, 5))
            plt.plot(xs, yt_ds, label="Ground Truth", linewidth=1.0)
            plt.plot(xs, yp_ds, label="Prediction", linewidth=1.0, alpha=0.9)
            plt.title(f"Fold {fold+1} {head.title()} Comparison: {col.replace('y_'+head+'__','')} ({model_name})")
            plt.xlabel("Sample Index")
            plt.ylabel(head.title())
            plt.legend()
            plt.tight_layout()

            out = model_dirs["plots"] / f"fold_{fold+1}_{model_name}_{head}_{col.replace('y_'+head+'__','')}_timeseries.png"
            plt.savefig(out, bbox_inches="tight")
            plt.close()

def plot_status_timeseries_per_device(y_true: np.ndarray,
                                      y_pred: np.ndarray,
                                      status_cols: List[str],
                                      fold: int, model_name: str, model_dirs,
                                      max_points: int = 120_000):
    """
    วาดกราฟ time-series 0/1 (จริง vs ทำนาย) รายอุปกรณ์
    เซฟเป็นไฟล์: runs/<MODEL>/plots/fold_<k>_<MODEL>_status_<device>_timeseries.png
    """
    N, D = y_true.shape
    stride = max(1, math.ceil(N / max_points)) if max_points else 1
    xs = np.arange(0, N, stride)
    for i, col in enumerate(status_cols):
        yt = y_true[:, i][::stride]
        yp = y_pred[:, i][::stride]
        dev = col.replace("y_status__", "")
        plt.figure(figsize=(16, 3.8))
        # จุดจริง (สีเขียว) + พยากรณ์ (กากบาทแดง)
        plt.plot(xs, yt, marker='o', markersize=3, linewidth=0.8, label='Ground Truth')
        plt.plot(xs, yp, marker='x', markersize=3, linewidth=0.8, linestyle='--', label='Prediction')
        plt.ylim(-0.1, 1.1)
        plt.yticks([0, 1], ['Off', 'On'])
        plt.grid(True, alpha=0.3)
        plt.title(f"{dev} - Ground Truth vs Prediction")
        plt.xlabel("Sample Index")
        plt.ylabel("Status (0=Off, 1=On)")
        plt.legend()
        plt.tight_layout()
        out = model_dirs["plots"] / f"fold_{fold+1}_{model_name}_status_{dev}_timeseries.png"
        plt.savefig(out, bbox_inches="tight")
        plt.close()


def plot_status_timeseries_combined(y_true: np.ndarray,
                                    y_pred: np.ndarray,
                                    status_cols: List[str],
                                    model_name: str, fold: int, model_dirs,
                                    max_panels: int = 8, max_points: int = 50_000):
    """
    รวมหลายอุปกรณ์ในภาพเดียว (สูงสุด max_panels เส้น) เพื่อดูภาพรวมเร็วๆ
    เซฟเป็นไฟล์: runs/<MODEL>/plots/fold_<k>_<MODEL>_status_timeseries_combined.png
    """
    D = len(status_cols)
    use = min(D, max_panels)
    N = y_true.shape[0]
    stride = max(1, math.ceil(N / max_points)) if max_points else 1
    xs = np.arange(0, N, stride)

    h = use * 2.0  # ความสูงรูปภาพ
    fig, axes = plt.subplots(use, 1, figsize=(16, h), sharex=True)
    if use == 1:
        axes = [axes]  # normalize

    fig.suptitle(f"Ground Truth vs Prediction for {model_name.title()}", y=0.995, fontsize=16)
    for r in range(use):
        col = status_cols[r]
        dev = col.replace("y_status__", "")
        yt = y_true[:, r][::stride]
        yp = y_pred[:, r][::stride]
        ax = axes[r]
        ax.plot(xs, yt, marker='o', markersize=3, linewidth=0.8, label='Ground Truth')
        ax.plot(xs, yp, marker='x', markersize=3, linewidth=0.8, linestyle='--', label='Prediction')
        ax.set_ylim(-0.1, 1.1)
        ax.set_yticks([0,1]); ax.set_yticklabels(['Off','On'])
        ax.grid(True, alpha=0.3)
        ax.set_title(f"{dev} - Ground Truth vs Prediction", fontsize=11)
        if r == use-1:
            ax.set_xlabel("Sample Index")
        ax.set_ylabel("Status (0=Off, 1=On)")
        ax.legend(loc='upper right', fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.98])
    out = model_dirs["plots"] / f"fold_{fold+1}_{model_name}_status_timeseries_combined.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()

# ---- Multi-state helpers ----
_multi_state_regex = re.compile(r"^(?P<base>.+?)_(?P<state>\d+)$")

def detect_multistate_families(status_cols: List[str]) -> Dict[str, List[str]]:
    fam: Dict[str, List[Tuple[int,str]]] = {}
    for col in status_cols:
        dev = col.replace("y_status__","")
        if dev.startswith("SuperLabel__"):
            continue
        m = _multi_state_regex.match(dev)
        if not m:
            continue
        base = m.group("base"); st = int(m.group("state"))
        fam.setdefault(base, []).append((st, col))
    return {base: [c for _, c in sorted(v)] for base, v in fam.items() if len(v) >= 2}

def compute_multistate_series(y_true_status: np.ndarray,
                              y_pred_status_proba: Optional[np.ndarray],
                              best_thresholds: Dict[str, float],
                              status_cols: List[str]) -> Dict[str, Dict[str, np.ndarray]]:
    """
    คำนวณ time-series ของสถานะรวม 0..K สำหรับแต่ละ family
    return:
      { family: {"true": np.array(shape [N], int), "pred": np.array(shape [N], int), "levels": int(K)} }
    """
    families = detect_multistate_families(status_cols)
    if not families:
        return {}

    col_index_map = {c: i for i, c in enumerate(status_cols)}
    out = {}
    N = y_true_status.shape[0]

    for fam, cols in families.items():
        idxs = [col_index_map[c] for c in cols]
        true_states = np.zeros(N, dtype=np.int32)
        pred_states = np.zeros(N, dtype=np.int32)

        for n in range(N):
            # TRUE: เลือก state สูงสุดที่เป็น 1 (ถ้าไม่มี → 0)
            active = [k for k, c in enumerate(cols) if y_true_status[n, col_index_map[c]] == 1]
            true_states[n] = (active[-1] + 1) if active else 0

            if y_pred_status_proba is None:
                pred_states[n] = 0
            else:
                # PRED: เลือกตัวที่ prob - threshold มากสุดในบรรดาที่ผ่าน threshold (ถ้าไม่มี → 0)
                passed = [(k, y_pred_status_proba[n, idxs[k]] - float(best_thresholds.get(cols[k], 0.5)))
                          for k in range(len(cols))
                          if y_pred_status_proba[n, idxs[k]] >= float(best_thresholds.get(cols[k], 0.5))]
                if passed:
                    passed.sort(key=lambda t: (t[1], t[0]))
                    pred_states[n] = passed[-1][0] + 1
                else:
                    pred_states[n] = 0

        out[fam] = {"true": true_states, "pred": pred_states, "levels": len(cols)}
    return out

def plot_multistate_timeseries(fam_series: Dict[str, Dict[str, np.ndarray]],
                               fold: int, model_name: str, model_dirs,
                               max_points: int = 200_000):
    """
    วาดกราฟเส้นเดียว 0..K (จริง vs ทำนาย) ต่อ family
    เซฟไฟล์: runs/<MODEL>/plots/fold_<k>_<MODEL>_multistate_<family>_timeseries.png
    """
    for fam, payload in fam_series.items():
        y_true = payload["true"]
        y_pred = payload["pred"]
        K = payload["levels"]  # จำนวน state (ไม่รวม 0)

        N = len(y_true)
        if N == 0:
            continue
        stride = max(1, math.ceil(N / max_points)) if max_points else 1
        xs = np.arange(0, N, stride)
        yt = y_true[::stride]
        yp = y_pred[::stride]

        plt.figure(figsize=(16, 5))
        plt.step(xs, yt, where='post', label='Ground Truth', linewidth=1.2)
        plt.step(xs, yp, where='post', label='Prediction', linewidth=1.2, linestyle='--')
        plt.yticks(range(0, K+1))
        plt.ylim(-0.3, K + 0.3)
        plt.grid(True, alpha=0.3)
        plt.title(f"Fold {fold+1} MULTI-STATE {fam}: True vs Pred ({model_name})")
        plt.xlabel("Sample Index")
        plt.ylabel(f"State (0..{K})")
        plt.legend()
        plt.tight_layout()

        out = model_dirs["plots"] / f"fold_{fold+1}_{model_name}_multistate_{fam}_timeseries.png"
        plt.savefig(out, bbox_inches="tight")
        plt.close()

def _inverse_df_with_scalers(df: pd.DataFrame, scalers_Y: dict) -> pd.DataFrame:
    df2 = df.copy()
    for col, sc in scalers_Y.items():
        if col in df2.columns:
            df2[col] = sc.inverse_transform(df2[[col]].values).ravel()
    return df2

def _inverse_preds_with_scalers(pred: np.ndarray, cols: List[str], scalers_Y: dict) -> Optional[np.ndarray]:
    if pred is None or not cols: return None
    P = pred.copy()
    for j, col in enumerate(cols):
        sc = scalers_Y.get(col)
        if sc is not None:
            P[:, j] = sc.inverse_transform(P[:, j].reshape(-1,1)).ravel()
    return P

def save_thresholds(best_thresholds, model_name, fold, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"thresholds_{model_name}_fold_{fold}.json"
    with open(p, "w") as f:
        json.dump(best_thresholds, f, indent=2)
    return p

def build_model_for(name: str, n_features: int, n_outs: dict):
    builders = {
        'dnn': build_dnn_model, 'gru': build_gru_model, 'lstm': build_lstm_model, 'bilstm': build_bilstm_model,
        'gru_lstm': build_gru_lstm_model, 'gru_bilstm': build_gru_bilstm_model, 'cnn': build_cnn_model,
        'attention': build_attention_model, 'transformer': build_transformer_model, 'cnn_gru': build_cnn_gru_model,
        'encoder_decoder': build_hybrid_encoder_model, 'maed_net': build_maed_net_model, 'hybrid_encoder_model': build_hybrid_encoder_model
    }
    if name not in builders:
        raise ValueError(f"Unknown model name: {name}")
    return builders[name](n_features, n_outs)

def export_best_model(best: Dict, saved_dir: Path):
    best_dir = saved_dir / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    dst_weights = best_dir / "model_best.weights.h5"
    shutil.copyfile(best["weights_path"], dst_weights)
    dst_thresholds = best_dir / "thresholds.json"
    shutil.copyfile(best["thresholds_path"], dst_thresholds)
    info = {"model_name": best["model_name"], "fold": best["fold"], "mean_f1": best["mean_f1"],
            "weights": str(dst_weights.as_posix()), "thresholds": str(dst_thresholds.as_posix())}
    with open(best_dir / "best_model.json", "w") as f:
        json.dump(info, f, indent=2)
    print(f"[BEST] Exported best model -> {best_dir}")

# ========================= OPTIMIZED DATA SAMPLER =========================
class BalancedBatchSampler(tf.keras.utils.Sequence):
    def __init__(self, X: np.ndarray, Y_df: pd.DataFrame, meta_df: pd.DataFrame, batch_size: int):
        self.X = X.astype(np.float32, copy=False)
        self.Y = {h: Y_df.filter(like=f'y_{h}__').to_numpy(dtype=np.float32, copy=False)
                  for h in ['status','power','current','voltage']}
        self.N = len(meta_df)
        self.batch_size = int(batch_size)
        self.pos = np.arange(self.N, dtype=np.int64)
        k = meta_df['k_active'].values if 'k_active' in meta_df.columns else np.zeros(self.N, dtype=np.int32)
        self.ids0 = np.where(k == 0)[0]
        self.ids1 = np.where(k == 1)[0]
        self.ids2 = np.where(k >= 2)[0]
        self.rng = np.random.default_rng(1337)
        self.q0, self.q1 = 0.30, 0.50
        self.q2 = 1.0 - (self.q0 + self.q1)
        self.steps = max(1, math.ceil(self.N / self.batch_size))

    def __len__(self): return self.steps

    def __getitem__(self, idx):
        b0 = max(1, int(round(self.batch_size * self.q0)))
        b1 = max(1, int(round(self.batch_size * self.q1)))
        b2 = self.batch_size - (b0 + b1)

        def _pick(pool, n):
            if len(pool) == 0:
                return self.rng.integers(0, self.N, size=n, dtype=np.int64)
            return self.rng.choice(pool, size=n, replace=(len(pool) < n))

        ids = np.concatenate([_pick(self.ids0, b0), _pick(self.ids1, b1), _pick(self.ids2, b2)])
        self.rng.shuffle(ids)

        Xb = self.X[ids]
        Yb = {h: self.Y[h][ids] for h in self.Y.keys() if self.Y[h].size > 0}
        return Xb, Yb

# ========================= TRAIN =========================
def run_training(X, Y_orig: pd.DataFrame, meta_df: pd.DataFrame, manifest: dict, model_to_use: str, cfg: dict, resume_this=False):
    input_cols = [c['col'] if isinstance(c, dict) else c for c in manifest['inputs']]
    n_features = len(input_cols)
    n_outs = {
        'status':  len([c for c in manifest['targets'] if 'y_status__'  in c['col']]),
        'power':   len([c for c in manifest['targets'] if 'y_power__'   in c['col']]),
        'current': len([c for c in manifest['targets'] if 'y_current__' in c['col']]),
        'voltage': len([c for c in manifest['targets'] if 'y_voltage__' in c['col']]),
    }

    model_dirs = ensure_model_dirs(model_to_use)
    kf = KFold(n_splits=cfg['training']['n_splits'], shuffle=True, random_state=42)

    model = build_model_for(model_to_use, n_features, n_outs)
    losses = {}
    if n_outs['status']  > 0: losses['status']  = BinaryCrossentropy()
    if n_outs['power']   > 0: losses['power']   = Huber()
    if n_outs['current'] > 0: losses['current'] = Huber()
    if n_outs['voltage'] > 0: losses['voltage'] = Huber()

    metrics_map = {}
    if n_outs['status'] > 0:
        metrics_map['status'] = [tf.keras.metrics.BinaryAccuracy(name='status_accuracy', threshold=0.5)]

    model.compile(
        optimizer=Adam(cfg['optimizer']['learning_rate']),
        loss=losses, loss_weights=cfg['optimizer']['loss_weights'],
        metrics=metrics_map,
        jit_compile=bool(cfg['optimization']['jit_compile'] and tf.config.list_physical_devices('GPU'))
    )

    all_results = []
    fold_threshold_paths = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        current_fold_number = fold + 1
        print(f"\n===== {model_to_use} | Fold {current_fold_number}/{cfg['training']['n_splits']} =====")

        X_train, X_val = X[train_idx], X[val_idx]
        Y_train_scaled_fold = Y_orig.iloc[train_idx].copy()
        Y_val_scaled        = Y_orig.iloc[val_idx].copy()
        Y_val_orig          = Y_val_scaled.copy()

        checkpoint_path = SAVED_MODEL_DIR / model_to_use / f"fold_{current_fold_number}" / "best.weights.h5"
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        callbacks = [
            EarlyStopping(monitor='val_loss', patience=cfg['optimizer']['es_patience'], restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=max(2, cfg['optimizer']['es_patience']//2), verbose=1),
            ModelCheckpoint(filepath=str(checkpoint_path), save_weights_only=True, save_best_only=True, monitor='val_loss', mode='min'),
        ]
        if cfg['progress']['use_tqdm_epoch_batch']:
            callbacks.append(TqdmCallback(verbose=1))

        initial_epoch = 0
        if resume_this:
            if checkpoint_path.exists():
                print(f"Resuming from checkpoint: {checkpoint_path}, starting from epoch {cfg['resume']['from_epoch'] + 1}")
                model.load_weights(checkpoint_path)
                initial_epoch = cfg['resume']['from_epoch']
            else:
                print(f"[warn] resume requested but checkpoint not found. Starting Fold {current_fold_number} from scratch.")

        train_sampler = BalancedBatchSampler(X_train, Y_train_scaled_fold, meta_df.iloc[train_idx], cfg['training']['batch_size'])
        val_targets = {name: Y_val_scaled.filter(like=f'y_{name}__').values for name in model.output_names}

        history = model.fit(
            train_sampler,
            validation_data=(X_val, val_targets),
            epochs=cfg['training']['epochs'],
            callbacks=callbacks,
            steps_per_epoch=len(train_sampler),
            initial_epoch=initial_epoch,
            verbose=(0 if cfg['progress']['use_tqdm_epoch_batch'] else 2)
        )

        model.load_weights(checkpoint_path)

        fold_results, best_thresholds, y_true_status, y_pred_tuned, status_cols = evaluate_and_log(
            model, X_val, Y_val_orig, fold, model_to_use, model_dirs
        )
        all_results.append(fold_results)

        thr_path = save_thresholds(best_thresholds, model_to_use, current_fold_number, SAVED_MODEL_DIR / model_to_use / f"fold_{current_fold_number}")
        fold_threshold_paths.append((current_fold_number, thr_path))
        plot_and_save_history(history, fold, model_to_use, model_dirs)
        plot_confusion_matrices(y_true_status, y_pred_tuned, status_cols, fold, model_to_use, model_dirs)

    print("\n" + "="*20 + f" CV SUMMARY for {model_to_use.upper()} " + "="*20)
    df_results = pd.DataFrame(all_results)
    df_results.loc['mean'] = df_results.mean(numeric_only=True)
    df_results.loc['std'] = df_results.std(numeric_only=True)
    results_path = model_dirs["reports"] / f"cross_validation_results_{model_to_use}.csv"
    df_results.to_csv(results_path)
    print(df_results)
    print(f"\n[ok] Full results saved to '{results_path}'")

    return df_results, fold_threshold_paths

# ========================= EVAL & LOG (per fold) =========================
def evaluate_and_log(model, X_val, Y_val_orig, fold, model_name, model_dirs):
    y_pred_all = model.predict(X_val, verbose=0)
    outs = model.output_names
    if isinstance(y_pred_all, list):
        out_map = {outs[i]: y_pred_all[i] for i in range(len(outs))}
    else:
        out_map = {outs[0]: y_pred_all}

    y_pred_status_proba = out_map.get('status')
    y_pred_power   = out_map.get('power')
    y_pred_current = out_map.get('current')
    y_pred_voltage = out_map.get('voltage')

    status_cols = Y_val_orig.filter(like='y_status__').columns.tolist()
    y_true_status = Y_val_orig[status_cols].values.astype(int)

    best_thresholds = {}
    if y_pred_status_proba is not None and len(status_cols) > 0:
        for i, device_name in enumerate(tqdm(status_cols, desc="Tuning Thresholds", leave=False)):
            best_f1, best_thresh = -1.0, 0.5
            for t in np.arange(0.10, 0.91, 0.01):
                f1 = f1_score(y_true_status[:, i], (y_pred_status_proba[:, i] > t).astype(int), zero_division=0)
                if f1 > best_f1:
                    best_f1, best_thresh = f1, t
            best_thresholds[str(device_name)] = float(best_thresh)
        y_pred_tuned = (y_pred_status_proba >= np.array([best_thresholds[str(c)] for c in status_cols])[None,:]).astype(int)
    else:
        y_pred_tuned = np.zeros_like(y_true_status, dtype=int)

    if len(status_cols) > 0:
        report_dict = classification_report(y_true_status, y_pred_tuned, target_names=status_cols, output_dict=True, zero_division=0)
        df_report = pd.DataFrame(report_dict).transpose()
        report_path = model_dirs["reports"] / f"fold_{fold+1}_{model_name}_class_report.csv"
        df_report.to_csv(report_path)
        status_acc = (y_true_status == y_pred_tuned).mean()
        f1_macro = df_report.loc['macro avg', 'f1-score']
        prec_macro = df_report.loc['macro avg', 'precision']
        rec_macro = df_report.loc['macro avg', 'recall']
    else:
        status_acc = None; f1_macro = None; prec_macro = None; rec_macro = None

    comp_rows = {'row_index': np.arange(len(Y_val_orig))}
    for j, col in enumerate(status_cols):
        comp_rows[f"true__{col}"] = y_true_status[:, j]
        if y_pred_status_proba is not None:
            comp_rows[f"prob__{col}"] = y_pred_status_proba[:, j]
        comp_rows[f"pred__{col}"] = y_pred_tuned[:, j]
    df_status_compare = pd.DataFrame(comp_rows)
    status_comp_path = model_dirs["preds"] / f"fold_{fold+1}_{model_name}_status_compare.csv"
    df_status_compare.to_csv(status_comp_path, index=False)

    families = detect_multistate_families(status_cols)
    multi_rows = []
    multi_metrics = []
    if families and y_pred_status_proba is not None:
        col_index_map = {c:i for i,c in enumerate(status_cols)}
        for fam, cols in families.items():
            idxs = [col_index_map[c] for c in cols]
            true_states = []
            pred_states = []
            for n in range(len(Y_val_orig)):
                active = [k for k, c in enumerate(cols) if y_true_status[n, col_index_map[c]] == 1]
                true_state = (active[-1] + 1) if active else 0
                passed = [(k, y_pred_status_proba[n, idxs[k]] - float(best_thresholds[cols[k]]))
                          for k in range(len(cols))
                          if y_pred_status_proba[n, idxs[k]] >= float(best_thresholds[cols[k]])]
                if passed:
                    passed.sort(key=lambda t: (t[1], t[0]))
                    pred_state = passed[-1][0] + 1
                else:
                    pred_state = 0
                true_states.append(true_state); pred_states.append(pred_state)
                multi_rows.append({"family": fam, "true_state": true_state, "pred_state": pred_state})
            acc = accuracy_score(true_states, pred_states)
            multi_metrics.append({"family": fam, "multistate_accuracy": float(acc)})
        pd.DataFrame(multi_rows).to_csv(model_dirs["preds"] / f"fold_{fold+1}_{model_name}_multistate_rows.csv", index=False)
        pd.DataFrame(multi_metrics).to_csv(model_dirs["reports"] / f"fold_{fold+1}_{model_name}_multistate_metrics.csv", index=False)
    else:
        pd.DataFrame(columns=["family","true_state","pred_state"]).to_csv(model_dirs["preds"] / f"fold_{fold+1}_{model_name}_multistate_rows.csv", index=False)
        pd.DataFrame(columns=["family","multistate_accuracy"]).to_csv(model_dirs["reports"] / f"fold_{fold+1}_{model_name}_multistate_metrics.csv", index=False)

    scalers_Y = joblib.load(SAVED_MODEL_DIR / "scalers.pkl")['Y']
    Y_val_raw = _inverse_df_with_scalers(Y_val_orig, scalers_Y)

    power_cols   = [c for c in Y_val_orig.columns if c.startswith('y_power__')]
    current_cols = [c for c in Y_val_orig.columns if c.startswith('y_current__')]
    voltage_cols = [c for c in Y_val_orig.columns if c.startswith('y_voltage__')]

    y_pred_power_inv   = _inverse_preds_with_scalers(y_pred_power,   power_cols,   scalers_Y)
    y_pred_current_inv = _inverse_preds_with_scalers(y_pred_current, current_cols, scalers_Y)
    y_pred_voltage_inv = _inverse_preds_with_scalers(y_pred_voltage, voltage_cols, scalers_Y)

    out_rows = {'row_index': np.arange(len(Y_val_orig))}
    for cols, preds in [(power_cols, y_pred_power_inv), (current_cols, y_pred_current_inv), (voltage_cols, y_pred_voltage_inv)]:
        if cols and preds is not None:
            y_true_head = Y_val_raw[cols].values
            for j, col in enumerate(cols):
                out_rows[f"true__{col}"] = y_true_head[:, j]
                out_rows[f"pred__{col}"] = preds[:, j]
    df_pred_regs = pd.DataFrame(out_rows)
    pred_regs_path = model_dirs["preds"] / f"fold_{fold+1}_{model_name}_regression_predictions.csv"
    df_pred_regs.to_csv(pred_regs_path, index=False)

    # --- Regression time-series (จริง vs ทำนาย) ---
    preds_inv_map = {
        'power':   (y_pred_power_inv,   power_cols),
        'current': (y_pred_current_inv, current_cols),
        'voltage': (y_pred_voltage_inv, voltage_cols),
    }
    plot_regression_timeseries(Y_val_raw, preds_inv_map, fold, model_name, model_dirs, max_points=600_000)
    
    # --- Classification time-series (จริง vs ทำนาย) ---
    plot_status_timeseries_per_device(y_true_status, y_pred_tuned, status_cols, fold, model_name, model_dirs, max_points=120_000)
    plot_status_timeseries_combined(y_true_status, y_pred_tuned, status_cols, model_name, fold, model_dirs,
                                   max_panels=8, max_points=50_000)
    # === Multi-state time-series plot (single line 0..K per family) ===
    fam_series = compute_multistate_series(y_true_status, y_pred_status_proba, best_thresholds, status_cols)
    plot_multistate_timeseries(fam_series, fold, model_name, model_dirs, max_points=200_000)

    results = {
        'fold': fold + 1,
        'f1_macro_tuned': f1_macro,
        'precision_macro_tuned': prec_macro,
        'recall_macro_tuned': rec_macro,
        'status_accuracy': status_acc
    }
    for head, cols, preds_inv in [
        ('power',   power_cols,   y_pred_power_inv),
        ('current', current_cols, y_pred_current_inv),
        ('voltage', voltage_cols, y_pred_voltage_inv),
    ]:
        if cols and preds_inv is not None:
            results[f'{head}_mae'] = float(mean_absolute_error(Y_val_raw[cols].values, preds_inv))
        else:
            results[f'{head}_mae'] = None

    with open(model_dirs["reports"] / f"fold_{fold+1}_{model_name}_thresholds.json", "w") as f:
        json.dump(best_thresholds, f, indent=2)

    per_device_acc = []
    for j, col in enumerate(status_cols):
        acc = float((y_true_status[:, j] == y_pred_tuned[:, j]).mean())
        per_device_acc.append({"device": col.replace("y_status__",""), "accuracy": acc})
    pd.DataFrame(per_device_acc).to_csv(model_dirs["reports"] / f"fold_{fold+1}_{model_name}_per_device_accuracy.csv", index=False)

    return results, best_thresholds, y_true_status, y_pred_tuned, status_cols

# ========================= Inference Demo =========================
def run_infer_demo(model_name: str, manifest: dict, X: np.ndarray, Y_df: pd.DataFrame, example_count: int = 64):
    best_dir = SAVED_MODEL_DIR / "best"
    best_info = best_dir / "best_model.json"
    if not best_info.exists():
        print("[infer] Best model not found. Skip demo."); return
    meta = json.loads(best_info.read_text())
    weights = Path(meta["weights"])
    thr_path = Path(meta["thresholds"])
    if not (weights.exists() and thr_path.exists()):
        print("[infer] Best model files missing. Skip demo."); return

    input_cols = [c['col'] if isinstance(c, dict) else c for c in manifest['inputs']]
    n_features = len(input_cols)
    n_outs = {
        'status':  len([c for c in manifest['targets'] if 'y_status__'  in c['col']]),
        'power':   len([c for c in manifest['targets'] if 'y_power__'   in c['col']]),
        'current': len([c for c in manifest['targets'] if 'y_current__' in c['col']]),
        'voltage': len([c for c in manifest['targets'] if 'y_voltage__' in c['col']]),
    }
    mdl = build_model_for(meta["model_name"], n_features, n_outs)
    mdl.load_weights(weights)

    thr = json.loads(thr_path.read_text())
    status_cols = [c['col'] if isinstance(c, dict) else c for c in manifest['targets'] if (isinstance(c, dict) and c['col'].startswith('y_status__')) or (isinstance(c, str) and c.startswith('y_status__'))]

    N = min(example_count, X.shape[0])
    Xsmall = X[:N]
    y_pred_all = mdl.predict(Xsmall, verbose=0)
    outs = mdl.output_names
    out_map = {outs[i]: y_pred_all[i] for i in range(len(outs))} if isinstance(y_pred_all, list) else {outs[0]: y_pred_all}
    proba = out_map.get('status')

    rows = []
    for n in range(N):
        row = {'row_index': int(n)}
        if proba is not None:
            for j, col in enumerate(status_cols):
                t = float(thr.get(col, 0.5))
                row[f"prob__{col}"] = float(proba[n, j])
                row[f"pred__{col}"] = int(proba[n, j] >= t)
        rows.append(row)

    demo_dir = RUNS_ROOT / "infer_demo"
    demo_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(demo_dir / "infer_demo_status.csv", index=False)
    (demo_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[infer] Demo saved at {demo_dir}")

# ========================= KNN Baseline (optional) =========================
def run_knn_eval(X, Y_orig):
    try:
        print("\n" + "="*20 + " KNN BASELINE EVALUATION " + "="*20)
        X_train, X_test, Y_train, Y_test = train_test_split(X, Y_orig, test_size=0.2, random_state=42)
        Y_train_status, Y_test_status = Y_train.filter(like='y_status__'), Y_test.filter(like='y_status__')
        knn_c = MultiOutputClassifier(KNeighborsClassifier(n_neighbors=7))
        knn_c.fit(X_train, Y_train_status)
        y_pred_status = knn_c.predict(X_test)
        f1 = f1_score(Y_test_status, y_pred_status, average='macro', zero_division=0)
        print(f"KNN Classifier Macro F1-Score: {f1:.4f}")
        (RUNS_ROOT / "knn_metrics.json").write_text(json.dumps({"status_f1_macro": float(f1)}, indent=2), encoding="utf-8")
    except Exception as e:
        print("[warn] KNN baseline failed:", e)

# ----------------------- ALL-MODELS COMBINED SUMMARY -----------------------
def write_combined_cv_summaries(model_fold_assets: dict):
    rows = []
    aggs = []
    for model_name, pack in model_fold_assets.items():
        df = pack.get("df", None)
        if df is None:
            continue
        df_rows = df.drop(index=[i for i in ['mean','std'] if i in df.index], errors='ignore').copy()
        df_rows = df_rows.assign(model=model_name)
        rows.append(df_rows)
        agg = {'model': model_name}
        if 'mean' in df.index:
            for c in df.columns:
                try:
                    agg[f"mean_{c}"] = float(df.loc['mean', c])
                except Exception:
                    pass
        if 'std' in df.index:
            for c in df.columns:
                try:
                    agg[f"std_{c}"] = float(df.loc['std', c])
                except Exception:
                    pass
        aggs.append(agg)

    if rows:
        pd.concat(rows, ignore_index=True).to_csv(RUNS_ROOT / "_ALL_cv_summary_rows.csv", index=False)
        print(f"[ok] combined per-fold -> {RUNS_ROOT / '_ALL_cv_summary_rows.csv'}")
    if aggs:
        df_agg = pd.DataFrame(aggs)
        if 'mean_f1_macro_tuned' in df_agg.columns:
            df_agg = df_agg.sort_values('mean_f1_macro_tuned', ascending=False).reset_index(drop=True)
            df_agg.insert(0, 'rank_by_f1_macro', df_agg.index + 1)
        df_agg.to_csv(RUNS_ROOT / "_ALL_cv_aggregate.csv", index=False)
        print(f"[ok] combined aggregates -> {RUNS_ROOT / '_ALL_cv_aggregate.csv'}")

# ========================= MAIN =========================
def main():
    try:
        manifest_path = resolve_manifest_path(config['paths']['manifest_path'])
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr); return

    X, Y_orig, Y_scaled, meta_df, manifest = load_data(
        manifest_path,
        config['optimization']['fast_mode'],
        config['optimization']['training_data_fraction']
    )

    models_to_run_now = config['models_to_run'] if not config['optimization']['fast_mode'] else config['fast_mode_models']

    if config['main_controls']['run_training']:
        all_final_summaries, model_fold_assets = [], {}
        start_running = not config['resume']['enabled']

        models_pbar = tqdm(models_to_run_now, desc="Overall Progress", ncols=100)
        for model_name in models_pbar:
            model_dirs = ensure_model_dirs(model_name)
            models_pbar.set_postfix_str(f"Current Model: {model_name}")
            if config['resume']['enabled'] and model_name == config['resume']['model_name']:
                start_running = True
            if not start_running:
                print(f"--- RESUME MODE: Skipping {model_name}. ---")
                results_path = RUNS_ROOT / model_name / "reports" / f"cross_validation_results_{model_name}.csv"
                if results_path.exists():
                    df_existing = pd.read_csv(results_path, index_col=0)
                    all_final_summaries.append({
                        'model': model_name,
                        'mean_f1': df_existing.loc['mean', 'f1_macro_tuned'],
                        'mean_accuracy': df_existing.loc['mean', 'status_accuracy'] if 'status_accuracy' in df_existing.columns else np.nan
                    })
                continue

            is_resuming_this_model = (config['resume']['enabled'] and model_name == config['resume']['model_name'])
            df_summary, fold_threshold_paths = run_training(X, Y_orig, meta_df, manifest, model_name, config, is_resuming_this_model)

            # ✅ เพิ่ม mean_accuracy ลงใน summary ข้ามโมเดล
            mean_f1 = df_summary.loc['mean', 'f1_macro_tuned']
            mean_acc = df_summary.loc['mean', 'status_accuracy'] if 'status_accuracy' in df_summary.columns else np.nan
            all_final_summaries.append({'model': model_name, 'mean_f1': mean_f1, 'mean_accuracy': mean_acc})

            model_fold_assets[model_name] = {"df": df_summary, "thr_paths": fold_threshold_paths}
            plot_cv_summary(df_summary, model_name, ensure_model_dirs(model_name))

        if all_final_summaries:
            # แสดง/บันทึก ranking โดยยัง sort ตาม F1 แต่มีคอลัมน์ mean_accuracy แนบให้ด้วย
            df_comparison = pd.DataFrame(all_final_summaries).sort_values('mean_f1', ascending=False)
            print("\n" + "#"*20 + " FINAL SUMMARY " + "#"*20)
            print(df_comparison)
            (RUNS_ROOT / "_ALL_model_rankings.csv").write_text(df_comparison.to_csv(index=False), encoding="utf-8")

            write_combined_cv_summaries(model_fold_assets)

            # เลือก best model โดยอิง F1 (หากอยากเปลี่ยนเป็น accuracy แจ้งได้)
            best_row = df_comparison.iloc[0]
            best_model_name, best_mean_f1 = best_row['model'], float(best_row['mean_f1'])
            df_best = model_fold_assets[best_model_name]["df"]
            best_fold_idx = int(df_best.drop(['mean', 'std']).sort_values('f1_macro_tuned', ascending=False).iloc[0]['fold'])
            best_weights = SAVED_MODEL_DIR / best_model_name / f"fold_{best_fold_idx}" / "best.weights.h5"
            best_thr_path = dict(model_fold_assets[best_model_name]["thr_paths"]).get(best_fold_idx)

            if best_weights.exists() and best_thr_path:
                export_best_model({
                    "model_name": best_model_name, "fold": best_fold_idx, "mean_f1": best_mean_f1,
                    "weights_path": best_weights, "thresholds_path": best_thr_path,
                }, SAVED_MODEL_DIR)

    if config['main_controls']['run_knn_eval']:
        run_knn_eval(X, Y_orig)

    if config['main_controls']['run_infer_demo']:
        run_infer_demo("best", manifest, X, Y_orig)

if __name__ == "__main__":
    main()
