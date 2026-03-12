# Data Preparation 

import os, json, sys, warnings
from pathlib import Path
from typing import Dict, List, Tuple, DefaultDict
import numpy as np
import pandas as pd
from collections import defaultdict
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ========================= CONFIG =========================
PROJECT_ROOT = Path(__file__).resolve().parent
IN_PATH = PROJECT_ROOT / "prep_in"
OUT_DIR = PROJECT_ROOT / "prep_out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = IN_PATH / "DATASAT_FOR_NILM_MAIN.csv"
SAMPLES_FILE = OUT_DIR / "samples.csv"
MANIFEST_FILE = OUT_DIR / "manifest_plus.jsonl"

# --- Windowing (switched to 10s for fast response; stride 1 sec keeps frequent updates) ---
WINDOW = 10
STRIDE = 1
CHUNK_SIZE = 50000

# --- Steady-state oriented options (no column name changes downstream) ---
POS_FRAC_MIN = 0.5     # device counts as ON if it is ON for >=50% of the window
USE_THD = False        # THD at 1 Hz over 10s is too noisy; keep column but set to 0.0
TRIM_LO, TRIM_HI = 0.10, 0.90  # trimmed-mean guard against spikes (keeps steady-state core)

# Auto-superlabel keywords (adjust per your dataset)
SUPERLABEL_KEYWORDS = {
    "FAN": ["FAN"],
    "NOTEBOOK": ["NOTEBOOK", "LAPTOP"],
    "AIR_PURIFIER": ["AIR", "PURIFIER"],
    "REFRIGERATOR": ["REFRIGERATOR", "FRIDGE", "SANDEN"],
    "LIGHT": ["LIGHT", "LAMP", "CFL", "LED"],
}
# ==========================================================

def _trimmed_mean(x: np.ndarray, lo=0.10, hi=0.90) -> float:
    if x.size == 0: return 0.0
    ql, qh = np.quantile(x, [lo, hi])
    sel = (x >= ql) & (x <= qh)
    return float(np.mean(x[sel])) if np.any(sel) else float(np.mean(x))

def _stable_subset(x: np.ndarray, k=3.0):
    """Return values near the median within k*MAD (steady-core) + stability score (0..1)."""
    if x.size == 0: return x, 0.0
    med = np.median(x)
    mad = np.median(np.abs(x - med)) + 1e-9
    mask = np.abs(x - med) <= k * mad
    return x[mask], float(mask.mean())

def get_device_cols(df: pd.DataFrame) -> List[str]:
    """Return device flag columns (0/1). Exclude meta and any per-device trace columns."""
    meta_cols = ['Timestamp', 'Voltage', 'Current', 'Power', 'PF', 'combo', 'k_active', 'segment']
    trace_prefixes = ("Power__", "Current__", "Voltage__")
    return [c for c in df.columns if (c not in meta_cols and not c.startswith(trace_prefixes))]

def detect_per_device_traces(df: pd.DataFrame) -> Dict[str, Dict[str, str]]:
    """
    Detect available per-device trace columns and map:
    { device_flag_name : {"Power": "Power__<DEVICE>", "Current": "...", "Voltage": "..."} }
    """
    m: Dict[str, Dict[str, str]] = {}
    candidate_power = [c for c in df.columns if c.startswith("Power__")]
    candidate_current = [c for c in df.columns if c.startswith("Current__")]
    candidate_voltage = [c for c in df.columns if c.startswith("Voltage__")]

    def device_name(col: str, prefix: str) -> str:
        return col[len(prefix):]

    pmap = {device_name(c, "Power__"): c for c in candidate_power}
    cmap = {device_name(c, "Current__"): c for c in candidate_current}
    vmap = {device_name(c, "Voltage__"): c for c in candidate_voltage}

    all_devices = set(pmap.keys()) | set(cmap.keys()) | set(vmap.keys())
    for dev in all_devices:
        m[dev] = {}
        if dev in pmap: m[dev]["Power"] = pmap[dev]
        if dev in cmap: m[dev]["Current"] = cmap[dev]
        if dev in vmap: m[dev]["Voltage"] = vmap[dev]
    return m

def auto_superlabels(device_cols: List[str]) -> Dict[str, List[str]]:
    """
    Create SuperLabels automatically by matching keywords.
    Return: { "SuperLabel__X": [member_device_cols...] }
    """
    super_map: Dict[str, List[str]] = {}
    upper_devices = [(d, d.upper()) for d in device_cols]
    for label, kws in SUPERLABEL_KEYWORDS.items():
        members = [d for d, up in upper_devices if any(kw in up for kw in kws)]
        if members:
            super_map[f"SuperLabel__{label}"] = members
    return super_map

def feature_engineer(win_df: pd.DataFrame) -> Dict[str, float]:
    """Steady-core features (keep original column names)."""
    feats = {}
    c = win_df['Current'].to_numpy(dtype=float)
    p = win_df['Power'].to_numpy(dtype=float)
    v = win_df['Voltage'].to_numpy(dtype=float)
    pf = win_df['PF'].to_numpy(dtype=float) if 'PF' in win_df.columns else (p / (np.maximum(v*c, 1e-9)))

    # steady-core subsets
    c_core, sc = _stable_subset(c, k=3.0)
    p_core, sp = _stable_subset(p, k=3.0)

    c_max_val = float(np.max(c)) if c.size else 0.0
    c_min_val = float(np.min(c)) if c.size else 0.0

    feats.update({
        'c_mean': _trimmed_mean(c, TRIM_LO, TRIM_HI) if c.size else 0.0,
        'c_std':  float(np.std(c_core, ddof=1)) if c_core.size>1 else (float(np.std(c, ddof=1)) if c.size>1 else 0.0),
        'c_rms':  float(np.sqrt(np.mean(c_core**2))) if c_core.size else (float(np.sqrt(np.mean(c**2))) if c.size else 0.0),
        'c_max':  c_max_val,
        'c_min':  c_min_val,
        'c_range': c_max_val - c_min_val,

        'p_mean': _trimmed_mean(p, TRIM_LO, TRIM_HI) if p.size else 0.0,
        'p_rms':  float(np.sqrt(np.mean(p_core**2))) if p_core.size else (float(np.sqrt(np.mean(p**2))) if p.size else 0.0),
        'p_max':  float(np.max(p)) if p.size else 0.0,

        'pf_mean': float(np.mean(np.clip(pf, 0.0, 1.0))) if pf.size else 0.0,
        'pf_std':  float(np.std(np.clip(pf, 0.0, 1.0), ddof=1)) if pf.size>1 else 0.0,
    })

    # crest, slope (keep original names)
    feats['c_crest_factor'] = float((feats['c_max'] / feats['c_rms']) if feats['c_rms'] > 1e-12 else 0.0)
    diff_c = np.diff(c) if c.size>1 else np.array([0.0])
    feats.update({'c_slope_mean': float(np.mean(diff_c)), 'c_slope_max': float(np.max(diff_c)) if diff_c.size else 0.0})

    # THD (disabled for 10s@1Hz; keep column for compatibility)
    if USE_THD:
        fft_c = np.fft.fft(c)
        mag = np.abs(fft_c)[:len(c)//2]
        if mag.size>3:
            fundamental_power_spec = np.sum(mag[1:3]**2)
            harmonic_power_spec = np.sum(mag[3:]**2)
            thd = np.sqrt(harmonic_power_spec / fundamental_power_spec) if fundamental_power_spec > 0 else 0
        else:
            thd = 0.0
        feats['c_thd'] = float(thd if np.isfinite(thd) else 0.0)
    else:
        feats['c_thd'] = 0.0

    # stability scores (optional additional inputs)
    feats['stability_c'] = sc
    feats['stability_p'] = sp
    return feats

def main():
    if not INPUT_FILE.exists():
        print(f"[error] Input file not found: {INPUT_FILE}", file=sys.stderr)
        return

    print(f"[read] {INPUT_FILE}")
    df = pd.read_csv(INPUT_FILE)

    # 1) device flags + per-device traces
    device_cols = get_device_cols(df)
    perdev_map = detect_per_device_traces(df)  # key = device flag name
    print(f"[info] base device flags: {len(device_cols)}  | per-device traces detected: {len(perdev_map)}")

    # 2) Super Labels
    superlabel_map = auto_superlabels(device_cols)  # {"SuperLabel__FAN": [...], ...}
    for super_name, members in superlabel_map.items():
        df[super_name] = df[members].max(axis=1)
        device_cols.append(super_name)
        print(f"  - Created {super_name} with {len(members)} members")

    # 3) Duplicate flags for clarity (original kept)
    for d in device_cols:
        df[f"Flag__{d}"] = df.get(d, 0)

    # 4) Build samples
    if SAMPLES_FILE.exists(): SAMPLES_FILE.unlink()
    buffer, header_written, feat_cols = [], False, []

    def flush_chunk(data_buffer):
        nonlocal header_written
        if not data_buffer: return
        pd.DataFrame(data_buffer).to_csv(SAMPLES_FILE, mode='a', header=not header_written, index=False)
        header_written = True

    print("[process] sliding windows & building samples...")
    for i in tqdm(range(0, len(df) - WINDOW + 1, STRIDE), ncols=80):
        df_win = df.iloc[i: i + WINDOW]
        row = {'k_active': float(df_win['k_active'].iloc[0]) if 'k_active' in df_win.columns else 0.0}

        # features (steady-core)
        feats = feature_engineer(df_win)
        if not feat_cols: feat_cols = list(feats.keys())
        row.update(feats)

        # targets
        for d in device_cols:
            mflag = (df_win.get(f'Flag__{d}', pd.Series([0])).to_numpy(dtype=float) > 0.5)
            on_frac = float(np.mean(mflag))
            is_active = (on_frac >= POS_FRAC_MIN)
            row[f'y_status__{d}'] = 1.0 if is_active else 0.0

            use_perdev = (d in perdev_map) and (not d.startswith("SuperLabel__"))
            if is_active:
                if use_perdev:
                    pcol = perdev_map[d].get("Power", "Power")
                    ccol = perdev_map[d].get("Current", "Current")
                    vcol = perdev_map[d].get("Voltage", "Voltage")
                    if np.any(mflag):
                        row[f'y_power__{d}']   = float(df_win[pcol].to_numpy(dtype=float)[mflag].mean())
                        row[f'y_current__{d}'] = float(df_win[ccol].to_numpy(dtype=float)[mflag].mean())
                        row[f'y_voltage__{d}'] = float(df_win[vcol].to_numpy(dtype=float)[mflag].mean()) if vcol in df_win.columns else float(df_win['Voltage'].mean())
                    else:
                        row[f'y_power__{d}']   = float(df_win['Power'].mean())
                        row[f'y_current__{d}'] = float(df_win['Current'].mean())
                        row[f'y_voltage__{d}'] = float(df_win['Voltage'].mean())
                else:
                    # >>> PATCH: masked mean on aggregate columns (use only rows the device is ON) <<<
                    if np.any(mflag):
                        row[f'y_power__{d}']   = float(df_win['Power'].to_numpy(dtype=float)[mflag].mean())
                        row[f'y_current__{d}'] = float(df_win['Current'].to_numpy(dtype=float)[mflag].mean())
                        row[f'y_voltage__{d}'] = float(df_win['Voltage'].to_numpy(dtype=float)[mflag].mean())
                    else:
                        row[f'y_power__{d}']   = float(df_win['Power'].mean())
                        row[f'y_current__{d}'] = float(df_win['Current'].mean())
                        row[f'y_voltage__{d}'] = float(df_win['Voltage'].mean())
                    # <<< END PATCH >>>
            else:
                row[f'y_power__{d}']   = 0.0
                row[f'y_current__{d}'] = 0.0
                row[f'y_voltage__{d}'] = 0.0

        buffer.append(row)
        if len(buffer) >= CHUNK_SIZE:
            flush_chunk(buffer); buffer.clear()

    flush_chunk(buffer)
    print(f"[ok] samples → {SAMPLES_FILE.resolve()}")

    # Verification
    print("\n" + "="*20 + " VERIFICATION " + "="*20)
    df_samples = pd.read_csv(SAMPLES_FILE)
    status_cols_final = [c for c in df_samples.columns if c.startswith('y_status__')]
    for col in status_cols_final[:50]:
        on_pct = df_samples[col].value_counts(normalize=True).get(1.0, 0.0) * 100
        print(f"{col:<50s} | ON: {on_pct:5.2f}%")
    if 'k_active' in df_samples.columns:
        print("k_active distribution:")
        print(df_samples['k_active'].value_counts().sort_index())

    # Manifest
    all_target_cols = [f"y_{t}__{d}" for t in ['status', 'power', 'current', 'voltage'] for d in device_cols]
    mani = {
        "sample_file": str(SAMPLES_FILE.as_posix()),
        "inputs": [{"col": c} for c in feat_cols],
        "targets": [{"col": c} for c in all_target_cols if c in df_samples.columns],
        "meta_cols": ["k_active"],
    }
    with open(MANIFEST_FILE, "w") as f:
        json.dump(mani, f, indent=2)
    print(f"[ok] manifest → {MANIFEST_FILE.resolve()}")

if __name__ == "__main__":
    main()
