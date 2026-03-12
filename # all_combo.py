# all_combo.py
# -*- coding: utf-8 -*-
"""
NILM Synthetic Aggregate (All Combos) — 1 Hz, Single-Phase (Upgraded)
- Keeps original behavior, PLUS per-device traces:
    * Adds per-device columns: Power__<DEVICE>, Current__<DEVICE>
    * Saves energy summaries per device per segment (detail + wide)
- Publishes a CLEAN copy to prep_in/ without the new columns to keep pipeline compatibility.
"""
from pathlib import Path
from itertools import product
from typing import List, Tuple
import sys, random

import numpy as np
import pandas as pd
from tqdm import tqdm

# --- Path Setup ---
PROJECT_ROOT = Path(__file__).resolve().parent
PREP_IN  = PROJECT_ROOT / "prep_in"
PREP_OUT = PROJECT_ROOT / "prep_out"
PREP_IN.mkdir(exist_ok=True, parents=True)
PREP_OUT.mkdir(exist_ok=True, parents=True)

# ========================= CONFIG =========================
INPUT_CSV = "DATASAT_FOR_NILM_MAIN.csv"      # source single-device traces
OUTPUT_CSV = "Aggregate_AllCombos.csv"       # main synthetic aggregate with per-device traces
COMBO_HOURS = 4.0
SEED = 42
INCLUDE_ALL_OFF = True                       # include () combo
# ==========================================================

# ========================= DEVICE DEFINITIONS =========================
INDEPENDENTS = [
    "NOTEBOOK_DELL_G5_15",
    "LIGHT_CFL_20W",
    "SANDEN_SPB_0500_refrigerator",
    "NOTEBOOK_DELL_inspiron",
]
EXCLUSIVE_GROUPS = {
    "g1_fan_hatari": [
        "HATARI_HE_S8M1_FAN_1",
        "HATARI_HE_S8M1_FAN_2",
        "HATARI_HE_S8M1_FAN_3",
    ],
    "g2_air_purifier": [
        "Xiaomi_MiJia_Mi_Air_Purifier_Pro_Favorite_hight_speed",
        "Xiaomi_MiJia_Mi_Air_Purifier_Pro_Sleep",
    ],
}
# ======================================================================

def generate_all_combos(include_all_off: bool = True) -> List[Tuple[str, ...]]:
    """Generate all valid device combinations (exclusive groups pick <=1 each)."""
    group_choices = [[None] + devices for devices in EXCLUSIVE_GROUPS.values()]
    independent_choices = [[None, device] for device in INDEPENDENTS]
    all_choices = group_choices + independent_choices
    all_products = list(product(*all_choices))
    final_combos = {
        tuple(sorted([item for item in prod if item is not None]))
        for prod in all_products
    }
    final_list = sorted(list(final_combos))
    if not include_all_off:
        final_list = [c for c in final_list if c]
    return final_list

def main():
    random.seed(SEED)
    np.random.seed(SEED)

    in_path = Path(INPUT_CSV)
    if not in_path.exists():
        print(f"[error] Input file not found: {in_path}", file=sys.stderr)
        sys.exit(1)

    print(f"[read] {in_path}")
    df = pd.read_csv(in_path)

    # All device flags available in the input (must already exist as 0/1)
    all_devices = INDEPENDENTS + [d for group in EXCLUSIVE_GROUPS.values() for d in group]

    print("[build] generating all valid device combinations...")
    combos = generate_all_combos(INCLUDE_ALL_OFF)
    random.shuffle(combos)
    print(f"[info] total unique combos: {len(combos)}")

    L = int(COMBO_HOURS * 3600)  # seconds per combo
    all_segments = []

    print(f"[synthesize] per combo length = {L} seconds")
    for seg_id, combo in tqdm(list(enumerate(combos)), total=len(combos), ncols=80):
        # Base frame with original columns
        df_combo = pd.DataFrame(index=range(L), columns=df.columns).fillna(0)

        # NEW per-device trace columns (initialized to 0)
        for dev in all_devices:
            df_combo[f"Power__{dev}"] = 0.0
            df_combo[f"Current__{dev}"] = 0.0

        # Timestamp for this segment
        df_combo['Timestamp'] = range(seg_id * L, (seg_id + 1) * L)

        active_flags = list(combo)

        # Blend active device traces into the aggregate + write per-device traces
        for device in active_flags:
            df_dev = df[df[device] == 1].copy()
            if len(df_dev) >= L:
                start = random.randint(0, len(df_dev) - L)
                df_sample = df_dev.iloc[start:start + L].reset_index(drop=True)
            elif not df_dev.empty:
                # If device trace shorter than L, pad with zeros
                df_sample = df_dev.reset_index(drop=True).reindex(range(L)).fillna(0)
            else:
                # No positive rows for this device in INPUT => skip
                continue

            # Aggregate signals
            df_combo['Power']   = df_combo['Power'].to_numpy()   + df_sample['Power'].to_numpy()
            df_combo['Current'] = df_combo['Current'].to_numpy() + df_sample['Current'].to_numpy()
            df_combo[device] = 1

            # Per-device traces
            df_combo[f"Power__{device}"]   = df_combo[f"Power__{device}"].to_numpy()   + df_sample['Power'].to_numpy()
            df_combo[f"Current__{device}"] = df_combo[f"Current__{device}"].to_numpy() + df_sample['Current'].to_numpy()

        # Voltage selection (reuse last active device's voltage; else global mean)
        if active_flags:
            last_df = df[df[active_flags[-1]] == 1]
            if not last_df.empty and len(last_df) >= L:
                start_v = random.randint(0, len(last_df) - L)
                df_combo['Voltage'] = last_df['Voltage'].iloc[start_v:start_v + L].values
            else:
                df_combo['Voltage'] = df['Voltage'].mean()
        else:
            df_combo['Voltage'] = df['Voltage'].mean()

        # Derived PF from aggregate
        apparent = (df_combo['Voltage'] * df_combo['Current']).replace(0, 1e-9)
        df_combo['PF'] = (df_combo['Power'] / apparent).fillna(0).clip(0, 1)

        # Meta
        df_combo['combo'] = str(combo)
        df_combo['k_active'] = len(combo)
        df_combo['segment'] = seg_id

        all_segments.append(df_combo)

    print("[concat] building final dataframe...")
    df_final = pd.concat(all_segments, ignore_index=True)

    # Save full aggregate with per-device traces
    out_path = Path(OUTPUT_CSV)
    df_final.to_csv(out_path, index=False)
    print(f"[ok] saved main aggregate with per-device traces → {out_path.resolve()}")

    # Publish CLEAN copy for Data Preparation pipeline (drop per-device trace columns)
    drop_cols = [c for c in df_final.columns if c.startswith("Power__") or c.startswith("Current__")]
    df_clean = df_final.drop(columns=drop_cols)
    prep_in_path = PREP_IN / "DATASAT_FOR_NILM_MAIN.csv"
    df_clean.to_csv(prep_in_path, index=False)
    print(f"[ok] published CLEAN copy for prep → {prep_in_path.resolve()}")

    # --- Energy summaries ---
    print("[energy] computing energy summaries per segment...")
    detail_rows = []
    wide_rows = []

    segments = df_final['segment'].unique()
    for seg_id in tqdm(segments, ncols=80, desc="Energy"):
        seg = df_final[df_final['segment'] == seg_id]
        combo_str = seg['combo'].iloc[0] if not seg.empty else "()"

        total_Wh = seg['Power'].sum() / 3600.0
        row_wide = {"segment": seg_id, "combo": combo_str, "Energy_total_Wh": total_Wh}

        # Per-device energy (Wh) and share (% of total)
        for dev in all_devices:
            pcol = f"Power__{dev}"
            if pcol in seg.columns:
                dev_Wh = seg[pcol].sum() / 3600.0
                share = (dev_Wh / total_Wh * 100.0) if total_Wh > 0 else 0.0

                # long
                detail_rows.append({
                    "segment": seg_id,
                    "combo": combo_str,
                    "device": dev,
                    "energy_Wh": dev_Wh,
                    "share_percent": share,
                })

                # wide
                row_wide[f"Energy__{dev}_Wh"] = dev_Wh
                row_wide[f"Share__{dev}_pct"] = share

        wide_rows.append(row_wide)

    # Write energy CSVs
    if detail_rows:
        df_detail = pd.DataFrame(detail_rows)
        df_detail.to_csv(PREP_OUT / "EnergyBySegment_Detail.csv", index=False)
        print(f"[ok] energy detail → { (PREP_OUT / 'EnergyBySegment_Detail.csv').resolve()}")

    if wide_rows:
        df_wide = pd.DataFrame(wide_rows).fillna(0.0)
        df_wide.to_csv(PREP_OUT / "EnergyBySegment_Wide.csv", index=False)
        print(f"[ok] energy wide → { (PREP_OUT / 'EnergyBySegment_Wide.csv').resolve()}")

    print("\n[done] All combos synthesized successfully.")

if __name__ == "__main__":
    main()
