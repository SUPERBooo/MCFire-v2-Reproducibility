from __future__ import annotations

import json
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(r"E:\Fire\标签制作\MCFire_Dataset_v2")
HOLD_PATHS = {
    2021: BASE / "MCFire_Dataset_v2_2021/data/intermediate/S01_5_CANDIDATE_AUDIT/D2_S015_HOLD_CANDIDATES_2021.csv",
    2022: BASE / "MCFire_Dataset_v2_MultiYear/data/intermediate/S01_5_CANDIDATE_AUDIT/D2_S015_HOLD_CANDIDATES_2022.csv",
    2023: BASE / "MCFire_Dataset_v2_2023/data/intermediate/S01_5_CANDIDATE_AUDIT/D2_S015_HOLD_CANDIDATES_2023.csv",
    2024: BASE / "MCFire_Dataset_v2_2024/data/intermediate/S01_5_CANDIDATE_AUDIT/D2_S015_HOLD_CANDIDATES_2024.csv",
    2025: BASE / "MCFire_Dataset_v2_2025/data/intermediate/S01_5_CANDIDATE_AUDIT/D2_S015_HOLD_CANDIDATES_2025.csv",
}

print("=== 1. HOLD CANDIDATES AUDIT ===")
total_hold = 0
for yr, p in HOLD_PATHS.items():
    df = pd.read_csv(p, low_memory=False)
    total_hold += len(df)
    if yr == 2021:
        print("Columns:", list(df.columns))
    # Check reason/flag columns
    flag_cols = [c for c in df.columns if "flag" in c.lower() or "reason" in c.lower() or "risk" in c.lower() or "persist" in c.lower() or "chain" in c.lower()]
    if yr == 2021:
        print("Flag/reason cols:", flag_cols)
    p_rec = df["persistent_source_flag"].astype(str).str.lower().isin({"true", "1"}) if "persistent_source_flag" in df.columns else pd.Series(False, index=df.index)
    p_chn = df["chaining_risk_flag"].astype(str).str.lower().isin({"true", "1"}) if "chaining_risk_flag" in df.columns else pd.Series(False, index=df.index)
    print(f"  [{yr}] n={len(df):4d} | persistent_source={int(p_rec.sum()):4d} | chaining_risk={int(p_chn.sum()):4d} | both={int((p_rec & p_chn).sum()):3d} | only_rec={int((p_rec & ~p_chn).sum()):4d} | only_chain={int((~p_rec & p_chn).sum()):4d}")
print("Total HOLD:", total_hold)

print("\n=== 2. NASA FIRMS MODIS C6.1 AUSTRALIA ARCHIVE CHECK ===")
for yr in [2021, 2022, 2023, 2024, 2025]:
    url = f"https://firms.modaps.eosdis.nasa.gov/data/country/modis/{yr}/modis_{yr}_Australia.csv"
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=15) as r:
            mb = int(r.headers.get("Content-Length", 0)) / 1e6
            print(f"  [{yr}] HTTP {r.status} | {mb:.2f} MB | {url}")
    except Exception as e:
        print(f"  [{yr}] FAILED: {e}")
