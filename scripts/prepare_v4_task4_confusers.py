"""
MCFire v4 — Task 4 (E4b) Preparation: Stratified 1,000-Confuser Manifest & Scan Count Audit
Samples exactly 1,000 held high-risk candidates across 2021-2025:
  - 500 RECURRENT_SOURCE (pure PERSISTENT_SOURCE_HIGH, 100/yr)
  - 500 LARGE_COMPLEX    (pure CHAINING_RISK_HIGH, 100/yr)
using SEED = 20260829, writes auxiliary_confusers/auxiliary_confusers_manifest_1000.csv,
and reports exact unique Himawari-8/9 scan count required so we can choose zero-traffic Colab extraction.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(r"E:\Fire\标签制作\MCFire_Dataset_v2")
V4_ROOT = BASE / "MCFire_Dataset_v4_Unified"
AUX_DIR = V4_ROOT / "auxiliary_confusers"
AUX_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20260829
HOLD_PATHS = {
    2021: BASE / "MCFire_Dataset_v2_2021/data/intermediate/S01_5_CANDIDATE_AUDIT/D2_S015_HOLD_CANDIDATES_2021.csv",
    2022: BASE / "MCFire_Dataset_v2_MultiYear/data/intermediate/S01_5_CANDIDATE_AUDIT/D2_S015_HOLD_CANDIDATES_2022.csv",
    2023: BASE / "MCFire_Dataset_v2_2023/data/intermediate/S01_5_CANDIDATE_AUDIT/D2_S015_HOLD_CANDIDATES_2023.csv",
    2024: BASE / "MCFire_Dataset_v2_2024/data/intermediate/S01_5_CANDIDATE_AUDIT/D2_S015_HOLD_CANDIDATES_2024.csv",
    2025: BASE / "MCFire_Dataset_v2_2025/data/intermediate/S01_5_CANDIDATE_AUDIT/D2_S015_HOLD_CANDIDATES_2025.csv",
}


def main():
    rng = np.random.default_rng(SEED)
    sampled = []
    for yr in [2021, 2022, 2023, 2024, 2025]:
        df = pd.read_csv(HOLD_PATHS[yr], low_memory=False)
        df["year"] = yr
        rec = df[df["hold_reason"] == "PERSISTENT_SOURCE_HIGH"].sort_values("event_id").reset_index(drop=True)
        lrg = df[df["hold_reason"] == "CHAINING_RISK_HIGH"].sort_values("event_id").reset_index(drop=True)

        idx_r = np.sort(rng.choice(len(rec), size=100, replace=False))
        idx_l = np.sort(rng.choice(len(lrg), size=100, replace=False))

        sr = rec.iloc[idx_r].copy()
        sr["aux_label"] = "RECURRENT_SOURCE"
        sl = lrg.iloc[idx_l].copy()
        sl["aux_label"] = "LARGE_COMPLEX"
        sampled.extend([sr, sl])

    out = pd.concat(sampled, ignore_index=True)
    out["hard_pool_flag"] = True
    out["sample_id"] = [f"AUX_{r.year}_{'RS' if r.aux_label == 'RECURRENT_SOURCE' else 'LC'}_{i+1:04d}" for i, r in enumerate(out.itertuples(index=False))]
    out["sample_lon"] = out["centroid_lon"].astype(float)
    out["sample_lat"] = out["centroid_lat"].astype(float)

    keep_cols = [
        "sample_id", "event_id", "year", "aux_label", "hard_pool_flag",
        "hold_reason", "reference_time_utc", "sample_lon", "sample_lat",
        "duration_hours", "point_count", "bbox_diagonal_km",
        "recurrence_event_count", "recurrence_active_months", "frp_max",
    ]
    keep_cols = [c for c in keep_cols if c in out.columns]
    out_clean = out[keep_cols].copy()
    out_clean.to_csv(AUX_DIR / "auxiliary_confusers_manifest_1000.csv", index=False)

    # Count unique 10-min Himawari scans required (19 slots: -180..0 min floored to 10-min scan grid)
    scans_by_yr = {}
    all_scans = set()
    for r in out_clean.itertuples(index=False):
        t0 = pd.Timestamp(r.reference_time_utc)
        t0_floor = t0.floor("10min")
        yr_set = scans_by_yr.setdefault(int(r.year), set())
        for k in range(19):
            ts = t0_floor - pd.Timedelta(minutes=10 * (18 - k))
            key = ts.strftime("%Y%m%d_%H%M")
            yr_set.add(key)
            all_scans.add(key)

    summary = {
        "total_confusers": int(len(out_clean)),
        "counts_by_label": out_clean["aux_label"].value_counts().to_dict(),
        "counts_by_year": out_clean["year"].value_counts().sort_index().to_dict(),
        "unique_scans_by_year": {str(k): len(v) for k, v in sorted(scans_by_yr.items())},
        "total_unique_scans": len(all_scans),
        "estimated_raw_aws_hsd_gb": round(len(all_scans) * 12.0 / 1024.0, 1),
        "estimated_v4_41x41_zip_mb": round(len(out_clean) * 0.096, 1),
    }
    (AUX_DIR / "confuser_sampling_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
