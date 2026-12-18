from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(r"E:\Fire\标签制作\MCFire_Dataset_v2")
V4_ROOT = BASE / "MCFire_Dataset_v4_Unified"
HARD_V4 = V4_ROOT / "hardening_v4"

# 1. Verify 1,977 full confirmed vs 1,824 ready fires dNBR_max & area_ha medians, and save Phase 3 reporting memos
s2_all = pd.read_csv(HARD_V4 / "S2_OPTICAL_CONFIRMATION_EVIDENCE_3000.csv", low_memory=False)
strict_1977 = s2_all[s2_all["s03_independent_label_tier"] == "INDEPENDENT_STRICT"].copy()

s10_frames = []
for yr in [2021, 2022, 2023, 2024, 2025]:
    p = list((V4_ROOT / "release" / f"MCFire_Dataset_v4_{yr}_RELEASE" / "splits").glob("D2_S10_*.csv"))[0]
    s10_frames.append(pd.read_csv(p, low_memory=False))
s10 = pd.concat(s10_frames, ignore_index=True)
ready_fire_ids = set(s10.loc[s10["binary_label"] == 1, "sample_id"].astype(str))
ready_1824 = strict_1977[strict_1977["event_id"].astype(str).isin(ready_fire_ids)].copy()

dnbr_1977 = pd.to_numeric(strict_1977["core500_dNBR_max"], errors="coerce")
dnbr_1824 = pd.to_numeric(ready_1824["core500_dNBR_max"], errors="coerce")
vprior_dnbr_1977 = pd.to_numeric(strict_1977["viirs_prior_dNBR_max"], errors="coerce")
vprior_dnbr_1824 = pd.to_numeric(ready_1824["viirs_prior_dNBR_max"], errors="coerce")
area_1977 = pd.to_numeric(strict_1977["viirs_supported_connected_dnbr_anchor_area_ha"], errors="coerce")
area_1824 = pd.to_numeric(ready_1824["viirs_supported_connected_dnbr_anchor_area_ha"], errors="coerce")

memos = {
    "memo_1_viirs_exclusion_window": (
        "Negative control VIIRS exclusion window is strictly (10 km & +/-24 h) OR (5 km & +/-168 h) "
        "[NEVER write '5 km / +/-48 h']."
    ),
    "memo_2_e1_terminology_and_dnbr_scope": {
        "terminology": (
            "In manuscript text and Supplementary Table S5, refer to the 242 optical-only control triggers "
            "as 'optical-rule trigger (no VIIRS anchor)' rather than 'confirmed_scar'; always pair with "
            "the 0.67% (6/895; persistent 0.45%, 4/895) joint optical+thermal upper bound and the "
            "connected-area contrast (1.20 ha controls vs 8.30 ha strict fires)."
        ),
        "strict_confirmed_1977_n": int(len(strict_1977)),
        "ready_fires_1824_n": int(len(ready_1824)),
        "core500_dNBR_max_median_1977": round(float(dnbr_1977.median()), 4),
        "core500_dNBR_max_median_1824": round(float(dnbr_1824.median()), 4),
        "viirs_prior_dNBR_max_median_1977": round(float(vprior_dnbr_1977.median()), 4),
        "viirs_prior_dNBR_max_median_1824": round(float(vprior_dnbr_1824.median()), 4),
        "connected_area_ha_median_1977": round(float(area_1977.median()), 4),
        "connected_area_ha_median_1824": round(float(area_1824.median()), 4),
    },
    "memo_3_e1_local_vs_regional_interpretation": (
        "When explaining why Local controls (28.22%) show a higher optical-rule trigger rate than Regional "
        "controls (21.89%), objectively note that local matched controls share the same high-agricultural-activity "
        "and synchronous seasonal-phenology neighborhood as fire events, while exhibiting no elevation in "
        "Himawari thermal onset rate relative to no_scar controls (2.69% vs 3.27%)."
    ),
}
(HARD_V4 / "v4_phase3_reporting_memos.json").write_text(json.dumps(memos, indent=2), encoding="utf-8")
print("=== PHASE 3 MEMOS & dNBR SCOPE CHECK ===")
print(json.dumps(memos["memo_2_e1_terminology_and_dnbr_scope"], indent=2))

# 2. Audit S01 / S01.5 held high-risk candidate tables across all 5 years
print("\n=== HELD HIGH-RISK CANDIDATE TABLES (TASK 4 / E4b) ===")
s015_roots = {
    2021: BASE / "MCFire_Dataset_v2_2021/data/intermediate/S015_QUEUE",
    2022: BASE / "MCFire_Dataset_v2_MultiYear/data/intermediate/S015_QUEUE",
    2023: BASE / "MCFire_Dataset_v2_2023/data/intermediate/S015_QUEUE",
    2024: BASE / "MCFire_Dataset_v2_2024/data/intermediate/S015_QUEUE",
    2025: BASE / "MCFire_Dataset_v2_2025/data/intermediate/S015_QUEUE",
}
for yr, d in s015_roots.items():
    if d.exists():
        files = [f.name for f in d.glob("*.csv")]
        print(f"  [{yr}] {d}: {files}")
    else:
        # Search parent intermediate
        inter = d.parent
        cands = list(inter.glob("*S01*/*.csv")) if inter.exists() else []
        print(f"  [{yr}] missing {d}; found {[str(c.relative_to(inter)) for c in cands[:8]]}")
