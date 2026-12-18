"""
1. Synchronize physically exact ECEF VZA (satellite_zenith_deg_t0) and recomputed
   terrain_parallax_proxy_km / possible_parallax_risk across all 5 V4 annual split CSVs
   (fixing the legacy missing-ratio bug in run_v3_s08_s09_dem.py that inflated VZA from ~38.6 deg to ~71.9 deg),
   and refresh V4 CURRENT_FILE_MANIFEST.json checksums.
2. Generate the exact Task 3 (E1) stratified 1,000-control sample (200/yr: 100 local + 100 regional,
   seed 20260829) from all 7,669 v3/v4 S05 negative controls -> hardening_v4/v4_e1_sample_1000.csv.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(r"E:\Fire\标签制作\MCFire_Dataset_v2")
V3_ROOT = BASE / "MCFire_Dataset_v3_Unified"
V4_ROOT = BASE / "MCFire_Dataset_v4_Unified"
REL_V4 = V4_ROOT / "release"
HARD_V4 = V4_ROOT / "hardening_v4"
HARD_V4.mkdir(parents=True, exist_ok=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sync_v4_vza_and_parallax():
    print("=== Syncing Physically Exact ECEF VZA & Parallax Proxy Across All 5 V4 Split CSVs ===", flush=True)
    s08_dir = V3_ROOT / "s08_s09_unified"
    vza_audit = []
    for yr in [2021, 2022, 2023, 2024, 2025]:
        rel = REL_V4 / f"MCFire_Dataset_v4_{yr}_RELEASE"
        spl_p = rel / f"splits/D2_S10_GROUP_AWARE_SPLIT_MASTER_{yr}.csv"
        spl = pd.read_csv(spl_p, low_memory=False)

        # Ensure 2023 also has elevation_m & local_relief_m from s08_s09_unified if available
        u_p = s08_dir / f"D2_S08_S09_UNIFIED_{yr}.csv"
        if u_p.exists() and ("local_relief_m" not in spl.columns or "elevation_m" not in spl.columns):
            udf = pd.read_csv(u_p, low_memory=False)
            for col in ["elevation_m", "local_relief_m"]:
                if col in udf.columns and col not in spl.columns:
                    spl[col] = spl["sample_id"].map(udf.set_index("sample_id")[col])

        # Replace inflated legacy view_zenith_angle_deg with exact ECEF satellite_zenith_deg_t0
        spl["view_zenith_angle_deg"] = spl["satellite_zenith_deg_t0"]
        if "local_relief_m" in spl.columns:
            tan_vza = np.tan(np.deg2rad(spl["satellite_zenith_deg_t0"].to_numpy(float)))
            proxy_km = (pd.to_numeric(spl["local_relief_m"], errors="coerce").to_numpy(float) / 1000.0) * tan_vza
            spl["terrain_parallax_proxy_km"] = np.round(proxy_km, 5)
            spl["possible_parallax_risk"] = proxy_km >= 0.5

        spl.to_csv(spl_p, index=False)

        # Refresh CURRENT_FILE_MANIFEST.json for the updated split CSV
        man_p = rel / "CURRENT_FILE_MANIFEST.json"
        man = json.loads(man_p.read_text(encoding="utf-8"))
        spl_rel = f"splits/D2_S10_GROUP_AWARE_SPLIT_MASTER_{yr}.csv"
        for entry in man["files"]:
            if entry["relpath"] == spl_rel:
                entry["bytes"] = spl_p.stat().st_size
                entry["sha256"] = sha256_file(spl_p)
        man["total_bytes"] = sum(e["bytes"] for e in man["files"])
        man_p.write_text(json.dumps(man, indent=2), encoding="utf-8")

        pr_rate = float(spl["possible_parallax_risk"].mean() * 100.0) if "possible_parallax_risk" in spl.columns else float("nan")
        vza_audit.append({
            "year": yr,
            "n": len(spl),
            "vza_min_deg": round(float(spl["satellite_zenith_deg_t0"].min()), 2),
            "vza_mean_deg": round(float(spl["satellite_zenith_deg_t0"].mean()), 2),
            "vza_max_deg": round(float(spl["satellite_zenith_deg_t0"].max()), 2),
            "parallax_risk_ge_0p5km_pct": round(pr_rate, 2),
        })
    df_va = pd.DataFrame(vza_audit)
    df_va.to_csv(HARD_V4 / "v4_vza_parallax_audit.csv", index=False)
    print(df_va.to_string(index=False), flush=True)


def build_e1_stratified_sample_1000():
    print("\n=== Building Task 3 (E1) Stratified 1,000-Control Sample (seed 20260829) ===", flush=True)
    rng = np.random.default_rng(20260829)
    all_neg = []
    sampled = []
    for yr in [2021, 2022, 2023, 2024, 2025]:
        rel = REL_V4 / f"MCFire_Dataset_v4_{yr}_RELEASE"
        s05 = pd.read_csv(rel / f"labels/D2_S05_FINAL_BINARY_MASTER_{yr}.csv", low_memory=False)
        spl = pd.read_csv(rel / f"splits/D2_S10_GROUP_AWARE_SPLIT_MASTER_{yr}.csv", low_memory=False)
        spl_map = spl.set_index("sample_id")["split"].to_dict()

        neg = s05[s05["binary_label"] == 0].copy()
        neg["year"] = yr
        neg["split_v4"] = neg["sample_id"].map(spl_map).fillna("EXCLUDED_NOT_READY")
        all_neg.append(neg)

        for pool in ["NEG_LOCAL_MATCHED", "NEG_GLOBAL_STRATIFIED"]:
            sub = neg[neg["source_pool"] == pool].sort_values("sample_id").reset_index(drop=True)
            pick_idx = np.sort(rng.choice(len(sub), size=100, replace=False))
            picked = sub.iloc[pick_idx].copy()
            sampled.append(picked)

    df_neg_all = pd.concat(all_neg, ignore_index=True)
    df_1000 = pd.concat(sampled, ignore_index=True)
    assert len(df_neg_all) == 7669, f"Expected 7,669 total S05 negative controls, got {len(df_neg_all)}"
    assert len(df_1000) == 1000, f"Expected 1,000 sampled controls, got {len(df_1000)}"

    keep = [
        "sample_id", "year", "source_pool", "split_anchor_group_id", "split_v4",
        "reference_time_utc", "sample_lon", "sample_lat", "landcover_group", "domain_class",
    ]
    keep = [c for c in keep if c in df_1000.columns]
    out_p = HARD_V4 / "v4_e1_sample_1000.csv"
    df_1000[keep].to_csv(out_p, index=False)
    print(f"  Total S05 negative controls across 2021-2025: {len(df_neg_all):,}")
    print(f"  Stratified sample saved: {out_p} (n={len(df_1000):,})")
    print("  Breakdown by year x source_pool:")
    print(df_1000.groupby(["year", "source_pool"]).size().unstack())
    print("  Breakdown by split_v4:")
    print(df_1000["split_v4"].value_counts().to_dict())


if __name__ == "__main__":
    sync_v4_vza_and_parallax()
    build_e1_stratified_sample_1000()
