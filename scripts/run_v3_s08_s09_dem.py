import os
"""
MCFire v3 Unified — Consistent S08 Thermal-Onset & S09 Copernicus GLO-90 DEM Parallax Audit
Computes identical S08 and S09 diagnostic flags across ALL five annual releases (2021-2025),
resolving the legacy 2022 S10 possible_parallax_risk=0 discrepancy cleanly.
Uses GEE Copernicus DEM (COPERNICUS/DEM/GLO30 aggregated at 90 m / 2 km neighborhood) for fast,
100% consistent elevation, local relief (2 km window), geostationary view zenith angle (140.7E),
and terrain_parallax_proxy_km = (local_relief_m / 1000) * tan(VZA).
"""
from __future__ import annotations

import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ee
import numpy as np
import pandas as pd

V3_ROOT = Path(os.environ.get("MCFIRE_V3_ROOT", ".")).resolve()
V2_2023_REL = Path(os.environ.get("MCFIRE_V3_ROOT", ".")).resolve() / "release/MCFire_Dataset_v3_2023_RELEASE"

RELS = {
    2021: V3_ROOT / "release/MCFire_Dataset_v3_2021_RELEASE",
    2022: V3_ROOT / "release/MCFire_Dataset_v3_2022_RELEASE",
    2023: V2_2023_REL,
    2024: V3_ROOT / "release/MCFire_Dataset_v3_2024_RELEASE",
    2025: V3_ROOT / "release/MCFire_Dataset_v3_2025_RELEASE",
}

SAT_LON = 140.7
R_EARTH_KM = 6371.0
H_GEO_KM = 35786.0


def view_zenith_deg(lon: float, lat: float) -> float:
    dlon = math.radians(lon - SAT_LON)
    rlat = math.radians(lat)
    cos_gamma = math.cos(rlat) * math.cos(dlon)
    cos_gamma = max(-1.0, min(1.0, cos_gamma))
    gamma = math.acos(cos_gamma)
    ratio = R_EARTH_KM / (R_EARTH_KM + H_GEO_KM)
    num = math.sin(gamma)
    den = math.sqrt(1.0 + ratio * ratio - 2.0 * ratio * cos_gamma)
    sin_nadir = max(-1.0, min(1.0, num / den))
    vza = gamma + math.asin(sin_nadir)
    return math.degrees(vza)


def compute_s08_s09_thermal_one(args: tuple[Path, str]) -> dict:
    npz_path, sid = args
    with np.load(npz_path, allow_pickle=False) as z:
        bt = np.asarray(z["bt_k"], dtype=np.float32)  # [19, 3, 81, 81]
        all_valid = np.asarray(z["all_band_valid_mask"], dtype=bool)
        slot_valid = np.asarray(z["slot_valid_mask"], dtype=bool)
        core = np.asarray(z["core_5km_mask"], dtype=bool)
        bg = np.asarray(z["background_10_30km_mask"], dtype=bool)
        dist = np.asarray(z["distance_km"], dtype=np.float32)

    def eval_radius(r_km: float) -> tuple[bool, bool]:
        cand = np.zeros(19, dtype=bool)
        for t in range(19):
            if not slot_valid[t]:
                continue
            cm = (dist[t] <= r_km) & all_valid[t]
            bm = bg[t] & all_valid[t]
            if cm.sum() < 3 or bm.sum() < 10:
                continue
            b07_c, b14_c, b15_c = bt[t, 0][cm], bt[t, 1][cm], bt[t, 2][cm]
            b07_b, b14_b, b15_b = bt[t, 0][bm], bt[t, 1][bm], bt[t, 2][bm]

            def comp(vc, vb, d_thr, z_thr):
                med_b = float(np.median(vb))
                mad_b = float(np.median(np.abs(vb - med_b)))
                sig = max(1.0, 1.4826 * mad_b)
                delta = float(np.percentile(vc, 95)) - med_b
                rz = delta / sig
                return (delta >= d_thr) and (rz >= z_thr)

            c_b07 = comp(b07_c, b07_b, 4.0, 3.0)
            c_b14 = comp(b07_c - b14_c, b07_b - b14_b, 2.0, 2.5)
            c_b15 = comp(b07_c - b15_c, b07_b - b15_b, 2.0, 2.5)
            if c_b07 and (int(c_b07) + int(c_b14) + int(c_b15) >= 2):
                cand[t] = True

        pers = False
        for t in range(19):
            if cand[t]:
                end = min(19, t + 3)
                if int(cand[t:end].sum()) >= 2:
                    pers = True
                    break
        return bool(cand.any()), pers

    c5, p5 = eval_radius(5.0)
    c75, p75 = eval_radius(7.5)
    c10, p10 = eval_radius(10.0)

    # Near-t0 peak distance check (offsets -20, -10, 0 -> indices 16, 17, 18)
    best_score = -1e9
    best_dist = float("nan")
    for t in [16, 17, 18]:
        if not slot_valid[t]:
            continue
        rm = (dist[t] <= 10.0) & all_valid[t]
        bm = bg[t] & all_valid[t]
        if rm.sum() < 3 or bm.sum() < 10:
            continue
        b07_b = bt[t, 0][bm]
        btd_b = (bt[t, 0] - bt[t, 1])[bm]
        sig07 = max(1.0, 1.4826 * float(np.median(np.abs(b07_b - np.median(b07_b)))))
        sigtd = max(1.0, 1.4826 * float(np.median(np.abs(btd_b - np.median(btd_b)))))
        z07 = (bt[t, 0][rm] - float(np.median(b07_b))) / sig07
        ztd = ((bt[t, 0] - bt[t, 1])[rm] - float(np.median(btd_b))) / sigtd
        sc = 0.5 * (z07 / 3.0 + ztd / 2.5)
        mi = int(np.argmax(sc))
        if float(sc[mi]) > best_score:
            best_score = float(sc[mi])
            best_dist = float(dist[t][rm][mi])

    spatial_mismatch = ((not c5) and (c75 or c10)) or ((not p5) and (p75 or p10)) or (
        np.isfinite(best_dist) and best_dist > 5.0 and best_score >= 1.0
    )
    return {
        "sample_id": sid,
        "candidate_onset_detected": c5,
        "persistent_onset_detected": p5,
        "possible_spatial_mismatch": bool(spatial_mismatch),
    }


def query_dem_gee(df: pd.DataFrame) -> pd.DataFrame:
    ee.Initialize(project=os.environ.get("GEE_PROJECT") or None)
    dem = ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM").mosaic()
    # Aggregate at ~90 m scale with 2 km local relief window (matching S09 Copernicus GLO-90 spec)
    kernel = ee.Kernel.square(radius=2000, units="meters")
    dem_min = dem.reduceNeighborhood(reducer=ee.Reducer.min(), kernel=kernel).rename("elev_min")
    dem_max = dem.reduceNeighborhood(reducer=ee.Reducer.max(), kernel=kernel).rename("elev_max")
    relief = dem_max.subtract(dem_min).rename("local_relief_m")
    stack = dem.rename("elevation_m").addBands(relief)

    out_parts = []
    batch_size = 500
    for start in range(0, len(df), batch_size):
        sub = df.iloc[start:start + batch_size]
        feats = [
            ee.Feature(ee.Geometry.Point([float(r.sample_lon), float(r.sample_lat)]), {"sample_id": str(r.sample_id)})
            for r in sub.itertuples(index=False)
        ]
        sampled = stack.sampleRegions(collection=ee.FeatureCollection(feats), properties=["sample_id"], scale=90, geometries=False, tileScale=4)
        res = ee.data.computeFeatures({"expression": sampled, "fileFormat": "PANDAS_DATAFRAME", "pageSize": 1000})
        if not isinstance(res, pd.DataFrame):
            res = pd.DataFrame(res)
        for col in ["geo", ".geo", "system:index"]:
            if col in res.columns:
                res = res.drop(columns=[col])
        out_parts.append(res)
    return pd.concat(out_parts, ignore_index=True).drop_duplicates("sample_id")


def run_all():
    out_dir = V3_ROOT / "s08_s09_unified"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    for yr in [2021, 2022, 2023, 2024, 2025]:
        rel = RELS[yr]
        lbl = pd.read_csv(rel / f"labels/D2_S05_FINAL_BINARY_MASTER_{yr}.csv", low_memory=False)
        idx = pd.read_csv(rel / f"tensors/D2_S07_MASK_FIRST_SAMPLE_INDEX_{yr}.csv", low_memory=False)
        m = idx.merge(lbl[["sample_id", "sample_lon", "sample_lat", "source_pool", "binary_label"]], on="sample_id", suffixes=("", "_lbl"))
        print(f"[S08/S09 | {yr}] Computing thermal diagnostics for n={len(m)}...", flush=True)
        jobs = [(rel / str(r.tensor_relpath), str(r.sample_id)) for r in m.itertuples(index=False)]
        with ThreadPoolExecutor(max_workers=8) as ex:
            t_rows = list(ex.map(compute_s08_s09_thermal_one, jobs))
        t_df = pd.DataFrame(t_rows)

        print(f"[S08/S09 | {yr}] Querying Copernicus DEM local relief on GEE...", flush=True)
        dem_df = query_dem_gee(m[["sample_id", "sample_lon", "sample_lat"]])
        full = m[["sample_id", "binary_label", "source_pool", "sample_lon", "sample_lat"]].merge(t_df, on="sample_id").merge(dem_df, on="sample_id", how="left")
        full["view_zenith_angle_deg"] = [view_zenith_deg(lo, la) for lo, la in zip(full["sample_lon"], full["sample_lat"])]
        full["terrain_parallax_proxy_km"] = (full["local_relief_m"].astype(float) / 1000.0) * np.tan(np.radians(full["view_zenith_angle_deg"]))
        full["possible_parallax_risk"] = full["terrain_parallax_proxy_km"].ge(0.5).fillna(False)
        full.to_csv(out_dir / f"S08_S09_UNIFIED_{yr}.csv", index=False, encoding="utf-8-sig")

        # Update v3 split master with these unified flags (for v3 years 2021, 2022, 2024, 2025)
        spl_p = rel / f"splits/D2_S10_GROUP_AWARE_SPLIT_MASTER_{yr}.csv"
        if yr != 2023 and spl_p.exists():
            spl = pd.read_csv(spl_p, low_memory=False)
            for col in ["candidate_onset_detected", "persistent_onset_detected", "possible_spatial_mismatch", "possible_parallax_risk", "elevation_m", "local_relief_m", "terrain_parallax_proxy_km"]:
                if col in spl.columns:
                    spl = spl.drop(columns=[col])
            spl = spl.merge(full[["sample_id", "candidate_onset_detected", "persistent_onset_detected", "possible_spatial_mismatch", "possible_parallax_risk", "elevation_m", "local_relief_m", "terrain_parallax_proxy_km"]], on="sample_id", how="left")
            spl.to_csv(spl_p, index=False, encoding="utf-8-sig")

        summary_rows.append({
            "year": yr, "n": len(full),
            "cand_onset_fire_pct": round(full.loc[full["binary_label"] == 1, "candidate_onset_detected"].mean() * 100, 2),
            "pers_onset_fire_pct": round(full.loc[full["binary_label"] == 1, "persistent_onset_detected"].mean() * 100, 2),
            "spatial_mismatch_pct": round(full["possible_spatial_mismatch"].mean() * 100, 2),
            "parallax_risk_pct": round(full["possible_parallax_risk"].mean() * 100, 2),
            "elev_med_m": round(float(full["elevation_m"].median()), 1),
            "relief_med_m": round(float(full["local_relief_m"].median()), 1),
        })
        print("  ", summary_rows[-1], flush=True)

    pd.DataFrame(summary_rows).to_csv(out_dir / "S08_S09_UNIFIED_SUMMARY.csv", index=False)
    print("Saved unified S08/S09 summary!", flush=True)


if __name__ == "__main__":
    run_all()
