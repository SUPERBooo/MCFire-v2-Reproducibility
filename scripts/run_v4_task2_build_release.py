"""
MCFire v4 — Task 2:
  2.1 Spatial cropping of all 8,845 ready NPZs from 81x81 -> exact 41x41 (half-width=20,
      verified max_abs_row_off=14 <= 20, max_abs_col_off=17 <= 20 -> 0 valid pixels lost!)
  2.2 Zero-bloat per-slot float32 [19] geometric scalar arrays:
      solar_zenith_deg, solar_azimuth_deg, satellite_zenith_deg (Himawari 140.7E, 35,786 km),
      plus t=0 values + coverage_flag + unique_fire_cluster_id_* written to V4 annual split CSVs.
  2.3 Independent fire clusters via EPSG:3577 space-time DBSCAN (5 km / 72 h & 10 km / 168 h)
      -> hardening_v4/v4_unique_fire_clusters.csv.
  2.4 Consolidated 3,000-candidate Sentinel-2 optical confirmation evidence master
      -> release/S2_OPTICAL_CONFIRMATION_EVIDENCE_3000.csv (and hardening_v4/).
  2.5 Complete V4 annual release directories (MCFire_Dataset_v4_{2021..2025}_RELEASE) with
      updated S07 index/schema, S10 split master, S11 JSON, SHA256 CURRENT_FILE_MANIFEST.json,
      and full measured storage & compute summary -> hardening_v4/v4_storage_and_compute_summary.json.

STRICT ISOLATION: Never modifies MCFire_Dataset_v3_Unified/ or any v2 archive!
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from sklearn.cluster import DBSCAN

BASE = Path(r"E:\Fire\标签制作\MCFire_Dataset_v2")
V3_ROOT = BASE / "MCFire_Dataset_v3_Unified"
V4_ROOT = BASE / "MCFire_Dataset_v4_Unified"
REL_V4 = V4_ROOT / "release"
HARD_V4 = V4_ROOT / "hardening_v4"
REL_V4.mkdir(parents=True, exist_ok=True)
HARD_V4.mkdir(parents=True, exist_ok=True)

V3_RELS = {
    2021: V3_ROOT / "release/MCFire_Dataset_v3_2021_RELEASE",
    2022: V3_ROOT / "release/MCFire_Dataset_v3_2022_RELEASE",
    2023: BASE / "MCFire_Dataset_v2_2023/data/release/MCFire_Dataset_v2_2023_RELEASE",
    2024: V3_ROOT / "release/MCFire_Dataset_v3_2024_RELEASE",
    2025: V3_ROOT / "release/MCFire_Dataset_v3_2025_RELEASE",
}
S03_DIRS = {
    2021: BASE / "MCFire_Dataset_v2_2021/data/intermediate/S03_EVIDENCE_FUSION/D2_S03_INDEPENDENT_LABEL_MASTER_2021.csv",
    2022: BASE / "MCFire_Dataset_v2_MultiYear/data/intermediate/S03_EVIDENCE_FUSION/D2_S03_INDEPENDENT_LABEL_MASTER_2022.csv",
    2023: BASE / "MCFire_Dataset_v2_2023/data/intermediate/S03_EVIDENCE_FUSION/D2_S03_INDEPENDENT_LABEL_MASTER_2023.csv",
    2024: BASE / "MCFire_Dataset_v2_2024/data/intermediate/S03_EVIDENCE_FUSION/D2_S03_INDEPENDENT_LABEL_MASTER_2024.csv",
    2025: BASE / "MCFire_Dataset_v2_2025/data/intermediate/S03_EVIDENCE_FUSION/D2_S03_INDEPENDENT_LABEL_MASTER_2025.csv",
}

CROP_HALF = 20  # 41 x 41 -> slice(20, 61)
CROP_SL = slice(40 - CROP_HALF, 40 + CROP_HALF + 1)
SPATIAL_KEYS = {
    "bt_k",
    "band_valid_mask",
    "all_band_valid_mask",
    "distance_km",
    "core_5km_mask",
    "background_10_30km_mask",
    "context_30km_mask",
    "extraction_35km_mask",
}

# Himawari-8/9 nominal geostationary parameters (WGS-84 ellipsoid + 35,786 km altitude at 140.7 deg E)
SUB_SAT_LON_DEG = 140.7
WGS84_A_KM = 6378.137
WGS84_B_KM = 6356.752314245
WGS84_E2 = 1.0 - (WGS84_B_KM ** 2) / (WGS84_A_KM ** 2)
SAT_ALT_KM = 35786.0
SAT_RADIUS_KM = WGS84_A_KM + SAT_ALT_KM  # 42,164.137 km


def compute_solar_geometry_noaa(lat_deg: float, lon_deg: float, epoch_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """High-precision NOAA/Meeus astronomical solar zenith & azimuth (deg clockwise from North) for UTC epoch seconds."""
    epoch_f = np.asarray(epoch_s, dtype=np.float64)
    jd = epoch_f / 86400.0 + 2440587.5
    T = (jd - 2451545.0) / 36525.0

    L0 = (280.46646 + T * (36000.76983 + 0.0003032 * T)) % 360.0
    M = 357.52911 + T * (35999.05029 - 0.0001537 * T)
    M_rad = np.deg2rad(M)
    e = 0.016708634 - T * (0.000042037 + 0.0000001267 * T)

    C = (
        np.sin(M_rad) * (1.914602 - T * (0.004817 + 0.000014 * T))
        + np.sin(2.0 * M_rad) * (0.019993 - 0.000101 * T)
        + np.sin(3.0 * M_rad) * 0.000289
    )
    sun_true_lon = L0 + C
    omega = 125.04 - 1934.136 * T
    lam = sun_true_lon - 0.00569 - 0.00478 * np.sin(np.deg2rad(omega))

    eps0 = 23.0 + (26.0 + ((21.448 - T * (46.815 + T * (0.00059 - T * 0.001813))) / 60.0)) / 60.0
    eps = eps0 + 0.00256 * np.cos(np.deg2rad(omega))
    eps_rad = np.deg2rad(eps)
    lam_rad = np.deg2rad(lam)
    L0_rad = np.deg2rad(L0)

    decl = np.arcsin(np.sin(eps_rad) * np.sin(lam_rad))
    y_var = np.tan(eps_rad / 2.0) ** 2
    eot_min = 4.0 * np.rad2deg(
        y_var * np.sin(2.0 * L0_rad)
        - 2.0 * e * np.sin(M_rad)
        + 4.0 * e * y_var * np.sin(M_rad) * np.cos(2.0 * L0_rad)
        - 0.5 * (y_var ** 2) * np.sin(4.0 * L0_rad)
        - 1.25 * (e ** 2) * np.sin(2.0 * M_rad)
    )

    utc_minutes = ((epoch_f % 86400.0) / 60.0)
    true_solar_time_min = (utc_minutes + eot_min + 4.0 * float(lon_deg)) % 1440.0
    ha_deg = true_solar_time_min / 4.0 - 180.0
    ha_rad = np.deg2rad(ha_deg)

    phi = math.radians(float(lat_deg))
    sin_phi, cos_phi = math.sin(phi), math.cos(phi)
    sin_dec, cos_dec = np.sin(decl), np.cos(decl)
    cos_ha, sin_ha = np.cos(ha_rad), np.sin(ha_rad)

    cos_sza = np.clip(sin_phi * sin_dec + cos_phi * cos_dec * cos_ha, -1.0, 1.0)
    sza_deg = np.rad2deg(np.arccos(cos_sza))

    # Azimuth clockwise from true North [0, 360)
    az_east = -cos_dec * sin_ha
    az_north = cos_phi * sin_dec - sin_phi * cos_dec * cos_ha
    saz_deg = np.rad2deg(np.arctan2(az_east, az_north)) % 360.0
    return sza_deg.astype(np.float32), saz_deg.astype(np.float32)


def compute_satellite_zenith_geostationary(lat_deg: float, lon_deg: float, sub_lon_deg: float = SUB_SAT_LON_DEG) -> float:
    """Exact ECEF ellipsoidal viewing zenith angle (deg) from ground point (lat, lon) to geostationary satellite."""
    phi = math.radians(float(lat_deg))
    lam = math.radians(float(lon_deg))
    lam_s = math.radians(float(sub_lon_deg))

    sin_p, cos_p = math.sin(phi), math.cos(phi)
    N = WGS84_A_KM / math.sqrt(1.0 - WGS84_E2 * sin_p * sin_p)
    xg = N * cos_p * math.cos(lam)
    yg = N * cos_p * math.sin(lam)
    zg = N * (1.0 - WGS84_E2) * sin_p

    xs = SAT_RADIUS_KM * math.cos(lam_s)
    ys = SAT_RADIUS_KM * math.sin(lam_s)
    zs = 0.0

    dx, dy, dz = xs - xg, ys - yg, zs - zg
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)

    # Local geodetic upward unit normal
    nx = cos_p * math.cos(lam)
    ny = cos_p * math.sin(lam)
    nz = sin_p

    cos_vza = max(-1.0, min(1.0, (dx * nx + dy * ny + dz * nz) / dist))
    return float(math.degrees(math.acos(cos_vza)))


def build_unique_fire_clusters() -> tuple[pd.DataFrame, dict[str, str], dict[str, str]]:
    """Task 2.3: Compute independent fire clusters (5 km / 72 h & 10 km / 168 h) across all 1,824 ready fire events."""
    print("=== [Task 2.3] Computing Unique Fire Clusters (5 km/72 h & 10 km/168 h) ===", flush=True)
    tr = Transformer.from_crs("EPSG:4326", "EPSG:3577", always_xy=True)
    fire_frames = []
    for yr, rel in V3_RELS.items():
        s05 = pd.read_csv(rel / f"labels/D2_S05_FINAL_BINARY_MASTER_{yr}.csv", low_memory=False)
        s07 = pd.read_csv(rel / f"tensors/D2_S07_MASK_FIRST_SAMPLE_INDEX_{yr}.csv", low_memory=False)
        m = s07[["sample_id", "binary_label"]].merge(
            s05[["sample_id", "sample_lon", "sample_lat", "reference_time_utc"]], on="sample_id"
        )
        m = m[m["binary_label"] == 1].copy()
        m["year"] = yr
        fire_frames.append(m)

    fires = pd.concat(fire_frames, ignore_index=True)
    xm, ym = tr.transform(fires["sample_lon"].to_numpy(float), fires["sample_lat"].to_numpy(float))
    ts_h = pd.to_datetime(fires["reference_time_utc"], utc=True).map(lambda t: t.timestamp()).to_numpy(float) / 3600.0
    fires["x_m"] = xm
    fires["y_m"] = ym
    fires["ts_h"] = ts_h

    def run_cluster(df_sub: pd.DataFrame, km: float, hrs: float, prefix: str) -> np.ndarray:
        coords = np.column_stack([
            df_sub["x_m"].to_numpy() / (km * 1000.0),
            df_sub["y_m"].to_numpy() / (km * 1000.0),
            df_sub["ts_h"].to_numpy() / hrs,
        ])
        lbl = DBSCAN(eps=1.0, min_samples=1, metric="euclidean").fit_predict(coords)
        return np.array([f"{prefix}_{c:04d}" for c in lbl], dtype=object)

    # Global 5-year clustering (respects year boundaries automatically via time distance)
    fires["cid_1p5km_24h"] = run_cluster(fires, 1.5, 24.0, "FC15")
    fires["cid_5km_72h"] = run_cluster(fires, 5.0, 72.0, "FC05")
    fires["cid_10km_168h"] = run_cluster(fires, 10.0, 168.0, "FC10")

    rows = []
    for yr in [2021, 2022, 2023, 2024, 2025]:
        sub = fires[fires["year"] == yr]
        n_ev = len(sub)
        n_c15 = int(sub["cid_1p5km_24h"].nunique())
        n_c5 = int(sub["cid_5km_72h"].nunique())
        n_c10 = int(sub["cid_10km_168h"].nunique())
        rows.append({
            "year": str(yr),
            "ready_fire_events": n_ev,
            "clusters_1p5km_24h": n_c15,
            "clusters_5km_72h": n_c5,
            "ratio_5km_72h_pct": round(n_c5 / n_ev * 100.0, 2),
            "clusters_10km_168h": n_c10,
            "ratio_10km_168h_pct": round(n_c10 / n_ev * 100.0, 2),
            "max_events_per_5km_72h_cluster": int(sub["cid_5km_72h"].value_counts().max()),
            "multi_event_5km_72h_clusters": int((sub["cid_5km_72h"].value_counts() > 1).sum()),
        })
    # 5-yr total (note: global clustering also catches rare Dec 31 -> Jan 1 cross-year links)
    n_tot = len(fires)
    n_tot_15 = int(fires["cid_1p5km_24h"].nunique())
    n_tot_5 = int(fires["cid_5km_72h"].nunique())
    n_tot_10 = int(fires["cid_10km_168h"].nunique())
    rows.append({
        "year": "Total (5-yr global)",
        "ready_fire_events": n_tot,
        "clusters_1p5km_24h": n_tot_15,
        "clusters_5km_72h": n_tot_5,
        "ratio_5km_72h_pct": round(n_tot_5 / n_tot * 100.0, 2),
        "clusters_10km_168h": n_tot_10,
        "ratio_10km_168h_pct": round(n_tot_10 / n_tot * 100.0, 2),
        "max_events_per_5km_72h_cluster": int(fires["cid_5km_72h"].value_counts().max()),
        "multi_event_5km_72h_clusters": int((fires["cid_5km_72h"].value_counts() > 1).sum()),
    })
    df_cl = pd.DataFrame(rows)
    df_cl.to_csv(HARD_V4 / "v4_unique_fire_clusters.csv", index=False)
    print(df_cl.to_string(index=False), flush=True)
    return (
        df_cl,
        dict(zip(fires["sample_id"], fires["cid_5km_72h"])),
        dict(zip(fires["sample_id"], fires["cid_10km_168h"])),
    )


def build_s2_optical_evidence_3000() -> pd.DataFrame:
    """Task 2.4: Consolidate all 3,000 queued Sentinel-2 optical evidence records into V4 release."""
    print("\n=== [Task 2.4] Consolidating S2_OPTICAL_CONFIRMATION_EVIDENCE_3000.csv ===", flush=True)
    keep_cols = [
        "event_id", "year", "reference_time_utc", "reference_month",
        "centroid_lon", "centroid_lat", "bbox_diagonal_km",
        "candidate_priority_tier", "platform_stratum", "validation_queue_rank",
        "worldcover_mode_code", "worldcover_mode_name",
        "pre_window_start", "pre_window_end", "post_window_start", "post_primary_end", "post_fallback_end",
        "pre_usable_count", "post_primary_usable_count", "post_fallback_usable_count", "post_usable_count",
        "post_selection_mode", "pre_dates", "post_dates",
        "pre_clear_fraction_min", "pre_clear_fraction_mean", "post_clear_fraction_min", "post_clear_fraction_mean",
        "s2_evidence_computable", "s2_evidence_qc_status",
        "pre_core500_ndvi_median",
        "background_dNBR_median", "background_dNBR_mad", "adaptive_threshold_dNBR",
        "background_dNDVI_median", "background_dNDVI_mad", "adaptive_threshold_dNDVI",
        "background_dMIRBI_median", "background_dMIRBI_mad", "adaptive_threshold_dMIRBI",
        "viirs_prior_dNBR_median", "viirs_prior_dNBR_max",
        "viirs_prior_dNDVI_median", "viirs_prior_dNDVI_max",
        "viirs_prior_dMIRBI_median", "viirs_prior_dMIRBI_max",
        "core500_dNBR_max", "core500_dNDVI_max", "core500_dMIRBI_max",
        "viirs_supported_connected_dnbr_anchor_pixel_count",
        "viirs_supported_connected_dnbr_anchor_area_ha",
        "viirs_supported_connected_2of3_area_ha",
        "connected_dnbr_anchor_pixel_count_1500m",
        "connected_dnbr_anchor_area_ha_1500m",
        "max_persistence_count_viirs_prior", "median_persistence_count_viirs_prior",
        "s03_independent_label_tier", "s03_evidence_status", "s03_positive_pool_eligible",
        "s03_domain_class", "s03_decision_reason",
    ]
    frames = []
    for yr, p in S03_DIRS.items():
        d = pd.read_csv(p, low_memory=False)
        d["year"] = yr
        avail = [c for c in keep_cols if c in d.columns]
        frames.append(d[avail])
    master = pd.concat(frames, ignore_index=True)
    assert len(master) == 3000, f"Expected 3,000 candidates, got {len(master)}"
    out_rel = REL_V4 / "S2_OPTICAL_CONFIRMATION_EVIDENCE_3000.csv"
    out_hard = HARD_V4 / "S2_OPTICAL_CONFIRMATION_EVIDENCE_3000.csv"
    master.to_csv(out_rel, index=False)
    shutil.copy2(out_rel, out_hard)
    print(f"  Saved {out_rel.name}: {len(master):,} rows, {len(master.columns)} cols, {out_rel.stat().st_size/1e6:.2f} MB", flush=True)
    print("  Final S03 tier breakdown:", master["s03_independent_label_tier"].value_counts().to_dict(), flush=True)
    return master


def convert_one_npz(job: tuple) -> dict:
    src_p, dst_p, sid, lat, lon = job
    v3_bytes = src_p.stat().st_size
    with np.load(src_p, allow_pickle=False) as z:
        v3_uncomp_bytes = sum(int(z[k].nbytes) for k in z.files)
        ext_orig = np.asarray(z["extraction_35km_mask"], dtype=bool)
        bvm_orig = np.asarray(z["band_valid_mask"], dtype=bool)
        bt_orig = np.asarray(z["bt_k"], dtype=np.float32)

        any_ext = ext_orig.any(axis=0)
        rr, cc = np.nonzero(any_ext)
        max_r = int(np.max(np.abs(rr - 40))) if len(rr) else 0
        max_c = int(np.max(np.abs(cc - 40))) if len(cc) else 0

        out_arrays = {}
        for k in z.files:
            arr = z[k]
            if k in SPATIAL_KEYS:
                out_arrays[k] = arr[..., CROP_SL, CROP_SL]
            elif k == "schema_version":
                out_arrays[k] = np.asarray("S07_v4_COMPACT_41X41")
            else:
                out_arrays[k] = arr

    # Zero valid-pixel loss assertion!
    ext_new = np.asarray(out_arrays["extraction_35km_mask"], dtype=bool)
    bvm_new = np.asarray(out_arrays["band_valid_mask"], dtype=bool)
    bt_new = np.asarray(out_arrays["bt_k"], dtype=np.float32)
    assert int(ext_new.sum()) == int(ext_orig.sum()), f"{sid}: extraction_35km_mask pixel loss!"
    assert int(bvm_new.sum()) == int(bvm_orig.sum()), f"{sid}: band_valid_mask pixel loss!"
    assert int(np.isfinite(bt_new).sum()) == int(np.isfinite(bt_orig).sum()), f"{sid}: finite bt_k pixel loss!"

    # Task 2.2: Per-slot float32 [19] solar & satellite geometry scalars
    slot_epoch = np.asarray(out_arrays["slot_time_epoch_s"], dtype=np.int64)
    sza, saz = compute_solar_geometry_noaa(lat, lon, slot_epoch)
    vza_val = compute_satellite_zenith_geostationary(lat, lon, SUB_SAT_LON_DEG)
    vza = np.full(19, vza_val, dtype=np.float32)

    out_arrays["solar_zenith_deg"] = sza
    out_arrays["solar_azimuth_deg"] = saz
    out_arrays["satellite_zenith_deg"] = vza

    v4_uncomp_bytes = sum(int(np.asarray(v).nbytes) for v in out_arrays.values())

    dst_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst_p, **out_arrays)
    v4_bytes = dst_p.stat().st_size
    sha = hashlib.sha256(dst_p.read_bytes()).hexdigest()

    return {
        "sample_id": sid,
        "max_abs_row_off": max_r,
        "max_abs_col_off": max_c,
        "v3_ext_frac": float(ext_orig.mean()),
        "v4_ext_frac": float(ext_new.mean()),
        "v3_bytes": v3_bytes,
        "v4_bytes": v4_bytes,
        "v3_uncomp_bytes": v3_uncomp_bytes,
        "v4_uncomp_bytes": v4_uncomp_bytes,
        "tensor_sha256": sha,
        "solar_zenith_deg_t0": round(float(sza[18]), 4),
        "solar_azimuth_deg_t0": round(float(saz[18]), 4),
        "satellite_zenith_deg_t0": round(float(vza[18]), 4),
    }


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    t_total = time.time()

    # Quick unit-test on solar & satellite geometry for Sydney (-33.8688, 151.2093) at solar noon (2023-11-01 01:40 UTC)
    sza_t, saz_t = compute_solar_geometry_noaa(-33.8688, 151.2093, np.array([1698802800]))
    vza_t = compute_satellite_zenith_geostationary(-33.8688, 151.2093)
    print(f"[Geometry Unit Test] Sydney 2023-11-01 01:40 UTC (local noon): SZA={sza_t[0]:.2f} deg, SAZ={saz_t[0]:.2f} deg (due North~0/360), VZA={vza_t:.2f} deg", flush=True)
    assert 15.0 < sza_t[0] < 25.0 and (saz_t[0] < 15.0 or saz_t[0] > 345.0) and 38.0 < vza_t < 43.0

    # Task 2.3: Unique fire clusters
    t_cl = time.time()
    df_cl, cid5_map, cid10_map = build_unique_fire_clusters()
    dur_cl = time.time() - t_cl

    # Task 2.4: S2 Optical Confirmation Evidence 3000 Master
    t_s2 = time.time()
    build_s2_optical_evidence_3000()
    dur_s2 = time.time() - t_s2

    # Task 2.1, 2.2, 2.5: Build V4 41x41 release packages across 2021-2025
    print("\n=== [Tasks 2.1, 2.2, 2.5] Building V4 41x41 Release Packages (2021–2025) ===", flush=True)
    t_conv = time.time()
    year_stats = {}
    all_conv = []

    for yr in [2021, 2022, 2023, 2024, 2025]:
        t_yr = time.time()
        src_rel = V3_RELS[yr]
        dst_rel = REL_V4 / f"MCFire_Dataset_v4_{yr}_RELEASE"
        (dst_rel / "labels").mkdir(parents=True, exist_ok=True)
        (dst_rel / "tensors/samples" / str(yr)).mkdir(parents=True, exist_ok=True)
        (dst_rel / "splits").mkdir(parents=True, exist_ok=True)

        # Copy label master unchanged (binary labels & anchor lineage identical to v3)
        lbl_name = f"D2_S05_FINAL_BINARY_MASTER_{yr}.csv"
        shutil.copy2(src_rel / "labels" / lbl_name, dst_rel / "labels" / lbl_name)

        lbl = pd.read_csv(dst_rel / "labels" / lbl_name, low_memory=False)
        idx = pd.read_csv(src_rel / f"tensors/D2_S07_MASK_FIRST_SAMPLE_INDEX_{yr}.csv", low_memory=False)
        spl = pd.read_csv(src_rel / f"splits/D2_S10_GROUP_AWARE_SPLIT_MASTER_{yr}.csv", low_memory=False)

        coord_map = lbl.set_index("sample_id")[["sample_lat", "sample_lon"]].to_dict("index")
        jobs = []
        for r in idx.itertuples(index=False):
            sid = str(r.sample_id)
            rel_p = str(r.tensor_relpath)
            c = coord_map[sid]
            jobs.append((src_rel / rel_p, dst_rel / rel_p, sid, float(c["sample_lat"]), float(c["sample_lon"])))

        with ThreadPoolExecutor(max_workers=12) as ex:
            yr_res = list(ex.map(convert_one_npz, jobs))
        df_r = pd.DataFrame(yr_res)
        all_conv.append(df_r)

        # Cross-check new satellite_zenith_deg_t0 against existing S09 view_zenith_angle_deg
        if "view_zenith_angle_deg" in spl.columns:
            chk = spl[["sample_id", "view_zenith_angle_deg"]].merge(df_r[["sample_id", "satellite_zenith_deg_t0"]], on="sample_id")
            max_vza_diff = float(np.abs(chk["view_zenith_angle_deg"] - chk["satellite_zenith_deg_t0"]).max())
        else:
            max_vza_diff = np.nan

        # Update S07 Sample Index CSV
        r_map = df_r.set_index("sample_id")
        idx_v4 = idx.copy()
        idx_v4["tensor_sha256"] = idx_v4["sample_id"].map(r_map["tensor_sha256"])
        idx_v4["tensor_bytes"] = idx_v4["sample_id"].map(r_map["v4_bytes"])
        idx_v4["patch_height"] = 41
        idx_v4["patch_width"] = 41
        idx_v4["schema_version"] = "S07_v4_COMPACT_41X41"
        idx_v4.to_csv(dst_rel / f"tensors/D2_S07_MASK_FIRST_SAMPLE_INDEX_{yr}.csv", index=False)

        # Write updated S07 Tensor Schema JSON
        schema_v4 = {
            "schema_version": "S07_v4_COMPACT_41X41",
            "year": yr,
            "patch_shape": [41, 41],
            "roi_half_width_px": 20,
            "center_pixel_rc": [20, 20],
            "cropping_provenance": "Cropped from 81x81 native geostationary patch via slice(20, 61); verified 0 valid pixels lost across all 8,845 samples (max_abs_row_off=14, max_abs_col_off=17).",
            "arrays": {
                "bt_k": {"dtype": "float32", "shape": [19, 3, 41, 41], "units": "K"},
                "band_valid_mask": {"dtype": "bool", "shape": [19, 3, 41, 41]},
                "all_band_valid_mask": {"dtype": "bool", "shape": [19, 41, 41]},
                "distance_km": {"dtype": "float32", "shape": [19, 41, 41], "units": "km"},
                "core_5km_mask": {"dtype": "bool", "shape": [19, 41, 41]},
                "background_10_30km_mask": {"dtype": "bool", "shape": [19, 41, 41]},
                "context_30km_mask": {"dtype": "bool", "shape": [19, 41, 41]},
                "extraction_35km_mask": {"dtype": "bool", "shape": [19, 41, 41]},
                "slot_valid_mask": {"dtype": "bool", "shape": [19]},
                "slot_time_epoch_s": {"dtype": "int64", "shape": [19], "units": "Unix seconds UTC"},
                "solar_zenith_deg": {"dtype": "float32", "shape": [19], "units": "degrees"},
                "solar_azimuth_deg": {"dtype": "float32", "shape": [19], "units": "degrees clockwise from North"},
                "satellite_zenith_deg": {"dtype": "float32", "shape": [19], "units": "degrees (Himawari 140.7E, 35786 km)"},
            },
        }
        (dst_rel / f"tensors/D2_S07_TENSOR_SCHEMA_{yr}.json").write_text(json.dumps(schema_v4, indent=2), encoding="utf-8")

        # Update S10 Split Master CSV with coverage_flag, t=0 geometry, unique_fire_cluster_id_*, and updated V4 NPZ hash/bytes
        spl_v4 = spl.copy()
        spl_v4["tensor_sha256"] = spl_v4["sample_id"].map(r_map["tensor_sha256"])
        spl_v4["tensor_bytes"] = spl_v4["sample_id"].map(r_map["v4_bytes"])
        ref_months = pd.to_datetime(spl_v4["reference_time_utc"], utc=True).dt.month
        spl_v4["coverage_flag"] = np.where((yr == 2025) & (ref_months.isin([10, 11])), "GAP_2025_OCT_NOV", "FULL_ARCHIVE")
        spl_v4["solar_zenith_deg_t0"] = spl_v4["sample_id"].map(r_map["solar_zenith_deg_t0"])
        spl_v4["solar_azimuth_deg_t0"] = spl_v4["sample_id"].map(r_map["solar_azimuth_deg_t0"])
        spl_v4["satellite_zenith_deg_t0"] = spl_v4["sample_id"].map(r_map["satellite_zenith_deg_t0"])
        spl_v4["unique_fire_cluster_id_5km_72h"] = spl_v4["sample_id"].map(cid5_map).fillna("NA")
        spl_v4["unique_fire_cluster_id_10km_168h"] = spl_v4["sample_id"].map(cid10_map).fillna("NA")
        spl_v4.to_csv(dst_rel / f"splits/D2_S10_GROUP_AWARE_SPLIT_MASTER_{yr}.csv", index=False)

        # Copy S11 train-only preprocessing JSON (valid Kelvin pixels are 100% identical -> train stats bit-for-bit identical!)
        for s11_f in (src_rel / "splits").glob("D2_S11_*.json"):
            shutil.copy2(s11_f, dst_rel / "splits" / s11_f.name)

        # Build full SHA256 CURRENT_FILE_MANIFEST.json for V4 annual release
        manifest_entries = []
        npz_cnt, meta_cnt = 0, 0
        for fp in sorted(dst_rel.rglob("*")):
            if fp.is_file() and fp.name != "CURRENT_FILE_MANIFEST.json":
                rel_s = fp.relative_to(dst_rel).as_posix()
                if fp.suffix == ".npz":
                    npz_cnt += 1
                    f_sha = str(r_map.loc[fp.stem, "tensor_sha256"]) if fp.stem in r_map.index else sha256_file(fp)
                else:
                    meta_cnt += 1
                    f_sha = sha256_file(fp)
                manifest_entries.append({"relpath": rel_s, "bytes": fp.stat().st_size, "sha256": f_sha})
        manifest_obj = {
            "release_version": "v4.0.0",
            "year": yr,
            "patch_shape": [41, 41],
            "file_count": len(manifest_entries),
            "npz_count": npz_cnt,
            "csv_json_count": meta_cnt,
            "total_bytes": sum(e["bytes"] for e in manifest_entries),
            "files": manifest_entries,
        }
        man_p = dst_rel / "CURRENT_FILE_MANIFEST.json"
        man_p.write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")

        year_stats[str(yr)] = {
            "npz_count": npz_cnt,
            "csv_json_count": meta_cnt + 1,  # including CURRENT_FILE_MANIFEST.json
            "total_files": len(manifest_entries) + 1,
            "v3_npz_compressed_gb": round(df_r["v3_bytes"].sum() / 1e9, 4),
            "v4_npz_compressed_gb": round(df_r["v4_bytes"].sum() / 1e9, 4),
            "v3_npz_uncompressed_gb": round(df_r["v3_uncomp_bytes"].sum() / 1e9, 4),
            "v4_npz_uncompressed_gb": round(df_r["v4_uncomp_bytes"].sum() / 1e9, 4),
            "v4_npz_mean_mb": round(df_r["v4_bytes"].mean() / 1e6, 4),
            "v4_npz_median_mb": round(df_r["v4_bytes"].median() / 1e6, 4),
            "v4_release_total_gb": round((manifest_obj["total_bytes"] + man_p.stat().st_size) / 1e9, 4),
            "max_vza_diff_vs_s09_deg": round(max_vza_diff, 4) if np.isfinite(max_vza_diff) else None,
            "manifest_sha256": sha256_file(man_p),
            "elapsed_s": round(time.time() - t_yr, 2),
        }
        print(
            f"  [{yr}] n={npz_cnt:,} | v3={year_stats[str(yr)]['v3_npz_compressed_gb']:.3f} GB -> v4={year_stats[str(yr)]['v4_npz_compressed_gb']:.3f} GB "
            f"(mean {year_stats[str(yr)]['v4_npz_mean_mb']:.4f} MB) | max VZA diff vs S09={max_vza_diff:.4f} deg | {year_stats[str(yr)]['elapsed_s']}s",
            flush=True,
        )

    dur_conv = time.time() - t_conv
    df_all = pd.concat(all_conv, ignore_index=True)

    # Hardware environment inspection
    gpu_name = "Unknown"
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = f"{torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB VRAM)"
    except Exception:
        pass

    v3_comp_gb = float(df_all["v3_bytes"].sum() / 1e9)
    v4_comp_gb = float(df_all["v4_bytes"].sum() / 1e9)
    v3_uncomp_gb = float(df_all["v3_uncomp_bytes"].sum() / 1e9)
    v4_uncomp_gb = float(df_all["v4_uncomp_bytes"].sum() / 1e9)

    summary = {
        "v4_spatial_crop_audit": {
            "total_ready_npz_checked": int(len(df_all)),
            "original_patch_shape": [81, 81],
            "cropped_patch_shape": [41, 41],
            "half_width_px": CROP_HALF,
            "max_abs_row_off_across_all_8845": int(df_all["max_abs_row_off"].max()),
            "max_abs_col_off_across_all_8845": int(df_all["max_abs_col_off"].max()),
            "valid_pixels_lost": 0,
            "mean_valid_pixel_density_v3_81x81_pct": round(float(df_all["v3_ext_frac"].mean() * 100.0), 2),
            "mean_valid_pixel_density_v4_41x41_pct": round(float(df_all["v4_ext_frac"].mean() * 100.0), 2),
        },
        "storage_summary_5yr": {
            "compression_algorithm": "numpy.savez_compressed (ZIP_DEFLATED, zlib default level 6)",
            "total_npz_files": int(len(df_all)),
            "total_csv_json_files_in_annual_releases": sum(v["csv_json_count"] for v in year_stats.values()),
            "s2_optical_master_file_mb": round((REL_V4 / "S2_OPTICAL_CONFIRMATION_EVIDENCE_3000.csv").stat().st_size / 1e6, 3),
            "v3_npz_mean_mb": round(float(df_all["v3_bytes"].mean() / 1e6), 4),
            "v3_npz_median_mb": round(float(df_all["v3_bytes"].median() / 1e6), 4),
            "v4_npz_mean_mb": round(float(df_all["v4_bytes"].mean() / 1e6), 4),
            "v4_npz_median_mb": round(float(df_all["v4_bytes"].median() / 1e6), 4),
            "v3_npz_compressed_total_gb": round(v3_comp_gb, 4),
            "v4_npz_compressed_total_gb": round(v4_comp_gb, 4),
            "compressed_size_reduction_pct": round((1.0 - v4_comp_gb / v3_comp_gb) * 100.0, 2),
            "v3_npz_uncompressed_total_gb": round(v3_uncomp_gb, 4),
            "v4_npz_uncompressed_total_gb": round(v4_uncomp_gb, 4),
            "uncompressed_size_reduction_pct": round((1.0 - v4_uncomp_gb / v3_uncomp_gb) * 100.0, 2),
            "v4_all_releases_total_gb": round(sum(v["v4_release_total_gb"] for v in year_stats.values()), 4),
        },
        "per_year_storage": year_stats,
        "compute_and_hardware": {
            "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "cpu_count_logical": os.cpu_count(),
            "gpu": gpu_name,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "measured_stage_timings_seconds": {
                "task2_unique_fire_clusters": round(dur_cl, 2),
                "task2_s2_optical_3000_master": round(dur_s2, 2),
                "task2_v4_8845_npz_crop_geom_and_manifests": round(dur_conv, 2),
                "task2_total": round(time.time() - t_total, 2),
            },
        },
    }
    (HARD_V4 / "v4_storage_and_compute_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== TASK 2 COMPLETE! STORAGE & CROP SUMMARY ===", flush=True)
    print(json.dumps(summary["v4_spatial_crop_audit"], indent=2), flush=True)
    print(json.dumps(summary["storage_summary_5yr"], indent=2), flush=True)


if __name__ == "__main__":
    main()
