"""
MCFire v4 — Task 5: External Operational Fire Product Comparison (MODIS C6.1 MOD14/MYD14)
Strictly excludes VIIRS to avoid circular validation.
Downloads NASA FIRMS MODIS C6.1 Australia archives (2021-2025, ~98 MB total),
clips to NSW + 0.5 deg buffer, and matches against all 1,824 ready fires and 7,021 ready
negative controls under:
  - Primary:     5 km & causal 3 h  (t_ref - 3h <= t_modis <= t_ref)
  - Sensitivity: 5 km & symmetric +/-3 h
  - Context:     5 km & +/-24 h
Outputs hardening_v4/benchmarks/v4_external_operational_product_eval.csv & .json.
"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

V4_ROOT = Path(r"E:\Fire\标签制作\MCFire_Dataset_v2\MCFire_Dataset_v4_Unified")
BENCH_DIR = V4_ROOT / "hardening_v4/benchmarks"
CACHE_DIR = BENCH_DIR / "_cache"
MODIS_DIR = BENCH_DIR / "external_modis"
MODIS_DIR.mkdir(parents=True, exist_ok=True)


def download_modis_australia(years=(2021, 2022, 2023, 2024, 2025)) -> pd.DataFrame:
    frames = []
    for yr in years:
        local_p = MODIS_DIR / f"modis_{yr}_Australia.csv"
        url = f"https://firms.modaps.eosdis.nasa.gov/data/country/modis/{yr}/modis_{yr}_Australia.csv"
        if not local_p.exists() or local_p.stat().st_size < 100000:
            print(f"  Downloading {url} -> {local_p.name} ...", flush=True)
            urllib.request.urlretrieve(url, local_p)
        df = pd.read_csv(local_p, usecols=["latitude", "longitude", "acq_date", "acq_time", "satellite", "confidence", "frp", "daynight"], low_memory=False)
        # NSW bounding box + generous 1.0 deg buffer: lat [-38.5, -27.0], lon [140.0, 155.0]
        df = df[(df["latitude"] >= -38.5) & (df["latitude"] <= -27.0) & (df["longitude"] >= 140.0) & (df["longitude"] <= 155.0)].copy()
        df["year"] = yr
        t_str = df["acq_time"].astype(int).astype(str).str.zfill(4)
        dt = pd.to_datetime(df["acq_date"].astype(str) + " " + t_str.str[:2] + ":" + t_str.str[2:] + ":00", utc=True, errors="coerce")
        df = df[dt.notna()].copy()
        dt_valid = dt[dt.notna()]
        df["ts_s"] = np.array([int(t.timestamp()) for t in dt_valid], dtype=np.int64)
        frames.append(df)
        print(f"  [{yr}] NSW MODIS C6.1 detections: {len(df):,}", flush=True)
    return pd.concat(frames, ignore_index=True)


def match_modis(meta: pd.DataFrame, modis: pd.DataFrame, dist_km: float, t_before_h: float, t_after_h: float) -> np.ndarray:
    """Exact projected-coordinate + UTC-second spatiotemporal matching."""
    n = len(meta)
    matched = np.zeros(n, dtype=bool)
    mx = modis["x_m"].to_numpy(np.float64)
    my = modis["y_m"].to_numpy(np.float64)
    mt = modis["ts_s"].to_numpy(np.int64)
    order = np.argsort(mt)
    mx, my, mt = mx[order], my[order], mt[order]

    sx = meta["x_m"].to_numpy(np.float64)
    sy = meta["y_m"].to_numpy(np.float64)
    st = meta["ts_s"].to_numpy(np.int64)

    dist_m2 = (dist_km * 1000.0) ** 2
    tb_s = int(round(t_before_h * 3600.0))
    ta_s = int(round(t_after_h * 3600.0))

    lo_idx = np.searchsorted(mt, st - tb_s, side="left")
    hi_idx = np.searchsorted(mt, st + ta_s, side="right")

    for i in range(n):
        lo, hi = lo_idx[i], hi_idx[i]
        if hi <= lo:
            continue
        dx = mx[lo:hi] - sx[i]
        dy = my[lo:hi] - sy[i]
        if np.any(dx * dx + dy * dy <= dist_m2):
            matched[i] = True
    return matched


def main():
    t0 = time.time()
    print("=== Task 5: External Operational Fire Product Evaluation (MODIS C6.1 MOD14/MYD14) ===", flush=True)
    meta = pd.read_csv(CACHE_DIR / "meta_v4_8845.csv", low_memory=False)
    modis = download_modis_australia()

    tr = Transformer.from_crs("EPSG:4326", "EPSG:3577", always_xy=True)
    modis["x_m"], modis["y_m"] = tr.transform(modis["longitude"].to_numpy(), modis["latitude"].to_numpy())

    windows = [
        ("5km_causal_3h", 5.0, 3.0, 0.0),      # [t0 - 3h, t0] matching MCFire 19-slot window
        ("5km_sym_pm3h", 5.0, 3.0, 3.0),       # [t0 - 3h, t0 + 3h] symmetric sensitivity
        ("5km_sym_pm24h", 5.0, 24.0, 24.0),    # [t0 - 24h, t0 + 24h] daily context
    ]

    rows = []
    for wname, dkm, tb, ta in windows:
        m = match_modis(meta, modis, dkm, tb, ta)
        meta[f"modis_{wname}"] = m
        for yr in [2021, 2022, 2023, 2024, 2025, "ALL_5YR"]:
            sub = meta if yr == "ALL_5YR" else meta[meta["year"] == yr]
            sub_m = sub[f"modis_{wname}"].to_numpy(bool)
            mf = sub["binary_label"] == 1
            mn = sub["binary_label"] == 0
            ml = sub["source_pool"] == "NEG_LOCAL_MATCHED"
            mr = sub["source_pool"] == "NEG_GLOBAL_STRATIFIED"

            tp = int(sub_m[mf].sum())
            nf = int(mf.sum())
            fp_all = int(sub_m[mn].sum())
            nn = int(mn.sum())
            fp_loc = int(sub_m[ml].sum())
            nl = int(ml.sum())
            fp_reg = int(sub_m[mr].sum())
            nr = int(mr.sum())

            rows.append({
                "product": "MODIS_C6_1_MOD14_MYD14",
                "window": wname,
                "year": str(yr),
                "n_fires": nf,
                "fire_detected_n": tp,
                "fire_tpr_pct": round(tp / max(nf, 1) * 100.0, 2),
                "n_neg_all": nn,
                "neg_all_fp_n": fp_all,
                "neg_all_fpr_pct": round(fp_all / max(nn, 1) * 100.0, 2),
                "n_neg_local": nl,
                "neg_local_fp_n": fp_loc,
                "neg_local_fpr_pct": round(fp_loc / max(nl, 1) * 100.0, 2),
                "n_neg_regional": nr,
                "neg_regional_fp_n": fp_reg,
                "neg_regional_fpr_pct": round(fp_reg / max(nr, 1) * 100.0, 2),
            })

    # Also add pooled TEST subset + diurnal / landcover breakdown for primary & sym +/-3h
    te = meta[meta["split"] == "TEST"]
    subgroup_summary = {}
    for wname in ["5km_causal_3h", "5km_sym_pm3h"]:
        col = f"modis_{wname}"
        subgroup_summary[wname] = {
            "pooled_TEST_fire_tpr_pct": round(float(te.loc[te["binary_label"] == 1, col].mean() * 100.0), 2),
            "pooled_TEST_neg_fpr_pct": round(float(te.loc[te["binary_label"] == 0, col].mean() * 100.0), 2),
            "by_landcover_fire_tpr_pct": {
                k: round(float(g[col].mean() * 100.0), 2)
                for k, g in meta[meta["binary_label"] == 1].groupby("landcover_group")
            },
            "by_diurnal_fire_tpr_pct": {
                k: round(float(g[col].mean() * 100.0), 2)
                for k, g in meta[meta["binary_label"] == 1].groupby("diurnal")
            },
        }

    out_df = pd.DataFrame(rows)
    out_df.to_csv(BENCH_DIR / "v4_external_operational_product_eval.csv", index=False)
    info = {
        "product": "NASA FIRMS MODIS Collection 6.1 Active Fire (MOD14/MYD14, Terra + Aqua)",
        "jaxa_himawari_wlf_status": "Not included: JAXA P-Tree Himawari WLF archive requires registered institutional credentials not configured locally; MODIS C6.1 provides a fully independent non-VIIRS operational baseline.",
        "nsw_total_modis_detections_2021_2025": int(len(modis)),
        "subgroup_summary": subgroup_summary,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (BENCH_DIR / "v4_external_operational_product_eval.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("=== Task 5 (MODIS C6.1) COMPLETE ===", flush=True)
    print(out_df[out_df["year"] == "ALL_5YR"].to_string(index=False))
    print(json.dumps(subgroup_summary, indent=2))


if __name__ == "__main__":
    main()
