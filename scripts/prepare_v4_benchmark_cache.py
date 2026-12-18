"""
MCFire v4 — Shared Benchmark Feature, Tensor & Lead-Time Cache Builder
Reads frozen V4 native 41x41 NPZ tensors and V4 split CSVs once, caching:
  - meta_v4_8845.csv (includes B1/B2 raw t=0 physical scores, B3 spatial-only features,
    >70km/3h disjoint flag, and >50km strict same-month same-landcover flag)
  - X_f74.npy            [8845, 74] float32 (full 19-slot FUSION74)
  - X_f74_lead_{c}.npy   [8845, 74] float32 for c in (-120, -90, -60, -30, -10)
  - M_slot.npy           [8845, 19] bool
  - X_cnn_fp16.dat       [8845, 19, 9, 41, 41] float16 memmap (direct 41x41, ZERO cropping!)
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

BASE = Path(r"E:\Fire\标签制作\MCFire_Dataset_v2")
MULTI_ROOT = BASE / "MCFire_Dataset_v2_MultiYear"
PUB_ROOT = MULTI_ROOT / "MCFire_ScientificData_Final/MCFire_Public_Reproducibility"
V4_ROOT = BASE / "MCFire_Dataset_v4_Unified"
BENCH_DIR = V4_ROOT / "hardening_v4/benchmarks"
CACHE_DIR = BENCH_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PUB_ROOT))
from src.historical.train_val_baselines import (
    _extract_one as extract_compact26,
    _feature_names as compact_feature_names,
)
from src.historical.compact_spatial_physics_fusion import (
    _extract_spatial48,
    _spatial_feature_names,
)

OFFSETS_19 = np.arange(-180, 1, 10, dtype=np.int16)
LEAD_CUTOFFS = (-120, -90, -60, -30, -10, 0)  # slots = 7, 10, 13, 16, 18, 19


def _slope_per_hour(values: np.ndarray, offsets_min: np.ndarray) -> float:
    m = np.isfinite(values)
    if int(m.sum()) < 3:
        return float("nan")
    x = offsets_min[m].astype(np.float64) / 60.0
    y = values[m].astype(np.float64)
    x = x - float(np.mean(x))
    denom = float(np.dot(x, x))
    if denom <= 0:
        return float("nan")
    return float(np.dot(x, y - float(np.mean(y))) / denom)


def _compute_all_lead_f74(bt, all_valid, slot_valid, core, background, extraction, offsets, distance) -> dict[int, np.ndarray]:
    """Computes exact COMPACT26 + SPATIAL48 across all 6 lead-time cutoffs in a SINGLE pass over the 19 slots!"""
    t_full = {
        "bt_k": bt, "bt": bt, "all_valid": all_valid, "slot_valid": slot_valid,
        "core": core, "background": background, "extraction": extraction,
        "offsets": offsets, "distance": distance,
    }
    # 1. Compute exact 6 x 19 compact series ONCE via upstream extract_compact26!
    c26_full, traj133, _ = extract_compact26(t_full, min_core=3, min_bg=10)
    series = traj133[:114].reshape(6, 19)  # exact 6 SERIES_NAMES x 19 slots!

    # 2. Compute SPATIAL48 for each cutoff's exact 3-slot triple (c-20, c-10, c)
    #    (_extract_spatial48 expects exactly 3 offsets per call)
    need_triples = {c: (c - 20, c - 10, c) for c in LEAD_CUTOFFS}

    out = {}
    for c in LEAD_CUTOFFS:
        if c == 0:
            c26 = c26_full.astype(np.float32)
        else:
            keep = offsets <= c
            k = int(keep.sum())
            pad = 19 - k
            ser_p = np.full((6, 19), np.nan, dtype=np.float64)
            sv_p = np.zeros(19, dtype=bool)
            ser_p[:, pad:] = series[:, keep]
            sv_p[pad:] = slot_valid[keep]
            near = np.isin(OFFSETS_19, np.asarray([-20, -10, 0], dtype=np.int16))
            comp = []
            for si in range(6):
                v = ser_p[si]
                fin = np.isfinite(v)
                comp.append(float(np.nanmedian(v)) if fin.any() else float("nan"))
                comp.append(float(np.nanmax(v)) if fin.any() else float("nan"))
                nv = v[near & fin]
                comp.append(float(np.max(nv)) if nv.size else float("nan"))
                comp.append(_slope_per_hour(v, OFFSETS_19))
            comp.append(float(np.mean(sv_p.astype(np.float64))))
            comp.append(float(np.mean(sv_p[near].astype(np.float64))))
            c26 = np.asarray(comp, dtype=np.float32)
        s48, _ = _extract_spatial48(t_full, need_triples[c], min_region=3, min_bg=10)
        out[c] = np.concatenate([c26, np.asarray(s48, dtype=np.float32)]).astype(np.float32)
    return out


def extract_one_v4_sample(args: tuple[Path, str]):
    npz_path, sid = args
    with np.load(npz_path, allow_pickle=False) as z:
        bt = np.asarray(z["bt_k"], dtype=np.float32)               # [19, 3, 41, 41]
        all_valid = np.asarray(z["all_band_valid_mask"], dtype=bool) # [19, 41, 41]
        slot_valid = np.asarray(z["slot_valid_mask"], dtype=bool)    # [19]
        core = np.asarray(z["core_5km_mask"], dtype=bool)            # [19, 41, 41]
        background = np.asarray(z["background_10_30km_mask"], dtype=bool)
        distance = np.asarray(z["distance_km"], dtype=np.float32)
        extraction = np.asarray(z["extraction_35km_mask"], dtype=bool)
        offsets = np.asarray(z["slot_offset_min"], dtype=np.int16)

    assert bt.shape == (19, 3, 41, 41), f"Unexpected V4 shape {bt.shape} in {npz_path}"

    # Single-pass FUSION74 across all 6 lead-time cutoffs!
    f74_by_cut = _compute_all_lead_f74(bt, all_valid, slot_valid, core, background, extraction, offsets, distance)

    # Extract B1 & B2 raw physical scores at t=0 (slot index 18)
    t0 = int(np.flatnonzero(offsets == 0)[0])
    cm0 = core[t0] & all_valid[t0]
    bm0 = background[t0] & all_valid[t0]
    b1_b07 = np.nan
    b1_btd = np.nan
    b2_db07 = np.nan
    b2_dbtd = np.nan
    if slot_valid[t0] and cm0.any():
        b07_c = bt[t0, 0][cm0]
        btd_c = (bt[t0, 0] - bt[t0, 1])[cm0]
        b1_b07 = float(np.nanmax(b07_c))
        b1_btd = float(np.nanmax(btd_c))
        if bm0.sum() >= 10:
            med07 = float(np.nanmedian(bt[t0, 0][bm0]))
            medtd = float(np.nanmedian((bt[t0, 0] - bt[t0, 1])[bm0]))
            b2_db07 = float(np.nanmax(b07_c - med07))
            b2_dbtd = float(np.nanmax(btd_c - medtd))

    # Build 9-channel 4D tensor directly on native 41x41 (NO cropping!)
    avc = all_valid.astype(np.float32)
    core_c = core.astype(np.float32)
    dist_c = np.clip(np.where(np.isfinite(distance), distance / 35.0, 1.0), 0.0, 1.0).astype(np.float32)
    btd = bt[:, 0] - bt[:, 1]
    db07 = np.full_like(btd, np.nan)
    dbtd = np.full_like(btd, np.nan)
    for t in range(19):
        if not slot_valid[t]:
            continue
        bm = background[t] & all_valid[t]
        if bm.sum() >= 10:
            med07 = float(np.median(bt[t, 0][bm]))
            medtd = float(np.median((bt[t, 0] - bt[t, 1])[bm]))
            db07[t] = bt[t, 0] - med07
            dbtd[t] = btd[t] - medtd

    # Stack 9 thermal+mask+distance channels as float16 (range easily within fp16 max 65504)
    cnn_raw = np.stack([bt[:, 0], bt[:, 1], bt[:, 2], btd, db07, dbtd, avc, core_c, dist_c], axis=1).astype(np.float16)

    phys = {
        "b1_max_b07_core": b1_b07,
        "b1_max_btd_core": b1_btd,
        "b2_max_db07_bg": b2_db07,
        "b2_max_dbtd_bg": b2_dbtd,
        "t0_core_valid_px": int(cm0.sum()),
        "t0_bg_valid_px": int(bm0.sum()),
    }
    return sid, f74_by_cut, cnn_raw, slot_valid, phys


def main():
    t0 = time.time()
    print("=== Building MCFire v4 Shared Benchmark Cache (Native 41x41) ===", flush=True)
    meta_list = []
    for yr in [2021, 2022, 2023, 2024, 2025]:
        rel = V4_ROOT / f"release/MCFire_Dataset_v4_{yr}_RELEASE"
        lbl = pd.read_csv(rel / f"labels/D2_S05_FINAL_BINARY_MASTER_{yr}.csv", low_memory=False)
        idx = pd.read_csv(rel / f"tensors/D2_S07_MASK_FIRST_SAMPLE_INDEX_{yr}.csv", low_memory=False)
        spl = pd.read_csv(rel / f"splits/D2_S10_GROUP_AWARE_SPLIT_MASTER_{yr}.csv", low_memory=False)

        spl_keep = [
            c for c in [
                "sample_id", "split", "elevation_m", "local_relief_m", "view_zenith_angle_deg",
                "terrain_parallax_proxy_km", "coverage_flag", "solar_zenith_deg_t0",
                "solar_azimuth_deg_t0", "satellite_zenith_deg_t0",
                "unique_fire_cluster_id_5km_72h", "unique_fire_cluster_id_10km_168h",
                "candidate_onset_detected", "persistent_onset_detected",
            ] if c in spl.columns
        ]
        df = idx.merge(lbl, on="sample_id", suffixes=("", "_lbl")).merge(spl[spl_keep], on="sample_id", suffixes=("", "_spl"))
        df["year"] = yr
        dt = pd.to_datetime(df["reference_time_utc"], utc=True)
        df["ref_month_num"] = dt.dt.month.astype(int)
        df["lst_hour"] = ((dt.dt.hour + dt.dt.minute / 60.0 + dt.dt.second / 3600.0) + df["sample_lon"] / 15.0) % 24.0
        df["diurnal"] = np.where((df["lst_hour"] >= 6.0) & (df["lst_hour"] < 18.0), "DAY", "NIGHT")
        df["npz_abs_path"] = [str(rel / str(r)) for r in df["tensor_relpath"]]
        meta_list.append(df)

    meta = pd.concat(meta_list, ignore_index=True)
    n_total = len(meta)
    print(f"Total V4 ready samples: {n_total} (FIRE={(meta['binary_label']==1).sum()}, NEG={(meta['binary_label']==0).sum()})", flush=True)

    # Project coordinates for distance audits
    tr_proj = Transformer.from_crs("EPSG:4326", "EPSG:3577", always_xy=True)
    meta["x_m"], meta["y_m"] = tr_proj.transform(meta["sample_lon"].values, meta["sample_lat"].values)
    meta["ts_s"] = [int(pd.Timestamp(t).timestamp()) for t in meta["reference_time_utc"]]

    # Allocate outputs
    X_f74_cuts = {c: np.zeros((n_total, 74), dtype=np.float32) for c in LEAD_CUTOFFS}
    M_slot = np.zeros((n_total, 19), dtype=bool)
    mm_path = CACHE_DIR / "X_cnn_fp16.dat"
    X_cnn = np.memmap(mm_path, dtype=np.float16, mode="w+", shape=(n_total, 19, 9, 41, 41))
    phys_rows = [None] * n_total

    jobs = [(Path(p), str(sid)) for p, sid in zip(meta["npz_abs_path"], meta["sample_id"])]
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i, (_, f74_map, cnn_raw, sv, phys) in enumerate(ex.map(extract_one_v4_sample, jobs)):
            for c in LEAD_CUTOFFS:
                X_f74_cuts[c][i] = f74_map[c]
            X_cnn[i] = cnn_raw
            M_slot[i] = sv
            phys_rows[i] = phys
            if (i + 1) % 1000 == 0 or (i + 1) == n_total:
                print(f"  Extracted {i+1}/{n_total} ({time.time()-t0:.1f}s)", flush=True)

    X_cnn.flush()
    del X_cnn

    phys_df = pd.DataFrame(phys_rows)
    for col in phys_df.columns:
        meta[col] = phys_df[col].values

    # Compute exact spatial-subset flags on TEST:
    # (a) >70 km or >3 h disjoint from within-year TRAIN (exact v3 definition)
    # (b) Strict >50 km same-month same-landcover subset:
    #     All TEST fires + TEST negative controls matching a TEST fire's (year, month, landcover_group)
    #     whose distance to ALL fire events in that year's dataset is > 50 km (also record min dist to any fire in same year & same month).
    meta["disjoint_gt70km_or_gt3h"] = False
    meta["min_dist_to_any_yr_fire_km"] = np.nan
    meta["min_dist_to_same_month_lc_test_fire_km"] = np.nan
    meta["in_strict_gt50km_subset"] = False

    for yr in [2021, 2022, 2023, 2024, 2025]:
        m_yr = meta["year"] == yr
        tr_idx = meta.index[m_yr & (meta["split"] == "TRAIN")]
        te_idx = meta.index[m_yr & (meta["split"] == "TEST")]
        yr_fires = meta.loc[m_yr & (meta["binary_label"] == 1)]
        te_fires = meta.loc[m_yr & (meta["split"] == "TEST") & (meta["binary_label"] == 1)]

        # Disjoint >70km or >3h vs TRAIN
        d_tr = np.hypot(
            meta.loc[te_idx, "x_m"].values[:, None] - meta.loc[tr_idx, "x_m"].values[None, :],
            meta.loc[te_idx, "y_m"].values[:, None] - meta.loc[tr_idx, "y_m"].values[None, :],
        ) / 1000.0
        dt_tr = np.abs(meta.loc[te_idx, "ts_s"].values[:, None] - meta.loc[tr_idx, "ts_s"].values[None, :]) / 3600.0
        overlap = ((d_tr <= 70.0) & (dt_tr <= 3.0)).any(axis=1)
        meta.loc[te_idx, "disjoint_gt70km_or_gt3h"] = ~overlap

        # Distance from each TEST sample to all fires in that year
        d_f = np.hypot(
            meta.loc[te_idx, "x_m"].values[:, None] - yr_fires["x_m"].values[None, :],
            meta.loc[te_idx, "y_m"].values[:, None] - yr_fires["y_m"].values[None, :],
        ) / 1000.0
        meta.loc[te_idx, "min_dist_to_any_yr_fire_km"] = d_f.min(axis=1)

        # Strict >50 km same-month same-landcover subset:
        # Keep all TEST fires, and keep TEST negatives that share (ref_month_num, landcover_group)
        # with at least one TEST fire in that year AND are > 50 km from ALL fires in that year
        # (which also guarantees > 50 km from all corresponding TEST fires and anchor fires!).
        te_fire_strata = set(zip(te_fires["ref_month_num"], te_fires["landcover_group"]))
        for idx_row in te_idx:
            r = meta.loc[idx_row]
            if int(r["binary_label"]) == 1:
                meta.loc[idx_row, "in_strict_gt50km_subset"] = True
            else:
                key = (int(r["ref_month_num"]), str(r["landcover_group"]))
                if key in te_fire_strata and float(r["min_dist_to_any_yr_fire_km"]) > 50.0:
                    meta.loc[idx_row, "in_strict_gt50km_subset"] = True

    # Save arrays & meta
    for c in LEAD_CUTOFFS:
        fname = "X_f74.npy" if c == 0 else f"X_f74_lead_{c}.npy"
        np.save(CACHE_DIR / fname, X_f74_cuts[c])
    np.save(CACHE_DIR / "M_slot.npy", M_slot)
    meta.to_csv(CACHE_DIR / "meta_v4_8845.csv", index=False)

    # Print diagnostics
    te = meta[meta["split"] == "TEST"]
    s50 = te[te["in_strict_gt50km_subset"]]
    s70 = te[te["disjoint_gt70km_or_gt3h"]]
    info = {
        "n_total": int(n_total),
        "n_test_total": int(len(te)),
        "n_test_pos": int((te["binary_label"] == 1).sum()),
        "n_test_disjoint_70km_3h": int(len(s70)),
        "n_test_disjoint_70km_3h_pos": int((s70["binary_label"] == 1).sum()),
        "n_test_strict_gt50km": int(len(s50)),
        "n_test_strict_gt50km_pos": int((s50["binary_label"] == 1).sum()),
        "n_test_strict_gt50km_neg": int((s50["binary_label"] == 0).sum()),
        "n_test_strict_gt50km_neg_pools": s50[s50["binary_label"] == 0]["source_pool"].value_counts().to_dict(),
        "b1_valid_in_test": int(te["b1_max_b07_core"].notna().sum()),
        "b2_valid_in_test": int(te["b2_max_db07_bg"].notna().sum()),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (CACHE_DIR / "cache_summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("=== V4 BENCHMARK CACHE READY ===")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
