"""
MCFire v4 — Task 3 (E1): 1,000-Control Sentinel-2 Dual-Temporal Optical Audit
Uses the EXACT same GEE Sentinel-2 + Cloud Score+ algorithm and adaptive thresholds
(dNBR / dNDVI / dMIRBI, median + 2.5 * 1.4826 * MAD, >=2 post dates, >=3 eight-connected px
in 500 m buffer) as the positive S02/S03 confirmation pipeline!

Can run in two modes:
  1. --mode gee      : Queries Google Earth Engine (project='ruboshi1023') with checkpointing
                       every 25 samples to hardening_v4/v4_e1_control_s2_raw_1000.csv, then
                       runs full summary & LightGBM TEST sensitivity analysis.
  2. --mode finalize : Consumes an already-completed hardening_v4/v4_e1_control_s2_raw_1000.csv
                       (e.g., downloaded from Colab notebook MCFire_v4_E1_Control_S2_Colab.ipynb)
                       and generates v4_e1_control_s2_audit.csv & LightGBM TEST sensitivity JSON/CSV.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, matthews_corrcoef, roc_auc_score

BASE = Path(r"E:\Fire\标签制作\MCFire_Dataset_v2")
V3_ROOT = BASE / "MCFire_Dataset_v3_Unified"
V4_ROOT = BASE / "MCFire_Dataset_v4_Unified"
HARD_V4 = V4_ROOT / "hardening_v4"
HARD_V4.mkdir(parents=True, exist_ok=True)

SAMPLE_CSV = HARD_V4 / "v4_e1_sample_1000.csv"
RAW_OUT_CSV = HARD_V4 / "v4_e1_control_s2_raw_1000.csv"
AUDIT_OUT_CSV = HARD_V4 / "v4_e1_control_s2_audit.csv"
SENS_OUT_JSON = HARD_V4 / "v4_e1_lgbm_sensitivity.json"

SEED = 20260829
N_BOOT = 2000


def classify_control_s2_row(df: pd.DataFrame) -> pd.DataFrame:
    """Apply exact S03 ruleset to control Sentinel-2 evidence, yielding 4 explicit classes:
       - confirmed_scar      : meets strict S03 positive rule (computable & core500_dnbr_anchor_px >= 3 & persistence >= 2)
       - subthreshold_scar   : computable, not confirmed_scar, but meets S03 supportive or weak spatial/temporal scar signal
       - no_scar             : computable with zero burn-scar candidate pixels
       - insufficient_obs    : not computable (<1 pre or <2 usable post clear dates)
    """
    out = df.copy()
    comp = out["s2_evidence_computable"].astype(str).str.lower().isin({"true", "1"})
    px_core = pd.to_numeric(out["core500_connected_dnbr_anchor_pixel_count"], errors="coerce").fillna(0.0)
    pers = pd.to_numeric(out["max_persistence_count_core500"], errors="coerce").fillna(0.0)
    a2_core = pd.to_numeric(out["core500_connected_2of3_area_ha"], errors="coerce").fillna(0.0)
    px_1500 = pd.to_numeric(out["connected_dnbr_anchor_pixel_count_1500m"], errors="coerce").fillna(0.0)
    dnbr_max = pd.to_numeric(out["core500_dNBR_max"], errors="coerce")
    t_dnbr = pd.to_numeric(out["adaptive_threshold_dNBR"], errors="coerce")
    cand2_core = pd.to_numeric(out["core500_candidate_2of3_area_ha"], errors="coerce").fillna(0.0)
    pers2_core = pd.to_numeric(out["core500_persistent_2of3_area_ha"], errors="coerce").fillna(0.0)
    cand2_1500 = pd.to_numeric(out["candidate_2of3_area_ha_1500m"], errors="coerce").fillna(0.0)

    confirmed = comp & (px_core >= 3) & (pers >= 2)
    supportive_aligned = comp & ~confirmed & (a2_core >= (0.12 - 1e-9))
    supportive_nearby = (
        comp & ~confirmed & ~supportive_aligned
        & (px_1500 >= 3) & (pers >= 2) & dnbr_max.notna() & t_dnbr.notna() & (dnbr_max >= t_dnbr)
    )
    weak_core = comp & ~confirmed & ~supportive_aligned & ~supportive_nearby & ((cand2_core > 0) | (pers2_core > 0))
    weak_1500 = comp & ~confirmed & ~supportive_aligned & ~supportive_nearby & ~weak_core & (cand2_1500 > 0)

    tier_3 = np.full(len(out), "insufficient_obs", dtype=object)
    tier_3[comp] = "no_scar"
    tier_3[supportive_aligned | supportive_nearby | weak_core] = "subthreshold_scar"
    tier_3[confirmed] = "confirmed_scar"

    tier_detail = np.full(len(out), "INSUFFICIENT_OBSERVATION", dtype=object)
    tier_detail[comp] = "NO_SCAR"
    tier_detail[weak_1500] = "NO_SCAR_CORE_DISTANT_1500M_WEAK"
    tier_detail[weak_core] = "SUBTHRESHOLD_WEAK_CORE500"
    tier_detail[supportive_nearby] = "SUBTHRESHOLD_SUPPORTIVE_NEARBY_1500M"
    tier_detail[supportive_aligned] = "SUBTHRESHOLD_SUPPORTIVE_CORE500_2OF3"
    tier_detail[confirmed] = "CONFIRMED_SCAR_STRICT"

    out["e1_audit_class"] = tier_3
    out["e1_audit_detail"] = tier_detail
    out["e1_core500_or_nearby_supportive"] = supportive_aligned | supportive_nearby
    return out


def eval_one_control_gee(ee, row: dict) -> dict:
    """Exact port of src/sentinel2_evidence.py S02 optical logic for a single control point."""
    sid = str(row["sample_id"])
    lon = float(row["sample_lon"])
    lat = float(row["sample_lat"])
    ref_utc = str(row["reference_time_utc"])

    analysis_crs = "EPSG:3577"
    analysis_scale = 20
    roi_buffer_m = 5000
    search_radius_m = 1500
    core_buffer_m = 500
    bg_inner_m = 2000
    bg_outer_m = 5000
    cs_thr = 0.60
    min_clear_frac = 0.70
    top_n_pre, top_n_post = 3, 3
    min_req_post = 2
    robust_k = 2.5
    pre_ndvi_floor = 0.15
    min_pers = 2
    min_conn_px = 3
    floor_nbr, floor_ndvi, floor_mirbi = 0.05, 0.03, 0.05
    s2_bands = ["B2", "B3", "B4", "B8A", "B11", "B12"]
    scl_exclude = [0, 1, 3, 8, 9, 10, 11]

    point = ee.Geometry.Point([lon, lat])
    roi = point.buffer(roi_buffer_m)
    search_roi = point.buffer(search_radius_m)
    core500 = point.buffer(core_buffer_m)
    background = point.buffer(bg_outer_m).difference(point.buffer(bg_inner_m), 1)
    event_date = ee.Date(ref_utc)

    def mask_s2(image):
        scl = image.select("SCL")
        cs = image.select("cs_cdf")
        mask = cs.gte(cs_thr)
        for cls in scl_exclude:
            mask = mask.And(scl.neq(cls))
        scaled = image.select(s2_bands).multiply(1e-4).updateMask(mask)
        return scaled.copyProperties(image, ["system:time_start"]).set("date_string", ee.Date(image.get("system:time_start")).format("yyyy-MM-dd"))

    def build_daily(start_d, end_d):
        s2 = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(roi)
            .filterDate(start_d, end_d)
            .filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", 80))
        )
        cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED").filterBounds(roi).filterDate(start_d, end_d)
        linked = s2.linkCollection(cs, ["cs_cdf"]).map(mask_s2)
        dates = ee.List(linked.aggregate_array("date_string")).distinct().sort()

        def make_day(d_str):
            d_str = ee.String(d_str)
            day_col = linked.filter(ee.Filter.eq("date_string", d_str))
            mosaic = day_col.mosaic().clip(roi)
            valid_img = mosaic.select("B8A").mask()
            cf = ee.Number(valid_img.reduceRegion(
                reducer=ee.Reducer.mean(), geometry=roi, scale=analysis_scale, crs=analysis_crs, maxPixels=10_000_000, bestEffort=True
            ).get("B8A"))
            cf = ee.Number(ee.Algorithms.If(cf, cf, 0))
            d_obj = ee.Date(d_str)
            return mosaic.set({
                "date_string": d_str,
                "clear_fraction": cf,
                "days_from_event": d_obj.difference(event_date, "day").abs(),
                "system:time_start": d_obj.millis(),
            })

        return ee.ImageCollection.fromImages(dates.map(make_day))

    def add_indices(img):
        nbr = img.normalizedDifference(["B8A", "B12"]).rename("NBR")
        ndvi = img.normalizedDifference(["B8A", "B4"]).rename("NDVI")
        mirbi = img.select("B12").multiply(10.0).subtract(img.select("B11").multiply(9.8)).add(2.0).rename("MIRBI")
        return img.addBands([nbr, ndvi, mirbi])

    def safe_num(d, key, default=0.0):
        v = d.get(key)
        return ee.Number(ee.Algorithms.If(v, v, default))

    def robust_thresholds_3band(change_img):
        med_d = change_img.reduceRegion(
            reducer=ee.Reducer.median(), geometry=background, scale=analysis_scale, crs=analysis_crs, maxPixels=10_000_000, bestEffort=True
        )
        med_n = safe_num(med_d, "dNBR", 0.0)
        med_v = safe_num(med_d, "dNDVI", 0.0)
        med_m = safe_num(med_d, "dMIRBI", 0.0)
        med_img = ee.Image.constant([med_n, med_v, med_m]).rename(["dNBR", "dNDVI", "dMIRBI"])
        mad_d = change_img.subtract(med_img).abs().reduceRegion(
            reducer=ee.Reducer.median(), geometry=background, scale=analysis_scale, crs=analysis_crs, maxPixels=10_000_000, bestEffort=True
        )
        t_n = med_n.add(safe_num(mad_d, "dNBR", 0.0).multiply(1.4826 * robust_k)).max(floor_nbr)
        t_v = med_v.add(safe_num(mad_d, "dNDVI", 0.0).multiply(1.4826 * robust_k)).max(floor_ndvi)
        t_m = med_m.add(safe_num(mad_d, "dMIRBI", 0.0).multiply(1.4826 * robust_k)).max(floor_mirbi)
        return t_n, t_v, t_m

    pre_start = event_date.advance(-60, "day")
    pre_end = event_date.advance(-3, "day")
    post_start = event_date.advance(3, "day")
    post_prim_end = event_date.advance(25, "day")
    post_fall_end = event_date.advance(35, "day")

    pre_daily = build_daily(pre_start, pre_end)
    pre_usable = pre_daily.filter(ee.Filter.gte("clear_fraction", min_clear_frac)).sort("days_from_event").limit(top_n_pre)
    pre_cnt = pre_usable.size()

    # Step 1a: lightweight pre availability call (avoids combining pre+post daily maps in 1 EE graph)
    pre_info = ee.Dictionary({
        "pre_usable_count": pre_cnt,
        "pre_dates": ee.List(pre_usable.aggregate_array("date_string")).join("|"),
        "pre_clear_fraction_min": ee.Number(ee.Algorithms.If(pre_cnt.gt(0), pre_usable.aggregate_min("clear_fraction"), 0)),
    }).getInfo()

    post_daily = build_daily(post_start, post_fall_end)
    post_prim = post_daily.filterDate(post_start, post_prim_end).filter(ee.Filter.gte("clear_fraction", min_clear_frac)).sort("days_from_event").limit(top_n_post)
    post_fall = post_daily.filter(ee.Filter.gte("clear_fraction", min_clear_frac)).sort("days_from_event").limit(top_n_post)
    use_prim = post_prim.size().gte(min_req_post)
    post_usable = ee.ImageCollection.fromImages(ee.List(ee.Algorithms.If(use_prim, post_prim.toList(top_n_post), post_fall.toList(top_n_post))))
    post_cnt = post_usable.size()

    # Step 1b: lightweight post availability call
    post_info = ee.Dictionary({
        "post_usable_count": post_cnt,
        "post_selection_mode": ee.String(ee.Algorithms.If(use_prim, "PRIMARY_25D", "FALLBACK_35D")),
        "post_dates": ee.List(post_usable.aggregate_array("date_string")).join("|"),
        "post_clear_fraction_min": ee.Number(ee.Algorithms.If(post_cnt.gt(0), post_usable.aggregate_min("clear_fraction"), 0)),
    }).getInfo()

    computable = bool(int(pre_info["pre_usable_count"]) >= 1 and int(post_info["post_usable_count"]) >= min_req_post)
    avail_info = {**pre_info, **post_info, "s2_evidence_computable": computable}

    base_res = {**row, **avail_info}
    if not computable:
        return {
            **base_res,
            "adaptive_threshold_dNBR": np.nan, "adaptive_threshold_dNDVI": np.nan, "adaptive_threshold_dMIRBI": np.nan,
            "core500_dNBR_max": np.nan, "core500_dNDVI_max": np.nan, "core500_dMIRBI_max": np.nan,
            "pre_core500_ndvi_median": np.nan,
            "core500_candidate_2of3_area_ha": 0.0, "core500_persistent_2of3_area_ha": 0.0,
            "core500_connected_2of3_area_ha": 0.0, "core500_connected_dnbr_anchor_area_ha": 0.0,
            "core500_connected_dnbr_anchor_pixel_count": 0.0,
            "candidate_2of3_area_ha_1500m": 0.0, "connected_dnbr_anchor_pixel_count_1500m": 0.0,
            "max_persistence_count_core500": 0.0,
        }

    # Build composites directly from the already-selected exact dates (skips re-evaluating daily clear_fraction!)
    def build_selected_col(date_list):
        s2_all = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(roi)
            .filterDate(pre_start, post_fall_end)
            .filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", 80))
        )
        cs_all = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED").filterBounds(roi).filterDate(pre_start, post_fall_end)
        linked_all = s2_all.linkCollection(cs_all, ["cs_cdf"]).map(mask_s2)
        imgs = []
        for ds in date_list:
            d0 = ee.Date(ds)
            d1 = d0.advance(1, "day")
            m = linked_all.filterDate(d0, d1).mosaic().clip(roi).set("date_string", ds)
            imgs.append(m)
        return ee.ImageCollection.fromImages(imgs)

    pre_date_list = [d for d in str(pre_info["pre_dates"]).split("|") if d]
    post_date_list = [d for d in str(post_info["post_dates"]).split("|") if d]
    pre_sel = build_selected_col(pre_date_list)
    post_sel = build_selected_col(post_date_list)

    pre = pre_sel.median().clip(roi)
    post = post_sel.median().clip(roi)
    pre_idx = add_indices(pre)
    post_idx = add_indices(post)

    d_nbr = pre_idx.select("NBR").subtract(post_idx.select("NBR")).rename("dNBR")
    d_ndvi = pre_idx.select("NDVI").subtract(post_idx.select("NDVI")).rename("dNDVI")
    d_mirbi = post_idx.select("MIRBI").subtract(pre_idx.select("MIRBI")).rename("dMIRBI")
    change_comp = ee.Image.cat([d_nbr, d_ndvi, d_mirbi])

    t_nbr, t_ndvi, t_mirbi = robust_thresholds_3band(change_comp)

    ab_nbr = d_nbr.gt(t_nbr)
    ab_ndvi = d_ndvi.gt(t_ndvi)
    ab_mirbi = d_mirbi.gt(t_mirbi)
    pre_veg = pre_idx.select("NDVI").gt(pre_ndvi_floor)
    cand_2 = ab_nbr.add(ab_ndvi).add(ab_mirbi).gte(2).And(pre_veg)
    cand_a = cand_2.And(ab_nbr)

    def per_post(pimg):
        pimg = ee.Image(pimg)
        pidx = add_indices(pimg)
        dn = pre_idx.select("NBR").subtract(pidx.select("NBR")).rename("dNBR")
        dv = pre_idx.select("NDVI").subtract(pidx.select("NDVI")).rename("dNDVI")
        dm = pidx.select("MIRBI").subtract(pre_idx.select("MIRBI")).rename("dMIRBI")
        tn, tv, tm = robust_thresholds_3band(ee.Image.cat([dn, dv, dm]))
        sc = dn.gt(tn).add(dv.gt(tv)).add(dm.gt(tm))
        val = pre.select("B8A").mask().And(pimg.select("B8A").mask())
        h2 = sc.gte(2).And(pre_veg).updateMask(val).rename("hit2")
        ha = h2.And(dn.gt(tn)).rename("hita")
        return ee.Image.cat([h2, ha])

    pcol = post_sel.map(per_post)
    pers2 = pcol.select("hit2").sum().rename("pers2")
    persa = pcol.select("hita").sum().rename("persa")

    p2_mask = cand_2.And(pers2.gte(min_pers)).selfMask()
    pa_mask = cand_a.And(persa.gte(min_pers)).selfMask()
    c2_mask = p2_mask.updateMask(p2_mask.connectedPixelCount(100, True).gte(min_conn_px))
    ca_mask = pa_mask.updateMask(pa_mask.connectedPixelCount(100, True).gte(min_conn_px))

    px_ha = ee.Image.pixelArea().divide(10000.0)
    core_stack = ee.Image.cat([
        px_ha.updateMask(cand_2.selfMask()).rename("c_cand2_ha"),
        px_ha.updateMask(p2_mask).rename("c_pers2_ha"),
        px_ha.updateMask(c2_mask).rename("c_conn2_ha"),
        px_ha.updateMask(ca_mask).rename("c_conna_ha"),
        ee.Image.constant(1).updateMask(ca_mask).rename("c_conna_px"),
    ])
    core_sums = core_stack.reduceRegion(
        reducer=ee.Reducer.sum(), geometry=core500, scale=analysis_scale, crs=analysis_crs, maxPixels=10_000_000, bestEffort=True
    )
    sr_stack = ee.Image.cat([
        px_ha.updateMask(cand_2.selfMask()).rename("s_cand2_ha"),
        ee.Image.constant(1).updateMask(ca_mask).rename("s_conna_px"),
    ])
    sr_sums = sr_stack.reduceRegion(
        reducer=ee.Reducer.sum(), geometry=search_roi, scale=analysis_scale, crs=analysis_crs, maxPixels=10_000_000, bestEffort=True
    )

    c_max = change_comp.reduceRegion(
        reducer=ee.Reducer.max(), geometry=core500, scale=analysis_scale, crs=analysis_crs, maxPixels=10_000_000, bestEffort=True
    )
    pre_ndvi_med = pre_idx.select("NDVI").reduceRegion(
        reducer=ee.Reducer.median(), geometry=core500, scale=analysis_scale, crs=analysis_crs, maxPixels=10_000_000, bestEffort=True
    )
    pmax_core = persa.reduceRegion(
        reducer=ee.Reducer.max(), geometry=core500, scale=analysis_scale, crs=analysis_crs, maxPixels=10_000_000, bestEffort=True
    )

    stats_raw = ee.Dictionary({
        "adaptive_threshold_dNBR": t_nbr,
        "adaptive_threshold_dNDVI": t_ndvi,
        "adaptive_threshold_dMIRBI": t_mirbi,
        "core500_dNBR_max": safe_num(c_max, "dNBR", -999.0),
        "core500_dNDVI_max": safe_num(c_max, "dNDVI", -999.0),
        "core500_dMIRBI_max": safe_num(c_max, "dMIRBI", -999.0),
        "pre_core500_ndvi_median": safe_num(pre_ndvi_med, "NDVI", -999.0),
        "core500_candidate_2of3_area_ha": safe_num(core_sums, "c_cand2_ha", 0.0),
        "core500_persistent_2of3_area_ha": safe_num(core_sums, "c_pers2_ha", 0.0),
        "core500_connected_2of3_area_ha": safe_num(core_sums, "c_conn2_ha", 0.0),
        "core500_connected_dnbr_anchor_area_ha": safe_num(core_sums, "c_conna_ha", 0.0),
        "core500_connected_dnbr_anchor_pixel_count": safe_num(core_sums, "c_conna_px", 0.0),
        "candidate_2of3_area_ha_1500m": safe_num(sr_sums, "s_cand2_ha", 0.0),
        "connected_dnbr_anchor_pixel_count_1500m": safe_num(sr_sums, "s_conna_px", 0.0),
        "max_persistence_count_core500": safe_num(pmax_core, "persa", 0.0),
    }).getInfo()
    stats = {}
    for k, v in stats_raw.items():
        if k in ("core500_dNBR_max", "core500_dNDVI_max", "core500_dMIRBI_max", "pre_core500_ndvi_median"):
            stats[k] = np.nan if (v is None or float(v) <= -998.0) else float(v)
        else:
            stats[k] = v
    return {**base_res, **stats}


def _eval_with_retry(ee, rec: dict, max_attempts: int = 5) -> dict:
    last_err = ""
    for att in range(max_attempts):
        try:
            res = eval_one_control_gee(ee, rec)
            res["error"] = ""
            return res
        except Exception as e:
            last_err = str(e)
            wait_s = min(30.0, 2.5 * (att + 1))
            if "Too many concurrent" in last_err or "429" in last_err or "quota" in last_err.lower():
                wait_s = min(45.0, 5.0 * (att + 1))
            print(f"  [retry {att+1}/{max_attempts}] {rec['sample_id']}: {last_err[:160]}", flush=True)
            time.sleep(wait_s)
    return {**rec, "s2_evidence_computable": False, "error": f"GEE_FAILED: {last_err[:200]}"}


def run_gee_batch(project: str = "ruboshi1023", workers: int = 6, smoke_test: int = 0):
    import ee
    ee.Initialize(project=project)
    sample_df = pd.read_csv(SAMPLE_CSV)

    if smoke_test > 0:
        print(f"[E1 SMOKE TEST] Testing {smoke_test} controls via project={project} ...", flush=True)
        for rec in sample_df.head(smoke_test).to_dict("records"):
            t_s = time.time()
            res = _eval_with_retry(ee, rec, max_attempts=2)
            dt = time.time() - t_s
            print(
                f"  {rec['sample_id']} ({dt:.1f}s) | computable={res.get('s2_evidence_computable')} "
                f"| pre={res.get('pre_usable_count')} post={res.get('post_usable_count')} "
                f"| dNBR_max={res.get('core500_dNBR_max')} thr={res.get('adaptive_threshold_dNBR')} "
                f"| px_core={res.get('core500_connected_dnbr_anchor_pixel_count')} err={res.get('error')}",
                flush=True,
            )
        return

    if RAW_OUT_CSV.exists():
        done_df = pd.read_csv(RAW_OUT_CSV, low_memory=False)
        # Keep only rows that did NOT fail so failed rows are automatically retried
        if "error" in done_df.columns:
            err_mask = done_df["error"].fillna("").astype(str).str.startswith("GEE_FAILED")
            if err_mask.any():
                print(f"[E1 GEE] Dropping {int(err_mask.sum())} previously failed rows for automatic retry.", flush=True)
            done_df = done_df[~err_mask].copy()
        done_df = done_df.drop_duplicates(subset=["sample_id"], keep="last")
    else:
        done_df = pd.DataFrame()

    done_ids = set(done_df["sample_id"].astype(str)) if not done_df.empty else set()
    todo = sample_df[~sample_df["sample_id"].astype(str).isin(done_ids)].to_dict("records")
    print(f"[E1 GEE] Total={len(sample_df)} | Done={len(done_ids)} | Remaining={len(todo)} (workers={workers})", flush=True)
    if not todo:
        return

    results = done_df.to_dict("records") if not done_df.empty else []
    t0 = time.time()
    completed = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_eval_with_retry, ee, rec): rec["sample_id"] for rec in todo}
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            completed += 1
            if str(res.get("error", "")).startswith("GEE_FAILED"):
                failed += 1
            if completed % 25 == 0 or completed == len(todo):
                out_df = pd.DataFrame(results).drop_duplicates(subset=["sample_id"], keep="last")
                out_df.to_csv(RAW_OUT_CSV, index=False)
                elapsed = max(1e-6, time.time() - t0)
                rate = completed / elapsed
                eta_min = (len(todo) - completed) / max(rate, 1e-4) / 60.0
                print(
                    f"  [{len(out_df)}/{len(sample_df)}] +{completed}/{len(todo)} | fail={failed} "
                    f"| {rate:.2f} samples/s | ETA {eta_min:.1f} min",
                    flush=True,
                )


def _group_bootstrap_lgb(sub_tp: pd.DataFrame, seed: int = SEED, n_boot: int = N_BOOT) -> dict:
    """2,000-resample split_anchor_group_id bootstrap 95% CIs matching v3 benchmark discipline."""
    rng = np.random.default_rng(seed)
    groups = sub_tp["split_anchor_group_id"].astype(str).to_numpy()
    uniq_g = np.unique(groups)
    g_to_idx = {}
    for idx, g in enumerate(groups):
        g_to_idx.setdefault(g, []).append(idx)
    idx_lists = [np.asarray(g_to_idx[g], dtype=np.int64) for g in uniq_g]
    n_g = len(idx_lists)

    y_all = sub_tp["binary_label"].to_numpy(int)
    p_all = sub_tp["prob_lgb"].to_numpy(float)
    yh_all = sub_tp["pred_lgb"].to_numpy(int)

    aucs, aps, bals, mccs = [], [], [], []
    for _ in range(n_boot):
        chosen = rng.integers(0, n_g, size=n_g)
        sel = np.concatenate([idx_lists[c] for c in chosen])
        yb = y_all[sel]
        if yb.min() == yb.max():
            continue
        pb = p_all[sel]
        yhb = yh_all[sel]
        aucs.append(float(roc_auc_score(yb, pb)))
        aps.append(float(average_precision_score(yb, pb)))
        bals.append(float(balanced_accuracy_score(yb, yhb)))
        mccs.append(float(matthews_corrcoef(yb, yhb)))

    def ci95(arr):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    return {
        "n_groups": int(n_g),
        "n_boot_valid": int(len(aucs)),
        "roc_auc_ci95": ci95(aucs),
        "ap_ci95": ci95(aps),
        "balanced_accuracy_ci95": ci95(bals),
        "mcc_ci95": ci95(mccs),
    }


def finalize_e1_audit():
    if not RAW_OUT_CSV.exists():
        raise FileNotFoundError(f"Missing {RAW_OUT_CSV}. Run --mode gee (locally or in Colab) first.")
    raw = pd.read_csv(RAW_OUT_CSV, low_memory=False)
    raw = raw.drop_duplicates(subset=["sample_id"], keep="last")
    n_failed = int(raw["error"].fillna("").astype(str).str.startswith("GEE_FAILED").sum()) if "error" in raw.columns else 0
    df = classify_control_s2_row(raw)
    df.to_csv(HARD_V4 / "v4_e1_control_s2_classified_1000.csv", index=False)

    # Summary table: pool x year x scar rates (Supplementary Table S5)
    rows = []
    for pool in ["NEG_LOCAL_MATCHED", "NEG_GLOBAL_STRATIFIED", "ALL_CONTROLS"]:
        sub_p = df if pool == "ALL_CONTROLS" else df[df["source_pool"] == pool]
        for yr in [2021, 2022, 2023, 2024, 2025, "ALL"]:
            sub = sub_p if yr == "ALL" else sub_p[sub_p["year"] == yr]
            n = len(sub)
            n_comp = int((sub["e1_audit_class"] != "insufficient_obs").sum())
            n_conf = int((sub["e1_audit_class"] == "confirmed_scar").sum())
            n_sub = int((sub["e1_audit_class"] == "subthreshold_scar").sum())
            n_no = int((sub["e1_audit_class"] == "no_scar").sum())
            n_ins = int((sub["e1_audit_class"] == "insufficient_obs").sum())
            rows.append({
                "source_pool": pool, "year": str(yr), "sampled_n": n, "computable_n": n_comp,
                "confirmed_scar_n": n_conf,
                "confirmed_scar_pct_of_computable": round(n_conf / max(n_comp, 1) * 100.0, 2),
                "confirmed_scar_pct_of_all": round(n_conf / max(n, 1) * 100.0, 2),
                "subthreshold_scar_n": n_sub,
                "subthreshold_scar_pct_of_computable": round(n_sub / max(n_comp, 1) * 100.0, 2),
                "no_scar_n": n_no,
                "no_scar_pct_of_computable": round(n_no / max(n_comp, 1) * 100.0, 2),
                "insufficient_obs_n": n_ins,
                "insufficient_obs_pct": round(n_ins / max(n, 1) * 100.0, 2),
            })
    df_aud = pd.DataFrame(rows)
    df_aud.to_csv(AUDIT_OUT_CSV, index=False)

    # Land-cover x pool breakdown (distinguishing cropland harvesting/tillage vs wildland)
    lc_rows = []
    for pool in ["NEG_LOCAL_MATCHED", "NEG_GLOBAL_STRATIFIED", "ALL_CONTROLS"]:
        sub_p = df if pool == "ALL_CONTROLS" else df[df["source_pool"] == pool]
        for lc in ["CROPLAND", "WOODY_WILDLAND", "OPEN_WILDLAND", "OTHER"]:
            if lc == "OTHER":
                sub = sub_p[~sub_p["landcover_group"].isin(["CROPLAND", "WOODY_WILDLAND", "OPEN_WILDLAND"])]
            else:
                sub = sub_p[sub_p["landcover_group"] == lc]
            n = len(sub)
            if n == 0:
                continue
            n_comp = int((sub["e1_audit_class"] != "insufficient_obs").sum())
            n_conf = int((sub["e1_audit_class"] == "confirmed_scar").sum())
            n_sub = int((sub["e1_audit_class"] == "subthreshold_scar").sum())
            n_no = int((sub["e1_audit_class"] == "no_scar").sum())
            n_ins = int((sub["e1_audit_class"] == "insufficient_obs").sum())
            lc_rows.append({
                "source_pool": pool, "landcover_group": lc, "sampled_n": n, "computable_n": n_comp,
                "confirmed_scar_n": n_conf,
                "confirmed_scar_pct_of_computable": round(n_conf / max(n_comp, 1) * 100.0, 2),
                "subthreshold_scar_n": n_sub,
                "subthreshold_scar_pct_of_computable": round(n_sub / max(n_comp, 1) * 100.0, 2),
                "no_scar_n": n_no,
                "no_scar_pct_of_computable": round(n_no / max(n_comp, 1) * 100.0, 2),
                "insufficient_obs_n": n_ins,
            })
    pd.DataFrame(lc_rows).to_csv(HARD_V4 / "v4_e1_control_s2_by_landcover.csv", index=False)

    # LightGBM TEST sensitivity: drop confirmed_scar controls from pooled TEST predictions
    tp = pd.read_csv(V3_ROOT / "benchmarks_v3/pooled_test_predictions.csv")
    tp_ids = set(tp["sample_id"].astype(str))
    df_test_aud = df[df["sample_id"].astype(str).isin(tp_ids)].copy()

    conf_ids = set(df.loc[df["e1_audit_class"] == "confirmed_scar", "sample_id"].astype(str))
    sub_only_ids = set(df.loc[df["e1_audit_class"] == "subthreshold_scar", "sample_id"].astype(str))
    sub_or_conf_ids = conf_ids | sub_only_ids

    test_class_counts = {
        k: int((df_test_aud["e1_audit_class"] == k).sum())
        for k in ["confirmed_scar", "subthreshold_scar", "no_scar", "insufficient_obs"]
    }
    test_pool_breakdown = {}
    for pool in ["NEG_LOCAL_MATCHED", "NEG_GLOBAL_STRATIFIED"]:
        sp = df_test_aud[df_test_aud["source_pool"] == pool]
        test_pool_breakdown[pool] = {
            "total": int(len(sp)),
            "confirmed_scar": int((sp["e1_audit_class"] == "confirmed_scar").sum()),
            "subthreshold_scar": int((sp["e1_audit_class"] == "subthreshold_scar").sum()),
            "no_scar": int((sp["e1_audit_class"] == "no_scar").sum()),
            "insufficient_obs": int((sp["e1_audit_class"] == "insufficient_obs").sum()),
        }

    test_conf_records = []
    for _, r in df_test_aud[df_test_aud["e1_audit_class"] == "confirmed_scar"].iterrows():
        tp_row = tp[tp["sample_id"].astype(str) == str(r["sample_id"])].iloc[0]
        test_conf_records.append({
            "sample_id": str(r["sample_id"]),
            "year": int(r["year"]),
            "source_pool": str(r["source_pool"]),
            "landcover_group": str(r.get("landcover_group", "")),
            "core500_connected_dnbr_anchor_pixel_count": float(r["core500_connected_dnbr_anchor_pixel_count"]),
            "max_persistence_count_core500": float(r["max_persistence_count_core500"]),
            "core500_dNBR_max": None if pd.isna(r["core500_dNBR_max"]) else round(float(r["core500_dNBR_max"]), 4),
            "prob_lgb": round(float(tp_row["prob_lgb"]), 4),
            "pred_lgb": int(tp_row["pred_lgb"]),
        })

    def eval_lgb(sub_tp: pd.DataFrame, tag: str) -> dict:
        y = sub_tp["binary_label"].to_numpy(int)
        p = sub_tp["prob_lgb"].to_numpy(float)
        yh = sub_tp["pred_lgb"].to_numpy(int)
        boot = _group_bootstrap_lgb(sub_tp, seed=SEED, n_boot=N_BOOT)
        return {
            "tag": tag, "n": int(len(sub_tp)), "pos": int(y.sum()), "neg": int((y == 0).sum()),
            "roc_auc": round(float(roc_auc_score(y, p)), 4),
            "roc_auc_ci95": boot["roc_auc_ci95"],
            "ap": round(float(average_precision_score(y, p)), 4),
            "ap_ci95": boot["ap_ci95"],
            "balanced_accuracy": round(float(balanced_accuracy_score(y, yh)), 4),
            "balanced_accuracy_ci95": boot["balanced_accuracy_ci95"],
            "mcc": round(float(matthews_corrcoef(y, yh)), 4),
            "mcc_ci95": boot["mcc_ci95"],
            "n_groups": boot["n_groups"],
        }

    tp_excl_conf = tp[~tp["sample_id"].astype(str).isin(conf_ids)]
    tp_excl_all_scar = tp[~tp["sample_id"].astype(str).isin(sub_or_conf_ids)]

    base_res = eval_lgb(tp, "Full pooled TEST")
    excl_conf_res = eval_lgb(tp_excl_conf, "TEST excluding confirmed_scar controls")
    excl_all_res = eval_lgb(tp_excl_all_scar, "TEST excluding confirmed+subthreshold controls")

    sens = {
        "total_audited_controls": int(len(df)),
        "gee_failed_count": int(n_failed),
        "audited_controls_in_TEST": int(len(df_test_aud)),
        "test_audited_class_counts": test_class_counts,
        "test_audited_pool_breakdown": test_pool_breakdown,
        "confirmed_scar_in_TEST": int(test_class_counts["confirmed_scar"]),
        "subthreshold_scar_in_TEST": int(test_class_counts["subthreshold_scar"]),
        "subthreshold_or_confirmed_in_TEST": int(test_class_counts["confirmed_scar"] + test_class_counts["subthreshold_scar"]),
        "test_confirmed_scar_records": test_conf_records,
        "baseline_full_TEST": base_res,
        "excl_confirmed_scar_TEST": excl_conf_res,
        "excl_confirmed_and_subthreshold_TEST": excl_all_res,
        "delta_excl_confirmed_vs_baseline": {
            "roc_auc": round(excl_conf_res["roc_auc"] - base_res["roc_auc"], 4),
            "ap": round(excl_conf_res["ap"] - base_res["ap"], 4),
            "balanced_accuracy": round(excl_conf_res["balanced_accuracy"] - base_res["balanced_accuracy"], 4),
            "mcc": round(excl_conf_res["mcc"] - base_res["mcc"], 4),
        },
        "delta_excl_confirmed_and_subthreshold_vs_baseline": {
            "roc_auc": round(excl_all_res["roc_auc"] - base_res["roc_auc"], 4),
            "ap": round(excl_all_res["ap"] - base_res["ap"], 4),
            "balanced_accuracy": round(excl_all_res["balanced_accuracy"] - base_res["balanced_accuracy"], 4),
            "mcc": round(excl_all_res["mcc"] - base_res["mcc"], 4),
        },
    }
    SENS_OUT_JSON.write_text(json.dumps(sens, indent=2), encoding="utf-8")
    print("=== E1 AUDIT & LIGHTGBM SENSITIVITY COMPLETE ===", flush=True)
    print(df_aud[df_aud["year"] == "ALL"].to_string(index=False), flush=True)
    print(json.dumps(sens, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gee", "finalize"], default="gee")
    ap.add_argument("--project", type=str, default="ruboshi1023")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--smoke-test", type=int, default=0)
    args = ap.parse_args()
    if args.mode == "gee":
        run_gee_batch(project=args.project, workers=args.workers, smoke_test=args.smoke_test)
    if args.smoke_test == 0:
        finalize_e1_audit()
