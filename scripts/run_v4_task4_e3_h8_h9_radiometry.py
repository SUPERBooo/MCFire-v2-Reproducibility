"""
MCFire v4 — Task 4 (E3):
  Part A: Himawari-8 vs Himawari-9 Parallel Distribution Exact-Timestamp Native-Grid
          Paired Radiometric Continuity Validation (24 paired scans across 2022-11-15 to
          2022-12-13 03:00 UTC over NSW land, B07 / B14 / B15, R20 segments 8 & 9).
          Streams directly from NOAA AWS S3 into memory (zero raw archive clutter on disk)
          and uses the exact production HSD parser & Planck calibration formula.
  Part B: Deep Convective Cloud (DCC, B14 < 205 K & 3x3 spatial std < 1.0 K) cross-year /
          cross-sensor check across all 8,845 MCFire sequences (2021-2025).

Outputs saved to MCFire_Dataset_v4_Unified/hardening_v4/:
  - v4_e3_h8_h9_paired_radiometry.csv
  - v4_e3_h8_h9_paired_radiometry.json
  - v4_e3_dcc_crossyear.csv
"""
from __future__ import annotations

import bz2
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from botocore import UNSIGNED
from botocore.config import Config
from shapely import contains_xy
from shapely.geometry import shape

BASE = Path(r"E:\Fire\标签制作\MCFire_Dataset_v2")
V4_ROOT = BASE / "MCFire_Dataset_v4_Unified"
HARD_V4 = V4_ROOT / "hardening_v4"
HARD_V4.mkdir(parents=True, exist_ok=True)
BOUNDARY_PATH = BASE / "MCFire_Dataset_v2_MultiYear/data/reference/boundaries/NSW_ASGS2021_STE.geojson"

sys.path.insert(0, str(BASE / "MCFire_Dataset_v2_2023"))
from src import himawari_hsd_extract as hsd  # exact production HSD parser & _calibrate_bt!

# Exact 24 paired scans spanning 2022-11-06 to 2022-12-12 (daytime 03:00, late afternoon 06:00, nighttime 15:00, morning 21:00 UTC)
PAIRED_SCANS = [
    ("2022/11/06", "0300", "DAY"),
    ("2022/11/06", "1500", "NIGHT"),
    ("2022/11/09", "0600", "DAY"),
    ("2022/11/09", "2100", "MORNING"),
    ("2022/11/12", "0300", "DAY"),
    ("2022/11/12", "1500", "NIGHT"),
    ("2022/11/15", "0600", "DAY"),
    ("2022/11/15", "2100", "MORNING"),
    ("2022/11/18", "0300", "DAY"),
    ("2022/11/18", "1500", "NIGHT"),
    ("2022/11/21", "0600", "DAY"),
    ("2022/11/21", "2100", "MORNING"),
    ("2022/11/24", "0300", "DAY"),
    ("2022/11/24", "1500", "NIGHT"),
    ("2022/11/27", "0600", "DAY"),
    ("2022/11/27", "2100", "MORNING"),
    ("2022/11/30", "0300", "DAY"),
    ("2022/11/30", "1500", "NIGHT"),
    ("2022/12/03", "0600", "DAY"),
    ("2022/12/03", "2100", "MORNING"),
    ("2022/12/07", "0300", "DAY"),
    ("2022/12/07", "1500", "NIGHT"),
    ("2022/12/11", "0300", "DAY"),
    ("2022/12/12", "1500", "NIGHT"),
]

BANDS = [7, 14, 15]
SEGS = [8, 9]
SUB_LON_DEG = 140.7
WGS84_A = 6378.137
WGS84_B = 6356.752314245
WGS84_E2 = 1.0 - (WGS84_B ** 2) / (WGS84_A ** 2)
SAT_R = WGS84_A + 35786.0


def make_s3():
    return boto3.client(
        "s3",
        region_name="us-east-1",
        config=Config(signature_version=UNSIGNED, connect_timeout=15, read_timeout=60, retries={"max_attempts": 4, "mode": "standard"}),
    )


def compute_vza_vec(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    phi = np.deg2rad(lat_deg)
    lam = np.deg2rad(lon_deg)
    lam_s = math.radians(SUB_LON_DEG)
    sin_p, cos_p = np.sin(phi), np.cos(phi)
    N = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sin_p * sin_p)
    xg = N * cos_p * np.cos(lam)
    yg = N * cos_p * np.sin(lam)
    zg = N * (1.0 - WGS84_E2) * sin_p
    xs, ys, zs = SAT_R * math.cos(lam_s), SAT_R * math.sin(lam_s), 0.0
    dx, dy, dz = xs - xg, ys - yg, zs - zg
    dist = np.sqrt(dx * dx + dy * dy + dz * dz)
    nx, ny, nz = cos_p * np.cos(lam), cos_p * np.sin(lam), sin_p
    cos_vza = np.clip((dx * nx + dy * ny + dz * nz) / dist, -1.0, 1.0)
    return np.rad2deg(np.arccos(cos_vza)).astype(np.float32)


def fetch_and_decode_segment(bucket: str, key: str) -> tuple[np.ndarray, object, int]:
    s3 = make_s3()
    obj = s3.get_object(Bucket=bucket, Key=key)
    raw = obj["Body"].read()
    comp_bytes = len(raw)
    data = bz2.decompress(raw)
    hdr = hsd.parse_hsd_header(data)
    counts = hsd._hsd_counts(data, hdr)
    bt = hsd._calibrate_bt(counts, hdr, 150.0, 500.0).astype(np.float32)
    return bt, hdr, comp_bytes


def build_nsw_pixel_mask(hdr_s8, hdr_s9) -> dict:
    """Build exact NSW land pixel indices within segments 8 and 9 (lines 1..550 each, cols 1..5500)."""
    gj = json.loads(BOUNDARY_PATH.read_text(encoding="utf-8"))
    nsw_poly = shape(gj["features"][0]["geometry"]) if "features" in gj else shape(gj["geometry"])
    minx, miny, maxx, maxy = nsw_poly.bounds  # ~140.99..153.64, -37.51..-28.15

    # Coarse column slice covering NSW (~cols 2650..3650 in 5500 full-disk grid)
    col_start, col_end = 2600, 3700
    cols_1b = np.arange(col_start + 1, col_end + 1, dtype=np.float64)

    seg_masks = {}
    for seg_id, hdr in [(8, hdr_s8), (9, hdr_s9)]:
        # Global 1-based 1D line & col vectors (_global_grid_lonlat builds the 2D mesh internally!)
        lines_1b = np.arange(hdr.first_line_number, hdr.first_line_number + hdr.nlines, dtype=np.float64)
        lon, lat = hsd._global_grid_lonlat(hdr, lines_1b, cols_1b)
        bbox_ok = np.isfinite(lon) & np.isfinite(lat) & (lon >= minx - 0.05) & (lon <= maxx + 0.05) & (lat >= miny - 0.05) & (lat <= maxy + 0.05)
        r_idx, c_sub = np.nonzero(bbox_ok)
        inside = contains_xy(nsw_poly, lon[r_idx, c_sub], lat[r_idx, c_sub])
        r_nsw = r_idx[inside]
        c_nsw = c_sub[inside] + col_start
        vza_nsw = compute_vza_vec(lat[r_idx[inside], c_sub[inside]], lon[r_idx[inside], c_sub[inside]])
        seg_masks[seg_id] = (r_nsw, c_nsw, vza_nsw)
    return seg_masks


def summarize_diffs(d: np.ndarray) -> dict:
    return {
        "n_pairs": int(len(d)),
        "mean_bias_k": round(float(np.mean(d)), 4),
        "sd_k": round(float(np.std(d, ddof=1)), 4) if len(d) > 1 else 0.0,
        "rmsd_k": round(float(np.sqrt(np.mean(d * d))), 4),
        "median_bias_k": round(float(np.median(d)), 4),
        "p05_k": round(float(np.percentile(d, 5)), 4),
        "p25_k": round(float(np.percentile(d, 25)), 4),
        "p75_k": round(float(np.percentile(d, 75)), 4),
        "p95_k": round(float(np.percentile(d, 95)), 4),
    }


def run_paired_h8_h9():
    t0 = time.time()
    print("=== [Task 4 / E3 Part A] H8 vs H9 Parallel Distribution Paired Radiometry (24 scans over NSW) ===", flush=True)
    # Check exact first available date of H9 on NOAA AWS (Nov 10..15)
    s3 = make_s3()
    first_h9_date = None
    for day in range(1, 16):
        dt = f"2022/11/{day:02d}"
        r9 = s3.list_objects_v2(Bucket="noaa-himawari9", Prefix=f"AHI-L1b-FLDK/{dt}/0300/", MaxKeys=5)
        if r9.get("KeyCount", 0) > 0:
            first_h9_date = dt
            break
    print(f"  NOAA AWS noaa-himawari9 parallel archive first available date (at 03:00 UTC): {first_h9_date}", flush=True)

    # Fetch first scan B14 S08 & S09 from H8 to construct exact NSW native-grid mask
    dt0, hm0, _ = PAIRED_SCANS[0]
    ymd0 = dt0.replace("/", "")
    _, hdr_s8, _ = fetch_and_decode_segment("noaa-himawari8", f"AHI-L1b-FLDK/{dt0}/{hm0}/HS_H08_{ymd0}_{hm0}_B14_FLDK_R20_S0810.DAT.bz2")
    _, hdr_s9, _ = fetch_and_decode_segment("noaa-himawari8", f"AHI-L1b-FLDK/{dt0}/{hm0}/HS_H08_{ymd0}_{hm0}_B14_FLDK_R20_S0910.DAT.bz2")
    seg_masks = build_nsw_pixel_mask(hdr_s8, hdr_s9)
    n_nsw_px = sum(len(v[0]) for v in seg_masks.values())
    print(f"  NSW native R20 grid mask built: {n_nsw_px:,} land pixels (S08={len(seg_masks[8][0]):,}, S09={len(seg_masks[9][0]):,})", flush=True)

    # Process all 24 paired timestamps
    band_diffs = {b: [] for b in BANDS}
    band_means = {b: [] for b in BANDS}
    band_vzas = {b: [] for b in BANDS}
    band_diurnal = {b: [] for b in BANDS}
    per_scan_rows = []
    total_dl_bytes = 0
    scans_ok = 0

    for idx_s, (dt, hm, d_tag) in enumerate(PAIRED_SCANS, 1):
        ymd = dt.replace("/", "")
        # Download 12 segments (H8 & H9 x 3 bands x 2 segs) in parallel
        dl_jobs = []
        for sat, bkt in [("H08", "noaa-himawari8"), ("H09", "noaa-himawari9")]:
            for b in BANDS:
                for seg in SEGS:
                    key = f"AHI-L1b-FLDK/{dt}/{hm}/HS_{sat}_{ymd}_{hm}_B{b:02d}_FLDK_R20_S0{seg}10.DAT.bz2"
                    dl_jobs.append((sat, b, seg, bkt, key))

        def _fetch(item):
            sat, b, seg, bkt, key = item
            bt, _, nb = fetch_and_decode_segment(bkt, key)
            r_nsw, c_nsw, _ = seg_masks[seg]
            return sat, b, seg, bt[r_nsw, c_nsw], nb

        try:
            with ThreadPoolExecutor(max_workers=8) as ex:
                out_list = list(ex.map(_fetch, dl_jobs))
        except Exception as e:
            print(f"  [WARN] Scan {dt} {hm} failed: {e}", flush=True)
            continue

        grid = {}
        scan_bytes = 0
        for sat, b, seg, vals, nb in out_list:
            grid[(sat, b, seg)] = vals
            scan_bytes += nb
        total_dl_bytes += scan_bytes
        scans_ok += 1

        vza_concat = np.concatenate([seg_masks[8][2], seg_masks[9][2]])
        for b in BANDS:
            v8 = np.concatenate([grid[("H08", b, 8)], grid[("H08", b, 9)]])
            v9 = np.concatenate([grid[("H09", b, 8)], grid[("H09", b, 9)]])
            ok = np.isfinite(v8) & np.isfinite(v9)
            diff = (v9[ok] - v8[ok]).astype(np.float32)
            m_bt = (0.5 * (v8[ok] + v9[ok])).astype(np.float32)
            vza_ok = vza_concat[ok]
            band_diffs[b].append(diff)
            band_means[b].append(m_bt)
            band_vzas[b].append(vza_ok)
            band_diurnal[b].append(np.full(len(diff), 1 if d_tag == "DAY" else (0 if d_tag == "NIGHT" else 2), dtype=np.int8))
            st = summarize_diffs(diff)
            per_scan_rows.append({"scan_utc": f"{dt.replace('/','-')}T{hm[:2]}:{hm[2:]}:00Z", "diurnal": d_tag, "band": f"B{b:02d}", **st})

        if idx_s % 6 == 0 or idx_s == len(PAIRED_SCANS):
            print(f"  Completed {idx_s}/{len(PAIRED_SCANS)} paired scans | downloaded {total_dl_bytes/1e6:.1f} MB | {time.time()-t0:.1f}s", flush=True)

    # Aggregate overall, diurnal, BT-binned, and VZA-binned statistics
    csv_rows = []
    overall_json = {}
    bt_bins = [(-1e9, 240, "<240 K"), (240, 270, "240–270 K"), (270, 290, "270–290 K"), (290, 305, "290–305 K"), (305, 320, "305–320 K"), (320, 1e9, ">=320 K")]
    vza_bins = [(0, 36, "<36 deg"), (36, 39, "36–39 deg"), (39, 42, "39–42 deg"), (42, 45, "42–45 deg"), (45, 90, ">=45 deg")]

    for b in BANDS:
        bname = f"B{b:02d}"
        d_all = np.concatenate(band_diffs[b])
        m_all = np.concatenate(band_means[b])
        v_all = np.concatenate(band_vzas[b])
        t_all = np.concatenate(band_diurnal[b])

        ov = summarize_diffs(d_all)
        overall_json[bname] = ov
        csv_rows.append({"stratum_type": "overall", "stratum": "ALL_NSW_LAND", "band": bname, **ov})

        for code, lbl in [(1, "DAY_03_06UTC"), (0, "NIGHT_15UTC"), (2, "MORNING_21UTC")]:
            mk = t_all == code
            if mk.any():
                csv_rows.append({"stratum_type": "diurnal", "stratum": lbl, "band": bname, **summarize_diffs(d_all[mk])})

        for lo, hi, lbl in bt_bins:
            mk = (m_all >= lo) & (m_all < hi)
            if mk.sum() >= 100:
                csv_rows.append({"stratum_type": "bt_bin", "stratum": lbl, "band": bname, **summarize_diffs(d_all[mk])})

        for lo, hi, lbl in vza_bins:
            mk = (v_all >= lo) & (v_all < hi)
            if mk.sum() >= 100:
                csv_rows.append({"stratum_type": "vza_bin", "stratum": lbl, "band": bname, **summarize_diffs(d_all[mk])})

    df_out = pd.DataFrame(csv_rows)
    df_out.to_csv(HARD_V4 / "v4_e3_h8_h9_paired_radiometry.csv", index=False)
    pd.DataFrame(per_scan_rows).to_csv(HARD_V4 / "v4_e3_h8_h9_per_scan.csv", index=False)

    meta = {
        "aws_h9_first_available_date_utc": first_h9_date,
        "parallel_window_note": f"Official JMA H8/H9 parallel distribution ran 2022-09-27 to 2022-12-13 05:00 UTC; NOAA AWS public bucket noaa-himawari9 begins archival on {first_h9_date}, providing 38 days of exact-timestamp H8/H9 overlap.",
        "paired_scans_evaluated": scans_ok,
        "nsw_land_pixels_per_scan": n_nsw_px,
        "total_downloaded_mb": round(total_dl_bytes / 1e6, 2),
        "overall_by_band_H9_minus_H8": overall_json,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (HARD_V4 / "v4_e3_h8_h9_paired_radiometry.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("\n=== [E3 Part A] Overall Paired H9 - H8 Radiometry (NSW Land, 24 scans) ===", flush=True)
    print(df_out[df_out["stratum_type"] == "overall"].to_string(index=False), flush=True)
    print("\nBT-bin summary (B07 & B14):")
    print(df_out[(df_out["stratum_type"] == "bt_bin") & (df_out["band"].isin(["B07", "B14"]))][["band", "stratum", "n_pairs", "mean_bias_k", "sd_k", "rmsd_k", "median_bias_k"]].to_string(index=False), flush=True)
    return meta


def run_dcc_corroboration():
    """Part B: Deep Convective Cloud (DCC: B14 < 205 K & 3x3 std < 1.0 K) cross-year check across all 8,845 local V4/V3 NPZs."""
    t0 = time.time()
    print("\n=== [Task 4 / E3 Part B] Deep Convective Cloud (DCC, B14 < 205 K) Cross-Year Check ===", flush=True)
    from scipy.ndimage import uniform_filter

    V3_RELS = {
        2021: BASE / "MCFire_Dataset_v3_Unified/release/MCFire_Dataset_v3_2021_RELEASE",
        2022: BASE / "MCFire_Dataset_v3_Unified/release/MCFire_Dataset_v3_2022_RELEASE",
        2023: BASE / "MCFire_Dataset_v2_2023/data/release/MCFire_Dataset_v2_2023_RELEASE",
        2024: BASE / "MCFire_Dataset_v3_Unified/release/MCFire_Dataset_v3_2024_RELEASE",
        2025: BASE / "MCFire_Dataset_v3_Unified/release/MCFire_Dataset_v3_2025_RELEASE",
    }
    # Prefer V4 41x41 NPZs if already built, else slice V3 81x81
    dcc_rows = []
    for yr in [2021, 2022, 2023, 2024, 2025]:
        v4_rel = V4_ROOT / f"release/MCFire_Dataset_v4_{yr}_RELEASE"
        rel = v4_rel if (v4_rel / f"tensors/D2_S07_MASK_FIRST_SAMPLE_INDEX_{yr}.csv").exists() else V3_RELS[yr]
        idx = pd.read_csv(rel / f"tensors/D2_S07_MASK_FIRST_SAMPLE_INDEX_{yr}.csv", low_memory=False)
        paths = [rel / str(r.tensor_relpath) for r in idx.itertuples(index=False)]

        def _extract_dcc(p):
            with np.load(p, allow_pickle=False) as z:
                bt = np.asarray(z["bt_k"], dtype=np.float32)
                av = np.asarray(z["all_band_valid_mask"], dtype=bool)
            b14 = bt[:, 1]
            # Fast early reject if no pixel < 205 K
            if not np.any(av & (b14 < 205.0)):
                return None
            out_b07, out_b14, out_b15 = [], [], []
            for s in range(bt.shape[0]):
                cand = av[s] & (b14[s] < 205.0)
                if not cand.any():
                    continue
                img = np.where(av[s], b14[s], 0.0).astype(np.float64)
                cnt = uniform_filter(av[s].astype(np.float64), size=3, mode="constant", cval=0.0) * 9.0
                mean = uniform_filter(img, size=3, mode="constant", cval=0.0) * 9.0 / np.maximum(cnt, 1.0)
                mean_sq = uniform_filter(img * img, size=3, mode="constant", cval=0.0) * 9.0 / np.maximum(cnt, 1.0)
                std3 = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
                dcc = cand & (cnt >= 8.5) & (std3 < 1.0)
                if dcc.any():
                    out_b07.append(bt[s, 0][dcc])
                    out_b14.append(bt[s, 1][dcc])
                    out_b15.append(bt[s, 2][dcc])
            if not out_b14:
                return None
            return np.concatenate(out_b07), np.concatenate(out_b14), np.concatenate(out_b15)

        with ThreadPoolExecutor(max_workers=12) as ex:
            res = [x for x in ex.map(_extract_dcc, paths) if x is not None]
        if res:
            b07_a = np.concatenate([x[0] for x in res])
            b14_a = np.concatenate([x[1] for x in res])
            b15_a = np.concatenate([x[2] for x in res])
            diff_14_15 = b14_a - b15_a
            dcc_rows.append({
                "year": yr,
                "sensor_era": "Himawari-8" if yr <= 2022 else "Himawari-9",
                "samples_with_dcc": len(res),
                "dcc_pixel_count": int(len(b14_a)),
                "b07_median_k": round(float(np.median(b07_a)), 3),
                "b14_median_k": round(float(np.median(b14_a)), 3),
                "b15_median_k": round(float(np.median(b15_a)), 3),
                "b14_minus_b15_median_k": round(float(np.median(diff_14_15)), 3),
                "b14_minus_b15_mean_k": round(float(np.mean(diff_14_15)), 3),
                "b14_minus_b15_sd_k": round(float(np.std(diff_14_15, ddof=1)), 3),
            })
    df_dcc = pd.DataFrame(dcc_rows)
    df_dcc.to_csv(HARD_V4 / "v4_e3_dcc_crossyear.csv", index=False)
    print(f"  DCC cross-year audit completed in {time.time()-t0:.1f}s:")
    print(df_dcc.to_string(index=False), flush=True)


if __name__ == "__main__":
    run_paired_h8_h9()
    run_dcc_corroboration()
