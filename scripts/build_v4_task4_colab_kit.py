"""
MCFire v4 — Task 4 (E4b) Zero-Traffic Google Colab Extractor Kit Builder
Packages:
  1. auxiliary_confusers/mcfire_v4_e4b_colab_tasks.zip (< 100 KB):
     - hsd_core.py
     - tasks/confusers_tasks_1000.csv (exact 1,000 stratified RECURRENT_SOURCE + LARGE_COMPLEX events with req_segs)
  2. auxiliary_confusers/MCFire_v4_E4b_Confusers_Colab.ipynb:
     - 100% proven v2.2 full bz2.decompress + hsd_core decoding + direct V4 native 41x41 crop
       + exact NOAA solar_zenith_deg, solar_azimuth_deg, satellite_zenith_deg [19] arrays
       + every-300-scans Google Drive checkpointing -> saves 5 annual ZIPs (~20 MB each, ~96 MB total)
       to Google Drive MyDrive/MCFire_v4_E4b_Colab/ with ZERO user proxy bandwidth!
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(r"E:\Fire\标签制作\MCFire_Dataset_v2")
V4_ROOT = BASE / "MCFire_Dataset_v4_Unified"
AUX_DIR = V4_ROOT / "auxiliary_confusers"
HSD_CORE = BASE / "MCFire_Dataset_v3_Unified/publish_packages/github_v3_reproducibility/src/hsd_core.py"


def determine_nsw_req_segs(lat: float) -> str:
    # Himawari R20 10-segment FLDK over NSW:
    # Segment 8 covers ~lines 3851..4400 (~lat -23.5 to -33.8), Segment 9 covers ~lines 4401..4950 (~lat -33.8 to -46.5).
    # Boundary is near lat -33.5..-34.2; request both 8,9 near boundary [-35.5, -32.0] for 100% safety!
    if lat > -32.0:
        return "8"
    if lat < -35.5:
        return "9"
    return "8,9"


def main():
    df = pd.read_csv(AUX_DIR / "auxiliary_confusers_manifest_1000.csv")
    df["ref_epoch"] = [int(pd.Timestamp(t).timestamp()) for t in df["reference_time_utc"]]
    df["req_segs"] = [determine_nsw_req_segs(float(lat)) for lat in df["sample_lat"]]

    tasks_csv = AUX_DIR / "_confusers_tasks_1000.csv"
    df.to_csv(tasks_csv, index=False)

    zip_path = AUX_DIR / "mcfire_v4_e4b_colab_tasks.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(HSD_CORE, arcname="hsd_core.py")
        zf.write(tasks_csv, arcname="tasks/confusers_tasks_1000.csv")
    tasks_csv.unlink(missing_ok=True)

    # Build clean Colab notebook
    cell_md = (
        "# MCFire v4 — E4b Auxiliary Confusers Cloud Extractor (1,000 Held High-Risk Events -> Native 41x41 V4 NPZ)\n\n"
        "- **0 本地代理流量**：全部 NOAA AWS Himawari-8/9 R20 HSD 下载与解码均在 Google Colab 云端完成，最终仅需从 Google Drive 下载 5 个压缩包（合计约 **~96 MB**）；\n"
        "- **100% V4 规范**：直接输出原生 `41 × 41` 张量 + `solar_zenith_deg` / `solar_azimuth_deg` / `satellite_zenith_deg` (`float32 [19]`)，并附带 `aux_label ∈ {RECURRENT_SOURCE, LARGE_COMPLEX}` 与 `hard_pool_flag = True`；\n"
        "- **每 300 景自动断点保存至 Google Drive**（`MyDrive/MCFire_v4_E4b_Colab/`），断连重跑自动续传。\n"
    )

    cell1 = """# Cell 1: Install dependencies & mount Google Drive
!pip install -q boto3 pyproj
from google.colab import drive
drive.mount('/content/drive')

from pathlib import Path
DRIVE_DIR = Path('/content/drive/MyDrive/MCFire_v4_E4b_Colab')
DRIVE_DIR.mkdir(parents=True, exist_ok=True)
print('Google Drive output folder ready:', DRIVE_DIR)
for p in sorted(DRIVE_DIR.glob('*.zip')):
    print(f'  [{p.name}] {p.stat().st_size/1e6:.2f} MB')
"""

    cell2 = """# Cell 2: Locate or upload mcfire_v4_e4b_colab_tasks.zip (< 100 KB) and unzip
import shutil, zipfile
from pathlib import Path
import pandas as pd

WORK = Path('/content/mcfire_v4_e4b_work')
WORK.mkdir(parents=True, exist_ok=True)
ZIP_IN_DRIVE = DRIVE_DIR / 'mcfire_v4_e4b_colab_tasks.zip'
ZIP_LOCAL = Path('/content/mcfire_v4_e4b_colab_tasks.zip')

if ZIP_IN_DRIVE.exists():
    task_zip = ZIP_IN_DRIVE
elif ZIP_LOCAL.exists():
    task_zip = ZIP_LOCAL
else:
    from google.colab import files
    print('Please upload mcfire_v4_e4b_colab_tasks.zip from your PC:')
    uploaded = files.upload()
    fname = next(iter(uploaded.keys()))
    task_zip = Path('/content') / fname
    shutil.copy2(task_zip, ZIP_IN_DRIVE)

with zipfile.ZipFile(task_zip) as zf:
    zf.extractall(WORK)

df_all = pd.read_csv(WORK / 'tasks/confusers_tasks_1000.csv')
print(f'Loaded {len(df_all)} confuser tasks:')
print(df_all.groupby(['year', 'aux_label']).size().unstack(fill_value=0))
"""

    cell3 = r"""# Cell 3: Extract all 5 years of auxiliary_confusers (native 41x41 V4 NPZ + solar/sat geometry) with Drive checkpointing
import bz2, hashlib, math, shutil, sys, threading, time, zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import ClientError

sys.path.insert(0, str(WORK))
import hsd_core as hsd

H09_SWITCH_EPOCH = int(pd.Timestamp('2022-12-13T05:00:00Z').timestamp())
OFFSETS_MIN = np.arange(-180, 1, 10, dtype=np.int16)
EXPECTED_BANDS = (7, 14, 15)
BAND_NAMES = np.asarray(['B07', 'B14', 'B15'], dtype='<U3')
HALF_WIDTH = 20
PATCH_SIZE = 41
CORE_KM, BG_INNER_KM, BG_OUTER_KM, CONTEXT_KM, EXTRACTION_KM = 5.0, 10.0, 30.0, 30.0, 35.0
MIN_BT_K, MAX_BT_K = 150.0, 500.0

SUB_SAT_LON_DEG = 140.7
WGS84_A_KM = 6378.137
WGS84_B_KM = 6356.752314245
WGS84_E2 = 1.0 - (WGS84_B_KM ** 2) / (WGS84_A_KM ** 2)
SAT_RADIUS_KM = WGS84_A_KM + 35786.0

def compute_solar_geometry_noaa(lat_deg, lon_deg, epoch_s):
    epoch_f = np.asarray(epoch_s, dtype=np.float64)
    jd = epoch_f / 86400.0 + 2440587.5
    T = (jd - 2451545.0) / 36525.0
    L0 = (280.46646 + T * (36000.76983 + 0.0003032 * T)) % 360.0
    M = 357.52911 + T * (35999.05029 - 0.0001537 * T)
    M_rad = np.deg2rad(M)
    e = 0.016708634 - T * (0.000042037 + 0.0000001267 * T)
    C = (np.sin(M_rad) * (1.914602 - T * (0.004817 + 0.000014 * T))
         + np.sin(2.0 * M_rad) * (0.019993 - 0.000101 * T)
         + np.sin(3.0 * M_rad) * 0.000289)
    omega = 125.04 - 1934.136 * T
    lam = (L0 + C) - 0.00569 - 0.00478 * np.sin(np.deg2rad(omega))
    eps0 = 23.0 + (26.0 + ((21.448 - T * (46.815 + T * (0.00059 - T * 0.001813))) / 60.0)) / 60.0
    eps = eps0 + 0.00256 * np.cos(np.deg2rad(omega))
    eps_rad, lam_rad, L0_rad = np.deg2rad(eps), np.deg2rad(lam), np.deg2rad(L0)
    decl = np.arcsin(np.sin(eps_rad) * np.sin(lam_rad))
    y_var = np.tan(eps_rad / 2.0) ** 2
    eot_min = 4.0 * np.rad2deg(
        y_var * np.sin(2.0 * L0_rad) - 2.0 * e * np.sin(M_rad)
        + 4.0 * e * y_var * np.sin(M_rad) * np.cos(2.0 * L0_rad)
        - 0.5 * (y_var ** 2) * np.sin(4.0 * L0_rad) - 1.25 * (e ** 2) * np.sin(2.0 * M_rad)
    )
    utc_minutes = (epoch_f % 86400.0) / 60.0
    true_solar_time_min = (utc_minutes + eot_min + 4.0 * float(lon_deg)) % 1440.0
    ha_rad = np.deg2rad(true_solar_time_min / 4.0 - 180.0)
    phi = math.radians(float(lat_deg))
    sin_phi, cos_phi = math.sin(phi), math.cos(phi)
    sin_dec, cos_dec = np.sin(decl), np.cos(decl)
    cos_ha, sin_ha = np.cos(ha_rad), np.sin(ha_rad)
    sza_deg = np.rad2deg(np.arccos(np.clip(sin_phi * sin_dec + cos_phi * cos_dec * cos_ha, -1.0, 1.0)))
    saz_deg = np.rad2deg(np.arctan2(-cos_dec * sin_ha, cos_phi * sin_dec - sin_phi * cos_dec * cos_ha)) % 360.0
    return sza_deg.astype(np.float32), saz_deg.astype(np.float32)

def compute_satellite_zenith_geostationary(lat_deg, lon_deg):
    phi, lam, lam_s = math.radians(float(lat_deg)), math.radians(float(lon_deg)), math.radians(SUB_SAT_LON_DEG)
    sin_p, cos_p = math.sin(phi), math.cos(phi)
    N = WGS84_A_KM / math.sqrt(1.0 - WGS84_E2 * sin_p * sin_p)
    xg, yg, zg = N * cos_p * math.cos(lam), N * cos_p * math.sin(lam), N * (1.0 - WGS84_E2) * sin_p
    xs, ys, zs = SAT_RADIUS_KM * math.cos(lam_s), SAT_RADIUS_KM * math.sin(lam_s), 0.0
    dx, dy, dz = xs - xg, ys - yg, zs - zg
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    cos_vza = max(-1.0, min(1.0, (dx * cos_p * math.cos(lam) + dy * cos_p * math.sin(lam) + dz * sin_p) / dist))
    return float(math.degrees(math.acos(cos_vza)))

_TLS = threading.local()
_GEOM_LOCK = threading.Lock()
_GEOM_CACHE = {}

def get_s3():
    if not hasattr(_TLS, 's3'):
        _TLS.s3 = boto3.client(
            's3', region_name='us-east-1',
            config=Config(signature_version=UNSIGNED, max_pool_connections=40, connect_timeout=15, read_timeout=45, retries={'max_attempts': 4, 'mode': 'standard'}),
        )
    return _TLS.s3

def get_sample_geom(sample_id, lon, lat, ref_hdr):
    ev_line, ev_col = hsd._latlon_to_global_pixel(lon, lat, ref_hdr)
    cl, cc = int(np.rint(ev_line)), int(np.rint(ev_col))
    key = (sample_id, cl, cc, round(ref_hdr.sub_lon, 4), int(ref_hdr.cfac), int(ref_hdr.lfac), round(ref_hdr.coff, 3), round(ref_hdr.loff, 3))
    cached = _GEOM_CACHE.get(key)
    if cached is not None:
        return cached
    gl = np.arange(cl - HALF_WIDTH, cl + HALF_WIDTH + 1, dtype=np.int32)
    gc = np.arange(cc - HALF_WIDTH, cc + HALF_WIDTH + 1, dtype=np.int32)
    lon_g, lat_g = hsd._global_grid_lonlat(ref_hdr, gl, gc)
    dist = hsd._haversine_km(lat, lon, lat_g, lon_g).astype(np.float32)
    ext = np.isfinite(dist) & (dist <= EXTRACTION_KM)
    ctx = np.isfinite(dist) & (dist <= CONTEXT_KM)
    core = np.isfinite(dist) & (dist <= CORE_KM)
    bg = np.isfinite(dist) & (dist >= BG_INNER_KM) & (dist <= BG_OUTER_KM)
    val = (gl, gc, dist, ext, ctx, core, bg)
    with _GEOM_LOCK:
        if len(_GEOM_CACHE) > 25000:
            _GEOM_CACHE.clear()
        _GEOM_CACHE[key] = val
    return val

def fetch_hsd_ram(platform, slot_epoch, band, seg):
    ts = pd.Timestamp(slot_epoch, unit='s', tz='UTC')
    bucket = 'noaa-himawari8' if platform == 'H08' else 'noaa-himawari9'
    key = f'AHI-L1b-FLDK/{ts.year:04d}/{ts.month:02d}/{ts.day:02d}/{ts.hour:02d}{ts.minute:02d}/HS_{platform}_{ts.year:04d}{ts.month:02d}{ts.day:02d}_{ts.hour:02d}{ts.minute:02d}_B{band:02d}_FLDK_R20_S{seg:02d}10.DAT.bz2'
    client = get_s3()
    for attempt in range(4):
        try:
            raw = client.get_object(Bucket=bucket, Key=key)['Body'].read()
            return 'FOUND', bz2.decompress(raw)
        except ClientError as exc:
            code = exc.response.get('Error', {}).get('Code', '')
            if code in {'NoSuchKey', '404', 'NotFound'}:
                return 'NOT_FOUND', None
            if attempt == 3:
                return f'ERR:{code}', None
            time.sleep(1.2 * (attempt + 1))
        except Exception as exc:
            if attempt == 3:
                return f'ERR:{type(exc).__name__}', None
            time.sleep(1.2 * (attempt + 1))
    return 'ERR:UNK', None

def check_elig(sv):
    if int(sv.sum()) < 18 or not bool(sv[-1]) or int(sv[-3:].sum()) < 2:
        return False
    run = 0
    for v in sv:
        if not bool(v):
            run += 1
            if run > 1:
                return False
        else:
            run = 0
    return True

def process_scan(platform, slot_epoch, tasks, patch_dir):
    pending = [(t, patch_dir / f"{t['sample_id']}_s{t['slot_index']:02d}.npz") for t in tasks if not (patch_dir / f"{t['sample_id']}_s{t['slot_index']:02d}.npz").exists()]
    if not pending:
        return len(tasks), 0, 0, 0, []
    needed_segs = sorted({seg for t, _ in pending for seg in t['req_segs']})
    seg_data, seg_status = {}, {}
    for seg in needed_segs:
        st14, b14 = fetch_hsd_ram(platform, slot_epoch, 14, seg)
        if st14 != 'FOUND' or b14 is None:
            seg_status[seg] = st14; continue
        st07, b07 = fetch_hsd_ram(platform, slot_epoch, 7, seg)
        if st07 != 'FOUND' or b07 is None:
            seg_status[seg] = st07; continue
        st15, b15 = fetch_hsd_ram(platform, slot_epoch, 15, seg)
        if st15 != 'FOUND' or b15 is None:
            seg_status[seg] = st15; continue
        try:
            seg_data[seg] = {7: (hsd.parse_hsd_header(b07), b07), 14: (hsd.parse_hsd_header(b14), b14), 15: (hsd.parse_hsd_header(b15), b15)}
            seg_status[seg] = 'FOUND'
        except Exception as exc:
            seg_status[seg] = f'DEC:{type(exc).__name__}'
    ok = miss = err = 0
    written_files = []
    for t, out_p in pending:
        t_segs = t['req_segs']
        if not all(seg_status.get(s) == 'FOUND' for s in t_segs):
            st_msg = ','.join(f'S{s}:{seg_status.get(s)}' for s in t_segs)
            np.savez(out_p, slot_valid=np.asarray(False, dtype=bool), status=np.asarray(st_msg))
            written_files.append(out_p)
            if any(str(seg_status.get(s, '')).startswith(('ERR:', 'DEC:')) for s in t_segs):
                err += 1
            else:
                miss += 1
            continue
        try:
            ref_hdr = seg_data[t_segs[0]][14][0]
            gl, gc, dist, ext, ctx, core, bg = get_sample_geom(t['sample_id'], t['lon'], t['lat'], ref_hdr)
            bt = np.full((3, PATCH_SIZE, PATCH_SIZE), np.nan, dtype=np.float64)
            for seg in t_segs:
                h14 = seg_data[seg][14][0]
                s0, s1 = int(h14.first_line_number), int(h14.first_line_number) + int(h14.nlines) - 1
                ov0, ov1 = max(int(gl.min()), s0), min(int(gl.max()), s1)
                if ov0 > ov1:
                    continue
                lr0, lr1 = ov0 - s0, ov1 - s0 + 1
                c0, c1 = int(gc.min()) - 1, int(gc.max())
                dr0, dr1 = ov0 - int(gl.min()), ov1 - int(gl.min()) + 1
                for bi, band in enumerate(EXPECTED_BANDS):
                    hb, rb = seg_data[seg][band]
                    cnt = hsd._hsd_counts(rb, hb)[lr0:lr1, c0:c1]
                    bt[bi, dr0:dr1, :] = hsd._calibrate_bt(cnt, hb, min_bt=MIN_BT_K, max_bt=MAX_BT_K)
            bt[:, ~ext] = np.nan
            av = np.all(np.isfinite(bt), axis=0)
            phys_ok = (int((av & core).sum()) >= 1) and (int((av & bg).sum()) >= 1)
            np.savez(
                out_p, slot_valid=np.asarray(phys_ok, dtype=bool),
                status=np.asarray('OK' if phys_ok else 'SPATIAL_FAIL'),
                bt_k=bt.astype(np.float32), distance_km=dist,
                core_5km_mask=core, background_10_30km_mask=bg,
                context_30km_mask=ctx, extraction_35km_mask=ext,
            )
            written_files.append(out_p)
            if phys_ok: ok += 1
            else: miss += 1
        except Exception as exc:
            np.savez(out_p, slot_valid=np.asarray(False, dtype=bool), status=np.asarray(f'SLICE_ERR:{type(exc).__name__}:{exc}'))
            written_files.append(out_p)
            err += 1
    return len(tasks) - len(pending), ok, miss, err, written_files

def flush_checkpoint(ckpt_dir, part_idx, files_to_save):
    if not files_to_save:
        return
    tmp_p = WORK / f'_ckpt_part_{part_idx:04d}.zip'
    dst_p = ckpt_dir / f'part_{part_idx:04d}.zip'
    with zipfile.ZipFile(tmp_p, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for p in files_to_save:
            if p.exists():
                zf.write(p, arcname=p.name)
    shutil.move(str(tmp_p), str(dst_p))

def run_year(year, workers=24, ckpt_every_scans=300):
    out_zip = DRIVE_DIR / f'mcfire_v4_aux_confusers_{year}.zip'
    if out_zip.exists() and out_zip.stat().st_size > 10000:
        print(f'[{year}] Output ZIP already exists in Drive ({out_zip.stat().st_size/1e6:.2f} MB) -> SKIPPING!')
        return
    df = df_all[df_all['year'] == year].copy()
    patch_dir = WORK / f'patches_{year}'
    patch_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = DRIVE_DIR / f'ckpt_{year}'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    existing_parts = sorted(ckpt_dir.glob('part_*.zip'))
    if existing_parts:
        for zp in existing_parts:
            try:
                with zipfile.ZipFile(zp) as zf:
                    zf.extractall(patch_dir)
            except Exception as exc:
                print(f'  [{year}] Warning: corrupted ckpt {zp.name} ignored ({exc})')
        print(f'[{year}] Restored {len(list(patch_dir.glob("*.npz"))):,} patches from {len(existing_parts)} Drive checkpoints!')
    next_part_idx = (max(int(p.stem.split('_')[1]) for p in existing_parts) + 1) if existing_parts else 1

    scan_groups = {}
    for r in df.itertuples(index=False):
        segs = tuple(int(x) for x in str(r.req_segs).split(','))
        term_ep = (int(r.ref_epoch) // 600) * 600
        for si, off in enumerate(OFFSETS_MIN):
            sep = int(term_ep + int(off) * 60)
            plat = 'H08' if sep < H09_SWITCH_EPOCH else 'H09'
            scan_groups.setdefault((plat, sep), []).append({
                'sample_id': str(r.sample_id), 'slot_index': si,
                'lon': float(r.sample_lon), 'lat': float(r.sample_lat), 'req_segs': segs,
            })

    pending_items, skipped_scans = [], 0
    for (pl, se), ts in scan_groups.items():
        if all((patch_dir / f"{t['sample_id']}_s{t['slot_index']:02d}.npz").exists() for t in ts):
            skipped_scans += 1
        else:
            pending_items.append(((pl, se), ts))
    print(f'\n=== [{year}] Confusers={len(df)} | Unique scans={len(scan_groups):,} | Done={skipped_scans:,} | Remaining={len(pending_items):,} ({workers} workers) ===')

    if pending_items:
        tested_ok = False
        new_files_buf = []
        done = ok_t = miss_t = err_t = 0
        start_idx = 0
        for idx in range(min(10, len(pending_items))):
            (pl, se), ts = pending_items[idx]
            _, o, m, e, wfiles = process_scan(pl, se, ts, patch_dir)
            done += 1; ok_t += o; miss_t += m; err_t += e
            new_files_buf.extend(wfiles)
            start_idx = idx + 1
            if e > 0:
                with np.load(wfiles[0], allow_pickle=False) as d_err:
                    raise RuntimeError(f'[{year}] SELF-TEST ERROR: {d_err["status"].item()}')
            if o > 0:
                with np.load(wfiles[0], allow_pickle=False) as d_ok:
                    bt0 = d_ok['bt_k']
                    print(f'  [SELF-TEST PASSED!] ok={o}, err=0 | {wfiles[0].stem} center BT: B07={bt0[0,20,20]:.1f} K, B14={bt0[1,20,20]:.1f} K, B15={bt0[2,20,20]:.1f} K')
                tested_ok = True
                break
        if not tested_ok:
            raise RuntimeError(f'[{year}] SELF-TEST FAILED!')
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(process_scan, pl, se, ts, patch_dir) for (pl, se), ts in pending_items[start_idx:]]
            for fut in as_completed(futs):
                _, o, m, e, wfiles = fut.result()
                done += 1; ok_t += o; miss_t += m; err_t += e
                if wfiles:
                    new_files_buf.extend(wfiles)
                if done % ckpt_every_scans == 0 or done == len(pending_items):
                    flush_checkpoint(ckpt_dir, next_part_idx, new_files_buf)
                    next_part_idx += 1
                    new_files_buf.clear()
                    rate = (done - start_idx) / max(time.time() - t0, 1e-6)
                    eta = (len(pending_items) - done) / max(rate, 1e-6) / 60.0
                    tot_done = skipped_scans + done
                    print(f'  [{year}] {tot_done}/{len(scan_groups)} ({tot_done/len(scan_groups)*100:.1f}%) | ok={ok_t} miss={miss_t} err={err_t} | {rate:.2f} scans/s | ETA {eta:.1f} min [Drive ckpt]')

    # Assemble native 41x41 V4 NPZs with solar/satellite geometry scalars
    npz_dir = WORK / f'final_npz_{year}'
    npz_dir.mkdir(parents=True, exist_ok=True)
    kept = excl = 0
    for r in df.itertuples(index=False):
        sid = str(r.sample_id)
        term_ep = (int(r.ref_epoch) // 600) * 600
        slot_eps = (term_ep + OFFSETS_MIN.astype(np.int64) * 60).astype(np.int64)
        sv = np.zeros(19, dtype=bool)
        bt = np.full((19, 3, PATCH_SIZE, PATCH_SIZE), np.nan, dtype=np.float32)
        dist = np.full((19, PATCH_SIZE, PATCH_SIZE), np.nan, dtype=np.float32)
        core = np.zeros((19, PATCH_SIZE, PATCH_SIZE), dtype=bool)
        bg = np.zeros((19, PATCH_SIZE, PATCH_SIZE), dtype=bool)
        ctx = np.zeros((19, PATCH_SIZE, PATCH_SIZE), dtype=bool)
        ext = np.zeros((19, PATCH_SIZE, PATCH_SIZE), dtype=bool)
        for si in range(19):
            pp = patch_dir / f'{sid}_s{si:02d}.npz'
            if not pp.exists():
                continue
            with np.load(pp, allow_pickle=False) as d:
                if bool(d['slot_valid'].item()):
                    sv[si] = True
                    bt[si] = d['bt_k']; dist[si] = d['distance_km']
                    core[si] = d['core_5km_mask']; bg[si] = d['background_10_30km_mask']
                    ctx[si] = d['context_30km_mask']; ext[si] = d['extraction_35km_mask']
        if not check_elig(sv):
            excl += 1; continue
        bv = np.isfinite(bt); av = np.all(bv, axis=1)
        sza, saz = compute_solar_geometry_noaa(float(r.sample_lat), float(r.sample_lon), slot_eps)
        vza = np.full(19, compute_satellite_zenith_geostationary(float(r.sample_lat), float(r.sample_lon)), dtype=np.float32)
        fp = hashlib.sha256(f'v4_aux|{year}|{sid}|{int(r.ref_epoch)}|{sv.tobytes().hex()}'.encode()).hexdigest()
        np.savez_compressed(
            npz_dir / f'{sid}__{fp[:12]}.npz',
            schema_version=np.asarray('S07_v4_AUX_CONFUSER'),
            sample_id=np.asarray(sid), event_id=np.asarray(str(r.event_id)),
            aux_label=np.asarray(str(r.aux_label)), hard_pool_flag=np.asarray(True, dtype=bool),
            reference_time_utc=np.asarray(str(r.reference_time_utc)),
            reference_time_epoch_s=np.asarray(int(r.ref_epoch), dtype=np.int64),
            band_names=BAND_NAMES, slot_index=np.arange(19, dtype=np.int16),
            slot_offset_min=OFFSETS_MIN, slot_time_epoch_s=slot_eps,
            slot_valid_mask=sv, bt_k=bt, band_valid_mask=bv, all_band_valid_mask=av,
            distance_km=dist, core_5km_mask=core, background_10_30km_mask=bg,
            context_30km_mask=ctx, extraction_35km_mask=ext,
            solar_zenith_deg=sza, solar_azimuth_deg=saz, satellite_zenith_deg=vza,
            source_fingerprint_sha256=np.asarray(fp),
        )
        kept += 1
    tmp_zip = WORK / out_zip.name
    with zipfile.ZipFile(tmp_zip, 'w', compression=zipfile.ZIP_STORED) as zf:
        for p in sorted(npz_dir.glob('*.npz')):
            zf.write(p, arcname=p.name)
    shutil.move(str(tmp_zip), str(out_zip))
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    print(f'  [{year}] DONE! Assembled {kept} ready 41x41 NPZs (excluded {excl}) -> {out_zip} ({out_zip.stat().st_size/1e6:.2f} MB)')

for yr in [2021, 2022, 2023, 2024, 2025]:
    run_year(yr, workers=24, ckpt_every_scans=300)
print('\n=== ALL 5 YEARS OF E4b AUXILIARY CONFUSERS COMPLETE! Download the 5 ZIPs from MyDrive/MCFire_v4_E4b_Colab/ ===')
"""

    nb = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.10.0"}},
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": cell_md.splitlines(keepends=True)},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell1.splitlines(keepends=True)},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell2.splitlines(keepends=True)},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell3.splitlines(keepends=True)},
        ],
    }
    nb_path = AUX_DIR / "MCFire_v4_E4b_Confusers_Colab.ipynb"
    nb_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Built Task 4 Colab kit:\n  1. {zip_path} ({zip_path.stat().st_size/1e3:.1f} KB)\n  2. {nb_path}")


if __name__ == "__main__":
    main()
