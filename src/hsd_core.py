from __future__ import annotations

import bz2
import json
import math
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from tqdm import tqdm

# standalone colab mode (no relative import needed)


class S06DError(RuntimeError):
    pass


AWS_REGION = "us-east-1"
EXPECTED_BANDS = (7, 14, 15)
EXPECTED_BAND_NAMES = ("B07", "B14", "B15")
STD_FULL_DISK_LINES = 5500
STD_FULL_DISK_COLUMNS = 5500
STD_TOTAL_SEGMENTS = 10
_THREAD_LOCAL = threading.local()


# =============================================================================
# HSD binary structures
# Reused from the validated Dataset-v1 Step6C1 HSD reader.
# =============================================================================

BASIC_INFO_TYPE = np.dtype([
    ("hblock_number", "u1"),
    ("blocklength", "<u2"),
    ("total_number_of_hblocks", "<u2"),
    ("byte_order", "u1"),
    ("satellite", "S16"),
    ("proc_center_name", "S16"),
    ("observation_area", "S4"),
    ("other_observation_info", "S2"),
    ("observation_timeline", "<u2"),
    ("observation_start_time", "f8"),
    ("observation_end_time", "f8"),
    ("file_creation_time", "f8"),
    ("total_header_length", "<u4"),
    ("total_data_length", "<u4"),
    ("quality_flag1", "u1"),
    ("quality_flag2", "u1"),
    ("quality_flag3", "u1"),
    ("quality_flag4", "u1"),
    ("file_format_version", "S32"),
    ("file_name", "S128"),
    ("spare", "S40"),
])

DATA_INFO_TYPE = np.dtype([
    ("hblock_number", "u1"),
    ("blocklength", "<u2"),
    ("number_of_bits_per_pixel", "<u2"),
    ("number_of_columns", "<u2"),
    ("number_of_lines", "<u2"),
    ("compression_flag_for_data", "u1"),
    ("spare", "S40"),
])

PROJ_INFO_TYPE = np.dtype([
    ("hblock_number", "u1"),
    ("blocklength", "<u2"),
    ("sub_lon", "f8"),
    ("CFAC", "<u4"),
    ("LFAC", "<u4"),
    ("COFF", "f4"),
    ("LOFF", "f4"),
    ("distance_from_earth_center", "f8"),
    ("earth_equatorial_radius", "f8"),
    ("earth_polar_radius", "f8"),
    ("req2_rpol2_req2", "f8"),
    ("rpol2_req2", "f8"),
    ("req2_rpol2", "f8"),
    ("coeff_for_sd", "f8"),
    ("resampling_types", "<i2"),
    ("resampling_size", "<i2"),
    ("spare", "S40"),
])

NAV_INFO_TYPE = np.dtype([
    ("hblock_number", "u1"),
    ("blocklength", "<u2"),
    ("navigation_info_time", "f8"),
    ("SSP_longitude", "f8"),
    ("SSP_latitude", "f8"),
    ("distance_earth_center_to_satellite", "f8"),
    ("nadir_longitude", "f8"),
    ("nadir_latitude", "f8"),
    ("sun_position", "f8", (3,)),
    ("moon_position", "f8", (3,)),
    ("spare", "S40"),
])

CAL_INFO_TYPE = np.dtype([
    ("hblock_number", "u1"),
    ("blocklength", "<u2"),
    ("band_number", "<u2"),
    ("central_wave_length", "f8"),
    ("valid_number_of_bits_per_pixel", "<u2"),
    ("count_value_error_pixels", "<u2"),
    ("count_value_outside_scan_pixels", "<u2"),
    ("gain_count2rad_conversion", "f8"),
    ("offset_count2rad_conversion", "f8"),
])

IRCAL_INFO_TYPE = np.dtype([
    ("c0_rad2tb_conversion", "f8"),
    ("c1_rad2tb_conversion", "f8"),
    ("c2_rad2tb_conversion", "f8"),
    ("c0_tb2rad_conversion", "f8"),
    ("c1_tb2rad_conversion", "f8"),
    ("c2_tb2rad_conversion", "f8"),
    ("speed_of_light", "f8"),
    ("planck_constant", "f8"),
    ("boltzmann_constant", "f8"),
    ("spare", "S40"),
])

SEGMENT_INFO_TYPE = np.dtype([
    ("hblock_number", "u1"),
    ("blocklength", "<u2"),
    ("total_number_of_segments", "u1"),
    ("segment_sequence_number", "u1"),
    ("first_line_number_of_image_segment", "u2"),
    ("spare", "S40"),
])


@dataclass(frozen=True)
class HSDHeader:
    satellite: str
    observation_area: str
    observation_timeline: int
    total_header_length: int
    ncols: int
    nlines: int
    band_number: int
    central_wavelength_um: float
    count_error: int
    count_outside: int
    gain: float
    offset: float
    c0: float
    c1: float
    c2: float
    speed_of_light: float
    planck_constant: float
    boltzmann_constant: float
    sub_lon: float
    cfac: float
    lfac: float
    coff: float
    loff: float
    distance_from_earth_center_km: float
    earth_equatorial_radius_km: float
    earth_polar_radius_km: float
    segment_number: int
    total_segments: int
    first_line_number: int


@dataclass(frozen=True)
class LocalObject:
    object_key: str
    local_file: Path
    remote_size_bytes: int
    band: int
    segment: int
    slot_time_utc: str


@dataclass
class CachedHSD:
    data: bytes
    header: HSDHeader
    compressed_size_bytes: int
    decompressed_size_bytes: int


# =============================================================================
# Generic helpers
# =============================================================================


def _read_qc(path: Path, stage: str) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"{stage} QC report not found:\n{path}")
    with path.open("r", encoding="utf-8") as f:
        report = json.load(f)
    if report.get("status") != "PASS":
        raise S06DError(f"{stage} QC status is not PASS: {report.get('status')}")
    return report


def _require_columns(df: pd.DataFrame, cols: Sequence[str], source: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise S06DError(f"{source} missing required S06D columns: {missing}")


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    return str(value).strip()


def _to_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return _clean_text(value).lower() in {"1", "true", "t", "yes", "y"}


def _timestamp(value: Any) -> pd.Timestamp:
    ts = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(ts):
        raise ValueError(f"Invalid UTC timestamp: {value!r}")
    return pd.Timestamp(ts)


def _timestamp_iso(value: Any) -> str:
    return _timestamp(value).isoformat()


def _decode_bytes(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("ascii", errors="replace").strip("\x00 ")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("ascii", errors="replace").strip("\x00 ")
    return _clean_text(value)


def _safe_float(value: Any, default: float = np.nan) -> float:
    try:
        x = float(value)
        return x if np.isfinite(x) else float(default)
    except Exception:
        return float(default)


def _local_path(raw_root: Path, object_key: str) -> Path:
    # Preserve NOAA object-key hierarchy under the raw cache.
    return raw_root / Path(str(object_key).replace("/", os.sep))


def _atomic_save_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    if tmp.exists():
        try:
            tmp.unlink()
        except OSError:
            pass
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


# =============================================================================
# Anonymous NOAA AWS targeted download with resume
# =============================================================================


def _require_boto3() -> None:
    try:
        import boto3  # noqa: F401
        import botocore  # noqa: F401
    except Exception as exc:
        raise S06DError(
            "S06D requires boto3/botocore. Install with: python -m pip install boto3"
        ) from exc


def _new_s3_client(cfg: dict[str, Any]):
    _require_boto3()
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config

    return boto3.client(
        "s3",
        region_name=AWS_REGION,
        config=Config(
            signature_version=UNSIGNED,
            retries={
                "max_attempts": int(cfg.get("aws_sdk_max_attempts", 4)),
                "mode": "standard",
            },
            connect_timeout=float(cfg.get("connect_timeout_seconds", 20)),
            read_timeout=float(cfg.get("read_timeout_seconds", 120)),
            max_pool_connections=max(16, int(cfg.get("workers", 6)) * 2),
        ),
    )


def _thread_client(cfg: dict[str, Any]):
    client = getattr(_THREAD_LOCAL, "s3", None)
    if client is None:
        client = _new_s3_client(cfg)
        _THREAD_LOCAL.s3 = client
    return client


def _retry_sleep(attempt: int, cfg: dict[str, Any]) -> None:
    base = float(cfg.get("retry_base_seconds", 1.0))
    cap = float(cfg.get("retry_max_seconds", 16.0))
    time.sleep(min(cap, base * (2 ** max(0, attempt - 1))))


def _download_one(
    row: dict[str, Any],
    raw_root: Path,
    bucket: str,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    from botocore.exceptions import BotoCoreError, ClientError

    key = str(row["object_key"])
    explicit_bucket = str(row.get("s3_bucket", "") or "").strip()
    if explicit_bucket:
        object_bucket = explicit_bucket
    elif "HS_H08_" in key:
        object_bucket = str(cfg.get("h08_bucket", "noaa-himawari8"))
    elif "HS_H09_" in key:
        object_bucket = str(cfg.get("h09_bucket", "noaa-himawari9"))
    else:
        object_bucket = bucket
    expected = int(float(row.get("remote_size_bytes", 0) or 0))
    local = _local_path(raw_root, key)
    part = local.with_name(local.name + ".part")
    local.parent.mkdir(parents=True, exist_ok=True)

    if local.exists() and expected > 0 and local.stat().st_size == expected:
        with local.open("rb") as f:
            magic = f.read(3)
        if magic == b"BZh":
            return {
                **row,
                "local_file": str(local),
                "local_size_bytes": int(local.stat().st_size),
                "download_status": "EXISTING_VALID",
                "download_attempts": 0,
                "download_error": "",
            }
        local.unlink(missing_ok=True)

    if local.exists() and (expected <= 0 or local.stat().st_size != expected):
        local.unlink(missing_ok=True)

    if part.exists() and expected > 0 and part.stat().st_size > expected:
        part.unlink(missing_ok=True)

    max_attempts = int(cfg.get("object_max_attempts", 5))
    chunk = int(cfg.get("stream_chunk_bytes", 4 * 1024 * 1024))
    last_error = ""

    for attempt in range(1, max_attempts + 1):
        try:
            start = int(part.stat().st_size) if part.exists() else 0
            if expected > 0 and start == expected:
                os.replace(part, local)
            else:
                kwargs: dict[str, Any] = {"Bucket": object_bucket, "Key": key}
                if start > 0:
                    kwargs["Range"] = f"bytes={start}-"
                response = _thread_client(cfg).get_object(**kwargs)
                mode = "ab" if start > 0 else "wb"
                with part.open(mode) as f:
                    body = response["Body"]
                    while True:
                        block = body.read(chunk)
                        if not block:
                            break
                        f.write(block)
                actual = int(part.stat().st_size)
                if expected > 0 and actual != expected:
                    raise OSError(f"size mismatch after download: {actual} != {expected}")
                os.replace(part, local)

            with local.open("rb") as f:
                magic = f.read(3)
            if magic != b"BZh":
                raise OSError(f"invalid bz2 magic: {magic!r}")

            return {
                **row,
                "s3_bucket": object_bucket,
                "local_file": str(local),
                "local_size_bytes": int(local.stat().st_size),
                "download_status": "RESUMED_DOWNLOADED" if start > 0 else "DOWNLOADED",
                "download_attempts": attempt,
                "download_error": "",
            }
        except (ClientError, BotoCoreError, OSError, TimeoutError, ConnectionError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if hasattr(_THREAD_LOCAL, "s3"):
                try:
                    delattr(_THREAD_LOCAL, "s3")
                except Exception:
                    pass
            if attempt < max_attempts:
                _retry_sleep(attempt, cfg)

    return {
        **row,
        "s3_bucket": object_bucket,
        "local_file": str(local),
        "local_size_bytes": int(local.stat().st_size) if local.exists() else 0,
        "download_status": "DOWNLOAD_ERROR",
        "download_attempts": max_attempts,
        "download_error": last_error,
    }


def _download_scope(
    plan: pd.DataFrame,
    raw_root: Path,
    bucket: str,
    cfg: dict[str, Any],
    checkpoint_path: Path,
) -> pd.DataFrame:
    rows = plan.to_dict("records")
    workers = max(1, int(cfg.get("workers", 6)))
    results: list[dict[str, Any]] = []
    checkpoint_every = max(1, int(cfg.get("checkpoint_every_objects", 100)))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_download_one, r, raw_root, bucket, cfg) for r in rows]
        with tqdm(total=len(futures), desc="S06D HSD download", unit="object") as pbar:
            for fut in as_completed(futures):
                results.append(fut.result())
                pbar.update(1)
                if len(results) % checkpoint_every == 0:
                    pd.DataFrame(results).sort_values(
                        ["slot_time_utc", "band", "segment"], kind="mergesort"
                    ).to_csv(checkpoint_path, index=False, encoding="utf-8-sig")

    out = pd.DataFrame(results).sort_values(
        ["slot_time_utc", "band", "segment"], kind="mergesort"
    ).reset_index(drop=True)
    out.to_csv(checkpoint_path, index=False, encoding="utf-8-sig")
    return out


# =============================================================================
# Validated HSD parsing/calibration/navigation (Dataset-v1 compatible)
# =============================================================================


def _read_one(data: bytes, dtype: np.dtype, offset: int):
    if offset < 0 or offset + dtype.itemsize > len(data):
        raise ValueError(
            f"HSD header read exceeds available bytes: offset={offset}, dtype={dtype.itemsize}, len={len(data)}"
        )
    return np.frombuffer(data, dtype=dtype, count=1, offset=offset)[0]


def _block_length_at(data: bytes, offset: int) -> int:
    if offset + 3 > len(data):
        raise ValueError("Cannot read HSD block length.")
    return int(np.frombuffer(data, dtype="<u2", count=1, offset=offset + 1)[0])


def parse_hsd_header(data: bytes) -> HSDHeader:
    offset = 0
    block1 = _read_one(data, BASIC_INFO_TYPE, offset)
    if int(block1["hblock_number"]) != 1:
        raise ValueError("Invalid HSD block #1.")
    offset += int(block1["blocklength"])

    block2 = _read_one(data, DATA_INFO_TYPE, offset)
    if int(block2["hblock_number"]) != 2:
        raise ValueError("Invalid HSD block #2.")
    offset += int(block2["blocklength"])

    block3 = _read_one(data, PROJ_INFO_TYPE, offset)
    if int(block3["hblock_number"]) != 3:
        raise ValueError("Invalid HSD block #3.")
    offset += int(block3["blocklength"])

    block4 = _read_one(data, NAV_INFO_TYPE, offset)
    if int(block4["hblock_number"]) != 4:
        raise ValueError("Invalid HSD block #4.")
    offset += int(block4["blocklength"])

    block5_offset = offset
    block5 = _read_one(data, CAL_INFO_TYPE, block5_offset)
    if int(block5["hblock_number"]) != 5:
        raise ValueError("Invalid HSD block #5.")
    band_number = int(block5["band_number"])
    if band_number not in EXPECTED_BANDS:
        raise ValueError(f"Unexpected HSD band B{band_number:02d} in S06D.")

    ircal = _read_one(data, IRCAL_INFO_TYPE, block5_offset + CAL_INFO_TYPE.itemsize)
    offset = block5_offset + int(block5["blocklength"])
    block6_len = _block_length_at(data, offset)
    if int(data[offset]) != 6:
        raise ValueError("Invalid HSD block #6.")
    offset += block6_len

    block7 = _read_one(data, SEGMENT_INFO_TYPE, offset)
    if int(block7["hblock_number"]) != 7:
        raise ValueError("Invalid HSD block #7.")

    total_header_length = int(block1["total_header_length"])
    ncols = int(block2["number_of_columns"])
    nlines = int(block2["number_of_lines"])
    if total_header_length + ncols * nlines * 2 > len(data):
        raise ValueError("Decompressed HSD bytes are shorter than header + image data.")

    return HSDHeader(
        satellite=_decode_bytes(block1["satellite"]),
        observation_area=_decode_bytes(block1["observation_area"]),
        observation_timeline=int(block1["observation_timeline"]),
        total_header_length=total_header_length,
        ncols=ncols,
        nlines=nlines,
        band_number=band_number,
        central_wavelength_um=float(block5["central_wave_length"]),
        count_error=int(block5["count_value_error_pixels"]),
        count_outside=int(block5["count_value_outside_scan_pixels"]),
        gain=float(block5["gain_count2rad_conversion"]),
        offset=float(block5["offset_count2rad_conversion"]),
        c0=float(ircal["c0_rad2tb_conversion"]),
        c1=float(ircal["c1_rad2tb_conversion"]),
        c2=float(ircal["c2_rad2tb_conversion"]),
        speed_of_light=float(ircal["speed_of_light"]),
        planck_constant=float(ircal["planck_constant"]),
        boltzmann_constant=float(ircal["boltzmann_constant"]),
        sub_lon=float(block3["sub_lon"]),
        cfac=float(block3["CFAC"]),
        lfac=float(block3["LFAC"]),
        coff=float(block3["COFF"]),
        loff=float(block3["LOFF"]),
        distance_from_earth_center_km=float(block3["distance_from_earth_center"]),
        earth_equatorial_radius_km=float(block3["earth_equatorial_radius"]),
        earth_polar_radius_km=float(block3["earth_polar_radius"]),
        segment_number=int(block7["segment_sequence_number"]),
        total_segments=int(block7["total_number_of_segments"]),
        first_line_number=int(block7["first_line_number_of_image_segment"]),
    )


def _hsd_counts(data: bytes, h: HSDHeader) -> np.ndarray:
    return np.frombuffer(
        data,
        dtype="<u2",
        count=h.nlines * h.ncols,
        offset=h.total_header_length,
    ).reshape(h.nlines, h.ncols)


def _calibrate_bt(counts: np.ndarray, h: HSDHeader, min_bt: float, max_bt: float) -> np.ndarray:
    raw = np.asarray(counts)
    dn = raw.astype(np.float64, copy=True)
    invalid = (raw == h.count_error) | (raw == h.count_outside)
    radiance = dn * h.gain + h.offset
    invalid |= ~np.isfinite(radiance) | (radiance <= 0.0)

    cwl_m = h.central_wavelength_um * 1.0e-6
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        a = (h.planck_constant * h.speed_of_light) / (h.boltzmann_constant * cwl_m)
        b = (
            (2.0 * h.planck_constant * h.speed_of_light ** 2)
            / (radiance * 1.0e6 * cwl_m ** 5)
        ) + 1.0
        te = a / np.log(b)
        bt = h.c0 + h.c1 * te + h.c2 * te ** 2

    bt[invalid] = np.nan
    bt[(bt < float(min_bt)) | (bt > float(max_bt))] = np.nan
    return bt


@lru_cache(maxsize=32)
def _geos_transformers(sub_lon: float, distance_center_km: float, req_km: float, rpol_km: float):
    a = req_km * 1000.0
    b = rpol_km * 1000.0
    sat_h = (distance_center_km - req_km) * 1000.0
    geos = CRS.from_proj4(
        f"+proj=geos +lon_0={sub_lon} +h={sat_h} +a={a} +b={b} +sweep=x +units=m +no_defs"
    )
    fwd = Transformer.from_crs("EPSG:4326", geos, always_xy=True)
    inv = Transformer.from_crs(geos, "EPSG:4326", always_xy=True)
    return fwd, inv, sat_h


def _latlon_to_global_pixel(lon: float, lat: float, h: HSDHeader) -> Tuple[float, float]:
    fwd, _, sat_h = _geos_transformers(
        h.sub_lon,
        h.distance_from_earth_center_km,
        h.earth_equatorial_radius_km,
        h.earth_polar_radius_km,
    )
    x_m, y_m = fwd.transform(float(lon), float(lat))
    if not np.isfinite(x_m) or not np.isfinite(y_m):
        return np.nan, np.nan
    x_deg = math.degrees(x_m / sat_h)
    y_deg = math.degrees(y_m / sat_h)
    col = h.coff + x_deg * h.cfac / 65536.0
    line = h.loff - y_deg * h.lfac / 65536.0
    return float(line), float(col)


def _global_grid_lonlat(h: HSDHeader, lines: np.ndarray, cols: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    _, inv, sat_h = _geos_transformers(
        h.sub_lon,
        h.distance_from_earth_center_km,
        h.earth_equatorial_radius_km,
        h.earth_polar_radius_km,
    )
    line_nums = np.asarray(lines, dtype=float)
    col_nums = np.asarray(cols, dtype=float)
    x_deg = (col_nums - h.coff) * 65536.0 / h.cfac
    y_deg = (line_nums - h.loff) * 65536.0 / h.lfac
    x_m = np.radians(x_deg) * sat_h
    y_m = -np.radians(y_deg) * sat_h
    xx, yy = np.meshgrid(x_m, y_m)
    lon, lat = inv.transform(xx, yy)
    return np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)


def _haversine_km(lat0: float, lon0: float, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    r = 6371.0088
    lat0_r, lon0_r = np.radians(lat0), np.radians(lon0)
    lat_r, lon_r = np.radians(lat), np.radians(lon)
    dlat, dlon = lat_r - lat0_r, lon_r - lon0_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat0_r) * np.cos(lat_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _headers_same_grid(a: HSDHeader, b: HSDHeader, require_same_segment: bool) -> bool:
    exact = [
        (a.ncols, b.ncols),
        (a.nlines, b.nlines),
        (a.total_segments, b.total_segments),
    ]
    if require_same_segment:
        exact += [
            (a.segment_number, b.segment_number),
            (a.first_line_number, b.first_line_number),
        ]
    if any(x != y for x, y in exact):
        return False
    pairs = [
        (a.sub_lon, b.sub_lon), (a.cfac, b.cfac), (a.lfac, b.lfac),
        (a.coff, b.coff), (a.loff, b.loff),
        (a.distance_from_earth_center_km, b.distance_from_earth_center_km),
        (a.earth_equatorial_radius_km, b.earth_equatorial_radius_km),
        (a.earth_polar_radius_km, b.earth_polar_radius_km),
    ]
    return all(np.isclose(x, y, rtol=0.0, atol=1e-6) for x, y in pairs)


class HSDCache:
    def __init__(self, max_objects: int):
        self.max_objects = max(3, int(max_objects))
        self.cache: OrderedDict[str, CachedHSD] = OrderedDict()
        self.header_audit: Dict[str, dict[str, Any]] = {}

    def get(self, obj: LocalObject) -> CachedHSD:
        key = obj.object_key
        if key in self.cache:
            item = self.cache.pop(key)
            self.cache[key] = item
            return item

        if not obj.local_file.exists():
            raise FileNotFoundError(f"Required local HSD is missing: {obj.local_file}")
        compressed_size = int(obj.local_file.stat().st_size)
        if obj.remote_size_bytes > 0 and compressed_size != obj.remote_size_bytes:
            raise OSError(
                f"Compressed HSD size mismatch for {key}: {compressed_size} != {obj.remote_size_bytes}"
            )

        try:
            with bz2.open(obj.local_file, "rb") as f:
                data = f.read()
        except Exception as exc:
            raise OSError(f"bz2 decompression failed for {key}: {exc}") from exc

        header = parse_hsd_header(data)
        if header.band_number != int(obj.band):
            raise ValueError(f"Header band mismatch for {key}: {header.band_number} != {obj.band}")
        if header.segment_number != int(obj.segment):
            raise ValueError(f"Header segment mismatch for {key}: {header.segment_number} != {obj.segment}")
        if header.total_segments != STD_TOTAL_SEGMENTS:
            raise ValueError(f"Unexpected total HSD segments for {key}: {header.total_segments}")

        item = CachedHSD(
            data=data,
            header=header,
            compressed_size_bytes=compressed_size,
            decompressed_size_bytes=len(data),
        )
        self.cache[key] = item
        while len(self.cache) > self.max_objects:
            self.cache.popitem(last=False)

        self.header_audit[key] = {
            "object_key": key,
            "band": int(header.band_number),
            "segment": int(header.segment_number),
            "satellite": header.satellite,
            "observation_area": header.observation_area,
            "observation_timeline": int(header.observation_timeline),
            "ncols": int(header.ncols),
            "nlines": int(header.nlines),
            "first_line_number": int(header.first_line_number),
            "central_wavelength_um": float(header.central_wavelength_um),
            "gain_count2rad": float(header.gain),
            "offset_count2rad": float(header.offset),
            "c0_rad2tb": float(header.c0),
            "c1_rad2tb": float(header.c1),
            "c2_rad2tb": float(header.c2),
            "sub_lon": float(header.sub_lon),
            "compressed_size_bytes": compressed_size,
            "decompressed_size_bytes": len(data),
            "header_parse_status": "PASS",
        }
        return item


# =============================================================================
# Scope selection and extraction task construction
# =============================================================================


def _select_pilot_groups(samples: pd.DataFrame, req: pd.DataFrame, max_groups: int) -> pd.DataFrame:
    x = samples.copy()
    x["sample_id"] = x["sample_id"].astype(str)
    x["split_anchor_group_id"] = x["split_anchor_group_id"].astype(str)
    req = req.copy()
    req["sample_id"] = req["sample_id"].astype(str)
    req["split_anchor_group_id"] = req["split_anchor_group_id"].astype(str)

    grp = (
        x.groupby("split_anchor_group_id", as_index=False)
        .agg(
            eligible_samples=("sample_id", "nunique"),
            fire_samples=("binary_label", lambda s: int(pd.Series(s).eq(1).sum())),
            non_fire_samples=("binary_label", lambda s: int(pd.Series(s).eq(0).sum())),
            reference_month=("reference_month", "first"),
            pool_diversity=("source_pool", lambda s: int(pd.Series(s).astype(str).nunique())),
        )
    )
    obj = (
        req[req["remote_status"].eq("FOUND")]
        .groupby("split_anchor_group_id", as_index=False)["object_key"]
        .nunique()
        .rename(columns={"object_key": "unique_found_objects"})
    )
    grp = grp.merge(obj, on="split_anchor_group_id", how="left")
    grp["unique_found_objects"] = grp["unique_found_objects"].fillna(0).astype(int)
    # Prefer groups whose FIRE anchor remains model-input eligible, then broad pool diversity.
    grp = grp[grp["fire_samples"].gt(0)].copy()
    if grp.empty:
        raise S06DError("No S06C2 eligible split-anchor group contains an eligible FIRE sample.")

    months = sorted(grp["reference_month"].dropna().astype(int).unique().tolist())
    n = min(max(1, int(max_groups)), len(months))
    month_positions = sorted(set(np.linspace(0, len(months) - 1, n).round().astype(int).tolist()))
    selected: list[pd.Series] = []
    for pos in month_positions:
        month = months[pos]
        gm = grp[grp["reference_month"].astype(int).eq(month)].copy()
        med = float(gm["unique_found_objects"].median())
        gm["object_distance_to_median"] = (gm["unique_found_objects"].astype(float) - med).abs()
        gm = gm.sort_values(
            ["pool_diversity", "object_distance_to_median", "split_anchor_group_id"],
            ascending=[False, True, True],
            kind="mergesort",
        )
        selected.append(gm.iloc[0])

    out = pd.DataFrame(selected).drop_duplicates("split_anchor_group_id").reset_index(drop=True)
    out.insert(0, "pilot_group_order", np.arange(1, len(out) + 1))
    return out


def _patch_path(patch_root: Path, sample_id: str, slot_time: pd.Timestamp) -> Path:
    return patch_root / str(sample_id) / f"{slot_time:%Y%m%d_%H%M}.npz"


def _patch_cache_valid(path: Path, sample_id: str, slot_time: pd.Timestamp, version: str, size: int) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            required = {
                "bt_k", "btd07_14_k", "btd14_15_k", "longitude", "latitude", "distance_km",
                "core_5km_mask", "background_10_30km_mask", "context_30km_mask",
                "extraction_35km_mask", "all_band_valid_mask", "band_numbers",
                "sample_id", "slot_time_utc", "s06d_version",
            }
            if not required.issubset(set(z.files)):
                return False
            if tuple(z["bt_k"].shape) != (3, size, size):
                return False
            if _clean_text(z["sample_id"].item()) != str(sample_id):
                return False
            if _timestamp_iso(z["slot_time_utc"].item()) != _timestamp_iso(slot_time):
                return False
            if _clean_text(z["s06d_version"].item()) != version:
                return False
        return True
    except Exception:
        return False


def _extract_patch(
    task: pd.Series,
    req_slot: pd.DataFrame,
    object_lookup: Dict[str, LocalObject],
    cache: HSDCache,
    patch_root: Path,
    cfg: dict[str, Any],
    version: str,
) -> dict[str, Any]:
    sid = str(task["sample_id"])
    scan = _timestamp(task["slot_time_utc"])
    event_lon = float(task["sample_lon"])
    event_lat = float(task["sample_lat"])

    half = int(cfg.get("working_half_width_pixels", 40))
    size = 2 * half + 1
    core_km = float(cfg.get("core_radius_km", 5.0))
    bg_inner = float(cfg.get("background_inner_km", 10.0))
    bg_outer = float(cfg.get("background_outer_km", 30.0))
    context_km = float(cfg.get("context_radius_km", 30.0))
    margin_km = float(cfg.get("extraction_margin_radius_km", 35.0))
    min_bt = float(cfg.get("min_valid_bt_k", 150.0))
    max_bt = float(cfg.get("max_valid_bt_k", 500.0))

    out_path = _patch_path(patch_root, sid, scan)
    if bool(cfg.get("reuse_valid_patches", True)) and _patch_cache_valid(out_path, sid, scan, version, size):
        with np.load(out_path, allow_pickle=False) as z:
            core_valid = int((np.asarray(z["all_band_valid_mask"], bool) & np.asarray(z["core_5km_mask"], bool)).sum())
            bg_valid = int((np.asarray(z["all_band_valid_mask"], bool) & np.asarray(z["background_10_30km_mask"], bool)).sum())
            context_valid = int((np.asarray(z["all_band_valid_mask"], bool) & np.asarray(z["context_30km_mask"], bool)).sum())
        return {
            "extraction_status": "EXISTING_VALID_PATCH",
            "patch_file": str(out_path),
            "patch_size_bytes": int(out_path.stat().st_size),
            "core_all_band_valid_pixels": core_valid,
            "background_all_band_valid_pixels": bg_valid,
            "context_all_band_valid_pixels": context_valid,
            "spatial_qc_status": "PASS" if core_valid >= 1 and bg_valid >= 1 else "WARN",
            "extraction_error": "",
        }

    segs = sorted(req_slot["segment"].astype(int).unique().tolist())
    if not segs:
        raise ValueError(f"{sid} {scan}: no HSD segments in selected requirements.")

    # B14 is the navigation reference; all three bands should share R20 geometry.
    first_key_rows = req_slot[(req_slot["band"].astype(int).eq(14)) & (req_slot["segment"].astype(int).eq(segs[0]))]
    if first_key_rows.empty:
        raise ValueError(f"{sid} {scan}: B14 navigation reference object missing from requirements.")
    first_key = str(first_key_rows.iloc[0]["object_key"])
    reference = cache.get(object_lookup[first_key]).header

    event_line, event_col = _latlon_to_global_pixel(event_lon, event_lat, reference)
    if not np.isfinite(event_line) or not np.isfinite(event_col):
        raise ValueError(f"{sid}: sample cannot be projected into HSD grid.")

    center_line = int(np.rint(event_line))
    center_col = int(np.rint(event_col))
    global_lines = np.arange(center_line - half, center_line + half + 1, dtype=np.int32)
    global_cols = np.arange(center_col - half, center_col + half + 1, dtype=np.int32)
    if global_lines.min() < 1 or global_lines.max() > STD_FULL_DISK_LINES:
        raise ValueError(f"{sid}: working patch reaches HSD line edge.")
    if global_cols.min() < 1 or global_cols.max() > STD_FULL_DISK_COLUMNS:
        raise ValueError(f"{sid}: working patch reaches HSD column edge.")

    longitude, latitude = _global_grid_lonlat(reference, global_lines, global_cols)
    distance = _haversine_km(event_lat, event_lon, latitude, longitude)
    bt = np.full((3, size, size), np.nan, dtype=np.float64)
    source_keys: Dict[str, List[str]] = {name: [] for name in EXPECTED_BAND_NAMES}
    used_segments: list[int] = []

    for seg in segs:
        cached: dict[int, CachedHSD] = {}
        keys: dict[int, str] = {}
        for band in EXPECTED_BANDS:
            match = req_slot[(req_slot["band"].astype(int).eq(band)) & (req_slot["segment"].astype(int).eq(seg))]
            if match.empty:
                raise ValueError(f"{sid} {scan}: missing B{band:02d} segment {seg} requirement.")
            key = str(match.iloc[0]["object_key"])
            if key not in object_lookup:
                raise KeyError(f"Local-object lookup missing required key: {key}")
            keys[band] = key
            cached[band] = cache.get(object_lookup[key])

        h14 = cached[14].header
        if not _headers_same_grid(reference, h14, require_same_segment=False):
            raise ValueError(f"{sid} {scan}: B14 segment {seg} not on reference full-disk grid.")
        for band in (7, 15):
            if not _headers_same_grid(h14, cached[band].header, require_same_segment=True):
                raise ValueError(f"{sid} {scan}: B{band:02d} differs from B14 grid for segment {seg}.")

        segment_first = int(h14.first_line_number)
        segment_last = segment_first + int(h14.nlines) - 1
        overlap_start = max(int(global_lines.min()), segment_first)
        overlap_end = min(int(global_lines.max()), segment_last)
        if overlap_start > overlap_end:
            continue

        local_r0 = overlap_start - segment_first
        local_r1 = overlap_end - segment_first + 1
        c0 = int(global_cols.min()) - 1
        c1 = int(global_cols.max())
        dest_r0 = overlap_start - int(global_lines.min())
        dest_r1 = overlap_end - int(global_lines.min()) + 1

        for bi, band in enumerate(EXPECTED_BANDS):
            cobj = cached[band]
            counts = _hsd_counts(cobj.data, cobj.header)[local_r0:local_r1, c0:c1]
            calibrated = _calibrate_bt(counts, cobj.header, min_bt=min_bt, max_bt=max_bt)
            if calibrated.shape != (dest_r1 - dest_r0, size):
                raise RuntimeError(
                    f"{sid}: calibrated patch shape mismatch B{band:02d} S{seg}: {calibrated.shape}"
                )
            bt[bi, dest_r0:dest_r1, :] = calibrated
            source_keys[f"B{band:02d}"].append(keys[band])
        used_segments.append(seg)

    if not used_segments:
        raise RuntimeError(f"{sid}: no required segment intersects the working patch.")

    extraction = np.isfinite(distance) & (distance <= margin_km)
    context = np.isfinite(distance) & (distance <= context_km)
    core = np.isfinite(distance) & (distance <= core_km)
    background = np.isfinite(distance) & (distance >= bg_inner) & (distance <= bg_outer)
    bt[:, ~extraction] = np.nan
    all_valid = np.all(np.isfinite(bt), axis=0)
    btd07_14 = bt[0] - bt[1]
    btd14_15 = bt[1] - bt[2]

    core_valid = int((all_valid & core).sum())
    bg_valid = int((all_valid & background).sum())
    context_valid = int((all_valid & context).sum())
    spatial_qc = "PASS" if core_valid >= 1 and bg_valid >= 1 else "WARN"

    _atomic_save_npz(
        out_path,
        bt_k=bt.astype(np.float32),
        btd07_14_k=btd07_14.astype(np.float32),
        btd14_15_k=btd14_15.astype(np.float32),
        longitude=longitude.astype(np.float32),
        latitude=latitude.astype(np.float32),
        distance_km=distance.astype(np.float32),
        core_5km_mask=core.astype(np.uint8),
        background_10_30km_mask=background.astype(np.uint8),
        context_30km_mask=context.astype(np.uint8),
        extraction_35km_mask=extraction.astype(np.uint8),
        all_band_valid_mask=all_valid.astype(np.uint8),
        global_line_numbers=global_lines.astype(np.int32),
        global_col_numbers=global_cols.astype(np.int32),
        band_numbers=np.asarray(EXPECTED_BANDS, dtype=np.int16),
        band_names=np.asarray(EXPECTED_BAND_NAMES, dtype="<U3"),
        event_global_line=np.asarray(event_line, dtype=np.float64),
        event_global_col=np.asarray(event_col, dtype=np.float64),
        center_global_line=np.asarray(center_line, dtype=np.int32),
        center_global_col=np.asarray(center_col, dtype=np.int32),
        sample_longitude=np.asarray(event_lon, dtype=np.float64),
        sample_latitude=np.asarray(event_lat, dtype=np.float64),
        sample_id=np.asarray(sid),
        split_anchor_group_id=np.asarray(str(task["split_anchor_group_id"])),
        final_label=np.asarray(str(task["final_label"])),
        binary_label=np.asarray(int(task["binary_label"]), dtype=np.int8),
        source_pool=np.asarray(str(task["source_pool"])),
        reference_time_utc=np.asarray(_timestamp_iso(task["reference_time_utc"])),
        slot_time_utc=np.asarray(_timestamp_iso(scan)),
        slot_index=np.asarray(int(task["slot_index"]), dtype=np.int16),
        slot_offset_from_anchor_min=np.asarray(int(task["slot_offset_from_anchor_min"]), dtype=np.int16),
        temporal_remote_complete=np.asarray(1, dtype=np.uint8),
        temporal_interpolation_applied=np.asarray(0, dtype=np.uint8),
        source_segments=np.asarray(used_segments, dtype=np.int16),
        source_keys_json=np.asarray(json.dumps(source_keys, sort_keys=True)),
        bt_unit=np.asarray("K"),
        primary_representation=np.asarray("RAW_CALIBRATED_BT_PLUS_VALIDITY_MASKS"),
        working_window_shape=np.asarray([size, size], dtype=np.int16),
        final_model_tensor_shape_frozen=np.asarray("NO"),
        s06d_version=np.asarray(version),
    )

    return {
        "extraction_status": "EXTRACTED_OK" if spatial_qc == "PASS" else "EXTRACTED_SPATIAL_QC_WARN",
        "patch_file": str(out_path),
        "patch_size_bytes": int(out_path.stat().st_size),
        "core_all_band_valid_pixels": core_valid,
        "background_all_band_valid_pixels": bg_valid,
        "context_all_band_valid_pixels": context_valid,
        "spatial_qc_status": spatial_qc,
        "extraction_error": "",
    }


# =============================================================================
# Main stage
# =============================================================================


def run_s06d(root: Path, cfg: dict[str, Any], year: int, scope: str = "PILOT") -> dict[str, Any]:
    scope = str(scope).upper().strip()
    if scope not in {"PILOT", "ALL"}:
        raise S06DError(f"Unsupported S06D scope: {scope}")

    dcfg = cfg.get("s06d", {})
    version = str(dcfg.get("rule_version", "S06D_v1_TARGETED_HSD_BT_PATCH_A"))
    bucket = str(dcfg.get("bucket", "noaa-himawari9"))
    raw_root = root / cfg["paths"].get("himawari_raw_dir", "data/raw/himawari9/hsd")
    out_dir = root / cfg["paths"].get("s06d_output_dir", "data/intermediate/S06D_HSD_RADIOMETRIC_PATCHES")
    patch_root = out_dir / "patches"
    out_dir.mkdir(parents=True, exist_ok=True)
    patch_root.mkdir(parents=True, exist_ok=True)
    raw_root.mkdir(parents=True, exist_ok=True)

    s05_dir = root / cfg["paths"]["s05_output_dir"]
    s06_dir = root / cfg["paths"]["s06_output_dir"]
    c2_dir = root / cfg["paths"]["s06c2_output_dir"]

    s05_master_path = s05_dir / f"D2_S05_FINAL_BINARY_MASTER_{year}.csv"
    s06_slot_path = s06_dir / f"D2_S06_CAUSAL_SLOT_MANIFEST_{year}.csv"
    c2_sample_path = c2_dir / f"D2_S06C2_MODEL_ELIGIBLE_SAMPLE_MASTER_{year}.csv"
    c2_slot_cov_path = c2_dir / f"D2_S06C2_SAMPLE_SLOT_COVERAGE_{year}.csv"
    c2_req_path = c2_dir / f"D2_S06C2_SELECTED_OBJECT_REQUIREMENTS_{year}.csv"
    c2_plan_path = c2_dir / f"D2_S06C2_TARGETED_HSD_DOWNLOAD_PLAN_{year}.csv"
    c2_qc_path = c2_dir / f"D2_S06C2_QC_REPORT_{year}.json"
    c2_freeze_path = c2_dir / f"D2_S06C2_CAUSAL_SUFFICIENCY_FREEZE_{year}.json"

    for p in [
        s05_master_path, s06_slot_path, c2_sample_path, c2_slot_cov_path,
        c2_req_path, c2_plan_path, c2_qc_path, c2_freeze_path,
    ]:
        if not p.exists():
            raise FileNotFoundError(f"S06D prerequisite not found:\n{p}")

    print("[S06D-1/9] Reading frozen S06C2 model-input eligibility and targeted HSD plan...", flush=True)
    c2_qc = _read_qc(c2_qc_path, "S06C2")
    if str(c2_qc.get("decision_status", "")).upper() != "FROZEN":
        raise S06DError("S06D requires S06C2 decision_status=FROZEN.")

    s05 = pd.read_csv(s05_master_path, encoding="utf-8-sig", low_memory=False)
    slots = pd.read_csv(s06_slot_path, encoding="utf-8-sig", low_memory=False)
    samples = pd.read_csv(c2_sample_path, encoding="utf-8-sig", low_memory=False)
    slot_cov = pd.read_csv(c2_slot_cov_path, encoding="utf-8-sig", low_memory=False)
    req = pd.read_csv(c2_req_path, encoding="utf-8-sig", low_memory=False)
    full_plan = pd.read_csv(c2_plan_path, encoding="utf-8-sig", low_memory=False)

    _require_columns(s05, [
        "sample_id", "split_anchor_group_id", "final_label", "binary_label", "source_pool",
        "reference_time_utc", "sample_lon", "sample_lat",
    ], s05_master_path.name)
    _require_columns(samples, [
        "sample_id", "split_anchor_group_id", "final_label", "binary_label", "source_pool",
        "reference_time_utc", "reference_month", "s06c2_model_input_eligible",
    ], c2_sample_path.name)
    _require_columns(slot_cov, [
        "sample_id", "slot_index", "slot_offset_from_anchor_min", "slot_time_utc", "slot_complete",
    ], c2_slot_cov_path.name)
    _require_columns(req, [
        "sample_id", "split_anchor_group_id", "slot_index", "slot_offset_from_anchor_min",
        "slot_time_utc", "band", "segment", "object_key", "remote_status", "remote_size_bytes",
    ], c2_req_path.name)
    _require_columns(full_plan, [
        "slot_time_utc", "band", "segment", "object_key", "remote_size_bytes",
    ], c2_plan_path.name)

    samples = samples[samples["s06c2_model_input_eligible"].map(_to_bool)].copy()
    samples["sample_id"] = samples["sample_id"].astype(str)
    samples["split_anchor_group_id"] = samples["split_anchor_group_id"].astype(str)
    expected_n = int(c2_qc.get("counts", {}).get("selected_model_input_eligible_samples", len(samples)))
    if len(samples) != expected_n:
        raise S06DError(f"S06C2 selected-sample count mismatch: {len(samples)} != {expected_n}")

    coord = s05[["sample_id", "sample_lon", "sample_lat", "reference_time_utc"]].copy()
    coord["sample_id"] = coord["sample_id"].astype(str)
    samples = samples.drop(columns=[c for c in ["sample_lon", "sample_lat"] if c in samples.columns], errors="ignore")
    samples = samples.merge(coord[["sample_id", "sample_lon", "sample_lat"]], on="sample_id", how="left", validate="one_to_one")
    if samples[["sample_lon", "sample_lat"]].isna().any().any():
        raise S06DError("Missing S05 coordinates after S06C2 sample merge.")

    print(
        f"          S06C2 eligible samples: {len(samples):,} | FIRE={int(samples['binary_label'].eq(1).sum()):,} | "
        f"NON_FIRE={int(samples['binary_label'].eq(0).sum()):,} | full FOUND plan={len(full_plan):,} objects",
        flush=True,
    )

    print("[S06D-2/9] Selecting deterministic acquisition/extraction scope...", flush=True)
    pilot_file = out_dir / f"D2_S06D_PILOT_GROUPS_{year}.csv"
    if scope == "PILOT":
        pilot_groups = _select_pilot_groups(
            samples,
            req,
            max_groups=int(dcfg.get("pilot", {}).get("max_groups", 2)),
        )
        pilot_groups.to_csv(pilot_file, index=False, encoding="utf-8-sig")
        group_ids = set(pilot_groups["split_anchor_group_id"].astype(str))
        scope_samples = samples[samples["split_anchor_group_id"].astype(str).isin(group_ids)].copy()
    else:
        if not bool(dcfg.get("allow_all_download", False)):
            raise S06DError(
                "S06D ALL is safety-locked. Run PILOT first. After PILOT passes, set s06d.allow_all_download: true in config.yaml."
            )
        pilot_groups = pd.DataFrame()
        scope_samples = samples.copy()

    scope_ids = set(scope_samples["sample_id"].astype(str))
    scope_groups = set(scope_samples["split_anchor_group_id"].astype(str))
    scope_req = req[req["sample_id"].astype(str).isin(scope_ids)].copy()

    # Acquisition optimization: if a sample-slot is remotely incomplete, the
    # primary S06C2 policy masks that whole slot. Therefore S06D does NOT waste
    # bandwidth downloading the other partial objects from that masked slot.
    # This changes no eligibility rule and no label; it only prunes unnecessary
    # transfer from the frozen FOUND-object superset.
    cov_key = slot_cov[["sample_id", "slot_index", "slot_complete"]].copy()
    cov_key["sample_id"] = cov_key["sample_id"].astype(str)
    scope_req["sample_id"] = scope_req["sample_id"].astype(str)
    scope_req_for_download = scope_req.merge(
        cov_key, on=["sample_id", "slot_index"], how="left", validate="many_to_one"
    )
    scope_req_for_download["slot_complete"] = scope_req_for_download["slot_complete"].map(_to_bool)
    scope_plan_cols = ["slot_time_utc"]
    scope_plan_cols += [c for c in ["platform_code", "s3_bucket"] if c in scope_req_for_download.columns]
    scope_plan_cols += ["band", "segment", "object_key", "remote_size_bytes"]
    scope_plan = (
        scope_req_for_download[
            scope_req_for_download["slot_complete"] & scope_req_for_download["remote_status"].eq("FOUND")
        ][scope_plan_cols]
        .drop_duplicates("object_key")
        .sort_values(["slot_time_utc", "band", "segment"], kind="mergesort")
        .reset_index(drop=True)
    )
    scope_plan["remote_size_bytes"] = pd.to_numeric(scope_plan["remote_size_bytes"], errors="raise").astype(np.int64)
    scope_plan["download_status"] = "NOT_STARTED"
    scope_plan.insert(0, "s06d_object_id", [f"S06DOBJ_{i:06d}" for i in range(1, len(scope_plan) + 1)])

    print(
        f"          Scope={scope} | groups={len(scope_groups):,} | samples={len(scope_samples):,} | "
        f"FOUND HSD objects={len(scope_plan):,} | compressed={scope_plan['remote_size_bytes'].sum()/(1024**3):.2f} GiB",
        flush=True,
    )

    print("[S06D-3/9] Downloading only exact FOUND HSD segments with cache + resume...", flush=True)
    outputs = {
        "download_manifest": out_dir / f"D2_S06D_DOWNLOAD_MANIFEST_{scope}_{year}.csv",
        "slot_manifest": out_dir / f"D2_S06D_SLOT_EXTRACTION_MANIFEST_{scope}_{year}.csv",
        "sample_summary": out_dir / f"D2_S06D_SAMPLE_EXTRACTION_SUMMARY_{scope}_{year}.csv",
        "header_audit": out_dir / f"D2_S06D_HSD_HEADER_AUDIT_{scope}_{year}.csv",
        "problems": out_dir / f"D2_S06D_PROCESSING_PROBLEMS_{scope}_{year}.csv",
        "qc_report": out_dir / f"D2_S06D_QC_REPORT_{scope}_{year}.json",
    }
    download_manifest = _download_scope(
        scope_plan,
        raw_root,
        bucket=bucket,
        cfg=dcfg.get("download", {}),
        checkpoint_path=outputs["download_manifest"],
    )
    ready_status = {"DOWNLOADED", "RESUMED_DOWNLOADED", "EXISTING_VALID"}
    download_ready = download_manifest["download_status"].isin(ready_status)
    print(
        f"          Local-ready HSD: {int(download_ready.sum()):,}/{len(download_manifest):,} | "
        f"errors={int((~download_ready).sum()):,}",
        flush=True,
    )

    print("[S06D-4/9] Building 19-slot extraction tasks while preserving remote-missing slots as masks...", flush=True)
    scope_slots = slots[slots["sample_id"].astype(str).isin(scope_ids)].copy()
    scope_cov = slot_cov[slot_cov["sample_id"].astype(str).isin(scope_ids)].copy()
    task_cols = ["sample_id", "slot_index", "slot_offset_from_anchor_min", "slot_time_utc"]
    tasks = scope_slots.merge(
        scope_cov[task_cols + ["slot_complete"]],
        on=task_cols,
        how="left",
        validate="one_to_one",
    )
    tasks = tasks.merge(
        scope_samples[[
            "sample_id", "split_anchor_group_id", "final_label", "binary_label", "source_pool",
            "reference_time_utc", "sample_lon", "sample_lat",
        ]],
        on="sample_id",
        how="left",
        validate="many_to_one",
        suffixes=("", "_sample"),
    )
    # Prefer frozen sample-master lineage columns when merge created duplicates.
    for c in ["split_anchor_group_id", "final_label", "binary_label", "source_pool", "reference_time_utc"]:
        sc = c + "_sample"
        if sc in tasks.columns:
            tasks[c] = tasks[sc]
            tasks.drop(columns=[sc], inplace=True)
    tasks["slot_complete"] = tasks["slot_complete"].map(_to_bool)
    tasks = tasks.sort_values(["sample_id", "slot_index"], kind="mergesort").reset_index(drop=True)
    if len(tasks) != len(scope_samples) * 19:
        raise S06DError(f"Unexpected S06D task rows: {len(tasks)} != {len(scope_samples)*19}")

    # Download lookup by exact object key.
    object_lookup: Dict[str, LocalObject] = {}
    for row in download_manifest.itertuples(index=False):
        if str(row.download_status) not in ready_status:
            continue
        object_lookup[str(row.object_key)] = LocalObject(
            object_key=str(row.object_key),
            local_file=Path(str(row.local_file)),
            remote_size_bytes=int(row.remote_size_bytes),
            band=int(row.band),
            segment=int(row.segment),
            slot_time_utc=str(row.slot_time_utc),
        )

    print("[S06D-5/9] Parsing HSD, calibrating B07/B14/B15 and extracting 81x81 working patches...", flush=True)
    ecfg = dcfg.get("extraction", {})
    cache = HSDCache(max_objects=int(ecfg.get("hsd_cache_objects", 12)))
    slot_rows: list[dict[str, Any]] = []
    problems: list[dict[str, Any]] = []

    with tqdm(total=len(tasks), desc="S06D slot extraction", unit="slot") as pbar:
        for _, task in tasks.iterrows():
            base = {
                "sample_id": str(task["sample_id"]),
                "split_anchor_group_id": str(task["split_anchor_group_id"]),
                "final_label": str(task["final_label"]),
                "binary_label": int(task["binary_label"]),
                "source_pool": str(task["source_pool"]),
                "reference_time_utc": _timestamp_iso(task["reference_time_utc"]),
                "sample_lon": float(task["sample_lon"]),
                "sample_lat": float(task["sample_lat"]),
                "slot_index": int(task["slot_index"]),
                "slot_offset_from_anchor_min": int(task["slot_offset_from_anchor_min"]),
                "slot_time_utc": _timestamp_iso(task["slot_time_utc"]),
                "remote_slot_complete": bool(task["slot_complete"]),
                "temporal_interpolation_applied": False,
            }
            if not bool(task["slot_complete"]):
                slot_rows.append({
                    **base,
                    "extraction_status": "REMOTE_MISSING_MASKED",
                    "patch_file": "",
                    "patch_size_bytes": 0,
                    "core_all_band_valid_pixels": 0,
                    "background_all_band_valid_pixels": 0,
                    "context_all_band_valid_pixels": 0,
                    "spatial_qc_status": "NOT_OBSERVED",
                    "extraction_error": "",
                })
                pbar.update(1)
                continue

            req_slot = scope_req[
                scope_req["sample_id"].astype(str).eq(str(task["sample_id"]))
                & scope_req["slot_index"].astype(int).eq(int(task["slot_index"]))
            ].copy()
            required_found = req_slot["remote_status"].eq("FOUND").all() and len(req_slot) > 0
            missing_local = [k for k in req_slot["object_key"].astype(str).unique().tolist() if k not in object_lookup]
            if not required_found or missing_local:
                msg = (
                    f"remote_complete={bool(task['slot_complete'])}, required_found={required_found}, "
                    f"missing_local_objects={len(missing_local)}"
                )
                slot_rows.append({
                    **base,
                    "extraction_status": "LOCAL_OBJECTS_INCOMPLETE",
                    "patch_file": "",
                    "patch_size_bytes": 0,
                    "core_all_band_valid_pixels": 0,
                    "background_all_band_valid_pixels": 0,
                    "context_all_band_valid_pixels": 0,
                    "spatial_qc_status": "ERROR",
                    "extraction_error": msg,
                })
                problems.append({
                    "sample_id": str(task["sample_id"]),
                    "slot_time_utc": _timestamp_iso(task["slot_time_utc"]),
                    "problem_code": "LOCAL_OBJECTS_INCOMPLETE",
                    "message": msg,
                })
                pbar.update(1)
                continue

            try:
                metrics = _extract_patch(
                    task,
                    req_slot,
                    object_lookup,
                    cache,
                    patch_root,
                    ecfg,
                    version,
                )
                slot_rows.append({**base, **metrics})
                if metrics["spatial_qc_status"] == "WARN":
                    problems.append({
                        "sample_id": str(task["sample_id"]),
                        "slot_time_utc": _timestamp_iso(task["slot_time_utc"]),
                        "problem_code": "SPATIAL_VALIDITY_WARN",
                        "message": (
                            f"core_valid={metrics['core_all_band_valid_pixels']}, "
                            f"background_valid={metrics['background_all_band_valid_pixels']}"
                        ),
                    })
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}"
                slot_rows.append({
                    **base,
                    "extraction_status": "EXTRACTION_ERROR",
                    "patch_file": "",
                    "patch_size_bytes": 0,
                    "core_all_band_valid_pixels": 0,
                    "background_all_band_valid_pixels": 0,
                    "context_all_band_valid_pixels": 0,
                    "spatial_qc_status": "ERROR",
                    "extraction_error": msg,
                })
                problems.append({
                    "sample_id": str(task["sample_id"]),
                    "slot_time_utc": _timestamp_iso(task["slot_time_utc"]),
                    "problem_code": "EXTRACTION_ERROR",
                    "message": msg,
                })
            pbar.update(1)

    slot_manifest = pd.DataFrame(slot_rows)
    slot_manifest.to_csv(outputs["slot_manifest"], index=False, encoding="utf-8-sig")
    pd.DataFrame(list(cache.header_audit.values())).to_csv(outputs["header_audit"], index=False, encoding="utf-8-sig")
    pd.DataFrame(problems, columns=["sample_id", "slot_time_utc", "problem_code", "message"]).to_csv(
        outputs["problems"], index=False, encoding="utf-8-sig"
    )

    print("[S06D-6/9] Building sample-level observed/masked/spatial-valid summaries...", flush=True)
    summary_rows: list[dict[str, Any]] = []
    ok_status = {"EXTRACTED_OK", "EXISTING_VALID_PATCH", "EXTRACTED_SPATIAL_QC_WARN"}
    for sid, g in slot_manifest.groupby("sample_id", sort=False):
        meta = g.iloc[0]
        extracted = g["extraction_status"].isin(ok_status)
        spatial_pass = g["spatial_qc_status"].eq("PASS")
        summary_rows.append({
            "sample_id": str(sid),
            "split_anchor_group_id": str(meta["split_anchor_group_id"]),
            "final_label": str(meta["final_label"]),
            "binary_label": int(meta["binary_label"]),
            "source_pool": str(meta["source_pool"]),
            "planned_slots": int(len(g)),
            "remote_complete_slots": int(g["remote_slot_complete"].sum()),
            "remote_missing_slots": int((~g["remote_slot_complete"]).sum()),
            "extracted_patch_slots": int(extracted.sum()),
            "spatial_qc_pass_slots": int(spatial_pass.sum()),
            "spatial_qc_warn_slots": int(g["spatial_qc_status"].eq("WARN").sum()),
            "extraction_error_slots": int(g["extraction_status"].isin({"EXTRACTION_ERROR", "LOCAL_OBJECTS_INCOMPLETE"}).sum()),
            "t0_remote_complete": bool(g.loc[g["slot_offset_from_anchor_min"].eq(0), "remote_slot_complete"].all()),
            "t0_extracted": bool(g.loc[g["slot_offset_from_anchor_min"].eq(0), "extraction_status"].isin(ok_status).all()),
            "no_temporal_interpolation": bool((~g["temporal_interpolation_applied"]).all()),
        })
    sample_summary = pd.DataFrame(summary_rows)
    sample_summary.to_csv(outputs["sample_summary"], index=False, encoding="utf-8-sig")

    print("[S06D-7/9] Checking radiometric/header consistency and extraction anomalies...", flush=True)
    header_df = pd.DataFrame(list(cache.header_audit.values()))
    header_parse_errors = 0  # parse failures appear as extraction errors; successful header rows are audited here.
    if not header_df.empty:
        bad_band = int((~header_df["band"].isin(EXPECTED_BANDS)).sum())
        bad_seg = int((~header_df["segment"].between(1, STD_TOTAL_SEGMENTS)).sum())
        bad_shape = int((~header_df["ncols"].eq(STD_FULL_DISK_COLUMNS)).sum())
    else:
        bad_band = bad_seg = bad_shape = 0

    download_errors = int((~download_ready).sum())
    extraction_errors = int(slot_manifest["extraction_status"].isin({"EXTRACTION_ERROR", "LOCAL_OBJECTS_INCOMPLETE"}).sum())
    spatial_warns = int(slot_manifest["spatial_qc_status"].eq("WARN").sum())
    expected_remote_complete = int(slot_manifest["remote_slot_complete"].sum())
    extracted_slots = int(slot_manifest["extraction_status"].isin(ok_status).sum())

    print("[S06D-8/9] Writing provenance/QC report and readiness decision...", flush=True)
    technical_qc = {
        "s06c2_qc_pass": c2_qc.get("status") == "PASS",
        "s06c2_decision_frozen": str(c2_qc.get("decision_status", "")).upper() == "FROZEN",
        "scope_samples_are_s06c2_eligible": set(scope_samples["sample_id"].astype(str)).issubset(set(samples["sample_id"].astype(str))),
        "slot_rows_equal_19_per_sample": len(slot_manifest) == len(scope_samples) * 19,
        "no_future_slots": bool(
            (
                pd.to_datetime(slot_manifest["slot_time_utc"], utc=True)
                <= pd.to_datetime(slot_manifest["reference_time_utc"], utc=True)
            ).all()
        ),
        "labels_unchanged": bool(slot_manifest["binary_label"].eq(slot_manifest["final_label"].map({"FIRE": 1, "NON_FIRE": 0})).all()),
        "no_temporal_interpolation": bool((~slot_manifest["temporal_interpolation_applied"]).all()),
        "download_errors_zero": download_errors == 0,
        "successful_headers_have_expected_bands": bad_band == 0,
        "successful_headers_have_valid_segments": bad_seg == 0,
        "successful_headers_have_expected_r20_width": bad_shape == 0,
    }
    technical_pass = all(bool(v) for v in technical_qc.values())

    if not technical_pass:
        readiness = "TECHNICAL_FAIL"
    elif extraction_errors > 0:
        readiness = "REVIEW_EXTRACTION_ERRORS"
    elif spatial_warns > 0:
        readiness = "REVIEW_SPATIAL_VALIDITY"
    elif extracted_slots != expected_remote_complete:
        readiness = "REVIEW_PATCH_COUNT_MISMATCH"
    else:
        readiness = "READY_FOR_ALL" if scope == "PILOT" else "ALL_EXTRACTION_COMPLETE"

    report = {
        "dataset": "MCFire Dataset-v2",
        "stage": "S06D_TARGETED_HSD_RADIOMETRIC_PATCH_EXTRACTION",
        "status": "PASS" if technical_pass else "FAIL",
        "scope": scope,
        "year": int(year),
        "created_utc": utc_now_iso(),
        "rule_version": version,
        "source": "NOAA Open Data on AWS | operational Himawari-8/9 AHI L1b Full Disk HSD | targeted R20 segments",
        "scientific_role": (
            "Acquire only S06C2-frozen FOUND HSD segments, reuse Dataset-v1-validated HSD navigation/radiometric logic, "
            "extract local raw-calibrated BT patches, and preserve temporal/spatial validity masks without interpolation."
        ),
        "primary_representation": "RAW_CALIBRATED_BT_PLUS_TEMPORAL_AND_SPATIAL_VALIDITY_MASKS",
        "reference_time_semantics": "VIIRS/event reference anchor; not physical ignition time",
        "readiness": readiness,
        "counts": {
            "scope_groups": int(len(scope_groups)),
            "scope_samples": int(len(scope_samples)),
            "scope_fire_samples": int(scope_samples["binary_label"].eq(1).sum()),
            "scope_non_fire_samples": int(scope_samples["binary_label"].eq(0).sum()),
            "scope_found_hsd_objects": int(len(scope_plan)),
            "scope_compressed_gib": float(scope_plan["remote_size_bytes"].sum() / (1024 ** 3)),
            "download_ready_objects": int(download_ready.sum()),
            "download_errors": download_errors,
            "slot_rows": int(len(slot_manifest)),
            "remote_complete_slots": expected_remote_complete,
            "remote_missing_masked_slots": int((~slot_manifest["remote_slot_complete"]).sum()),
            "extracted_patch_slots": extracted_slots,
            "spatial_qc_warn_slots": spatial_warns,
            "extraction_error_slots": extraction_errors,
            "header_audit_objects": int(len(header_df)),
        },
        "lineage": {
            "s05_master": str(s05_master_path),
            "s05_master_sha256": sha256_file(s05_master_path),
            "s06_slots": str(s06_slot_path),
            "s06_slots_sha256": sha256_file(s06_slot_path),
            "s06c2_sample_master": str(c2_sample_path),
            "s06c2_sample_master_sha256": sha256_file(c2_sample_path),
            "s06c2_selected_requirements": str(c2_req_path),
            "s06c2_selected_requirements_sha256": sha256_file(c2_req_path),
            "s06c2_download_plan": str(c2_plan_path),
            "s06c2_download_plan_sha256": sha256_file(c2_plan_path),
        },
        "technical_qc": technical_qc,
        "guardrails": [
            "S05 FIRE/NON_FIRE labels are never changed by Himawari extraction.",
            "No observation after reference_time_utc is used.",
            "Remote-missing slots remain explicitly masked; no default temporal interpolation is performed.",
            "B07/B14/B15 are calibrated using the same HSD header logic as Dataset-v1 Step6C1.",
            "The 81x81 array is a working extraction patch, not a frozen final neural-network tensor shape.",
            "Spatial/radiometric invalidity is reported separately from remote temporal availability.",
            "No train/validation/test split or normalization is performed in S06D.",
        ],
        "outputs": {k: str(v) for k, v in outputs.items()},
    }
    write_json(outputs["qc_report"], report)

    print("[S06D-9/9] S06D targeted HSD acquisition/radiometric extraction finished.", flush=True)
    if not technical_pass:
        failed = [k for k, v in technical_qc.items() if not bool(v)]
        raise S06DError(f"S06D technical QC failed: {failed}")

    return report
