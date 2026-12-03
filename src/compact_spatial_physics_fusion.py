from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd

from .common import sha256_file, utc_now_iso, write_json
from .train_val_baselines import _fit_one_representation


EXPECTED_BANDS = ("B07", "B14", "B15")
NEAR_T0_OFFSETS = (-20, -10, 0)
REPRESENTATIONS = ("SPATIAL48", "FUSION74")


class S14Error(RuntimeError):
    pass


def _read_json(path: Path, label: str) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    return str(value).strip()


def _to_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _resolve_path(root: Path, value: Any) -> Path:
    p = Path(str(value))
    return p if p.is_absolute() else (root / p).resolve()


def _require_columns(df: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise S14Error(f"{label} missing columns: {missing}")


def _iter_progress(items: Iterable[Any], total: int, desc: str, unit: str = "sample"):
    try:
        from tqdm import tqdm
        return tqdm(items, total=total, desc=desc, unit=unit)
    except Exception:
        return items


def _protocol(cfg_s14: Mapping[str, Any]) -> dict[str, Any]:
    cv = cfg_s14.get("cv", {})
    lr = cfg_s14.get("logistic_regression", {})
    th = cfg_s14.get("threshold_selection", {})
    return {
        "rule_version": str(cfg_s14.get("rule_version", "S14_v1_COMPACT_SPATIAL_PHYSICS_FUSION_A")),
        "scientific_role": "TRAIN_VAL_COMPACT_SPATIAL_PHYSICS_FUSION",
        "near_t0_offsets_min": [int(x) for x in cfg_s14.get("near_t0_offsets_min", NEAR_T0_OFFSETS)],
        "min_region_common_valid_pixels": int(cfg_s14.get("min_region_common_valid_pixels", 3)),
        "min_background_common_valid_pixels": int(cfg_s14.get("min_background_common_valid_pixels", 10)),
        "verify_train_val_tensor_sha256": bool(cfg_s14.get("verify_train_val_tensor_sha256", True)),
        "cv": {
            "folds": int(cv.get("folds", 5)),
            "random_seed": int(cv.get("random_seed", 20260829)),
        },
        "model": {
            "c_grid": [float(x) for x in lr.get("c_grid", [0.01, 0.1, 1.0, 10.0, 100.0])],
            "class_weight_grid": [str(x).upper() for x in lr.get("class_weight_grid", ["NONE", "BALANCED"])],
            "solver": str(lr.get("solver", "liblinear")),
            "max_iter": int(lr.get("max_iter", 3000)),
            "random_state": int(cv.get("random_seed", 20260829)),
        },
        "threshold_selection": {
            "min": float(th.get("min", 0.05)),
            "max": float(th.get("max", 0.95)),
            "step": float(th.get("step", 0.005)),
        },
        "test_tensor_access": False,
        "test_scoring": False,
        "use_s08_s09_as_features": False,
        "label_modification": False,
        "sample_filtering": False,
        "class_balancing_by_resampling": False,
    }


def _validate_split_master(df: pd.DataFrame) -> pd.DataFrame:
    required = [
        "sample_id", "split_anchor_group_id", "final_label", "binary_label",
        "split", "tensor_file", "tensor_sha256",
    ]
    _require_columns(df, required, "S10 split master")
    out = df.copy()
    out["sample_id"] = out["sample_id"].astype(str)
    out["split_anchor_group_id"] = out["split_anchor_group_id"].astype(str)
    out["split"] = out["split"].astype(str).str.upper()
    out["final_label"] = out["final_label"].astype(str).str.upper()
    out["binary_label"] = pd.to_numeric(out["binary_label"], errors="raise").astype(int)
    if out["sample_id"].duplicated().any():
        raise S14Error("Duplicate sample_id in S10 split master")
    if not set(out["split"]).issubset({"TRAIN", "VAL", "TEST"}):
        raise S14Error(f"Unexpected split values: {sorted(set(out['split']))}")
    if not set(out["binary_label"]).issubset({0, 1}):
        raise S14Error("binary_label must be 0/1")
    return out


def _read_tensor(
    root: Path,
    row: pd.Series,
    expected_shape: tuple[int, int, int, int],
    expected_offsets: np.ndarray,
    verify_hash: bool,
) -> dict[str, np.ndarray]:
    path = _resolve_path(root, row["tensor_file"])
    if not path.exists():
        raise FileNotFoundError(f"S07 tensor missing for {row['sample_id']}: {path}")
    if verify_hash:
        expected_hash = _clean_text(row.get("tensor_sha256", ""))
        if len(expected_hash) != 64 or sha256_file(path) != expected_hash:
            raise S14Error(f"Tensor SHA256 mismatch for {row['sample_id']}")

    with np.load(path, allow_pickle=False) as z:
        required = {
            "sample_id", "band_names", "slot_offset_min", "slot_valid_mask", "bt_k",
            "band_valid_mask", "all_band_valid_mask", "distance_km",
            "extraction_35km_mask", "temporal_interpolation_applied", "normalization_applied",
        }
        missing = sorted(required.difference(z.files))
        if missing:
            raise S14Error(f"Tensor {path.name} missing S14 arrays: {missing}")
        sid = str(np.asarray(z["sample_id"]).item())
        if sid != str(row["sample_id"]):
            raise S14Error(f"sample_id mismatch CSV={row['sample_id']} NPZ={sid}")
        bands = tuple(str(x) for x in np.asarray(z["band_names"]).tolist())
        if bands != EXPECTED_BANDS:
            raise S14Error(f"Unexpected bands for {sid}: {bands}")
        offsets = np.asarray(z["slot_offset_min"], dtype=np.int16)
        if not np.array_equal(offsets, expected_offsets):
            raise S14Error(f"Causal offsets mismatch for {sid}")
        bt = np.asarray(z["bt_k"], dtype=np.float32)
        band_valid = np.asarray(z["band_valid_mask"], dtype=bool)
        all_valid = np.asarray(z["all_band_valid_mask"], dtype=bool)
        slot_valid = np.asarray(z["slot_valid_mask"], dtype=bool)
        distance = np.asarray(z["distance_km"], dtype=np.float32)
        extraction = np.asarray(z["extraction_35km_mask"], dtype=bool)
        interp = _to_bool(np.asarray(z["temporal_interpolation_applied"]).item())
        norm = _to_bool(np.asarray(z["normalization_applied"]).item())

    if tuple(bt.shape) != expected_shape:
        raise S14Error(f"Unexpected BT tensor shape for {sid}: {bt.shape}")
    t, _, h, w = expected_shape
    if band_valid.shape != bt.shape or all_valid.shape != (t, h, w):
        raise S14Error(f"Validity mask shape mismatch for {sid}")
    if distance.shape != (t, h, w) or extraction.shape != (t, h, w):
        raise S14Error(f"Distance/extraction shape mismatch for {sid}")
    if slot_valid.shape != (t,):
        raise S14Error(f"slot_valid_mask shape mismatch for {sid}")
    if interp or norm:
        raise S14Error(f"S14 expects raw S07 tensors without interpolation/normalization: {sid}")
    if not np.array_equal(np.isfinite(bt), band_valid):
        raise S14Error(f"band_valid_mask != isfinite(bt_k) for {sid}")
    if not np.array_equal(np.all(band_valid, axis=1), all_valid):
        raise S14Error(f"all_band_valid_mask mismatch for {sid}")
    if np.isfinite(bt[~slot_valid]).any():
        raise S14Error(f"Invalid temporal slot contains finite BT for {sid}")
    return {
        "bt": bt,
        "all_valid": all_valid,
        "slot_valid": slot_valid,
        "distance": distance,
        "extraction": extraction,
        "offsets": offsets,
    }


def _percentile(v: np.ndarray, q: float) -> float:
    if v.size == 0:
        return float("nan")
    return float(np.percentile(v.astype(np.float64, copy=False), q))


def _median(v: np.ndarray) -> float:
    if v.size == 0:
        return float("nan")
    return float(np.median(v.astype(np.float64, copy=False)))


def _std(v: np.ndarray) -> float:
    if v.size < 2:
        return float("nan")
    return float(np.std(v.astype(np.float64, copy=False), ddof=0))


def _spatial_feature_names(offsets: Sequence[int]) -> list[str]:
    per_slot = [
        "b07_delta_p95_bgmed_r2",
        "b07_delta_p95_bgmed_r5",
        "b07_delta_p95_bgmed_r7p5",
        "b07_delta_p95_bgmed_r10",
        "b07_delta_p95_bgmed_ann2_5",
        "b07_delta_p95_bgmed_ann5_7p5",
        "b07_delta_p95_bgmed_ann7p5_10",
        "btd0714_delta_p95_bgmed_r5",
        "btd0715_delta_p95_bgmed_r5",
        "b07_hotfrac_gt_bg95_r5",
        "b07_hotfrac_gt_bg95_r10",
        "b07_hotfrac_gt_bg99_r5",
        "b07_hottest_distance_km_r10",
        "btd0714_hottest_distance_km_r10",
        "b07_spatial_std_r5",
        "b07_p99_minus_median_r5",
    ]
    names: list[str] = []
    for off in offsets:
        suffix = f"m{abs(int(off)):03d}" if int(off) < 0 else "t000"
        names.extend([f"s48__{x}__{suffix}" for x in per_slot])
    if len(names) != 48:
        raise S14Error(f"Internal SPATIAL48 feature-name length mismatch: {len(names)}")
    return names


def _extract_spatial48(
    tensor: Mapping[str, np.ndarray],
    near_offsets: Sequence[int],
    min_region: int,
    min_bg: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    bt = tensor["bt"]
    common = tensor["all_valid"]
    slot_valid = tensor["slot_valid"]
    distance = tensor["distance"]
    extraction = tensor["extraction"]
    offsets = tensor["offsets"]
    out: list[float] = []
    usable_slots = 0

    for off in near_offsets:
        where = np.flatnonzero(offsets == int(off))
        if len(where) != 1:
            raise S14Error(f"Near-t0 offset {off} not found exactly once in S07 schedule")
        ti = int(where[0])
        if not bool(slot_valid[ti]):
            out.extend([float("nan")] * 16)
            continue

        valid = common[ti] & extraction[ti] & np.isfinite(distance[ti])
        d = distance[ti]
        bg = valid & (d >= 10.0) & (d <= 30.0)
        if int(bg.sum()) < min_bg:
            out.extend([float("nan")] * 16)
            continue

        b07 = bt[ti, 0]
        b14 = bt[ti, 1]
        b15 = bt[ti, 2]
        btd14 = b07 - b14
        btd15 = b07 - b15
        bg07 = b07[bg]
        bg_btd14 = btd14[bg]
        bg_btd15 = btd15[bg]
        bg_med07 = _median(bg07)
        bg_med_btd14 = _median(bg_btd14)
        bg_med_btd15 = _median(bg_btd15)
        bg95 = _percentile(bg07, 95.0)
        bg99 = _percentile(bg07, 99.0)

        masks = {
            "r2": valid & (d <= 2.0),
            "r5": valid & (d <= 5.0),
            "r7p5": valid & (d <= 7.5),
            "r10": valid & (d <= 10.0),
            "ann2_5": valid & (d > 2.0) & (d <= 5.0),
            "ann5_7p5": valid & (d > 5.0) & (d <= 7.5),
            "ann7p5_10": valid & (d > 7.5) & (d <= 10.0),
        }

        def delta(mask_name: str) -> float:
            m = masks[mask_name]
            return _percentile(b07[m], 95.0) - bg_med07 if int(m.sum()) >= min_region else float("nan")

        r5 = masks["r5"]
        r10 = masks["r10"]
        if int(r5.sum()) >= min_region:
            d_btd14 = _percentile(btd14[r5], 95.0) - bg_med_btd14
            d_btd15 = _percentile(btd15[r5], 95.0) - bg_med_btd15
            hotfrac95_r5 = float(np.mean(b07[r5] > bg95))
            hotfrac99_r5 = float(np.mean(b07[r5] > bg99))
            spatial_std = _std(b07[r5])
            p99_minus_med = _percentile(b07[r5], 99.0) - _median(b07[r5])
        else:
            d_btd14 = d_btd15 = hotfrac95_r5 = hotfrac99_r5 = spatial_std = p99_minus_med = float("nan")

        if int(r10.sum()) >= min_region:
            hotfrac95_r10 = float(np.mean(b07[r10] > bg95))
            idx10 = np.flatnonzero(r10)
            local_argmax_b07 = int(np.nanargmax(b07[r10]))
            hottest_b07_distance = float(d.ravel()[idx10[local_argmax_b07]])
            local_argmax_btd = int(np.nanargmax(btd14[r10]))
            hottest_btd_distance = float(d.ravel()[idx10[local_argmax_btd]])
        else:
            hotfrac95_r10 = hottest_b07_distance = hottest_btd_distance = float("nan")

        out.extend([
            delta("r2"), delta("r5"), delta("r7p5"), delta("r10"),
            delta("ann2_5"), delta("ann5_7p5"), delta("ann7p5_10"),
            d_btd14, d_btd15,
            hotfrac95_r5, hotfrac95_r10, hotfrac99_r5,
            hottest_b07_distance, hottest_btd_distance,
            spatial_std, p99_minus_med,
        ])
        usable_slots += 1

    if len(out) != 48:
        raise S14Error(f"Internal SPATIAL48 feature length mismatch: {len(out)}")
    return np.asarray(out, dtype=np.float64), {
        "near_t0_requested_slots": int(len(near_offsets)),
        "near_t0_slot_valid_count": int(sum(bool(slot_valid[np.flatnonzero(offsets == int(o))[0]]) for o in near_offsets)),
        "near_t0_metric_usable_count": int(usable_slots),
    }


def _read_s12_compact_feature_master(path: Path) -> tuple[pd.DataFrame, list[str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing S12 feature master: {path}")
    df = pd.read_csv(path, encoding="utf-8-sig")
    base = ["sample_id", "split_anchor_group_id", "final_label", "binary_label", "split"]
    _require_columns(df, base, "S12 feature master")
    compact = [c for c in df.columns if c.startswith("c26__")]
    if len(compact) != 26:
        raise S14Error(f"Expected 26 COMPACT26 columns from S12, found {len(compact)}")
    if df["sample_id"].astype(str).duplicated().any():
        raise S14Error("Duplicate sample_id in S12 feature master")
    if (df["split"].astype(str).str.upper() == "TEST").any():
        raise S14Error("S12 feature master unexpectedly contains TEST features")
    return df, compact


def _verify_existing_freeze(
    freeze_path: Path,
    protocol_sha256: str,
    split_hash: str,
    s12_freeze_hash: str,
    s13_freeze_hash: str,
    s07_schema_hash: str,
) -> dict[str, Any] | None:
    if not freeze_path.exists():
        return None
    existing = _read_json(freeze_path, "existing S14 freeze")
    if existing.get("status") != "PASS":
        return None
    lineage = existing.get("lineage", {})
    compatible = (
        existing.get("protocol_sha256") == protocol_sha256
        and lineage.get("s10_split_master_sha256") == split_hash
        and lineage.get("s12_freeze_sha256") == s12_freeze_hash
        and lineage.get("s13_freeze_sha256") == s13_freeze_hash
        and lineage.get("s07_tensor_schema_sha256") == s07_schema_hash
    )
    if compatible:
        return existing
    return {"_incompatible_existing_freeze": True, **existing}


def run_s14(root: Path, cfg: Mapping[str, Any], year: int) -> dict[str, Any]:
    cfg_s14 = cfg.get("s14", {})
    if not isinstance(cfg_s14, Mapping):
        raise S14Error("config.s14 must be a mapping")
    protocol = _protocol(cfg_s14)
    protocol_sha256 = __import__("hashlib").sha256(
        json.dumps(protocol, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    s07_dir = root / cfg["paths"]["s07_output_dir"]
    s10_dir = root / cfg["paths"]["s10_output_dir"]
    s11_dir = root / cfg["paths"]["s11_output_dir"]
    s12_dir = root / cfg["paths"]["s12_output_dir"]
    s13_dir = root / cfg["paths"]["s13_output_dir"]
    out_dir = root / cfg["paths"]["s14_output_dir"]
    models_dir = out_dir / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    s07_schema_path = s07_dir / f"D2_S07_TENSOR_SCHEMA_{year}.json"
    s07_qc_path = s07_dir / f"D2_S07_QC_REPORT_{year}.json"
    split_master_path = s10_dir / f"D2_S10_GROUP_AWARE_SPLIT_MASTER_{year}.csv"
    s10_freeze_path = s10_dir / f"D2_S10_SPLIT_FREEZE_{year}.json"
    s11_freeze_path = s11_dir / f"D2_S11_PREPROCESSING_FREEZE_{year}.json"
    s12_freeze_path = s12_dir / f"D2_S12_BASELINE_FREEZE_{year}.json"
    s12_qc_path = s12_dir / f"D2_S12_QC_REPORT_{year}.json"
    s12_feature_master_path = s12_dir / f"D2_S12_TRAIN_VAL_FEATURE_MASTER_{year}.csv"
    s12_metrics_path = s12_dir / f"D2_S12_BASELINE_METRICS_{year}.csv"
    s13_freeze_path = s13_dir / f"D2_S13_NEURAL_FREEZE_{year}.json"
    s13_qc_path = s13_dir / f"D2_S13_QC_REPORT_{year}.json"

    outputs = {
        "feature_master": out_dir / f"D2_S14_TRAIN_VAL_SPATIAL_FEATURE_MASTER_{year}.csv",
        "feature_schema": out_dir / f"D2_S14_FEATURE_SCHEMA_{year}.json",
        "cv_model_selection": out_dir / f"D2_S14_TRAIN_CV_MODEL_SELECTION_{year}.csv",
        "cv_fold_metrics": out_dir / f"D2_S14_TRAIN_CV_FOLD_METRICS_{year}.csv",
        "threshold_selection": out_dir / f"D2_S14_TRAIN_OOF_THRESHOLD_SELECTION_{year}.csv",
        "metrics": out_dir / f"D2_S14_FUSION_METRICS_{year}.csv",
        "train_oof_predictions": out_dir / f"D2_S14_TRAIN_OOF_PREDICTIONS_{year}.csv",
        "val_predictions": out_dir / f"D2_S14_VAL_PREDICTIONS_{year}.csv",
        "comparison": out_dir / f"D2_S14_DEVELOPMENT_COMPARISON_{year}.csv",
        "leakage_audit": out_dir / f"D2_S14_LEAKAGE_AUDIT_{year}.csv",
        "protocol": out_dir / f"D2_S14_FUSION_PROTOCOL_{year}.json",
        "freeze_manifest": out_dir / f"D2_S14_FUSION_FREEZE_{year}.json",
        "qc_report": out_dir / f"D2_S14_QC_REPORT_{year}.json",
    }
    model_paths = {rep: models_dir / f"D2_S14_{rep}_LOGREG_{year}.joblib" for rep in REPRESENTATIONS}

    print("[S14-1/10] Reading frozen S10-S13 lineage and S07 tensor schema...", flush=True)
    s07_schema = _read_json(s07_schema_path, "S07 schema")
    s07_qc = _read_json(s07_qc_path, "S07 QC")
    s10_freeze = _read_json(s10_freeze_path, "S10 freeze")
    s11_freeze = _read_json(s11_freeze_path, "S11 freeze")
    s12_freeze = _read_json(s12_freeze_path, "S12 freeze")
    s12_qc = _read_json(s12_qc_path, "S12 QC")
    s13_freeze = _read_json(s13_freeze_path, "S13 freeze")
    s13_qc = _read_json(s13_qc_path, "S13 QC")
    for name, obj in [("S07", s07_qc), ("S10", s10_freeze), ("S11", s11_freeze), ("S12", s12_freeze), ("S12-QC", s12_qc), ("S13", s13_freeze), ("S13-QC", s13_qc)]:
        if obj.get("status") != "PASS":
            raise S14Error(f"{name} is not PASS")

    split_master = _validate_split_master(pd.read_csv(split_master_path, encoding="utf-8-sig"))
    train = split_master.loc[split_master["split"].eq("TRAIN")].reset_index(drop=True)
    val = split_master.loc[split_master["split"].eq("VAL")].reset_index(drop=True)
    test = split_master.loc[split_master["split"].eq("TEST")].reset_index(drop=True)
    if set(train["split_anchor_group_id"]).intersection(set(val["split_anchor_group_id"])):
        raise S14Error("TRAIN/VAL group overlap before S14")
    print(f"          Samples={len(split_master):,} | TRAIN={len(train):,} | VAL={len(val):,} | TEST locked={len(test):,}", flush=True)

    expected_shape = tuple(int(x) for x in s07_schema.get("sample_tensor_shape", []))
    expected_offsets = np.asarray(s07_schema.get("slot_offsets_min", []), dtype=np.int16)
    if len(expected_shape) != 4 or expected_shape[0] != 19 or expected_shape[1] != 3:
        raise S14Error(f"Unexpected S07 tensor shape: {expected_shape}")
    if expected_offsets.shape != (19,) or tuple(s07_schema.get("bands", [])) != EXPECTED_BANDS:
        raise S14Error("Unexpected S07 temporal/band schema")
    for off in protocol["near_t0_offsets_min"]:
        if int(np.sum(expected_offsets == int(off))) != 1:
            raise S14Error(f"Configured near-t0 offset missing from S07: {off}")

    split_hash = sha256_file(split_master_path)
    s07_schema_hash = sha256_file(s07_schema_path)
    s12_freeze_hash = sha256_file(s12_freeze_path)
    s13_freeze_hash = sha256_file(s13_freeze_path)
    if _clean_text(s10_freeze.get("lineage", {}).get("split_master_sha256", "")) != split_hash:
        raise S14Error("S10 split hash mismatch")

    print("[S14-2/10] Freezing compact spatial-physics protocol and TEST-nonuse guardrails...", flush=True)
    freeze_cfg = cfg_s14.get("freeze_policy", {}) if isinstance(cfg_s14.get("freeze_policy", {}), Mapping) else {}
    existing = _verify_existing_freeze(outputs["freeze_manifest"], protocol_sha256, split_hash, s12_freeze_hash, s13_freeze_hash, s07_schema_hash)
    if existing is not None:
        if existing.get("_incompatible_existing_freeze"):
            if bool(freeze_cfg.get("refuse_incompatible_existing_freeze", True)):
                raise S14Error("Incompatible PASS S14 freeze exists; use a reviewed new rule_version/output directory")
        elif bool(freeze_cfg.get("reuse_existing_if_compatible", True)):
            for key, path_str in existing.get("outputs", {}).items():
                p = Path(str(path_str))
                if not p.exists():
                    raise S14Error(f"Frozen S14 output missing: {key} -> {p}")
                expected = _clean_text(existing.get("output_hashes", {}).get(f"{key}_sha256", ""))
                if expected and sha256_file(p) != expected:
                    raise S14Error(f"Frozen S14 output hash mismatch: {key}")
            for rep, path_str in existing.get("model_files", {}).items():
                p = Path(str(path_str))
                expected = _clean_text(existing.get("model_hashes", {}).get(f"{rep}_sha256", ""))
                if not p.exists() or len(expected) != 64 or sha256_file(p) != expected:
                    raise S14Error(f"Frozen S14 model missing/hash mismatch: {rep}")
            reused = dict(existing)
            reused["reused_existing_freeze"] = True
            return reused

    write_json(outputs["protocol"], {
        "dataset": "MCFire Dataset-v2", "stage": "S14_COMPACT_SPATIAL_PHYSICS_FUSION", "year": int(year),
        "created_utc": utc_now_iso(), "protocol": protocol, "protocol_sha256": protocol_sha256,
        "test_policy": "TRAIN-only grouped CV and TRAIN-OOF threshold selection; VAL development evaluation only; TEST tensors never opened/scored.",
    })

    print("[S14-3/10] Loading frozen S12 COMPACT26 features for TRAIN/VAL only...", flush=True)
    s12_features, compact_names = _read_s12_compact_feature_master(s12_feature_master_path)
    s12_features["sample_id"] = s12_features["sample_id"].astype(str)
    allowed_ids = set(train["sample_id"]).union(set(val["sample_id"]))
    if set(s12_features["sample_id"]) != allowed_ids:
        raise S14Error("S12 TRAIN/VAL feature master sample set does not match frozen S10 TRAIN+VAL")

    print("[S14-4/10] Extracting label-independent near-t0 spatial morphology from TRAIN/VAL tensors only...", flush=True)
    spatial_names = _spatial_feature_names(protocol["near_t0_offsets_min"])
    verify_hash = bool(protocol["verify_train_val_tensor_sha256"])
    min_region = int(protocol["min_region_common_valid_pixels"])
    min_bg = int(protocol["min_background_common_valid_pixels"])
    accessed_train = accessed_val = accessed_test = 0
    rows: list[dict[str, Any]] = []
    audits: list[dict[str, Any]] = []
    dev = pd.concat([train, val], ignore_index=True)
    for row in _iter_progress((r for _, r in dev.iterrows()), total=len(dev), desc="S14 spatial extraction"):
        split = str(row["split"])
        if split == "TEST":
            accessed_test += 1
            raise S14Error("S14 attempted to open TEST tensor")
        tensor = _read_tensor(root, row, expected_shape, expected_offsets, verify_hash)
        spatial, audit = _extract_spatial48(tensor, protocol["near_t0_offsets_min"], min_region, min_bg)
        if split == "TRAIN": accessed_train += 1
        elif split == "VAL": accessed_val += 1
        else: raise S14Error(f"Unexpected development split: {split}")
        rr = {
            "sample_id": str(row["sample_id"]), "split_anchor_group_id": str(row["split_anchor_group_id"]),
            "final_label": str(row["final_label"]), "binary_label": int(row["binary_label"]), "split": split,
        }
        rr.update({n: float(v) for n, v in zip(spatial_names, spatial.tolist())})
        rows.append(rr)
        audits.append({"sample_id": str(row["sample_id"]), "split": split, **audit})

    spatial_df = pd.DataFrame(rows)
    compact_df = s12_features[["sample_id", *compact_names]].copy()
    fused = spatial_df.merge(compact_df, on="sample_id", how="left", validate="one_to_one")
    if fused[compact_names].isna().all(axis=1).any():
        raise S14Error("COMPACT26 merge failure")
    fused.to_csv(outputs["feature_master"], index=False, encoding="utf-8-sig")
    unusable_near_slots = int(sum(max(0, int(x["near_t0_slot_valid_count"]) - int(x["near_t0_metric_usable_count"])) for x in audits))
    print(f"          Features={len(fused):,} | TRAIN opened={accessed_train:,} | VAL opened={accessed_val:,} | TEST opened={accessed_test} | valid-but-spatial-unusable near-t0 slots={unusable_near_slots:,}", flush=True)

    write_json(outputs["feature_schema"], {
        "dataset": "MCFire Dataset-v2", "stage": "S14_COMPACT_SPATIAL_PHYSICS_FUSION", "year": int(year),
        "created_utc": utc_now_iso(), "source_tensor_shape": list(expected_shape), "bands": list(EXPECTED_BANDS),
        "near_t0_offsets_min": protocol["near_t0_offsets_min"],
        "representations": {
            "SPATIAL48": {"n_features": 48, "feature_names": spatial_names},
            "FUSION74": {"n_features": 74, "feature_names": compact_names + spatial_names, "components": ["S12_COMPACT26", "S14_SPATIAL48"]},
        },
        "spatial_design": {
            "radii_km": [2.0, 5.0, 7.5, 10.0], "background_km": [10.0, 30.0],
            "hot_fraction_thresholds": ["background B07 P95", "background B07 P99"],
            "distance_features": "Radial distance from frozen event/control center using S07 distance_km; no S09 audit flags are used.",
        },
        "labels_used_to_construct_features": False, "s08_s09_outputs_used_as_features": False, "test_features_materialized": False,
    })

    print("[S14-5/10] Running TRAIN-only grouped CV for SPATIAL48 and FUSION74...", flush=True)
    train_f = fused.loc[fused["split"].eq("TRAIN")].reset_index(drop=True)
    val_f = fused.loc[fused["split"].eq("VAL")].reset_index(drop=True)
    y_train = train_f["binary_label"].to_numpy(dtype=int)
    y_val = val_f["binary_label"].to_numpy(dtype=int)
    g_train = train_f["split_anchor_group_id"].astype(str).to_numpy()
    rep_cols = {"SPATIAL48": spatial_names, "FUSION74": compact_names + spatial_names}
    results: dict[str, dict[str, Any]] = {}
    for rep in REPRESENTATIONS:
        X_train = train_f[rep_cols[rep]].to_numpy(dtype=np.float64)
        X_val = val_f[rep_cols[rep]].to_numpy(dtype=np.float64)
        if np.isinf(X_train).any() or np.isinf(X_val).any():
            raise S14Error(f"Infinite feature in {rep}")
        results[rep] = _fit_one_representation(rep, X_train, y_train, g_train, X_val, y_val, train_f, val_f, protocol)

    print("[S14-6/10] Freezing TRAIN-CV hyperparameters / TRAIN-OOF thresholds and evaluating VAL...", flush=True)
    pd.concat([r["cv_candidates"] for r in results.values()], ignore_index=True).to_csv(outputs["cv_model_selection"], index=False, encoding="utf-8-sig")
    pd.concat([r["cv_fold_rows"] for r in results.values()], ignore_index=True).to_csv(outputs["cv_fold_metrics"], index=False, encoding="utf-8-sig")
    th_frames = []
    metric_rows = []
    oof_frames = []
    val_frames = []
    for rep, r in results.items():
        th = r["threshold_curve"].copy(); th.insert(0, "representation", rep); th["selected"] = np.isclose(th["threshold"], r["selected_threshold"]); th_frames.append(th)
        for eval_name, met in [("TRAIN_GROUP_CV_OOF_SELECTED_THRESHOLD", r["train_oof_metrics"]), ("VAL_SELECTED_THRESHOLD", r["val_metrics"]), ("VAL_THRESHOLD_0P5_DIAGNOSTIC", r["val_metrics_0p5"])]:
            metric_rows.append({"representation": rep, "evaluation": eval_name, "C": r["best_c"], "class_weight": r["best_class_weight"], **met})
        oof_frames.append(r["train_oof_predictions"]); val_frames.append(r["val_predictions"])
        joblib.dump(r["model"], model_paths[rep], compress=3)
    pd.concat(th_frames, ignore_index=True).to_csv(outputs["threshold_selection"], index=False, encoding="utf-8-sig")
    metrics_df = pd.DataFrame(metric_rows); metrics_df.to_csv(outputs["metrics"], index=False, encoding="utf-8-sig")
    pd.concat(oof_frames, ignore_index=True).to_csv(outputs["train_oof_predictions"], index=False, encoding="utf-8-sig")
    pd.concat(val_frames, ignore_index=True).to_csv(outputs["val_predictions"], index=False, encoding="utf-8-sig")

    print("[S14-7/10] Comparing S12/S13 references with S14 spatial/fusion development results...", flush=True)
    comparison_rows: list[dict[str, Any]] = []
    s12_metrics = pd.read_csv(s12_metrics_path, encoding="utf-8-sig")
    for rep in ["COMPACT26", "TRAJECTORY133"]:
        q = s12_metrics[(s12_metrics["representation"] == rep) & (s12_metrics["evaluation"] == "VAL_SELECTED_THRESHOLD")]
        if len(q) == 1:
            r = q.iloc[0]
            comparison_rows.append({"stage": "S12", "representation": rep, "balanced_accuracy": r["balanced_accuracy"], "roc_auc": r["roc_auc"], "f1": r["f1"], "test_used": False})
    s13_metrics_path = s13_dir / f"D2_S13_NEURAL_METRICS_{year}.csv"
    if s13_metrics_path.exists():
        sm = pd.read_csv(s13_metrics_path, encoding="utf-8-sig")
        for rep in ["MASKED_GRU12", "MASKED_TCN12"]:
            if "architecture" in sm.columns:
                q = sm[sm["architecture"].astype(str).eq(rep)].copy()
                if "partition" in q.columns:
                    q = q[q["partition"].astype(str).eq("VAL_INNER_TRAIN_SELECTED_THRESHOLD")]
            elif "representation" in sm.columns:
                q = sm[sm["representation"].astype(str).eq(rep)].copy()
                if "evaluation" in q.columns:
                    q = q[q["evaluation"].astype(str).str.contains("VAL") & ~q["evaluation"].astype(str).str.contains("0P5")]
            else:
                q = pd.DataFrame()
            if len(q) >= 1:
                r = q.iloc[0]
                ba = r.get("balanced_accuracy", r.get("val_balanced_accuracy", np.nan))
                auc = r.get("roc_auc", r.get("val_roc_auc", np.nan))
                f1 = r.get("f1", r.get("val_f1", np.nan))
                comparison_rows.append({"stage": "S13", "representation": rep, "balanced_accuracy": ba, "roc_auc": auc, "f1": f1, "test_used": False})
    for rep, r in results.items():
        m = r["val_metrics"]
        comparison_rows.append({"stage": "S14", "representation": rep, "balanced_accuracy": m["balanced_accuracy"], "roc_auc": m["roc_auc"], "f1": m["f1"], "test_used": False})
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(outputs["comparison"], index=False, encoding="utf-8-sig")
    ranked = comparison[np.isfinite(pd.to_numeric(comparison["balanced_accuracy"], errors="coerce"))].copy()
    ranked["balanced_accuracy"] = pd.to_numeric(ranked["balanced_accuracy"], errors="coerce")
    ranked["roc_auc"] = pd.to_numeric(ranked["roc_auc"], errors="coerce")
    ranked["f1"] = pd.to_numeric(ranked["f1"], errors="coerce")
    best = ranked.sort_values(["balanced_accuracy", "roc_auc", "f1"], ascending=[False, False, False], kind="mergesort").iloc[0]
    recommendation = str(best["representation"])

    print("[S14-8/10] Writing strict TEST-nonuse and no-audit-feature leakage audit...", flush=True)
    leakage = pd.DataFrame([
        {"check": "train_tensor_files_opened", "value": accessed_train, "pass": accessed_train == len(train)},
        {"check": "val_tensor_files_opened", "value": accessed_val, "pass": accessed_val == len(val)},
        {"check": "test_tensor_files_opened", "value": accessed_test, "pass": accessed_test == 0},
        {"check": "test_samples_scored", "value": 0, "pass": True},
        {"check": "hyperparameters_selected_on", "value": "TRAIN_GROUP_CV_ONLY", "pass": True},
        {"check": "thresholds_selected_on", "value": "TRAIN_GROUP_OOF_ONLY", "pass": True},
        {"check": "s08_s09_outputs_used_as_features", "value": False, "pass": True},
        {"check": "val_used_for_model_fitting_or_threshold_selection", "value": False, "pass": True},
    ])
    leakage.to_csv(outputs["leakage_audit"], index=False, encoding="utf-8-sig")

    print("[S14-9/10] Running scientific/lineage QC and freezing model artifacts...", flush=True)
    technical_qc = {
        "all_upstream_pass": True,
        "sample_closure": len(fused) == len(train) + len(val),
        "test_tensor_access_zero": accessed_test == 0,
        "test_scoring_zero": True,
        "train_val_open_counts_closed": accessed_train == len(train) and accessed_val == len(val),
        "spatial48_dimension": len(spatial_names) == 48,
        "fusion74_dimension": len(compact_names) + len(spatial_names) == 74,
        "no_s08_s09_features": True,
        "train_val_groups_disjoint": not bool(set(train["split_anchor_group_id"]).intersection(set(val["split_anchor_group_id"]))),
        "both_s14_models_written": all(p.exists() for p in model_paths.values()),
    }
    technical_pass = all(bool(v) for v in technical_qc.values())
    readiness = "READY_FOR_S15_ROBUSTNESS_AND_FINAL_MODEL_FREEZE" if technical_pass else "NOT_READY"

    output_hashes = {f"{k}_sha256": sha256_file(v) for k, v in outputs.items() if k not in {"freeze_manifest", "qc_report"} and v.exists()}
    model_hashes = {f"{k}_sha256": sha256_file(v) for k, v in model_paths.items()}
    summary = {
        "dataset": "MCFire Dataset-v2", "stage": "S14_COMPACT_SPATIAL_PHYSICS_FUSION",
        "status": "PASS" if technical_pass else "FAIL", "year": int(year), "created_utc": utc_now_iso(),
        "rule_version": protocol["rule_version"], "readiness": readiness, "reused_existing_freeze": False,
        "protocol_sha256": protocol_sha256,
        "counts": {"all_samples": len(split_master), "train": len(train), "val": len(val), "test_locked": len(test), "train_opened": accessed_train, "val_opened": accessed_val, "test_opened": accessed_test},
        "representations": {"SPATIAL48": 48, "FUSION74": 74},
        "model_summary": {rep: {"C": r["best_c"], "class_weight": r["best_class_weight"], "threshold": r["selected_threshold"], "train_oof": r["train_oof_metrics"], "val": r["val_metrics"]} for rep, r in results.items()},
        "development_recommendation": {"best_val_representation": recommendation, "selection_basis": "VAL balanced accuracy after all S14 model/threshold choices were frozen using TRAIN only; TEST not used."},
        "lineage": {
            "s07_tensor_schema": str(s07_schema_path), "s07_tensor_schema_sha256": s07_schema_hash,
            "s10_split_master": str(split_master_path), "s10_split_master_sha256": split_hash,
            "s11_freeze": str(s11_freeze_path), "s11_freeze_sha256": sha256_file(s11_freeze_path),
            "s12_freeze": str(s12_freeze_path), "s12_freeze_sha256": s12_freeze_hash,
            "s13_freeze": str(s13_freeze_path), "s13_freeze_sha256": s13_freeze_hash,
        },
        "guardrails": [
            "S14 opens only TRAIN/VAL S07 tensors; TEST remains unopened and unscored.",
            "SPATIAL48 is label-independent and uses only S07 raw BT/masks/distance_km at causal near-t0 slots -20/-10/0.",
            "S08 thermal-onset and S09 spatial/parallax audit outputs are not features.",
            "FUSION74 concatenates frozen S12 COMPACT26 with S14 SPATIAL48; no TEST-derived preprocessing is introduced.",
            "Hyperparameters are selected by group-aware CV inside TRAIN; thresholds by TRAIN OOF only; VAL is development evaluation only.",
        ],
        "technical_qc": technical_qc,
        "outputs": {k: str(v) for k, v in outputs.items()}, "output_hashes": output_hashes,
        "model_files": {k: str(v) for k, v in model_paths.items()}, "model_hashes": model_hashes,
    }
    write_json(outputs["freeze_manifest"], summary)
    write_json(outputs["qc_report"], summary)

    print("[S14-10/10] Verifying written hashes and final TEST-untouched readiness...", flush=True)
    for rep, p in model_paths.items():
        if sha256_file(p) != model_hashes[f"{rep}_sha256"]:
            raise S14Error(f"Post-write model hash verification failed: {rep}")
    if not technical_pass:
        failed = [k for k, v in technical_qc.items() if not bool(v)]
        raise S14Error(f"S14 technical QC failed: {failed}")
    return summary
