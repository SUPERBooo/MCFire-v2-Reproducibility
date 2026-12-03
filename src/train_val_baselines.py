from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

try:
    from sklearn.model_selection import StratifiedGroupKFold  # type: ignore
except ImportError:  # scikit-learn < 1.1 fallback
    StratifiedGroupKFold = None  # type: ignore
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .common import sha256_file, utc_now_iso, write_json


class S12Error(RuntimeError):
    pass


EXPECTED_BANDS: tuple[str, str, str] = ("B07", "B14", "B15")
EXPECTED_SPLITS: tuple[str, str, str] = ("TRAIN", "VAL", "TEST")
SERIES_NAMES: tuple[str, ...] = (
    "delta_b07_p95_bgmed_k",
    "delta_b14_p95_bgmed_k",
    "delta_b15_p95_bgmed_k",
    "delta_btd0714_p95_bgmed_k",
    "delta_btd0715_p95_bgmed_k",
    "core_b07_p95_k",
)
SUMMARY_NAMES: tuple[str, ...] = ("median", "max", "near_t0_max", "slope_per_hour")
REPRESENTATIONS: tuple[str, str] = ("COMPACT26", "TRAJECTORY133")


def _read_json(path: Path, label: str) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found:\n{path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _stable_json_sha256(obj: Any) -> str:
    text = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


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
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "t", "yes", "y", "pass"}


def _require_columns(df: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise S12Error(f"{label} is missing required columns: {missing}")


def _iter_progress(items: Iterable[Any], total: int, desc: str, unit: str = "sample"):
    try:
        from tqdm.auto import tqdm  # type: ignore

        yield from tqdm(items, total=total, desc=desc, unit=unit, dynamic_ncols=True)
    except Exception:
        for i, item in enumerate(items, 1):
            if i == 1 or i % 100 == 0 or i == total:
                print(f"          {desc}: {i:,}/{total:,}", flush=True)
            yield item


def _resolve_path(root: Path, value: Any) -> Path:
    text = _clean_text(value)
    if not text:
        raise S12Error("Encountered an empty tensor_file path.")
    p = Path(text)
    return p if p.is_absolute() else (root / p).resolve()


def _validate_split_master(df: pd.DataFrame) -> pd.DataFrame:
    required = [
        "sample_id",
        "split_anchor_group_id",
        "final_label",
        "binary_label",
        "split",
        "tensor_file",
        "tensor_sha256",
    ]
    _require_columns(df, required, "S10 split master")
    out = df.copy()
    for c in ["sample_id", "split_anchor_group_id", "final_label", "split", "tensor_file", "tensor_sha256"]:
        out[c] = out[c].map(_clean_text)
    out["split"] = out["split"].str.upper()
    out["binary_label"] = pd.to_numeric(out["binary_label"], errors="raise").astype(int)

    if out["sample_id"].eq("").any() or out["sample_id"].duplicated().any():
        raise S12Error("S10 split master sample_id must be non-empty and unique.")
    if out["split_anchor_group_id"].eq("").any():
        raise S12Error("S10 split master contains empty split_anchor_group_id values.")
    if set(out["split"]) != set(EXPECTED_SPLITS):
        raise S12Error(f"Expected TRAIN/VAL/TEST in S10 split master; found {sorted(set(out['split']))}")
    expected = out["final_label"].map({"FIRE": 1, "NON_FIRE": 0})
    if expected.isna().any() or not out["binary_label"].eq(expected.astype(int)).all():
        raise S12Error("S10 label lineage is inconsistent.")
    nsplit = out.groupby("split_anchor_group_id")["split"].nunique()
    if int((nsplit > 1).sum()) != 0:
        bad = nsplit[nsplit > 1].head(10).index.tolist()
        raise S12Error(f"Group atomicity is violated before S12. Examples: {bad}")
    return out


def _protocol(cfg_s12: Mapping[str, Any]) -> dict[str, Any]:
    rule_version = str(cfg_s12.get("rule_version", "S12_v1_TRAIN_VAL_PHYSICS_BASELINES_A"))
    min_core = int(cfg_s12.get("min_core_all_band_valid_pixels", 3))
    min_bg = int(cfg_s12.get("min_background_all_band_valid_pixels", 10))
    if min_core < 1 or min_bg < 1:
        raise S12Error("S12 region-valid pixel minima must be positive integers.")

    cv_cfg = cfg_s12.get("cv", {}) if isinstance(cfg_s12.get("cv", {}), Mapping) else {}
    n_splits = int(cv_cfg.get("folds", 5))
    seed = int(cv_cfg.get("random_seed", 20260829))
    if n_splits < 3:
        raise S12Error("S12 cv.folds must be >=3.")

    model_cfg = cfg_s12.get("logistic_regression", {}) if isinstance(cfg_s12.get("logistic_regression", {}), Mapping) else {}
    c_grid = [float(x) for x in model_cfg.get("c_grid", [0.01, 0.1, 1.0, 10.0, 100.0])]
    if not c_grid or any((not np.isfinite(x) or x <= 0) for x in c_grid):
        raise S12Error(f"Invalid S12 logistic_regression.c_grid: {c_grid}")
    class_weight_grid_raw = model_cfg.get("class_weight_grid", ["NONE", "BALANCED"])
    class_weight_grid: list[str] = []
    for x in class_weight_grid_raw:
        s = str(x).strip().upper()
        if s not in {"NONE", "BALANCED"}:
            raise S12Error("class_weight_grid supports only NONE and BALANCED.")
        if s not in class_weight_grid:
            class_weight_grid.append(s)

    threshold_cfg = cfg_s12.get("threshold_selection", {}) if isinstance(cfg_s12.get("threshold_selection", {}), Mapping) else {}
    tmin = float(threshold_cfg.get("min", 0.05))
    tmax = float(threshold_cfg.get("max", 0.95))
    tstep = float(threshold_cfg.get("step", 0.005))
    if not (0 < tmin < tmax < 1) or tstep <= 0:
        raise S12Error("Invalid S12 threshold grid.")

    if bool(cfg_s12.get("test_tensor_access", False)):
        raise S12Error("S12_v1 scientifically forbids TEST tensor access; keep test_tensor_access=false.")
    if bool(cfg_s12.get("test_scoring", False)):
        raise S12Error("S12_v1 forbids TEST scoring; keep test_scoring=false.")
    if bool(cfg_s12.get("use_s08_s09_as_features", False)):
        raise S12Error("S12_v1 forbids using S08/S09 audit outcomes as model features.")

    return {
        "rule_version": rule_version,
        "scientific_role": "TRAIN_VAL_BASELINE_AND_REPRESENTATION_DEVELOPMENT",
        "feature_source": "S07_RAW_KELVIN_AND_EXPLICIT_MASKS",
        "representations": list(REPRESENTATIONS),
        "series": list(SERIES_NAMES),
        "compact_summary_statistics": list(SUMMARY_NAMES),
        "compact_missingness_features": ["valid_slot_fraction", "near_t0_valid_fraction"],
        "trajectory_feature_semantics": "6_PHYSICAL_SERIES_X_19_CAUSAL_SLOTS_PLUS_19_EXPLICIT_SLOT_VALID_FLAGS",
        "min_core_all_band_valid_pixels": min_core,
        "min_background_all_band_valid_pixels": min_bg,
        "core_quantile": 0.95,
        "background_statistic": "MEDIAN",
        "near_t0_offsets_min": [-20, -10, 0],
        "slope_time_unit": "K_PER_HOUR_OR_EQUIVALENT_SERIES_UNIT_PER_HOUR",
        "cv": {
            "splitter": "STRATIFIED_GROUP_KFOLD_WITH_GROUP_KFOLD_FALLBACK",
            "folds": n_splits,
            "shuffle": True,
            "random_seed": seed,
            "group_key": "split_anchor_group_id",
            "hyperparameter_selection_partition": "TRAIN_ONLY",
            "primary_metric": "ROC_AUC",
            "secondary_metric": "AVERAGE_PRECISION",
        },
        "model": {
            "type": "SimpleImputer(median,add_indicator=True)+StandardScaler+L2_LogisticRegression",
            "c_grid": c_grid,
            "class_weight_grid": class_weight_grid,
            "solver": str(model_cfg.get("solver", "liblinear")),
            "max_iter": int(model_cfg.get("max_iter", 3000)),
            "random_state": seed,
        },
        "threshold_selection": {
            "partition": "TRAIN_GROUP_CV_OOF_ONLY",
            "objective": "BALANCED_ACCURACY_THEN_MCC_THEN_DISTANCE_TO_0P5",
            "min": tmin,
            "max": tmax,
            "step": tstep,
        },
        "val_role": "DEVELOPMENT_EVALUATION_AND_REPRESENTATION_COMPARISON_ONLY",
        "test_tensor_access": False,
        "test_scoring": False,
        "test_hyperparameter_selection": False,
        "test_threshold_selection": False,
        "use_s08_s09_as_features": False,
        "label_modification": False,
        "sample_filtering": False,
        "class_balancing_by_resampling": False,
        "future_himawari_input": False,
    }


def _feature_names(offsets: np.ndarray) -> tuple[list[str], list[str]]:
    compact: list[str] = []
    for series in SERIES_NAMES:
        base = series.replace("_k", "")
        for summary in SUMMARY_NAMES:
            compact.append(f"c26__{base}__{summary}")
    compact.extend(["c26__valid_slot_fraction", "c26__near_t0_valid_fraction"])

    trajectory: list[str] = []
    for series in SERIES_NAMES:
        base = series.replace("_k", "")
        for off in offsets.tolist():
            suffix = f"m{abs(int(off)):03d}" if int(off) < 0 else "t000"
            trajectory.append(f"t133__{base}__{suffix}")
    for off in offsets.tolist():
        suffix = f"m{abs(int(off)):03d}" if int(off) < 0 else "t000"
        trajectory.append(f"t133__slot_valid__{suffix}")
    if len(compact) != 26 or len(trajectory) != 133:
        raise S12Error(f"Internal feature-dimension mismatch: compact={len(compact)} trajectory={len(trajectory)}")
    return compact, trajectory


def _read_tensor_for_features(
    root: Path,
    row: pd.Series,
    expected_shape: tuple[int, int, int, int],
    expected_offsets: np.ndarray,
    verify_hash: bool,
) -> dict[str, np.ndarray]:
    path = _resolve_path(root, row["tensor_file"])
    if not path.exists():
        raise FileNotFoundError(f"S07 tensor missing for {row['sample_id']}:\n{path}")
    if verify_hash:
        expected_hash = _clean_text(row.get("tensor_sha256", ""))
        if len(expected_hash) != 64:
            raise S12Error(f"Invalid tensor SHA256 in split master for {row['sample_id']}")
        actual = sha256_file(path)
        if actual != expected_hash:
            raise S12Error(f"Tensor SHA256 mismatch for {row['sample_id']}")

    with np.load(path, allow_pickle=False) as z:
        required = {
            "sample_id",
            "band_names",
            "slot_offset_min",
            "slot_valid_mask",
            "bt_k",
            "band_valid_mask",
            "all_band_valid_mask",
            "core_5km_mask",
            "background_10_30km_mask",
            "extraction_35km_mask",
            "temporal_interpolation_applied",
            "normalization_applied",
        }
        missing = sorted(required.difference(z.files))
        if missing:
            raise S12Error(f"Tensor {path.name} is missing S07 arrays required by S12: {missing}")
        sid = str(np.asarray(z["sample_id"]).item())
        if sid != str(row["sample_id"]):
            raise S12Error(f"sample_id mismatch: CSV={row['sample_id']} NPZ={sid}")
        bands = tuple(str(x) for x in np.asarray(z["band_names"]).tolist())
        if bands != EXPECTED_BANDS:
            raise S12Error(f"Unexpected band order for {sid}: {bands}")
        offsets = np.asarray(z["slot_offset_min"], dtype=np.int16)
        if not np.array_equal(offsets, expected_offsets):
            raise S12Error(f"Causal offsets differ from frozen S07 schema for {sid}")
        bt = np.asarray(z["bt_k"], dtype=np.float32)
        band_valid = np.asarray(z["band_valid_mask"], dtype=bool)
        all_valid = np.asarray(z["all_band_valid_mask"], dtype=bool)
        slot_valid = np.asarray(z["slot_valid_mask"], dtype=bool)
        core = np.asarray(z["core_5km_mask"], dtype=bool)
        bg = np.asarray(z["background_10_30km_mask"], dtype=bool)
        extraction = np.asarray(z["extraction_35km_mask"], dtype=bool)
        interp = _to_bool(np.asarray(z["temporal_interpolation_applied"]).item())
        norm = _to_bool(np.asarray(z["normalization_applied"]).item())

    if tuple(bt.shape) != expected_shape:
        raise S12Error(f"Unexpected tensor shape for {row['sample_id']}: {bt.shape} != {expected_shape}")
    t, b, h, w = expected_shape
    if band_valid.shape != bt.shape:
        raise S12Error(f"band_valid_mask shape mismatch for {row['sample_id']}")
    for name, arr in {"all_band_valid_mask": all_valid, "core_5km_mask": core, "background_10_30km_mask": bg, "extraction_35km_mask": extraction}.items():
        if arr.shape != (t, h, w):
            raise S12Error(f"{name} shape mismatch for {row['sample_id']}: {arr.shape}")
    if slot_valid.shape != (t,):
        raise S12Error(f"slot_valid_mask shape mismatch for {row['sample_id']}")
    if interp or norm:
        raise S12Error(f"S12 expects raw, non-interpolated, non-normalized S07 tensors: {row['sample_id']}")
    finite = np.isfinite(bt)
    if not np.array_equal(finite, band_valid):
        raise S12Error(f"band_valid_mask != isfinite(bt_k) for {row['sample_id']}")
    if not np.array_equal(np.all(band_valid, axis=1), all_valid):
        raise S12Error(f"all_band_valid_mask mismatch for {row['sample_id']}")
    if np.isfinite(bt[~slot_valid]).any():
        raise S12Error(f"Missing temporal slot contains finite BT for {row['sample_id']}")
    return {
        "bt_k": bt,
        "all_valid": all_valid,
        "slot_valid": slot_valid,
        "core": core,
        "background": bg,
        "extraction": extraction,
        "offsets": offsets,
    }


def _p95(values: np.ndarray) -> float:
    if values.size == 0:
        return float("nan")
    return float(np.percentile(values.astype(np.float64, copy=False), 95.0))


def _median(values: np.ndarray) -> float:
    if values.size == 0:
        return float("nan")
    return float(np.median(values.astype(np.float64, copy=False)))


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


def _extract_one(
    tensor: Mapping[str, np.ndarray],
    min_core: int,
    min_bg: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    bt = tensor["bt_k"]
    all_valid = tensor["all_valid"]
    slot_valid = tensor["slot_valid"]
    core = tensor["core"]
    bg = tensor["background"]
    offsets = tensor["offsets"]
    n_t = bt.shape[0]
    series = np.full((len(SERIES_NAMES), n_t), np.nan, dtype=np.float64)
    usable = np.zeros(n_t, dtype=bool)
    core_counts = np.zeros(n_t, dtype=np.int32)
    bg_counts = np.zeros(n_t, dtype=np.int32)

    for ti in range(n_t):
        if not bool(slot_valid[ti]):
            continue
        common = all_valid[ti]
        cm = common & core[ti]
        bm = common & bg[ti]
        nc = int(cm.sum())
        nb = int(bm.sum())
        core_counts[ti] = nc
        bg_counts[ti] = nb
        if nc < min_core or nb < min_bg:
            continue

        b07 = bt[ti, 0]
        b14 = bt[ti, 1]
        b15 = bt[ti, 2]
        c07 = _p95(b07[cm])
        c14 = _p95(b14[cm])
        c15 = _p95(b15[cm])
        g07 = _median(b07[bm])
        g14 = _median(b14[bm])
        g15 = _median(b15[bm])
        c_btd14 = _p95((b07 - b14)[cm])
        g_btd14 = _median((b07 - b14)[bm])
        c_btd15 = _p95((b07 - b15)[cm])
        g_btd15 = _median((b07 - b15)[bm])

        series[:, ti] = [
            c07 - g07,
            c14 - g14,
            c15 - g15,
            c_btd14 - g_btd14,
            c_btd15 - g_btd15,
            c07,
        ]
        usable[ti] = bool(np.isfinite(series[:, ti]).all())

    compact: list[float] = []
    near = np.isin(offsets, np.asarray([-20, -10, 0], dtype=np.int16))
    for si in range(len(SERIES_NAMES)):
        v = series[si]
        finite = np.isfinite(v)
        compact.append(float(np.nanmedian(v)) if finite.any() else float("nan"))
        compact.append(float(np.nanmax(v)) if finite.any() else float("nan"))
        near_values = v[near & finite]
        compact.append(float(np.max(near_values)) if near_values.size else float("nan"))
        compact.append(_slope_per_hour(v, offsets))
    compact.append(float(np.mean(slot_valid.astype(np.float64))))
    compact.append(float(np.mean(slot_valid[near].astype(np.float64))))

    trajectory = np.concatenate([series.reshape(-1), slot_valid.astype(np.float64)], axis=0)
    if len(compact) != 26 or trajectory.size != 133:
        raise S12Error("Internal S12 feature length mismatch.")

    audit = {
        "valid_slots": int(slot_valid.sum()),
        "usable_metric_slots": int(usable.sum()),
        "metric_unusable_valid_slots": int((slot_valid & ~usable).sum()),
        "min_core_common_valid_pixels_on_valid_slots": int(core_counts[slot_valid].min()) if slot_valid.any() else 0,
        "min_background_common_valid_pixels_on_valid_slots": int(bg_counts[slot_valid].min()) if slot_valid.any() else 0,
    }
    return np.asarray(compact, dtype=np.float64), trajectory.astype(np.float64), audit


def _build_estimator(c_value: float, class_weight_name: str, protocol: Mapping[str, Any]) -> Pipeline:
    model_cfg = protocol["model"]
    cw: str | None = "balanced" if class_weight_name == "BALANCED" else None
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            (
                "logreg",
                LogisticRegression(
                    C=float(c_value),
                    solver=str(model_cfg["solver"]),
                    class_weight=cw,
                    max_iter=int(model_cfg["max_iter"]),
                    random_state=int(model_cfg["random_state"]),
                ),
            ),
        ]
    )


def _probability_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=np.float64)
    pred = (p >= float(threshold)).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    return {
        "n": int(len(y)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "recall_sensitivity": float(recall_score(y, pred, zero_division=0)),
        "specificity": specificity,
        "precision": float(precision_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _select_threshold(y: np.ndarray, prob: np.ndarray, protocol: Mapping[str, Any]) -> tuple[float, pd.DataFrame]:
    cfg = protocol["threshold_selection"]
    thresholds = np.round(
        np.arange(float(cfg["min"]), float(cfg["max"]) + 0.5 * float(cfg["step"]), float(cfg["step"])),
        6,
    )
    rows: list[dict[str, Any]] = []
    for th in thresholds:
        m = _probability_metrics(y, prob, float(th))
        rows.append({"threshold": float(th), "balanced_accuracy": m["balanced_accuracy"], "mcc": m["mcc"], "f1": m["f1"]})
    df = pd.DataFrame(rows)
    df["distance_to_0p5"] = (df["threshold"] - 0.5).abs()
    best = df.sort_values(
        ["balanced_accuracy", "mcc", "distance_to_0p5", "threshold"],
        ascending=[False, False, True, True],
        kind="mergesort",
    ).iloc[0]
    return float(best["threshold"]), df


def _fit_one_representation(
    representation: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    g_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    train_meta: pd.DataFrame,
    val_meta: pd.DataFrame,
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    cv_cfg = protocol["cv"]
    if StratifiedGroupKFold is not None:
        splitter = StratifiedGroupKFold(
            n_splits=int(cv_cfg["folds"]),
            shuffle=True,
            random_state=int(cv_cfg["random_seed"]),
        )
        folds = list(splitter.split(X_train, y_train, groups=g_train))
        splitter_name = "StratifiedGroupKFold"
    else:
        splitter = GroupKFold(n_splits=int(cv_cfg["folds"]))
        folds = list(splitter.split(X_train, y_train, groups=g_train))
        splitter_name = "GroupKFold_fallback"
    if len(folds) != int(cv_cfg["folds"]):
        raise S12Error(f"Unexpected number of CV folds for {representation}")

    # Strictly verify group isolation inside every TRAIN CV fold.
    for fi, (tr, va) in enumerate(folds, 1):
        if set(g_train[tr]).intersection(set(g_train[va])):
            raise S12Error(f"TRAIN CV group leakage in {representation} fold {fi}")
        if len(np.unique(y_train[tr])) < 2 or len(np.unique(y_train[va])) < 2:
            raise S12Error(f"TRAIN CV fold {fi} lacks both classes for {representation}")

    selection_rows: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    print(f"          {representation}: TRAIN-only group-CV hyperparameter search...", flush=True)
    for c_value in protocol["model"]["c_grid"]:
        for cw_name in protocol["model"]["class_weight_grid"]:
            fold_auc: list[float] = []
            fold_ap: list[float] = []
            fold_ba: list[float] = []
            for fi, (tr, va) in enumerate(folds, 1):
                est = _build_estimator(float(c_value), str(cw_name), protocol)
                est.fit(X_train[tr], y_train[tr])
                prob = est.predict_proba(X_train[va])[:, 1]
                auc = float(roc_auc_score(y_train[va], prob))
                ap = float(average_precision_score(y_train[va], prob))
                ba = float(balanced_accuracy_score(y_train[va], (prob >= 0.5).astype(int)))
                fold_auc.append(auc)
                fold_ap.append(ap)
                fold_ba.append(ba)
                selection_rows.append({
                    "representation": representation,
                    "cv_splitter": splitter_name,
                    "C": float(c_value),
                    "class_weight": str(cw_name),
                    "fold": int(fi),
                    "roc_auc": auc,
                    "average_precision": ap,
                    "balanced_accuracy_at_0p5": ba,
                })
            candidates.append({
                "representation": representation,
                "C": float(c_value),
                "class_weight": str(cw_name),
                "mean_roc_auc": float(np.mean(fold_auc)),
                "mean_average_precision": float(np.mean(fold_ap)),
                "mean_balanced_accuracy_at_0p5": float(np.mean(fold_ba)),
                "std_roc_auc": float(np.std(fold_auc, ddof=0)),
            })

    cand = pd.DataFrame(candidates)
    cand["log10_c_distance_from_1"] = np.abs(np.log10(cand["C"].astype(float)))
    cand["class_weight_tiebreak"] = cand["class_weight"].map({"NONE": 0, "BALANCED": 1}).fillna(2)
    best = cand.sort_values(
        ["mean_roc_auc", "mean_average_precision", "mean_balanced_accuracy_at_0p5", "log10_c_distance_from_1", "class_weight_tiebreak"],
        ascending=[False, False, False, True, True],
        kind="mergesort",
    ).iloc[0]
    best_c = float(best["C"])
    best_cw = str(best["class_weight"])

    # OOF probabilities from the selected hyperparameters. Threshold is selected
    # here, still exclusively from TRAIN group-CV OOF predictions.
    oof_prob = np.full(len(y_train), np.nan, dtype=np.float64)
    oof_fold = np.full(len(y_train), -1, dtype=np.int16)
    for fi, (tr, va) in enumerate(folds, 1):
        est = _build_estimator(best_c, best_cw, protocol)
        est.fit(X_train[tr], y_train[tr])
        oof_prob[va] = est.predict_proba(X_train[va])[:, 1]
        oof_fold[va] = fi
    if not np.isfinite(oof_prob).all() or np.any(oof_fold < 1):
        raise S12Error(f"Incomplete TRAIN OOF predictions for {representation}")

    threshold, threshold_curve = _select_threshold(y_train, oof_prob, protocol)
    train_oof_metrics = _probability_metrics(y_train, oof_prob, threshold)

    final_model = _build_estimator(best_c, best_cw, protocol)
    final_model.fit(X_train, y_train)
    val_prob = final_model.predict_proba(X_val)[:, 1]
    val_metrics = _probability_metrics(y_val, val_prob, threshold)
    val_metrics_0p5 = _probability_metrics(y_val, val_prob, 0.5)

    oof_pred = train_meta[["sample_id", "split_anchor_group_id", "final_label", "binary_label"]].copy()
    oof_pred["representation"] = representation
    oof_pred["cv_fold"] = oof_fold
    oof_pred["prob_fire"] = oof_prob
    oof_pred["selected_threshold"] = threshold
    oof_pred["predicted_label"] = np.where(oof_prob >= threshold, "FIRE", "NON_FIRE")

    val_pred = val_meta[["sample_id", "split_anchor_group_id", "final_label", "binary_label"]].copy()
    val_pred["representation"] = representation
    val_pred["prob_fire"] = val_prob
    val_pred["selected_threshold"] = threshold
    val_pred["predicted_label"] = np.where(val_prob >= threshold, "FIRE", "NON_FIRE")

    cand["selected"] = (cand["C"].eq(best_c) & cand["class_weight"].eq(best_cw))
    return {
        "representation": representation,
        "best_c": best_c,
        "best_class_weight": best_cw,
        "selected_threshold": threshold,
        "cv_candidates": cand,
        "cv_fold_rows": pd.DataFrame(selection_rows),
        "threshold_curve": threshold_curve,
        "train_oof_metrics": train_oof_metrics,
        "val_metrics": val_metrics,
        "val_metrics_0p5": val_metrics_0p5,
        "train_oof_predictions": oof_pred,
        "val_predictions": val_pred,
        "model": final_model,
    }


def _verify_existing_freeze(
    freeze_path: Path,
    protocol_sha256: str,
    split_master_sha256: str,
    s11_freeze_sha256: str,
    s07_schema_sha256: str,
) -> dict[str, Any] | None:
    if not freeze_path.exists():
        return None
    existing = _read_json(freeze_path, "existing S12 freeze")
    if existing.get("status") != "PASS":
        return None
    compatible = (
        existing.get("protocol_sha256") == protocol_sha256
        and existing.get("lineage", {}).get("s10_split_master_sha256") == split_master_sha256
        and existing.get("lineage", {}).get("s11_freeze_sha256") == s11_freeze_sha256
        and existing.get("lineage", {}).get("s07_tensor_schema_sha256") == s07_schema_sha256
    )
    if compatible:
        return existing
    return {"_incompatible_existing_freeze": True, **existing}


def run_s12(root: Path, cfg: Mapping[str, Any], year: int) -> dict[str, Any]:
    cfg_s12 = cfg.get("s12", {})
    if not isinstance(cfg_s12, Mapping):
        raise S12Error("config.yaml must contain an s12 mapping.")
    protocol = _protocol(cfg_s12)
    protocol_sha256 = _stable_json_sha256(protocol)

    paths = cfg.get("paths", {})
    s07_dir = root / str(paths.get("s07_output_dir", "data/intermediate/S07_MASK_FIRST_TENSORS"))
    s10_dir = root / str(paths.get("s10_output_dir", "data/intermediate/S10_GROUP_AWARE_SPLIT"))
    s11_dir = root / str(paths.get("s11_output_dir", "data/intermediate/S11_TRAIN_ONLY_PREPROCESSING"))
    out_dir = root / str(paths.get("s12_output_dir", "data/intermediate/S12_TRAIN_VAL_BASELINES"))
    models_dir = out_dir / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    s07_schema_path = s07_dir / f"D2_S07_TENSOR_SCHEMA_{year}.json"
    s07_qc_path = s07_dir / f"D2_S07_QC_REPORT_{year}.json"
    split_master_path = s10_dir / f"D2_S10_GROUP_AWARE_SPLIT_MASTER_{year}.csv"
    s10_freeze_path = s10_dir / f"D2_S10_SPLIT_FREEZE_{year}.json"
    s10_qc_path = s10_dir / f"D2_S10_QC_REPORT_{year}.json"
    s11_stats_path = s11_dir / f"D2_S11_TRAIN_ONLY_PREPROCESSING_STATS_{year}.json"
    s11_freeze_path = s11_dir / f"D2_S11_PREPROCESSING_FREEZE_{year}.json"
    s11_qc_path = s11_dir / f"D2_S11_QC_REPORT_{year}.json"

    outputs = {
        "feature_master": out_dir / f"D2_S12_TRAIN_VAL_FEATURE_MASTER_{year}.csv",
        "feature_schema": out_dir / f"D2_S12_FEATURE_SCHEMA_{year}.json",
        "cv_model_selection": out_dir / f"D2_S12_TRAIN_CV_MODEL_SELECTION_{year}.csv",
        "cv_fold_metrics": out_dir / f"D2_S12_TRAIN_CV_FOLD_METRICS_{year}.csv",
        "threshold_selection": out_dir / f"D2_S12_TRAIN_OOF_THRESHOLD_SELECTION_{year}.csv",
        "baseline_metrics": out_dir / f"D2_S12_BASELINE_METRICS_{year}.csv",
        "train_oof_predictions": out_dir / f"D2_S12_TRAIN_OOF_PREDICTIONS_{year}.csv",
        "val_predictions": out_dir / f"D2_S12_VAL_PREDICTIONS_{year}.csv",
        "leakage_audit": out_dir / f"D2_S12_LEAKAGE_AUDIT_{year}.csv",
        "protocol": out_dir / f"D2_S12_BASELINE_PROTOCOL_{year}.json",
        "freeze_manifest": out_dir / f"D2_S12_BASELINE_FREEZE_{year}.json",
        "qc_report": out_dir / f"D2_S12_QC_REPORT_{year}.json",
    }
    model_paths = {rep: models_dir / f"D2_S12_{rep}_LOGREG_{year}.joblib" for rep in REPRESENTATIONS}

    print("[S12-1/10] Reading frozen S10 split, S11 preprocessing freeze, and S07 tensor schema...", flush=True)
    s07_schema = _read_json(s07_schema_path, "S07 tensor schema")
    s07_qc = _read_json(s07_qc_path, "S07 QC")
    s10_freeze = _read_json(s10_freeze_path, "S10 freeze")
    s10_qc = _read_json(s10_qc_path, "S10 QC")
    s11_stats = _read_json(s11_stats_path, "S11 preprocessing stats")
    s11_freeze = _read_json(s11_freeze_path, "S11 freeze")
    s11_qc = _read_json(s11_qc_path, "S11 QC")
    if s07_qc.get("status") != "PASS":
        raise S12Error("S07 QC is not PASS.")
    if s10_freeze.get("status") != "PASS" or s10_qc.get("status") != "PASS":
        raise S12Error("S10 freeze/QC is not PASS.")
    if s11_freeze.get("status") != "PASS" or s11_qc.get("status") != "PASS":
        raise S12Error("S11 freeze/QC is not PASS.")
    if s11_freeze.get("readiness") != "READY_FOR_S12_BASELINES_AND_REPRESENTATION_DEVELOPMENT":
        raise S12Error(f"S11 is not ready for S12: {s11_freeze.get('readiness')}")
    if str(s11_stats.get("fit_split", "")).upper() != "TRAIN" or int(s11_stats.get("test_used_for_fitting", -1)) != 0:
        raise S12Error("S11 preprocessing statistics do not certify TRAIN-only fitting.")

    split_master = _validate_split_master(pd.read_csv(split_master_path, encoding="utf-8-sig"))
    actual_split_hash = sha256_file(split_master_path)
    frozen_split_hash = _clean_text(s10_freeze.get("lineage", {}).get("split_master_sha256", ""))
    s11_seen_split_hash = _clean_text(s11_freeze.get("lineage", {}).get("s10_split_master_sha256", ""))
    if actual_split_hash != frozen_split_hash or actual_split_hash != s11_seen_split_hash:
        raise S12Error("S10 split hash does not match S10/S11 frozen lineage; refusing S12 development.")

    train = split_master.loc[split_master["split"].eq("TRAIN")].reset_index(drop=True)
    val = split_master.loc[split_master["split"].eq("VAL")].reset_index(drop=True)
    test = split_master.loc[split_master["split"].eq("TEST")].reset_index(drop=True)
    if set(train["split_anchor_group_id"]).intersection(set(val["split_anchor_group_id"])):
        raise S12Error("TRAIN/VAL groups overlap before S12.")
    print(
        f"          Samples={len(split_master):,} | TRAIN={len(train):,} | VAL={len(val):,} | "
        f"TEST locked={len(test):,} (TEST tensors will not be opened)",
        flush=True,
    )

    shape_raw = s07_schema.get("sample_tensor_shape")
    if not isinstance(shape_raw, list) or len(shape_raw) != 4:
        raise S12Error(f"Invalid S07 sample_tensor_shape: {shape_raw}")
    expected_shape = tuple(int(x) for x in shape_raw)
    if expected_shape[0] != 19 or expected_shape[1] != 3:
        raise S12Error(f"S12 expects [19,3,H,W] S07 tensors, got {expected_shape}")
    if tuple(s07_schema.get("bands", [])) != EXPECTED_BANDS:
        raise S12Error("S07 band order is not B07/B14/B15.")
    expected_offsets = np.asarray(s07_schema.get("slot_offsets_min", []), dtype=np.int16)
    if expected_offsets.shape != (19,):
        raise S12Error(f"Invalid S07 slot_offsets_min: {expected_offsets.tolist()}")
    compact_names, trajectory_names = _feature_names(expected_offsets)

    print("[S12-2/10] Freezing TRAIN-only CV / TRAIN-OOF threshold / TEST-untouched protocol...", flush=True)
    protocol_payload = {
        "dataset": "MCFire Dataset-v2",
        "stage": "S12_TRAIN_VAL_BASELINES",
        "year": int(year),
        "created_utc": utc_now_iso(),
        "protocol": protocol,
        "protocol_sha256": protocol_sha256,
        "test_policy": "No TEST tensor is opened, no TEST prediction is produced, and no TEST label or metric participates in model/threshold/representation selection in S12.",
    }

    s07_schema_hash = sha256_file(s07_schema_path)
    s11_freeze_hash = sha256_file(s11_freeze_path)
    existing = _verify_existing_freeze(outputs["freeze_manifest"], protocol_sha256, actual_split_hash, s11_freeze_hash, s07_schema_hash)
    freeze_cfg = cfg_s12.get("freeze_policy", {}) if isinstance(cfg_s12.get("freeze_policy", {}), Mapping) else {}
    if existing is not None:
        if existing.get("_incompatible_existing_freeze"):
            if bool(freeze_cfg.get("refuse_incompatible_existing_freeze", True)):
                raise S12Error("An incompatible PASS S12 freeze already exists. Use a reviewed new rule_version/output directory; do not silently redefine development results.")
        elif bool(freeze_cfg.get("reuse_existing_if_compatible", True)):
            stored = existing.get("output_hashes", {})
            for key, path_str in existing.get("outputs", {}).items():
                p = Path(str(path_str))
                if not p.exists():
                    raise S12Error(f"Compatible S12 freeze exists but output is missing: {key} -> {p}")
                expected_hash = _clean_text(stored.get(f"{key}_sha256", ""))
                if expected_hash and sha256_file(p) != expected_hash:
                    raise S12Error(f"Existing S12 output hash mismatch: {key}")
            for rep, path_str in existing.get("model_files", {}).items():
                p = Path(str(path_str))
                expected_hash = _clean_text(existing.get("model_hashes", {}).get(f"{rep}_sha256", ""))
                if not p.exists() or len(expected_hash) != 64 or sha256_file(p) != expected_hash:
                    raise S12Error(f"Existing frozen S12 model missing/hash mismatch: {rep}")
            reused = dict(existing)
            reused["reused_existing_freeze"] = True
            return reused
    write_json(outputs["protocol"], protocol_payload)

    print("[S12-3/10] Extracting label-independent physical features from TRAIN/VAL tensors only...", flush=True)
    verify_hash = bool(cfg_s12.get("verify_train_val_tensor_sha256", True))
    feature_rows: list[dict[str, Any]] = []
    feature_audit_rows: list[dict[str, Any]] = []
    accessed_train = 0
    accessed_val = 0
    accessed_test = 0
    min_core = int(protocol["min_core_all_band_valid_pixels"])
    min_bg = int(protocol["min_background_all_band_valid_pixels"])

    dev = pd.concat([train, val], ignore_index=True)
    for row in _iter_progress((r for _, r in dev.iterrows()), total=len(dev), desc="S12 feature extraction"):
        split = str(row["split"])
        if split == "TEST":
            accessed_test += 1
            raise S12Error("Internal guardrail violation: S12 attempted to open a TEST tensor.")
        tensor = _read_tensor_for_features(root, row, expected_shape, expected_offsets, verify_hash)
        compact, trajectory, audit = _extract_one(tensor, min_core=min_core, min_bg=min_bg)
        if split == "TRAIN":
            accessed_train += 1
        elif split == "VAL":
            accessed_val += 1
        else:
            raise S12Error(f"Unexpected development split: {split}")
        fr: dict[str, Any] = {
            "sample_id": str(row["sample_id"]),
            "split_anchor_group_id": str(row["split_anchor_group_id"]),
            "final_label": str(row["final_label"]),
            "binary_label": int(row["binary_label"]),
            "split": split,
        }
        fr.update({name: float(value) for name, value in zip(compact_names, compact.tolist())})
        fr.update({name: float(value) for name, value in zip(trajectory_names, trajectory.tolist())})
        feature_rows.append(fr)
        feature_audit_rows.append({"sample_id": str(row["sample_id"]), "split": split, **audit})

    features = pd.DataFrame(feature_rows)
    if len(features) != len(train) + len(val):
        raise S12Error("TRAIN/VAL feature row count is not closed.")
    if (features["split"] == "TEST").any() or accessed_test != 0:
        raise S12Error("TEST contamination detected in S12 feature extraction.")
    if features["sample_id"].duplicated().any():
        raise S12Error("Duplicate sample_id in S12 feature master.")
    features.to_csv(outputs["feature_master"], index=False, encoding="utf-8-sig")

    schema_payload = {
        "dataset": "MCFire Dataset-v2",
        "stage": "S12_TRAIN_VAL_BASELINES",
        "year": int(year),
        "created_utc": utc_now_iso(),
        "source_tensor_shape": list(expected_shape),
        "slot_offsets_min": [int(x) for x in expected_offsets.tolist()],
        "bands": list(EXPECTED_BANDS),
        "representations": {
            "COMPACT26": {
                "n_features": len(compact_names),
                "feature_names": compact_names,
                "description": "Six label-independent physical thermal series summarized by median/max/near-t0-max/slope, plus valid-slot and near-t0-valid fractions.",
            },
            "TRAJECTORY133": {
                "n_features": len(trajectory_names),
                "feature_names": trajectory_names,
                "description": "Six physical series retained at all 19 causal slots (114 values) plus 19 explicit slot-valid flags; no future slots.",
            },
        },
        "physical_series_definitions": {
            "delta_b07_p95_bgmed_k": "P95(core B07) - median(background B07)",
            "delta_b14_p95_bgmed_k": "P95(core B14) - median(background B14)",
            "delta_b15_p95_bgmed_k": "P95(core B15) - median(background B15)",
            "delta_btd0714_p95_bgmed_k": "P95(core [B07-B14]) - median(background [B07-B14])",
            "delta_btd0715_p95_bgmed_k": "P95(core [B07-B15]) - median(background [B07-B15])",
            "core_b07_p95_k": "P95(core B07)",
        },
        "regions": {"core": "<=5 km frozen S07 core mask", "background": "10-30 km frozen S07 background mask"},
        "validity": f"slot_valid AND common B07/B14/B15 valid; require core>={min_core} pixels and background>={min_bg} pixels",
        "labels_used_to_construct_features": False,
        "s08_s09_audit_outputs_used_as_features": False,
        "test_features_materialized": False,
    }
    write_json(outputs["feature_schema"], schema_payload)

    audit_df = pd.DataFrame(feature_audit_rows)
    unusable_valid_slots = int(audit_df["metric_unusable_valid_slots"].sum())
    print(
        f"          Features={len(features):,} (TRAIN={accessed_train:,}, VAL={accessed_val:,}, TEST opened={accessed_test}) | "
        f"valid-but-metric-unusable slots={unusable_valid_slots:,}",
        flush=True,
    )

    print("[S12-4/10] Building TRAIN-only grouped CV matrices; TEST remains absent...", flush=True)
    train_f = features.loc[features["split"].eq("TRAIN")].reset_index(drop=True)
    val_f = features.loc[features["split"].eq("VAL")].reset_index(drop=True)
    y_train = train_f["binary_label"].to_numpy(dtype=int)
    y_val = val_f["binary_label"].to_numpy(dtype=int)
    g_train = train_f["split_anchor_group_id"].astype(str).to_numpy()
    if len(np.unique(g_train)) < int(protocol["cv"]["folds"]):
        raise S12Error("Too few TRAIN groups for configured CV folds.")

    rep_columns = {"COMPACT26": compact_names, "TRAJECTORY133": trajectory_names}
    results: dict[str, dict[str, Any]] = {}
    for rep in REPRESENTATIONS:
        X_train = train_f[rep_columns[rep]].to_numpy(dtype=np.float64)
        X_val = val_f[rep_columns[rep]].to_numpy(dtype=np.float64)
        if np.isinf(X_train).any() or np.isinf(X_val).any():
            raise S12Error(f"Infinite feature detected in {rep}; only finite or NaN is allowed.")
        results[rep] = _fit_one_representation(
            rep,
            X_train,
            y_train,
            g_train,
            X_val,
            y_val,
            train_f,
            val_f,
            protocol,
        )

    print("[S12-5/10] Freezing TRAIN-CV hyperparameters and TRAIN-OOF thresholds...", flush=True)
    cv_selection_frames: list[pd.DataFrame] = []
    cv_fold_frames: list[pd.DataFrame] = []
    threshold_frames: list[pd.DataFrame] = []
    for rep, r in results.items():
        tmp = r["cv_candidates"].copy()
        cv_selection_frames.append(tmp)
        cv_fold_frames.append(r["cv_fold_rows"].copy())
        th = r["threshold_curve"].copy()
        th.insert(0, "representation", rep)
        th["selected"] = np.isclose(th["threshold"].astype(float), float(r["selected_threshold"]), atol=1e-12)
        threshold_frames.append(th)
    pd.concat(cv_selection_frames, ignore_index=True).to_csv(outputs["cv_model_selection"], index=False, encoding="utf-8-sig")
    pd.concat(cv_fold_frames, ignore_index=True).to_csv(outputs["cv_fold_metrics"], index=False, encoding="utf-8-sig")
    pd.concat(threshold_frames, ignore_index=True).to_csv(outputs["threshold_selection"], index=False, encoding="utf-8-sig")

    print("[S12-6/10] Fitting selected baseline models on full TRAIN and evaluating VAL only...", flush=True)
    metric_rows: list[dict[str, Any]] = []
    oof_frames: list[pd.DataFrame] = []
    val_frames: list[pd.DataFrame] = []
    for rep, r in results.items():
        for eval_name, metric_dict in [
            ("TRAIN_GROUP_CV_OOF_SELECTED_THRESHOLD", r["train_oof_metrics"]),
            ("VAL_SELECTED_THRESHOLD", r["val_metrics"]),
            ("VAL_THRESHOLD_0P5_DIAGNOSTIC", r["val_metrics_0p5"]),
        ]:
            metric_rows.append({
                "representation": rep,
                "evaluation": eval_name,
                "C": float(r["best_c"]),
                "class_weight": str(r["best_class_weight"]),
                **metric_dict,
            })
        oof_frames.append(r["train_oof_predictions"])
        val_frames.append(r["val_predictions"])
        joblib.dump(r["model"], model_paths[rep], compress=3)

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(outputs["baseline_metrics"], index=False, encoding="utf-8-sig")
    pd.concat(oof_frames, ignore_index=True).to_csv(outputs["train_oof_predictions"], index=False, encoding="utf-8-sig")
    pd.concat(val_frames, ignore_index=True).to_csv(outputs["val_predictions"], index=False, encoding="utf-8-sig")

    val_selected = metrics_df.loc[metrics_df["evaluation"].eq("VAL_SELECTED_THRESHOLD")].copy()
    val_selected["representation_order"] = val_selected["representation"].map({"COMPACT26": 0, "TRAJECTORY133": 1})
    best_val = val_selected.sort_values(
        ["balanced_accuracy", "roc_auc", "average_precision", "mcc", "representation_order"],
        ascending=[False, False, False, False, True],
        kind="mergesort",
    ).iloc[0]
    recommended_rep = str(best_val["representation"])

    print("[S12-7/10] Writing explicit leakage / TEST-nonuse audit...", flush=True)
    leakage_rows = [
        {"check": "s10_test_remains_locked", "value": True, "pass": True},
        {"check": "train_tensor_files_opened", "value": int(accessed_train), "pass": accessed_train == len(train)},
        {"check": "val_tensor_files_opened", "value": int(accessed_val), "pass": accessed_val == len(val)},
        {"check": "test_tensor_files_opened", "value": int(accessed_test), "pass": accessed_test == 0},
        {"check": "test_samples_feature_materialized", "value": 0, "pass": True},
        {"check": "test_samples_scored", "value": 0, "pass": True},
        {"check": "hyperparameter_selection_partition", "value": "TRAIN_GROUP_CV_ONLY", "pass": True},
        {"check": "threshold_selection_partition", "value": "TRAIN_GROUP_CV_OOF_ONLY", "pass": True},
        {"check": "val_used_for_hyperparameter_selection", "value": False, "pass": True},
        {"check": "val_used_for_threshold_selection", "value": False, "pass": True},
        {"check": "val_used_for_development_representation_comparison", "value": True, "pass": True},
        {"check": "test_used_for_representation_comparison", "value": False, "pass": True},
        {"check": "s08_s09_diagnostics_used_as_features", "value": False, "pass": True},
        {"check": "features_constructed_without_label_values", "value": True, "pass": True},
        {"check": "future_himawari_slots_used", "value": False, "pass": bool(np.max(expected_offsets) <= 0)},
        {"check": "train_val_group_overlap", "value": 0, "pass": True},
        {"check": "resampling_or_smote", "value": False, "pass": True},
    ]
    leakage_df = pd.DataFrame(leakage_rows)
    leakage_df.to_csv(outputs["leakage_audit"], index=False, encoding="utf-8-sig")

    print("[S12-8/10] Running representation/model scientific QC...", flush=True)
    test_ids_in_features = set(test["sample_id"].astype(str)).intersection(set(features["sample_id"].astype(str)))
    test_ids_in_val_predictions = set(test["sample_id"].astype(str)).intersection(set(pd.concat(val_frames)["sample_id"].astype(str)))
    test_ids_in_oof = set(test["sample_id"].astype(str)).intersection(set(pd.concat(oof_frames)["sample_id"].astype(str)))
    technical_qc = {
        "s07_qc_pass": s07_qc.get("status") == "PASS",
        "s10_qc_pass": s10_qc.get("status") == "PASS",
        "s11_qc_pass": s11_qc.get("status") == "PASS",
        "s11_train_only_preprocessing_certified": str(s11_stats.get("fit_split", "")).upper() == "TRAIN" and int(s11_stats.get("test_used_for_fitting", -1)) == 0,
        "s10_split_hash_matches_s10_and_s11_freezes": actual_split_hash == frozen_split_hash == s11_seen_split_hash,
        "train_val_group_overlap_zero": len(set(train["split_anchor_group_id"]).intersection(set(val["split_anchor_group_id"]))) == 0,
        "feature_rows_equal_train_plus_val": len(features) == len(train) + len(val),
        "test_ids_absent_from_feature_master": len(test_ids_in_features) == 0,
        "test_ids_absent_from_train_oof": len(test_ids_in_oof) == 0,
        "test_ids_absent_from_val_predictions": len(test_ids_in_val_predictions) == 0,
        "test_tensor_access_zero": accessed_test == 0,
        "all_valid_slots_metric_usable": unusable_valid_slots == 0,
        "compact_dimension_26": len(compact_names) == 26,
        "trajectory_dimension_133": len(trajectory_names) == 133,
        "all_selected_thresholds_inside_0_1": all(0 < float(r["selected_threshold"]) < 1 for r in results.values()),
        "all_val_probabilities_finite": all(np.isfinite(r["val_predictions"]["prob_fire"].to_numpy(dtype=float)).all() for r in results.values()),
        "all_train_oof_probabilities_finite": all(np.isfinite(r["train_oof_predictions"]["prob_fire"].to_numpy(dtype=float)).all() for r in results.values()),
        "leakage_audit_all_pass": bool(leakage_df["pass"].map(_to_bool).all()),
        "no_s08_s09_features": protocol["use_s08_s09_as_features"] is False,
        "no_test_scoring": protocol["test_scoring"] is False,
    }
    technical_pass = all(bool(v) for v in technical_qc.values())
    readiness = "READY_FOR_S13_MASK_AWARE_NEURAL_BASELINES" if technical_pass else "S12_REVIEW_REQUIRED"

    print("[S12-9/10] Freezing reproducible TRAIN/VAL baseline artifacts and model files...", flush=True)
    output_hashes = {f"{k}_sha256": sha256_file(v) for k, v in outputs.items() if k not in {"freeze_manifest", "qc_report"} and v.exists()}
    model_hashes = {f"{rep}_sha256": sha256_file(path) for rep, path in model_paths.items()}
    model_summary = {
        rep: {
            "C": float(r["best_c"]),
            "class_weight": str(r["best_class_weight"]),
            "selected_threshold_from_train_oof": float(r["selected_threshold"]),
            "train_oof": r["train_oof_metrics"],
            "val": r["val_metrics"],
        }
        for rep, r in results.items()
    }
    report = {
        "dataset": "MCFire Dataset-v2",
        "stage": "S12_TRAIN_VAL_BASELINES",
        "status": "PASS" if technical_pass else "FAIL",
        "year": int(year),
        "created_utc": utc_now_iso(),
        "rule_version": protocol["rule_version"],
        "readiness": readiness,
        "reused_existing_freeze": False,
        "protocol_sha256": protocol_sha256,
        "counts": {
            "all_frozen_samples": int(len(split_master)),
            "train_samples": int(len(train)),
            "val_samples": int(len(val)),
            "test_samples_locked": int(len(test)),
            "train_tensor_files_opened": int(accessed_train),
            "val_tensor_files_opened": int(accessed_val),
            "test_tensor_files_opened": int(accessed_test),
            "test_samples_scored": 0,
            "train_groups": int(train["split_anchor_group_id"].nunique()),
            "val_groups": int(val["split_anchor_group_id"].nunique()),
        },
        "representations": {
            "COMPACT26": {"n_features": 26},
            "TRAJECTORY133": {"n_features": 133},
        },
        "model_summary": model_summary,
        "development_recommendation": {
            "best_val_representation": recommended_rep,
            "selection_basis": "VAL balanced accuracy at the threshold already selected from TRAIN grouped OOF; TEST not used.",
            "note": "This is a development recommendation, not a final TEST claim. S13+ may compare additional models using TRAIN/VAL only.",
        },
        "lineage": {
            "s07_tensor_schema": str(s07_schema_path),
            "s07_tensor_schema_sha256": s07_schema_hash,
            "s07_qc_report": str(s07_qc_path),
            "s07_qc_report_sha256": sha256_file(s07_qc_path),
            "s10_split_master": str(split_master_path),
            "s10_split_master_sha256": actual_split_hash,
            "s10_split_freeze": str(s10_freeze_path),
            "s10_split_freeze_sha256": sha256_file(s10_freeze_path),
            "s11_preprocessing_stats": str(s11_stats_path),
            "s11_preprocessing_stats_sha256": sha256_file(s11_stats_path),
            "s11_freeze": str(s11_freeze_path),
            "s11_freeze_sha256": s11_freeze_hash,
        },
        "guardrails": [
            "S12 opens only TRAIN and VAL S07 tensor files; TEST tensor files are not opened.",
            "Physical features are label-independent and use only causal slots -180..0 min.",
            "S08 thermal-onset and S09 spatial/parallax audit outcomes are not model features.",
            "Logistic-regression hyperparameters are selected only by grouped cross-validation inside TRAIN.",
            "Decision thresholds are selected only from TRAIN grouped out-of-fold predictions.",
            "VAL is used only for development evaluation/representation comparison after TRAIN-only choices are frozen.",
            "TEST has zero feature rows, zero predictions, zero metrics, and zero role in S12 selection.",
            "SimpleImputer and StandardScaler are fitted inside TRAIN CV folds and finally on full TRAIN only; no all-data preprocessing occurs.",
            "No SMOTE/resampling or label modification occurs.",
        ],
        "technical_qc": technical_qc,
        "outputs": {k: str(v) for k, v in outputs.items()},
        "output_hashes": output_hashes,
        "model_files": {k: str(v) for k, v in model_paths.items()},
        "model_hashes": model_hashes,
    }
    write_json(outputs["freeze_manifest"], report)
    # The QC report intentionally duplicates the final report so downstream
    # stages have a single status/readiness interface like S07-S11.
    write_json(outputs["qc_report"], report)

    print("[S12-10/10] Verifying written hashes and final TEST-untouched readiness...", flush=True)
    if sha256_file(outputs["feature_master"]) != output_hashes["feature_master_sha256"]:
        raise S12Error("Post-write feature_master hash verification failed.")
    for rep, p in model_paths.items():
        if sha256_file(p) != model_hashes[f"{rep}_sha256"]:
            raise S12Error(f"Post-write model hash verification failed: {rep}")

    if not technical_pass:
        failed = [k for k, v in technical_qc.items() if not bool(v)]
        raise S12Error(f"S12 technical QC failed: {failed}")
    return report
