"""
MCFire v4 — Task 4 (E4b): Auxiliary Confuser Inference & Evaluation
Unzips Colab-extracted auxiliary confuser 41x41 NPZs (mcfire_v4_aux_confusers_{2021..2025}.zip)
into auxiliary_confusers/npz/, builds the final auxiliary_confusers_index.csv,
and runs strictly leak-free LOYO inference using the saved 5-fold LOYO models from Task 2
(each confuser in year Y is scored by the model trained on the OTHER 4 years!).
Outputs hardening_v4/benchmarks/v4_e4b_confuser_eval.csv & .json:
  - FPR on RECURRENT_SOURCE (fraction predicted positive = compact fire)
  - TPR on LARGE_COMPLEX    (fraction predicted positive = detected as fire)
  - Overall + per-year + Wilson 95% CIs + mean predicted probabilities.
"""
from __future__ import annotations

import json
import math
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

BASE = Path(r"E:\Fire\标签制作\MCFire_Dataset_v2")
PUB_ROOT = BASE / "MCFire_Dataset_v2_MultiYear/MCFire_ScientificData_Final/MCFire_Public_Reproducibility"
V4_ROOT = BASE / "MCFire_Dataset_v4_Unified"
AUX_DIR = V4_ROOT / "auxiliary_confusers"
NPZ_DIR = AUX_DIR / "npz"
BENCH_DIR = V4_ROOT / "hardening_v4/benchmarks"
MODEL_DIR = BENCH_DIR / "saved_loyo_models"

sys.path.insert(0, str(PUB_ROOT))
sys.path.insert(0, str(V4_ROOT))
from src.historical.train_val_baselines import _extract_one as extract_compact26
from src.historical.compact_spatial_physics_fusion import _extract_spatial48
from v4_models import predict_neural_bundle


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2))


def extract_aux_one(npz_path: Path):
    with np.load(npz_path, allow_pickle=False) as z:
        sid = str(z["sample_id"].item())
        aux_label = str(z["aux_label"].item())
        bt = np.asarray(z["bt_k"], dtype=np.float32)
        all_valid = np.asarray(z["all_band_valid_mask"], dtype=bool)
        slot_valid = np.asarray(z["slot_valid_mask"], dtype=bool)
        core = np.asarray(z["core_5km_mask"], dtype=bool)
        background = np.asarray(z["background_10_30km_mask"], dtype=bool)
        distance = np.asarray(z["distance_km"], dtype=np.float32)
        extraction = np.asarray(z["extraction_35km_mask"], dtype=bool)
        offsets = np.asarray(z["slot_offset_min"], dtype=np.int16)

    t_dict = {
        "bt_k": bt, "bt": bt, "all_valid": all_valid, "slot_valid": slot_valid,
        "core": core, "background": background, "extraction": extraction,
        "offsets": offsets, "distance": distance,
    }
    c26, _, _ = extract_compact26(t_dict, min_core=3, min_bg=10)
    s48, _ = _extract_spatial48(t_dict, (-20, -10, 0), min_region=3, min_bg=10)
    f74 = np.concatenate([c26, s48]).astype(np.float32)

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
            db07[t] = bt[t, 0] - float(np.median(bt[t, 0][bm]))
            dbtd[t] = btd[t] - float(np.median((bt[t, 0] - bt[t, 1])[bm]))
    cnn = np.stack([bt[:, 0], bt[:, 1], bt[:, 2], btd, db07, dbtd, avc, core_c, dist_c], axis=1).astype(np.float16)
    return sid, aux_label, str(npz_path.name), f74, cnn, slot_valid


def main():
    NPZ_DIR.mkdir(parents=True, exist_ok=True)
    # Unzip any Colab ZIPs placed in auxiliary_confusers/
    for zp in sorted(AUX_DIR.glob("mcfire_v4_aux_confusers_*.zip")):
        with zipfile.ZipFile(zp) as zf:
            zf.extractall(NPZ_DIR)

    npz_files = sorted(NPZ_DIR.glob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(
            f"No confuser NPZs found in {NPZ_DIR}. Please run auxiliary_confusers/MCFire_v4_E4b_Confusers_Colab.ipynb "
            "in Google Colab and place the 5 output ZIPs in auxiliary_confusers/."
        )

    man = pd.read_csv(AUX_DIR / "auxiliary_confusers_manifest_1000.csv")
    print(f"Found {len(npz_files)} ready 41x41 confuser NPZs. Extracting features...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(extract_aux_one, npz_files))

    sids = [r[0] for r in res]
    fnames = [r[2] for r in res]
    X_f74 = np.stack([r[3] for r in res], axis=0)
    X_cnn = np.stack([r[4] for r in res], axis=0)
    M_slot = np.stack([r[5] for r in res], axis=0)

    idx_df = pd.DataFrame({"sample_id": sids, "npz_file": fnames}).merge(man, on="sample_id", how="left")
    idx_df.to_csv(AUX_DIR / "auxiliary_confusers_ready_index.csv", index=False)

    # Strictly leak-free LOYO inference: confusers from year Y scored by LOYO model trained on years != Y
    for mcol in ["prob_lr", "pred_lr", "prob_lgb", "pred_lgb", "prob_cnn", "pred_cnn", "prob_trf", "pred_trf"]:
        idx_df[mcol] = np.nan

    for yr in [2021, 2022, 2023, 2024, 2025]:
        mask = (idx_df["year"] == yr).to_numpy()
        if not mask.any():
            continue
        i_yr = np.flatnonzero(mask)

        b_lr = joblib.load(MODEL_DIR / f"loyo_{yr}_lr.joblib")
        p_lr = b_lr["model"].predict_proba(X_f74[i_yr])[:, 1]
        idx_df.loc[mask, "prob_lr"] = p_lr
        idx_df.loc[mask, "pred_lr"] = (p_lr >= b_lr["thr"]).astype(int)

        b_lgb = joblib.load(MODEL_DIR / f"loyo_{yr}_lgb.joblib")
        p_lgb = b_lgb["model"].predict_proba(X_f74[i_yr])[:, 1]
        idx_df.loc[mask, "prob_lgb"] = p_lgb
        idx_df.loc[mask, "pred_lgb"] = (p_lgb >= b_lgb["thr"]).astype(int)

        b_cnn = torch.load(MODEL_DIR / f"loyo_{yr}_stcnn.pt", weights_only=False)
        p_cnn = predict_neural_bundle(b_cnn, X_cnn[i_yr], M_slot[i_yr])
        idx_df.loc[mask, "prob_cnn"] = p_cnn
        idx_df.loc[mask, "pred_cnn"] = (p_cnn >= b_cnn["thr"]).astype(int)

        b_trf = torch.load(MODEL_DIR / f"loyo_{yr}_sttransformer.pt", weights_only=False)
        p_trf = predict_neural_bundle(b_trf, X_cnn[i_yr], M_slot[i_yr])
        idx_df.loc[mask, "prob_trf"] = p_trf
        idx_df.loc[mask, "pred_trf"] = (p_trf >= b_trf["thr"]).astype(int)

    idx_df.to_csv(BENCH_DIR / "v4_e4b_confuser_predictions.csv", index=False)

    rows = []
    model_specs = [
        ("LR_FUSION74", "prob_lr", "pred_lr"),
        ("LightGBM_FUSION74", "prob_lgb", "pred_lgb"),
        ("MaskAwareSTCNN_4D", "prob_cnn", "pred_cnn"),
        ("MaskAwareSTTransformer_4D", "prob_trf", "pred_trf"),
    ]
    for mname, pc, yc in model_specs:
        for yr in [2021, 2022, 2023, 2024, 2025, "ALL_5YR"]:
            sub = idx_df if yr == "ALL_5YR" else idx_df[idx_df["year"] == yr]
            rs = sub[sub["aux_label"] == "RECURRENT_SOURCE"]
            lc = sub[sub["aux_label"] == "LARGE_COMPLEX"]
            rs_k, rs_n = int(rs[yc].sum()), len(rs)
            lc_k, lc_n = int(lc[yc].sum()), len(lc)
            rs_lo, rs_hi = wilson_ci(rs_k, rs_n)
            lc_lo, lc_hi = wilson_ci(lc_k, lc_n)
            rows.append({
                "model": mname, "year": str(yr), "protocol": "LOYO_held_out_year",
                "recurrent_source_n": rs_n, "recurrent_source_fp_n": rs_k,
                "recurrent_source_fpr_pct": round(rs_k / max(rs_n, 1) * 100.0, 2),
                "recurrent_source_fpr_ci95": f"[{rs_lo:.2f}, {rs_hi:.2f}]",
                "recurrent_source_prob_mean": round(float(rs[pc].mean()), 4),
                "large_complex_n": lc_n, "large_complex_tp_n": lc_k,
                "large_complex_tpr_pct": round(lc_k / max(lc_n, 1) * 100.0, 2),
                "large_complex_tpr_ci95": f"[{lc_lo:.2f}, {lc_hi:.2f}]",
                "large_complex_prob_mean": round(float(lc[pc].mean()), 4),
            })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(BENCH_DIR / "v4_e4b_confuser_eval.csv", index=False)
    print("=== Task 4 (E4b) Confuser Evaluation Complete ===")
    print(out_df[out_df["year"] == "ALL_5YR"].to_string(index=False))


if __name__ == "__main__":
    main()
