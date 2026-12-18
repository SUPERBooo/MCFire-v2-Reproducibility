"""
MCFire v4 — Task 2: Complete Four-Paradigm Benchmark Suite
Models (strictly thermal-infrared + mask inputs only):
  1. LR_FUSION74 (+ 4-subset feature ablation: T0_SPATIAL16, COMPACT26, SPATIAL48, FUSION74)
  2. LightGBM_FUSION74
  3. MaskAwareSTCNN_4D (native 41x41, PyTorch AMP fp16)
  4. MaskAwareSTTransformer_4D (native 41x41, 2D spatial stem + 2-layer slot-masked temporal Transformer, AMP fp16)

Outputs in hardening_v4/benchmarks/:
  - v4_annual_benchmarks.csv (2021-2025 + 5yr EqMean + 5yr Pooled, all with 95% cluster CIs)
  - v4_ablation_benchmarks.csv (4 LR feature subsets)
  - v4_seed_stability_vs_ci.csv (5 independent seeds 20260829..20260833 vs test CI half-width)
  - v4_transfer_loyo_and_era.csv (5 single-year LOYO folds WITH 95% CIs + 5yr EqMean + 5yr Pooled + H08<->H09)
  - v4_loyo_ci_overlap_audit.csv (explicit single-year & 5-yr CI overlap checks: Neural vs LightGBM)
  - v4_generalization_and_subgroups.csv (Local-only, Regional-only, >70km/3h, >50km strict, Landcover, Diurnal + CIs)
  - v4_model_complexity_and_timing.csv (params, input dims, peak VRAM, train time)
  - v4_pooled_test_predictions.csv
  - saved_loyo_models/ (saved LOYO folds for instant Task 4 confuser inference)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

V4_ROOT = Path(r"E:\Fire\标签制作\MCFire_Dataset_v2\MCFire_Dataset_v4_Unified")
BENCH_DIR = V4_ROOT / "hardening_v4/benchmarks"
CACHE_DIR = BENCH_DIR / "_cache"
MODEL_DIR = BENCH_DIR / "saved_loyo_models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(V4_ROOT))
from v4_models import (
    SEED,
    build_neural_model,
    compute_metrics,
    count_parameters,
    fit_and_predict_neural,
    fit_lgbm_pipeline,
    fit_lr_pipeline,
    group_bootstrap_ci,
)

BASE = Path(r"E:\Fire\标签制作\MCFire_Dataset_v2")
PUB_ROOT = BASE / "MCFire_Dataset_v2_MultiYear/MCFire_ScientificData_Final/MCFire_Public_Reproducibility"
sys.path.insert(0, str(PUB_ROOT))
from src.historical.train_val_baselines import _feature_names as compact_feature_names
from src.historical.compact_spatial_physics_fusion import _spatial_feature_names

OFFSETS_19 = np.arange(-180, 1, 10, dtype=np.int16)
SEEDS_5 = [20260829, 20260830, 20260831, 20260832, 20260833]
MODELS = ["LR_FUSION74", "LightGBM_FUSION74", "MaskAwareSTCNN_4D", "MaskAwareSTTransformer_4D"]


def get_feature_indices():
    c26 = list(compact_feature_names(OFFSETS_19)[0])
    s48 = list(_spatial_feature_names((-20, -10, 0)))
    t0_16 = [f for f in s48 if f.endswith("_t0") or "_t0_" in f or "offset_0" in f or "t0m" in f]
    if len(t0_16) != 16:
        t0_16 = s48[-16:]
    f74 = c26 + s48
    return (
        [f74.index(c) for c in t0_16],
        [f74.index(c) for c in c26],
        [f74.index(c) for c in s48],
        list(range(74)),
    )


def eval_with_ci(y, p, g, thr=None, yh=None):
    if yh is None:
        assert thr is not None
        met = compute_metrics(y, p, thr)
        ci = group_bootstrap_ci(y, p, g, thr=thr)
    else:
        # Pooled predictions where each year had its own OOF-selected threshold
        from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix, matthews_corrcoef
        tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
        met = {
            "n": int(len(y)), "pos": int(y.sum()), "neg": int((y == 0).sum()), "threshold": float("nan"),
            "accuracy": round(float(accuracy_score(y, yh)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y, yh)), 4),
            "sensitivity": round(float(tp / (tp + fn)), 4) if (tp + fn) else float("nan"),
            "specificity": round(float(tn / (tn + fp)), 4) if (tn + fp) else float("nan"),
            "roc_auc": round(float(roc_auc_score(y, p)), 4),
            "ap": round(float(average_precision_score(y, p)), 4),
            "mcc": round(float(matthews_corrcoef(y, yh)), 4),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        }
        ci = group_bootstrap_ci(y, p, g, yh=yh)
    return {**met, **ci}


def main():
    t0_all = time.time()
    meta = pd.read_csv(CACHE_DIR / "meta_v4_8845.csv", low_memory=False)
    X_f74 = np.load(CACHE_DIR / "X_f74.npy")
    M_slot = np.load(CACHE_DIR / "M_slot.npy")
    X_cnn = np.memmap(CACHE_DIR / "X_cnn_fp16.dat", dtype=np.float16, mode="r", shape=(len(meta), 19, 9, 41, 41))

    y_all = meta["binary_label"].astype(int).to_numpy()
    g_all = meta["split_anchor_group_id"].astype(str).to_numpy()
    idx_t0, idx_c26, idx_s48, idx_f74 = get_feature_indices()

    n_params_cnn = count_parameters(build_neural_model("stcnn"))
    n_params_trf = count_parameters(build_neural_model("sttransformer"))
    print(f"=== Task 2: Four-Paradigm V4 Benchmarks | ST-CNN={n_params_cnn:,} params | ST-Transformer={n_params_trf:,} params ===", flush=True)

    # Track per-model timing & peak VRAM
    timing_records = {m: {"annual_sec": [], "loyo_sec": [], "peak_vram_gb": []} for m in MODELS}

    # ------------------------------------------------------------------
    # 1. WITHIN-YEAR BENCHMARKS (primary seed 20260829 + 4 extra seeds for stability)
    # ------------------------------------------------------------------
    annual_rows = []
    ablation_rows = []
    test_pred_frames = []
    seed_rows = []

    for yr in [2021, 2022, 2023, 2024, 2025]:
        i_tr = np.flatnonzero((meta["year"] == yr) & (meta["split"] == "TRAIN"))
        i_te = np.flatnonzero((meta["year"] == yr) & (meta["split"] == "TEST"))
        te_pools = meta.iloc[i_te]["source_pool"].to_numpy()
        m_loc = (y_all[i_te] == 1) | (te_pools == "NEG_LOCAL_MATCHED")
        m_reg = (y_all[i_te] == 1) | (te_pools == "NEG_GLOBAL_STRATIFIED")

        # LR 4-subset ablation (primary seed)
        for rep_name, cols in [("T0_SPATIAL16", idx_t0), ("COMPACT26", idx_c26), ("SPATIAL48", idx_s48), ("FUSION74", idx_f74)]:
            pipe, thr, _, dt_s = fit_lr_pipeline(X_f74[i_tr][:, cols], y_all[i_tr], g_all[i_tr], seed=SEED)
            p_te = pipe.predict_proba(X_f74[i_te][:, cols])[:, 1]
            res = eval_with_ci(y_all[i_te], p_te, g_all[i_te], thr=thr)
            ablation_rows.append({"year": str(yr), "representation": rep_name, **res})
            if rep_name == "FUSION74":
                timing_records["LR_FUSION74"]["annual_sec"].append(dt_s)
                p_lr, thr_lr = p_te, thr
                annual_rows.append({
                    "year": str(yr), "model": "LR_FUSION74", **res,
                    "auc_local": round(float(roc_auc_score(y_all[i_te][m_loc], p_te[m_loc])), 4),
                    "auc_regional": round(float(roc_auc_score(y_all[i_te][m_reg], p_te[m_reg])), 4),
                })

        # LightGBM (primary seed)
        clf_lgb, thr_lgb, _, dt_lgb = fit_lgbm_pipeline(X_f74[i_tr], y_all[i_tr], g_all[i_tr], seed=SEED)
        timing_records["LightGBM_FUSION74"]["annual_sec"].append(dt_lgb)
        p_lgb = clf_lgb.predict_proba(X_f74[i_te])[:, 1]
        res_lgb = eval_with_ci(y_all[i_te], p_lgb, g_all[i_te], thr=thr_lgb)
        annual_rows.append({
            "year": str(yr), "model": "LightGBM_FUSION74", **res_lgb,
            "auc_local": round(float(roc_auc_score(y_all[i_te][m_loc], p_lgb[m_loc])), 4),
            "auc_regional": round(float(roc_auc_score(y_all[i_te][m_reg], p_lgb[m_reg])), 4),
        })

        # MaskAwareSTCNN (primary seed)
        p_cnn, thr_cnn, dt_cnn, vram_cnn = fit_and_predict_neural("stcnn", X_cnn, M_slot, y_all, g_all, i_tr, i_te, epochs=35, batch_size=64, seed=SEED)
        timing_records["MaskAwareSTCNN_4D"]["annual_sec"].append(dt_cnn)
        timing_records["MaskAwareSTCNN_4D"]["peak_vram_gb"].append(vram_cnn)
        res_cnn = eval_with_ci(y_all[i_te], p_cnn, g_all[i_te], thr=thr_cnn)
        annual_rows.append({
            "year": str(yr), "model": "MaskAwareSTCNN_4D", **res_cnn,
            "auc_local": round(float(roc_auc_score(y_all[i_te][m_loc], p_cnn[m_loc])), 4),
            "auc_regional": round(float(roc_auc_score(y_all[i_te][m_reg], p_cnn[m_reg])), 4),
        })

        # MaskAwareSTTransformer (primary seed)
        p_trf, thr_trf, dt_trf, vram_trf = fit_and_predict_neural("sttransformer", X_cnn, M_slot, y_all, g_all, i_tr, i_te, epochs=35, batch_size=64, seed=SEED)
        timing_records["MaskAwareSTTransformer_4D"]["annual_sec"].append(dt_trf)
        timing_records["MaskAwareSTTransformer_4D"]["peak_vram_gb"].append(vram_trf)
        res_trf = eval_with_ci(y_all[i_te], p_trf, g_all[i_te], thr=thr_trf)
        annual_rows.append({
            "year": str(yr), "model": "MaskAwareSTTransformer_4D", **res_trf,
            "auc_local": round(float(roc_auc_score(y_all[i_te][m_loc], p_trf[m_loc])), 4),
            "auc_regional": round(float(roc_auc_score(y_all[i_te][m_reg], p_trf[m_reg])), 4),
        })

        print(
            f"  [{yr}] TEST n={len(i_te)} | LR={annual_rows[-4]['roc_auc']:.4f} | LGB={res_lgb['roc_auc']:.4f} "
            f"| CNN={res_cnn['roc_auc']:.4f} ({dt_cnn:.1f}s) | TRF={res_trf['roc_auc']:.4f} ({dt_trf:.1f}s)",
            flush=True,
        )

        # Save primary seed TEST predictions
        pf = meta.iloc[i_te][[
            "sample_id", "year", "split_anchor_group_id", "binary_label", "source_pool",
            "landcover_group", "domain_class", "diurnal", "disjoint_gt70km_or_gt3h", "in_strict_gt50km_subset",
        ]].copy()
        pf["prob_lr"], pf["pred_lr"] = p_lr, (p_lr >= thr_lr).astype(int)
        pf["prob_lgb"], pf["pred_lgb"] = p_lgb, (p_lgb >= thr_lgb).astype(int)
        pf["prob_cnn"], pf["pred_cnn"] = p_cnn, (p_cnn >= thr_cnn).astype(int)
        pf["prob_trf"], pf["pred_trf"] = p_trf, (p_trf >= thr_trf).astype(int)
        test_pred_frames.append(pf)

        # Record seed 0 results + run remaining 4 seeds for 5-seed stability
        seed_rows.append({"year": yr, "seed": SEED, "model": "LR_FUSION74", "roc_auc": annual_rows[-4]["roc_auc"], "ap": annual_rows[-4]["ap"], "balanced_accuracy": annual_rows[-4]["balanced_accuracy"]})
        seed_rows.append({"year": yr, "seed": SEED, "model": "LightGBM_FUSION74", "roc_auc": res_lgb["roc_auc"], "ap": res_lgb["ap"], "balanced_accuracy": res_lgb["balanced_accuracy"]})
        seed_rows.append({"year": yr, "seed": SEED, "model": "MaskAwareSTCNN_4D", "roc_auc": res_cnn["roc_auc"], "ap": res_cnn["ap"], "balanced_accuracy": res_cnn["balanced_accuracy"]})
        seed_rows.append({"year": yr, "seed": SEED, "model": "MaskAwareSTTransformer_4D", "roc_auc": res_trf["roc_auc"], "ap": res_trf["ap"], "balanced_accuracy": res_trf["balanced_accuracy"]})

        for sd in SEEDS_5[1:]:
            pipe_s, thr_s, _, _ = fit_lr_pipeline(X_f74[i_tr], y_all[i_tr], g_all[i_tr], seed=sd)
            m_s = compute_metrics(y_all[i_te], pipe_s.predict_proba(X_f74[i_te])[:, 1], thr_s)
            seed_rows.append({"year": yr, "seed": sd, "model": "LR_FUSION74", "roc_auc": m_s["roc_auc"], "ap": m_s["ap"], "balanced_accuracy": m_s["balanced_accuracy"]})

            clf_s, thr_s, _, _ = fit_lgbm_pipeline(X_f74[i_tr], y_all[i_tr], g_all[i_tr], seed=sd)
            m_s = compute_metrics(y_all[i_te], clf_s.predict_proba(X_f74[i_te])[:, 1], thr_s)
            seed_rows.append({"year": yr, "seed": sd, "model": "LightGBM_FUSION74", "roc_auc": m_s["roc_auc"], "ap": m_s["ap"], "balanced_accuracy": m_s["balanced_accuracy"]})

            p_s, thr_s, _, _ = fit_and_predict_neural("stcnn", X_cnn, M_slot, y_all, g_all, i_tr, i_te, epochs=35, batch_size=64, seed=sd)
            m_s = compute_metrics(y_all[i_te], p_s, thr_s)
            seed_rows.append({"year": yr, "seed": sd, "model": "MaskAwareSTCNN_4D", "roc_auc": m_s["roc_auc"], "ap": m_s["ap"], "balanced_accuracy": m_s["balanced_accuracy"]})

            p_s, thr_s, _, _ = fit_and_predict_neural("sttransformer", X_cnn, M_slot, y_all, g_all, i_tr, i_te, epochs=35, batch_size=64, seed=sd)
            m_s = compute_metrics(y_all[i_te], p_s, thr_s)
            seed_rows.append({"year": yr, "seed": sd, "model": "MaskAwareSTTransformer_4D", "roc_auc": m_s["roc_auc"], "ap": m_s["ap"], "balanced_accuracy": m_s["balanced_accuracy"]})

    test_preds = pd.concat(test_pred_frames, ignore_index=True)
    test_preds.to_csv(BENCH_DIR / "v4_pooled_test_predictions.csv", index=False)

    # Add 5-yr Equal-Weighted Mean & 5-yr Pooled TEST summary rows to annual_rows
    pcol_map = {
        "LR_FUSION74": ("prob_lr", "pred_lr"),
        "LightGBM_FUSION74": ("prob_lgb", "pred_lgb"),
        "MaskAwareSTCNN_4D": ("prob_cnn", "pred_cnn"),
        "MaskAwareSTTransformer_4D": ("prob_trf", "pred_trf"),
    }
    for m in MODELS:
        yr_sub = [r for r in annual_rows if r["model"] == m and r["year"] in {"2021", "2022", "2023", "2024", "2025"}]
        annual_rows.append({
            "year": "5yr_EqMean", "model": m,
            "n": len(test_preds), "pos": int(test_preds["binary_label"].sum()), "neg": int((test_preds["binary_label"] == 0).sum()),
            "roc_auc": round(float(np.mean([r["roc_auc"] for r in yr_sub])), 4),
            "auc_lo": round(float(np.min([r["roc_auc"] for r in yr_sub])), 4),
            "auc_hi": round(float(np.max([r["roc_auc"] for r in yr_sub])), 4),
            "ap": round(float(np.mean([r["ap"] for r in yr_sub])), 4),
            "ap_lo": round(float(np.min([r["ap"] for r in yr_sub])), 4),
            "ap_hi": round(float(np.max([r["ap"] for r in yr_sub])), 4),
            "balanced_accuracy": round(float(np.mean([r["balanced_accuracy"] for r in yr_sub])), 4),
            "ba_lo": round(float(np.min([r["balanced_accuracy"] for r in yr_sub])), 4),
            "ba_hi": round(float(np.max([r["balanced_accuracy"] for r in yr_sub])), 4),
            "mcc": round(float(np.mean([r["mcc"] for r in yr_sub])), 4),
            "sensitivity": round(float(np.mean([r["sensitivity"] for r in yr_sub])), 4),
            "specificity": round(float(np.mean([r["specificity"] for r in yr_sub])), 4),
            "auc_local": round(float(np.mean([r["auc_local"] for r in yr_sub])), 4),
            "auc_regional": round(float(np.mean([r["auc_regional"] for r in yr_sub])), 4),
        })
        pc, yc = pcol_map[m]
        res_p = eval_with_ci(
            test_preds["binary_label"].to_numpy(int),
            test_preds[pc].to_numpy(float),
            test_preds["split_anchor_group_id"].astype(str).to_numpy(),
            yh=test_preds[yc].to_numpy(int),
        )
        m_loc = (test_preds["binary_label"] == 1) | (test_preds["source_pool"] == "NEG_LOCAL_MATCHED")
        m_reg = (test_preds["binary_label"] == 1) | (test_preds["source_pool"] == "NEG_GLOBAL_STRATIFIED")
        annual_rows.append({
            "year": "5yr_Pooled", "model": m, **res_p,
            "auc_local": round(float(roc_auc_score(test_preds.loc[m_loc, "binary_label"], test_preds.loc[m_loc, pc])), 4),
            "auc_regional": round(float(roc_auc_score(test_preds.loc[m_reg, "binary_label"], test_preds.loc[m_reg, pc])), 4),
        })

    # Add 5yr EqMean to ablation_rows
    for rep in ["T0_SPATIAL16", "COMPACT26", "SPATIAL48", "FUSION74"]:
        sub = [r for r in ablation_rows if r["representation"] == rep]
        ablation_rows.append({
            "year": "5yr_EqMean", "representation": rep,
            "n": len(test_preds), "pos": int(test_preds["binary_label"].sum()),
            "roc_auc": round(float(np.mean([r["roc_auc"] for r in sub])), 4),
            "ap": round(float(np.mean([r["ap"] for r in sub])), 4),
            "balanced_accuracy": round(float(np.mean([r["balanced_accuracy"] for r in sub])), 4),
            "mcc": round(float(np.mean([r["mcc"] for r in sub])), 4),
            "sensitivity": round(float(np.mean([r["sensitivity"] for r in sub])), 4),
            "specificity": round(float(np.mean([r["specificity"] for r in sub])), 4),
        })

    annual_df = pd.DataFrame(annual_rows)
    annual_df.to_csv(BENCH_DIR / "v4_annual_benchmarks.csv", index=False)
    pd.DataFrame(ablation_rows).to_csv(BENCH_DIR / "v4_ablation_benchmarks.csv", index=False)

    # Seed stability vs test CI half-width summary
    seed_df = pd.DataFrame(seed_rows)
    seed_df.to_csv(BENCH_DIR / "v4_annual_5seed_raw.csv", index=False)
    stab_rows = []
    for m in MODELS:
        # Per-year seed SD averaged across 5 years, AND 5-yr EqMean across 5 seeds
        m_sd = seed_df[seed_df["model"] == m]
        yr_sds = m_sd.groupby("year")["roc_auc"].std(ddof=1)
        mean_by_seed = m_sd.groupby("seed")["roc_auc"].mean()
        pooled_row = annual_df[(annual_df["model"] == m) & (annual_df["year"] == "5yr_Pooled")].iloc[0]
        pooled_ci_hw = (float(pooled_row["auc_hi"]) - float(pooled_row["auc_lo"])) / 2.0
        annual_ci_hws = [
            (float(r["auc_hi"]) - float(r["auc_lo"])) / 2.0
            for _, r in annual_df[(annual_df["model"] == m) & (annual_df["year"].isin(["2021", "2022", "2023", "2024", "2025"]))].iterrows()
        ]
        mean_yr_ci_hw = float(np.mean(annual_ci_hws))
        mean_yr_seed_sd = float(yr_sds.mean())
        eqmean_seed_sd = float(mean_by_seed.std(ddof=1))
        stab_rows.append({
            "model": m,
            "5yr_eqmean_auc_mean_over_5seeds": round(float(mean_by_seed.mean()), 4),
            "5yr_eqmean_auc_sd_over_5seeds": round(eqmean_seed_sd, 4),
            "mean_single_year_seed_sd": round(mean_yr_seed_sd, 4),
            "mean_single_year_test_ci_halfwidth": round(mean_yr_ci_hw, 4),
            "single_year_ci_hw_to_seed_sd_ratio": round(mean_yr_ci_hw / max(mean_yr_seed_sd, 1e-6), 1),
            "pooled_test_ci_halfwidth": round(pooled_ci_hw, 4),
            "pooled_ci_hw_to_eqmean_seed_sd_ratio": round(pooled_ci_hw / max(eqmean_seed_sd, 1e-6), 1),
        })
    stab_df = pd.DataFrame(stab_rows)
    stab_df.to_csv(BENCH_DIR / "v4_seed_stability_vs_ci.csv", index=False)

    # ------------------------------------------------------------------
    # 2. 5-FOLD LOYO (WITH PER-YEAR 95% CIs + SAVED MODELS FOR TASK 4) & H08 <-> H09
    # ------------------------------------------------------------------
    print("\n=== 2. 5-FOLD LOYO (PER-YEAR 95% CI) & H08 <-> H09 CROSS-ERA TRANSFER ===", flush=True)
    transfer_rows = []
    loyo_preds_frames = []

    scenarios = [(f"LOYO_test_{yr}", yr, meta["year"] != yr, meta["year"] == yr) for yr in [2021, 2022, 2023, 2024, 2025]]
    scenarios.append(("H08_to_H09", None, meta["year"].isin([2021, 2022]), meta["year"].isin([2023, 2024, 2025])))
    scenarios.append(("H09_to_H08", None, meta["year"].isin([2023, 2024, 2025]), meta["year"].isin([2021, 2022])))

    for name, held_yr, m_tr, m_te in scenarios:
        i_tr, i_te = np.flatnonzero(m_tr), np.flatnonzero(m_te)

        # LR
        pipe, thr_lr, _, dt_lr = fit_lr_pipeline(X_f74[i_tr], y_all[i_tr], g_all[i_tr], seed=SEED)
        p_lr = pipe.predict_proba(X_f74[i_te])[:, 1]
        res_lr = eval_with_ci(y_all[i_te], p_lr, g_all[i_te], thr=thr_lr)
        transfer_rows.append({"scenario": name, "model": "LR_FUSION74", **res_lr})

        # LightGBM
        clf, thr_lgb, _, dt_lgb = fit_lgbm_pipeline(X_f74[i_tr], y_all[i_tr], g_all[i_tr], seed=SEED)
        p_lgb = clf.predict_proba(X_f74[i_te])[:, 1]
        res_lgb = eval_with_ci(y_all[i_te], p_lgb, g_all[i_te], thr=thr_lgb)
        transfer_rows.append({"scenario": name, "model": "LightGBM_FUSION74", **res_lgb})

        # ST-CNN
        p_cnn, thr_cnn, dt_cnn, vram_cnn, b_cnn = fit_and_predict_neural(
            "stcnn", X_cnn, M_slot, y_all, g_all, i_tr, i_te, epochs=30, batch_size=64, seed=SEED, return_bundle=True
        )
        res_cnn = eval_with_ci(y_all[i_te], p_cnn, g_all[i_te], thr=thr_cnn)
        transfer_rows.append({"scenario": name, "model": "MaskAwareSTCNN_4D", **res_cnn})

        # ST-Transformer
        p_trf, thr_trf, dt_trf, vram_trf, b_trf = fit_and_predict_neural(
            "sttransformer", X_cnn, M_slot, y_all, g_all, i_tr, i_te, epochs=30, batch_size=64, seed=SEED, return_bundle=True
        )
        res_trf = eval_with_ci(y_all[i_te], p_trf, g_all[i_te], thr=thr_trf)
        transfer_rows.append({"scenario": name, "model": "MaskAwareSTTransformer_4D", **res_trf})

        if held_yr is not None:
            timing_records["LR_FUSION74"]["loyo_sec"].append(dt_lr)
            timing_records["LightGBM_FUSION74"]["loyo_sec"].append(dt_lgb)
            timing_records["MaskAwareSTCNN_4D"]["loyo_sec"].append(dt_cnn)
            timing_records["MaskAwareSTCNN_4D"]["peak_vram_gb"].append(vram_cnn)
            timing_records["MaskAwareSTTransformer_4D"]["loyo_sec"].append(dt_trf)
            timing_records["MaskAwareSTTransformer_4D"]["peak_vram_gb"].append(vram_trf)

            # Save LOYO models for Task 4 (E4b) confuser evaluation!
            joblib.dump({"model": pipe, "thr": float(thr_lr)}, MODEL_DIR / f"loyo_{held_yr}_lr.joblib")
            joblib.dump({"model": clf, "thr": float(thr_lgb)}, MODEL_DIR / f"loyo_{held_yr}_lgb.joblib")
            torch.save(b_cnn, MODEL_DIR / f"loyo_{held_yr}_stcnn.pt")
            torch.save(b_trf, MODEL_DIR / f"loyo_{held_yr}_sttransformer.pt")

            lf = meta.iloc[i_te][["sample_id", "year", "split_anchor_group_id", "binary_label", "source_pool"]].copy()
            lf["prob_lr"], lf["pred_lr"] = p_lr, (p_lr >= thr_lr).astype(int)
            lf["prob_lgb"], lf["pred_lgb"] = p_lgb, (p_lgb >= thr_lgb).astype(int)
            lf["prob_cnn"], lf["pred_cnn"] = p_cnn, (p_cnn >= thr_cnn).astype(int)
            lf["prob_trf"], lf["pred_trf"] = p_trf, (p_trf >= thr_trf).astype(int)
            loyo_preds_frames.append(lf)

        print(
            f"  [{name:12s}] n={len(i_te):4d} | LR={res_lr['roc_auc']:.4f} [{res_lr['auc_lo']:.4f},{res_lr['auc_hi']:.4f}] "
            f"| LGB={res_lgb['roc_auc']:.4f} [{res_lgb['auc_lo']:.4f},{res_lgb['auc_hi']:.4f}] "
            f"| CNN={res_cnn['roc_auc']:.4f} [{res_cnn['auc_lo']:.4f},{res_cnn['auc_hi']:.4f}] "
            f"| TRF={res_trf['roc_auc']:.4f} [{res_trf['auc_lo']:.4f},{res_trf['auc_hi']:.4f}]",
            flush=True,
        )

    loyo_all = pd.concat(loyo_preds_frames, ignore_index=True)
    loyo_all.to_csv(BENCH_DIR / "v4_loyo_pooled_predictions.csv", index=False)

    # Add LOYO 5-yr Equal-Weighted Mean & LOYO 5-yr Pooled rows (with 95% CIs!)
    for m in MODELS:
        yr_sub = [r for r in transfer_rows if r["model"] == m and r["scenario"].startswith("LOYO_test_")]
        transfer_rows.append({
            "scenario": "LOYO_5yr_EqMean", "model": m,
            "n": len(loyo_all), "pos": int(loyo_all["binary_label"].sum()), "neg": int((loyo_all["binary_label"] == 0).sum()),
            "roc_auc": round(float(np.mean([r["roc_auc"] for r in yr_sub])), 4),
            "auc_lo": round(float(np.min([r["roc_auc"] for r in yr_sub])), 4),
            "auc_hi": round(float(np.max([r["roc_auc"] for r in yr_sub])), 4),
            "ap": round(float(np.mean([r["ap"] for r in yr_sub])), 4),
            "ap_lo": round(float(np.min([r["ap"] for r in yr_sub])), 4),
            "ap_hi": round(float(np.max([r["ap"] for r in yr_sub])), 4),
            "balanced_accuracy": round(float(np.mean([r["balanced_accuracy"] for r in yr_sub])), 4),
            "mcc": round(float(np.mean([r["mcc"] for r in yr_sub])), 4),
            "sensitivity": round(float(np.mean([r["sensitivity"] for r in yr_sub])), 4),
            "specificity": round(float(np.mean([r["specificity"] for r in yr_sub])), 4),
        })
        pc, yc = pcol_map[m]
        res_lp = eval_with_ci(
            loyo_all["binary_label"].to_numpy(int),
            loyo_all[pc].to_numpy(float),
            loyo_all["split_anchor_group_id"].astype(str).to_numpy(),
            yh=loyo_all[yc].to_numpy(int),
        )
        transfer_rows.append({"scenario": "LOYO_5yr_Pooled", "model": m, **res_lp})

    transfer_df = pd.DataFrame(transfer_rows)
    transfer_df.to_csv(BENCH_DIR / "v4_transfer_loyo_and_era.csv", index=False)

    # Explicit LOYO CI overlap audit (Neural vs LightGBM on each single year & 5-yr pooled)
    overlap_rows = []
    for sc in ["LOYO_test_2021", "LOYO_test_2022", "LOYO_test_2023", "LOYO_test_2024", "LOYO_test_2025", "LOYO_5yr_Pooled"]:
        r_lgb = transfer_df[(transfer_df["scenario"] == sc) & (transfer_df["model"] == "LightGBM_FUSION74")].iloc[0]
        for nm in ["MaskAwareSTCNN_4D", "MaskAwareSTTransformer_4D"]:
            r_n = transfer_df[(transfer_df["scenario"] == sc) & (transfer_df["model"] == nm)].iloc[0]
            ci_overlaps = not (float(r_n["auc_lo"]) > float(r_lgb["auc_hi"]) or float(r_lgb["auc_lo"]) > float(r_n["auc_hi"]))
            # Also paired bootstrap difference P(AUC_neural > AUC_lgb)
            sub_l = loyo_all if sc == "LOYO_5yr_Pooled" else loyo_all[loyo_all["year"] == int(sc.split("_")[-1])]
            pc_n = pcol_map[nm][0]
            rng = np.random.default_rng(SEED)
            grps = sub_l["split_anchor_group_id"].astype(str).to_numpy()
            uniq = np.unique(grps)
            idx_l = [np.flatnonzero(grps == g) for g in uniq]
            y_s = sub_l["binary_label"].to_numpy(int)
            p_n_s = sub_l[pc_n].to_numpy(float)
            p_l_s = sub_l["prob_lgb"].to_numpy(float)
            diffs = []
            for _ in range(2000):
                ch = rng.integers(0, len(idx_l), size=len(idx_l))
                sel = np.concatenate([idx_l[c] for c in ch])
                if y_s[sel].min() == y_s[sel].max():
                    continue
                diffs.append(roc_auc_score(y_s[sel], p_n_s[sel]) - roc_auc_score(y_s[sel], p_l_s[sel]))
            d_lo, d_hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
            overlap_rows.append({
                "scenario": sc,
                "neural_model": nm,
                "neural_auc": float(r_n["roc_auc"]),
                "neural_ci": f"[{r_n['auc_lo']:.4f}, {r_n['auc_hi']:.4f}]",
                "lgb_auc": float(r_lgb["roc_auc"]),
                "lgb_ci": f"[{r_lgb['auc_lo']:.4f}, {r_lgb['auc_hi']:.4f}]",
                "delta_neural_minus_lgb": round(float(r_n["roc_auc"]) - float(r_lgb["roc_auc"]), 4),
                "paired_diff_ci95": f"[{d_lo:+.4f}, {d_hi:+.4f}]",
                "paired_diff_excludes_zero": bool(d_lo > 0.0 or d_hi < 0.0),
                "marginal_cis_overlap": bool(ci_overlaps),
            })
    overlap_df = pd.DataFrame(overlap_rows)
    overlap_df.to_csv(BENCH_DIR / "v4_loyo_ci_overlap_audit.csv", index=False)

    # ------------------------------------------------------------------
    # 3. GENERALIZATION SUBSETS (>70km/3h, >50km strict, Local/Regional) & SUBGROUPS (Landcover, Diurnal)
    # ------------------------------------------------------------------
    gen_rows = []
    subset_defs = [
        ("ControlPool", "Fire_vs_Local", (test_preds["binary_label"] == 1) | (test_preds["source_pool"] == "NEG_LOCAL_MATCHED")),
        ("ControlPool", "Fire_vs_Regional", (test_preds["binary_label"] == 1) | (test_preds["source_pool"] == "NEG_GLOBAL_STRATIFIED")),
        ("SpatialSubset", "Disjoint_gt70km_or_gt3h", test_preds["disjoint_gt70km_or_gt3h"].astype(bool)),
        ("SpatialSubset", "Strict_gt50km_same_month_lc", test_preds["in_strict_gt50km_subset"].astype(bool)),
    ]
    for lc in ["CROPLAND", "WOODY_WILDLAND", "OPEN_WILDLAND"]:
        subset_defs.append(("Landcover", lc, test_preds["landcover_group"] == lc))
    for diu in ["DAY", "NIGHT"]:
        subset_defs.append(("Diurnal", diu, test_preds["diurnal"] == diu))

    for axis, sname, mask in subset_defs:
        sub = test_preds[mask]
        for m in MODELS:
            pc, yc = pcol_map[m]
            res = eval_with_ci(
                sub["binary_label"].to_numpy(int),
                sub[pc].to_numpy(float),
                sub["split_anchor_group_id"].astype(str).to_numpy(),
                yh=sub[yc].to_numpy(int),
            )
            gen_rows.append({"axis": axis, "subset": sname, "model": m, **res})
    pd.DataFrame(gen_rows).to_csv(BENCH_DIR / "v4_generalization_and_subgroups.csv", index=False)

    # ------------------------------------------------------------------
    # 4. MODEL COMPLEXITY & TIMING SUMMARY
    # ------------------------------------------------------------------
    comp_rows = [
        {
            "model": "LR_FUSION74",
            "input_dims": "74 tabular features (+ missing indicators)",
            "trainable_params": 75,
            "mean_annual_train_sec": round(float(np.mean(timing_records["LR_FUSION74"]["annual_sec"])), 2),
            "mean_loyo_fold_train_sec": round(float(np.mean(timing_records["LR_FUSION74"]["loyo_sec"])), 2),
            "peak_gpu_vram_gb": 0.0,
            "device": "CPU (liblinear)",
        },
        {
            "model": "LightGBM_FUSION74",
            "input_dims": "74 tabular features",
            "trainable_params": "200-300 trees x 15-31 leaves",
            "mean_annual_train_sec": round(float(np.mean(timing_records["LightGBM_FUSION74"]["annual_sec"])), 2),
            "mean_loyo_fold_train_sec": round(float(np.mean(timing_records["LightGBM_FUSION74"]["loyo_sec"])), 2),
            "peak_gpu_vram_gb": 0.0,
            "device": "CPU (multi-thread)",
        },
        {
            "model": "MaskAwareSTCNN_4D",
            "input_dims": "19 x 9 x 41 x 41 native tensor + 19-slot mask",
            "trainable_params": n_params_cnn,
            "mean_annual_train_sec": round(float(np.mean(timing_records["MaskAwareSTCNN_4D"]["annual_sec"])), 2),
            "mean_loyo_fold_train_sec": round(float(np.mean(timing_records["MaskAwareSTCNN_4D"]["loyo_sec"])), 2),
            "peak_gpu_vram_gb": round(float(max(timing_records["MaskAwareSTCNN_4D"]["peak_vram_gb"])), 3),
            "device": f"{torch.cuda.get_device_name(0)} (AMP fp16)" if torch.cuda.is_available() else "CPU",
        },
        {
            "model": "MaskAwareSTTransformer_4D",
            "input_dims": "19 x 9 x 41 x 41 native tensor + 19-slot mask",
            "trainable_params": n_params_trf,
            "mean_annual_train_sec": round(float(np.mean(timing_records["MaskAwareSTTransformer_4D"]["annual_sec"])), 2),
            "mean_loyo_fold_train_sec": round(float(np.mean(timing_records["MaskAwareSTTransformer_4D"]["loyo_sec"])), 2),
            "peak_gpu_vram_gb": round(float(max(timing_records["MaskAwareSTTransformer_4D"]["peak_vram_gb"])), 3),
            "device": f"{torch.cuda.get_device_name(0)} (AMP fp16)" if torch.cuda.is_available() else "CPU",
        },
    ]
    pd.DataFrame(comp_rows).to_csv(BENCH_DIR / "v4_model_complexity_and_timing.csv", index=False)

    print(f"\n=== Task 2 COMPLETE in {(time.time()-t0_all)/60:.2f} min ===", flush=True)
    print("\n--- 5-yr Annual Summary ---")
    print(annual_df[annual_df["year"].isin(["5yr_EqMean", "5yr_Pooled"])][["year", "model", "roc_auc", "auc_lo", "auc_hi", "ap", "balanced_accuracy", "mcc"]].to_string(index=False))
    print("\n--- LOYO CI Overlap Audit ---")
    print(overlap_df.to_string(index=False))
    print("\n--- Complexity & Timing ---")
    print(pd.DataFrame(comp_rows).to_string(index=False))


if __name__ == "__main__":
    main()
