"""
MCFire v4 — Task 3 (E4a): Lead-Time Truncation Curve & Training Sample-Size Learning Curve
Reuses Task 2's exact 5-fold LOYO predictions for cutoff=0 min (19 slots) and k=4 training years
to guarantee 100% numerical consistency with Task 2 and avoid redundant retraining.
1. Lead-time truncation (5-fold LOYO, LightGBM_FUSION74 + best 4D neural model MaskAwareSTCNN_4D):
   Cutoffs: -120 min (7 slots), -90 min (10 slots), -60 min (13 slots),
            -30 min (16 slots), -10 min (18 slots), 0 min (19 slots).
   -> hardening_v4/benchmarks/v4_e4a_leadtime_curve.csv
2. Sample-size learning curve (k = 1, 2, 3, 4 training years, all 4 paradigms: LR, LightGBM,
   MaskAwareSTCNN_4D, MaskAwareSTTransformer_4D):
   -> hardening_v4/benchmarks/v4_e4a_learning_curve.csv & v4_e4a_learning_curve_per_year.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, matthews_corrcoef, roc_auc_score

V4_ROOT = Path(r"E:\Fire\标签制作\MCFire_Dataset_v2\MCFire_Dataset_v4_Unified")
BENCH_DIR = V4_ROOT / "hardening_v4/benchmarks"
CACHE_DIR = BENCH_DIR / "_cache"

sys.path.insert(0, str(V4_ROOT))
from v4_models import (
    SEED,
    compute_metrics,
    fit_and_predict_neural,
    fit_lgbm_pipeline,
    fit_lr_pipeline,
    group_bootstrap_ci,
)

YEARS = [2021, 2022, 2023, 2024, 2025]
LEAD_SPECS = [
    (-120, 7, "X_f74_lead_-120.npy"),
    (-90, 10, "X_f74_lead_-90.npy"),
    (-60, 13, "X_f74_lead_-60.npy"),
    (-30, 16, "X_f74_lead_-30.npy"),
    (-10, 18, "X_f74_lead_-10.npy"),
    (0, 19, "X_f74.npy"),
]


def eval_pooled_with_ci(y, p, yh, g):
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    ci = group_bootstrap_ci(y, p, g, yh=yh)
    return {
        "n": int(len(y)), "pos": int(y.sum()),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "auc_lo": ci["auc_lo"], "auc_hi": ci["auc_hi"],
        "ap": round(float(average_precision_score(y, p)), 4),
        "ap_lo": ci["ap_lo"], "ap_hi": ci["ap_hi"],
        "balanced_accuracy": round(float(balanced_accuracy_score(y, yh)), 4),
        "ba_lo": ci["ba_lo"], "ba_hi": ci["ba_hi"],
        "mcc": round(float(matthews_corrcoef(y, yh)), 4),
        "sensitivity": round(float(tp / (tp + fn)), 4) if (tp + fn) else float("nan"),
        "specificity": round(float(tn / (tn + fp)), 4) if (tn + fp) else float("nan"),
    }


def main():
    t0 = time.time()
    meta = pd.read_csv(CACHE_DIR / "meta_v4_8845.csv", low_memory=False)
    M_slot = np.load(CACHE_DIR / "M_slot.npy")
    X_cnn = np.memmap(CACHE_DIR / "X_cnn_fp16.dat", dtype=np.float16, mode="r", shape=(len(meta), 19, 9, 41, 41))
    y_all = meta["binary_label"].astype(int).to_numpy()
    g_all = meta["split_anchor_group_id"].astype(str).to_numpy()
    yr_arr = meta["year"].astype(int).to_numpy()

    loyo_t2 = pd.read_csv(BENCH_DIR / "v4_loyo_pooled_predictions.csv")

    # ------------------------------------------------------------------
    # PART 1: LEAD-TIME TRUNCATION CURVE (5-FOLD LOYO: LightGBM + Best 4D Neural = MaskAwareSTCNN_4D)
    # ------------------------------------------------------------------
    print("=== E4a Part 1: Lead-Time Truncation Curve (5-fold LOYO: LightGBM + MaskAwareSTCNN_4D) ===", flush=True)
    lead_rows = []

    for cutoff_min, n_slots, x_fname in LEAD_SPECS:
        if cutoff_min == 0:
            # Reuse exact Task 2 5-fold LOYO predictions (100% consistent!)
            for mname, pc, yc in [
                ("LightGBM_FUSION74", "prob_lgb", "pred_lgb"),
                ("MaskAwareSTCNN_4D", "prob_cnn", "pred_cnn"),
            ]:
                yr_aucs, yr_aps, yr_sens = [], [], []
                for yr in YEARS:
                    sub = loyo_t2[loyo_t2["year"] == yr]
                    y_s, p_s, yh_s = sub["binary_label"].to_numpy(int), sub[pc].to_numpy(float), sub[yc].to_numpy(int)
                    tn, fp, fn, tp = confusion_matrix(y_s, yh_s, labels=[0, 1]).ravel()
                    yr_aucs.append(float(roc_auc_score(y_s, p_s)))
                    yr_aps.append(float(average_precision_score(y_s, p_s)))
                    yr_sens.append(float(tp / (tp + fn)))
                pooled = eval_pooled_with_ci(
                    loyo_t2["binary_label"].to_numpy(int),
                    loyo_t2[pc].to_numpy(float),
                    loyo_t2[yc].to_numpy(int),
                    loyo_t2["split_anchor_group_id"].astype(str).to_numpy(),
                )
                lead_rows.append({
                    "cutoff_min": 0, "n_slots": 19, "model": mname,
                    "loyo_eqmean_auc": round(float(np.mean(yr_aucs)), 4),
                    "loyo_eqmean_ap": round(float(np.mean(yr_aps)), 4),
                    "loyo_eqmean_sens": round(float(np.mean(yr_sens)), 4),
                    "loyo_pooled_auc": pooled["roc_auc"],
                    "loyo_pooled_auc_lo": pooled["auc_lo"],
                    "loyo_pooled_auc_hi": pooled["auc_hi"],
                    "loyo_pooled_ap": pooled["ap"],
                    "loyo_pooled_ap_lo": pooled["ap_lo"],
                    "loyo_pooled_ap_hi": pooled["ap_hi"],
                    "loyo_pooled_ba": pooled["balanced_accuracy"],
                    "loyo_pooled_mcc": pooled["mcc"],
                    "loyo_pooled_sens": pooled["sensitivity"],
                    "loyo_pooled_spec": pooled["specificity"],
                })
        else:
            X_cut = np.load(CACHE_DIR / x_fname)
            model_preds = {m: {"p": [], "yh": [], "y": [], "g": [], "yr_aucs": [], "yr_aps": [], "yr_sens": []}
                           for m in ["LightGBM_FUSION74", "MaskAwareSTCNN_4D"]}
            for yr in YEARS:
                i_tr = np.flatnonzero(yr_arr != yr)
                i_te = np.flatnonzero(yr_arr == yr)

                clf, thr_l, _, _ = fit_lgbm_pipeline(X_cut[i_tr], y_all[i_tr], g_all[i_tr], seed=SEED)
                pl = clf.predict_proba(X_cut[i_te])[:, 1]
                ml = compute_metrics(y_all[i_te], pl, thr_l)
                d = model_preds["LightGBM_FUSION74"]
                d["p"].append(pl); d["yh"].append((pl >= thr_l).astype(np.int8))
                d["y"].append(y_all[i_te]); d["g"].append(g_all[i_te])
                d["yr_aucs"].append(ml["roc_auc"]); d["yr_aps"].append(ml["ap"]); d["yr_sens"].append(ml["sensitivity"])

                pn, thr_n, _, _ = fit_and_predict_neural(
                    "stcnn", X_cnn, M_slot, y_all, g_all, i_tr, i_te,
                    n_slots=n_slots, epochs=30, batch_size=64, seed=SEED,
                )
                mn = compute_metrics(y_all[i_te], pn, thr_n)
                dn = model_preds["MaskAwareSTCNN_4D"]
                dn["p"].append(pn); dn["yh"].append((pn >= thr_n).astype(np.int8))
                dn["y"].append(y_all[i_te]); dn["g"].append(g_all[i_te])
                dn["yr_aucs"].append(mn["roc_auc"]); dn["yr_aps"].append(mn["ap"]); dn["yr_sens"].append(mn["sensitivity"])

            for mname, d in model_preds.items():
                pooled = eval_pooled_with_ci(
                    np.concatenate(d["y"]), np.concatenate(d["p"]),
                    np.concatenate(d["yh"]), np.concatenate(d["g"]),
                )
                lead_rows.append({
                    "cutoff_min": cutoff_min, "n_slots": n_slots, "model": mname,
                    "loyo_eqmean_auc": round(float(np.mean(d["yr_aucs"])), 4),
                    "loyo_eqmean_ap": round(float(np.mean(d["yr_aps"])), 4),
                    "loyo_eqmean_sens": round(float(np.mean(d["yr_sens"])), 4),
                    "loyo_pooled_auc": pooled["roc_auc"],
                    "loyo_pooled_auc_lo": pooled["auc_lo"],
                    "loyo_pooled_auc_hi": pooled["auc_hi"],
                    "loyo_pooled_ap": pooled["ap"],
                    "loyo_pooled_ap_lo": pooled["ap_lo"],
                    "loyo_pooled_ap_hi": pooled["ap_hi"],
                    "loyo_pooled_ba": pooled["balanced_accuracy"],
                    "loyo_pooled_mcc": pooled["mcc"],
                    "loyo_pooled_sens": pooled["sensitivity"],
                    "loyo_pooled_spec": pooled["specificity"],
                })

        print(
            f"  [cutoff={cutoff_min:4d} min | {n_slots:2d} slots] "
            f"LGB eq={lead_rows[-2]['loyo_eqmean_auc']:.4f} (pool {lead_rows[-2]['loyo_pooled_auc']:.4f} [{lead_rows[-2]['loyo_pooled_auc_lo']:.4f},{lead_rows[-2]['loyo_pooled_auc_hi']:.4f}]) | "
            f"CNN eq={lead_rows[-1]['loyo_eqmean_auc']:.4f} (pool {lead_rows[-1]['loyo_pooled_auc']:.4f} [{lead_rows[-1]['loyo_pooled_auc_lo']:.4f},{lead_rows[-1]['loyo_pooled_auc_hi']:.4f}])",
            flush=True,
        )
        pd.DataFrame(lead_rows).to_csv(BENCH_DIR / "v4_e4a_leadtime_curve.csv", index=False)

    # ------------------------------------------------------------------
    # PART 2: SAMPLE-SIZE LEARNING CURVE (1, 2, 3, 4 TRAINING YEARS, ALL 4 MODELS)
    # ------------------------------------------------------------------
    print("\n=== E4a Part 2: Training Sample-Size Learning Curve (1..4 Training Years, All 4 Models) ===", flush=True)
    X_full = np.load(CACHE_DIR / "X_f74.npy")
    lc_rows = []
    lc_raw_rows = []
    model_cols = [
        ("LR_FUSION74", "prob_lr", "pred_lr"),
        ("LightGBM_FUSION74", "prob_lgb", "pred_lgb"),
        ("MaskAwareSTCNN_4D", "prob_cnn", "pred_cnn"),
        ("MaskAwareSTTransformer_4D", "prob_trf", "pred_trf"),
    ]

    for k_yrs in [1, 2, 3, 4]:
        if k_yrs == 4:
            # Reuse exact Task 2 5-fold LOYO predictions!
            n_tr_list = [int((yr_arr != y).sum()) for y in YEARS]
            for mname, pc, yc in model_cols:
                yr_aucs, yr_sens = [], []
                for idx_y, test_yr in enumerate(YEARS):
                    sub = loyo_t2[loyo_t2["year"] == test_yr]
                    y_s, p_s, yh_s = sub["binary_label"].to_numpy(int), sub[pc].to_numpy(float), sub[yc].to_numpy(int)
                    tn, fp, fn, tp = confusion_matrix(y_s, yh_s, labels=[0, 1]).ravel()
                    auc_y = round(float(roc_auc_score(y_s, p_s)), 4)
                    sens_y = round(float(tp / (tp + fn)), 4)
                    yr_aucs.append(auc_y); yr_sens.append(sens_y)
                    other_yrs = [YEARS[(idx_y + off) % 5] for off in range(1, 5)]
                    lc_raw_rows.append({
                        "train_years_k": 4, "test_year": test_yr, "train_years": ",".join(map(str, other_yrs)),
                        "n_train": n_tr_list[idx_y], "n_test": len(sub), "model": mname,
                        "roc_auc": auc_y, "ap": round(float(average_precision_score(y_s, p_s)), 4),
                        "balanced_accuracy": round(float(balanced_accuracy_score(y_s, yh_s)), 4),
                        "sensitivity": sens_y, "specificity": round(float(tn / (tn + fp)), 4),
                        "mcc": round(float(matthews_corrcoef(y_s, yh_s)), 4),
                    })
                pooled = eval_pooled_with_ci(
                    loyo_t2["binary_label"].to_numpy(int), loyo_t2[pc].to_numpy(float),
                    loyo_t2[yc].to_numpy(int), loyo_t2["split_anchor_group_id"].astype(str).to_numpy(),
                )
                lc_rows.append({
                    "train_years_k": 4, "mean_n_train": int(round(np.mean(n_tr_list))), "model": mname,
                    "eqmean_auc": round(float(np.mean(yr_aucs)), 4),
                    "eqmean_sens": round(float(np.mean(yr_sens)), 4),
                    "pooled_auc": pooled["roc_auc"], "pooled_auc_lo": pooled["auc_lo"], "pooled_auc_hi": pooled["auc_hi"],
                    "pooled_ap": pooled["ap"], "pooled_ba": pooled["balanced_accuracy"],
                    "pooled_sens": pooled["sensitivity"], "pooled_spec": pooled["specificity"], "pooled_mcc": pooled["mcc"],
                })
        else:
            model_preds = {m: {"p": [], "yh": [], "y": [], "g": [], "yr_aucs": [], "yr_sens": [], "n_tr": []}
                           for m, _, _ in model_cols}
            for idx_y, test_yr in enumerate(YEARS):
                other_yrs = [YEARS[(idx_y + offset) % 5] for offset in range(1, 5)]
                train_yrs = other_yrs[:k_yrs]
                i_tr = np.flatnonzero(np.isin(yr_arr, train_yrs))
                i_te = np.flatnonzero(yr_arr == test_yr)

                pipe, thr_lr, _, _ = fit_lr_pipeline(X_full[i_tr], y_all[i_tr], g_all[i_tr], seed=SEED)
                p_lr = pipe.predict_proba(X_full[i_te])[:, 1]
                m_lr = compute_metrics(y_all[i_te], p_lr, thr_lr)

                clf, thr_lgb, _, _ = fit_lgbm_pipeline(X_full[i_tr], y_all[i_tr], g_all[i_tr], seed=SEED)
                p_lgb = clf.predict_proba(X_full[i_te])[:, 1]
                m_lgb = compute_metrics(y_all[i_te], p_lgb, thr_lgb)

                p_cnn, thr_cnn, _, _ = fit_and_predict_neural("stcnn", X_cnn, M_slot, y_all, g_all, i_tr, i_te, epochs=30, batch_size=64, seed=SEED)
                m_cnn = compute_metrics(y_all[i_te], p_cnn, thr_cnn)

                p_trf, thr_trf, _, _ = fit_and_predict_neural("sttransformer", X_cnn, M_slot, y_all, g_all, i_tr, i_te, epochs=30, batch_size=64, seed=SEED)
                m_trf = compute_metrics(y_all[i_te], p_trf, thr_trf)

                for mname, p_v, thr_v, mv in [
                    ("LR_FUSION74", p_lr, thr_lr, m_lr),
                    ("LightGBM_FUSION74", p_lgb, thr_lgb, m_lgb),
                    ("MaskAwareSTCNN_4D", p_cnn, thr_cnn, m_cnn),
                    ("MaskAwareSTTransformer_4D", p_trf, thr_trf, m_trf),
                ]:
                    d = model_preds[mname]
                    d["p"].append(p_v); d["yh"].append((p_v >= thr_v).astype(np.int8))
                    d["y"].append(y_all[i_te]); d["g"].append(g_all[i_te])
                    d["yr_aucs"].append(mv["roc_auc"]); d["yr_sens"].append(mv["sensitivity"]); d["n_tr"].append(len(i_tr))
                    lc_raw_rows.append({
                        "train_years_k": k_yrs, "test_year": test_yr, "train_years": ",".join(map(str, train_yrs)),
                        "n_train": len(i_tr), "n_test": len(i_te), "model": mname,
                        "roc_auc": mv["roc_auc"], "ap": mv["ap"], "balanced_accuracy": mv["balanced_accuracy"],
                        "sensitivity": mv["sensitivity"], "specificity": mv["specificity"], "mcc": mv["mcc"],
                    })

            for mname, _, _ in model_cols:
                d = model_preds[mname]
                pooled = eval_pooled_with_ci(
                    np.concatenate(d["y"]), np.concatenate(d["p"]),
                    np.concatenate(d["yh"]), np.concatenate(d["g"]),
                )
                lc_rows.append({
                    "train_years_k": k_yrs, "mean_n_train": int(round(np.mean(d["n_tr"]))), "model": mname,
                    "eqmean_auc": round(float(np.mean(d["yr_aucs"])), 4),
                    "eqmean_sens": round(float(np.mean(d["yr_sens"])), 4),
                    "pooled_auc": pooled["roc_auc"], "pooled_auc_lo": pooled["auc_lo"], "pooled_auc_hi": pooled["auc_hi"],
                    "pooled_ap": pooled["ap"], "pooled_ba": pooled["balanced_accuracy"],
                    "pooled_sens": pooled["sensitivity"], "pooled_spec": pooled["specificity"], "pooled_mcc": pooled["mcc"],
                })

        print(
            f"  [k={k_yrs} yr | ~{lc_rows[-1]['mean_n_train']} train] "
            f"LR={lc_rows[-4]['eqmean_auc']:.4f} | LGB={lc_rows[-3]['eqmean_auc']:.4f} "
            f"| CNN={lc_rows[-2]['eqmean_auc']:.4f} | TRF={lc_rows[-1]['eqmean_auc']:.4f}",
            flush=True,
        )
        pd.DataFrame(lc_rows).to_csv(BENCH_DIR / "v4_e4a_learning_curve.csv", index=False)
        pd.DataFrame(lc_raw_rows).to_csv(BENCH_DIR / "v4_e4a_learning_curve_per_year.csv", index=False)

    print(f"\n=== Task 3 (E4a) COMPLETE in {(time.time()-t0)/60:.2f} min ===", flush=True)


if __name__ == "__main__":
    main()
