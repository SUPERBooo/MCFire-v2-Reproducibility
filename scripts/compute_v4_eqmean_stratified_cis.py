"""
Computes exact year-stratified 2,000-resample split_anchor_group_id cluster bootstrap 95% CIs
for 5-year equal-weighted means (Annual TEST and 5-fold LOYO) across all 4 paradigms (plus B1/B2/B3).
Saves hardening_v4/benchmarks/v4_eqmean_stratified_ci.csv.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, matthews_corrcoef, roc_auc_score

V4_ROOT = Path(r"E:\Fire\标签制作\MCFire_Dataset_v2\MCFire_Dataset_v4_Unified")
BENCH_V4 = V4_ROOT / "hardening_v4/benchmarks"
SEED = 20260829
N_BOOT = 2000
YEARS = [2021, 2022, 2023, 2024, 2025]


def stratified_eqmean_ci(df: pd.DataFrame, pcol: str, ycol: str | None = None):
    rng = np.random.default_rng(SEED)
    by_yr = {}
    pt_aucs, pt_aps, pt_bas, pt_mccs = [], [], [], []
    for yr in YEARS:
        sub = df[df["year"] == yr]
        y = sub["binary_label"].to_numpy(int)
        p = sub[pcol].to_numpy(float)
        yh = sub[ycol].to_numpy(int) if ycol is not None else None
        g = sub["split_anchor_group_id"].astype(str).to_numpy()
        uniq = np.unique(g)
        idx_l = [np.flatnonzero(g == u) for u in uniq]
        by_yr[yr] = (y, p, yh, idx_l)
        pt_aucs.append(float(roc_auc_score(y, p)))
        pt_aps.append(float(average_precision_score(y, p)))
        if yh is not None:
            pt_bas.append(float(balanced_accuracy_score(y, yh)))
            pt_mccs.append(float(matthews_corrcoef(y, yh)))

    b_aucs, b_aps, b_bas, b_mccs = [], [], [], []
    for _ in range(N_BOOT):
        ya, yp, yb_l, ym = [], [], [], []
        ok = True
        for yr in YEARS:
            y, p, yh, idx_l = by_yr[yr]
            ch = rng.integers(0, len(idx_l), size=len(idx_l))
            sel = np.concatenate([idx_l[c] for c in ch])
            ys = y[sel]
            if ys.min() == ys.max():
                ok = False
                break
            ya.append(float(roc_auc_score(ys, p[sel])))
            yp.append(float(average_precision_score(ys, p[sel])))
            if yh is not None:
                yb_l.append(float(balanced_accuracy_score(ys, yh[sel])))
                ym.append(float(matthews_corrcoef(ys, yh[sel])))
        if ok:
            b_aucs.append(float(np.mean(ya)))
            b_aps.append(float(np.mean(yp)))
            if ycol is not None:
                b_bas.append(float(np.mean(yb_l)))
                b_mccs.append(float(np.mean(ym)))

    out = {
        "n": int(len(df)), "pos": int(df["binary_label"].sum()),
        "roc_auc": round(float(np.mean(pt_aucs)), 4),
        "auc_lo": round(float(np.percentile(b_aucs, 2.5)), 4),
        "auc_hi": round(float(np.percentile(b_aucs, 97.5)), 4),
        "ap": round(float(np.mean(pt_aps)), 4),
        "ap_lo": round(float(np.percentile(b_aps, 2.5)), 4),
        "ap_hi": round(float(np.percentile(b_aps, 97.5)), 4),
    }
    if ycol is not None:
        out.update({
            "balanced_accuracy": round(float(np.mean(pt_bas)), 4),
            "ba_lo": round(float(np.percentile(b_bas, 2.5)), 4),
            "ba_hi": round(float(np.percentile(b_bas, 97.5)), 4),
            "mcc": round(float(np.mean(pt_mccs)), 4),
            "mcc_lo": round(float(np.percentile(b_mccs, 2.5)), 4),
            "mcc_hi": round(float(np.percentile(b_mccs, 97.5)), 4),
        })
    return out


def main():
    tp = pd.read_csv(BENCH_V4 / "v4_pooled_test_predictions.csv")
    loyo = pd.read_csv(BENCH_V4 / "v4_loyo_pooled_predictions.csv")
    meta = pd.read_csv(BENCH_V4 / "_cache/meta_v4_8845.csv", low_memory=False)
    b3 = pd.read_csv(BENCH_V4 / "b3_pooled_test_predictions.csv")
    te_phys = meta[meta["split"] == "TEST"].merge(b3[["sample_id", "prob_b3_lr", "pred_b3_lr", "prob_b3_lgb", "pred_b3_lgb"]], on="sample_id")

    rows = []
    # Main 4 models: Annual EqMean & LOYO EqMean
    for mname, pc, yc in [
        ("LR_FUSION74", "prob_lr", "pred_lr"),
        ("LightGBM_FUSION74", "prob_lgb", "pred_lgb"),
        ("MaskAwareSTCNN_4D", "prob_cnn", "pred_cnn"),
        ("MaskAwareSTTransformer_4D", "prob_trf", "pred_trf"),
    ]:
        rows.append({"scope": "Annual_5yr_EqMean", "model": mname, **stratified_eqmean_ci(tp, pc, yc)})
        rows.append({"scope": "LOYO_5yr_EqMean", "model": mname, **stratified_eqmean_ci(loyo, pc, yc)})

    # B1, B2, B3 Annual EqMean
    for bname, pc, yc in [
        ("B1_max_B07_core", "b1_max_b07_core", None),
        ("B1_max_B07_minus_B14_core", "b1_max_btd_core", None),
        ("B2_max_dB07_core_minus_bg", "b2_max_db07_bg", None),
        ("B2_max_dBTD_core_minus_bg", "b2_max_dbtd_bg", None),
        ("B3_SpatialOnly_LR", "prob_b3_lr", "pred_b3_lr"),
        ("B3_SpatialOnly_LightGBM", "prob_b3_lgb", "pred_b3_lgb"),
    ]:
        rows.append({"scope": "Annual_5yr_EqMean", "model": bname, **stratified_eqmean_ci(te_phys, pc, yc)})

    out = pd.DataFrame(rows)
    out.to_csv(BENCH_V4 / "v4_eqmean_stratified_ci.csv", index=False)
    print(out[["scope", "model", "roc_auc", "auc_lo", "auc_hi", "ap", "ap_lo", "ap_hi"]].to_string(index=False))


if __name__ == "__main__":
    main()
