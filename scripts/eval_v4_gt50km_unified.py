"""
Computes unified 2,000-resample split_anchor_group_id 95% CIs on BOTH:
  - Strict_gt50km_corr_fires (n=787: all 268 TEST fires + 519 TEST controls matching same
    (year, month, landcover_group) as a TEST fire and >50 km from all corresponding TEST fires)
  - Strict_gt50km_any_yr_fire (n=410: >50 km from all ~350 fires in that year)
across ALL reference baselines (B1, B2, B3-LR, B3-LGB) AND all 4 main thermal-only models.
Saves hardening_v4/benchmarks/v4_e2_gt50km_unified_comparison.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

V4_ROOT = Path(r"E:\Fire\标签制作\MCFire_Dataset_v2\MCFire_Dataset_v4_Unified")
BENCH_DIR = V4_ROOT / "hardening_v4/benchmarks"
CACHE_DIR = BENCH_DIR / "_cache"
sys.path.insert(0, str(V4_ROOT))
from v4_models import SEED, group_bootstrap_ci
from sklearn.metrics import average_precision_score, roc_auc_score


def eval_rank_ci(y, score, groups):
    rng = np.random.default_rng(SEED)
    uniq = np.unique(groups)
    idx_l = [np.flatnonzero(groups == g) for g in uniq]
    aucs, aps = [], []
    for _ in range(2000):
        ch = rng.integers(0, len(idx_l), size=len(idx_l))
        sel = np.concatenate([idx_l[c] for c in ch])
        yb = y[sel]
        if yb.min() == yb.max():
            continue
        aucs.append(float(roc_auc_score(yb, score[sel])))
        aps.append(float(average_precision_score(yb, score[sel])))
    return {
        "n": int(len(y)), "pos": int(y.sum()), "neg": int((y == 0).sum()), "n_groups": int(len(idx_l)),
        "roc_auc": round(float(roc_auc_score(y, score)), 4),
        "auc_lo": round(float(np.percentile(aucs, 2.5)), 4),
        "auc_hi": round(float(np.percentile(aucs, 97.5)), 4),
        "ap": round(float(average_precision_score(y, score)), 4),
        "ap_lo": round(float(np.percentile(aps, 2.5)), 4),
        "ap_hi": round(float(np.percentile(aps, 97.5)), 4),
    }


def main():
    meta = pd.read_csv(CACHE_DIR / "meta_v4_8845.csv", low_memory=False)
    b3 = pd.read_csv(BENCH_DIR / "b3_pooled_test_predictions.csv")
    tp = pd.read_csv(BENCH_DIR / "v4_pooled_test_predictions.csv")

    te = meta[meta["split"] == "TEST"].merge(
        b3[["sample_id", "prob_b3_lr", "prob_b3_lgb"]], on="sample_id"
    ).merge(
        tp[["sample_id", "prob_lr", "prob_lgb", "prob_cnn", "prob_trf"]], on="sample_id"
    )

    # Exact literal >50 km from corresponding same-(year, month, landcover_group) TEST fires
    keep_corr = set()
    for yr, g in te.groupby("year"):
        fs = g[g["binary_label"] == 1]
        for r in g.itertuples(index=False):
            if r.binary_label == 1:
                keep_corr.add(r.sample_id)
            else:
                cf = fs[(fs["ref_month_num"] == r.ref_month_num) & (fs["landcover_group"] == r.landcover_group)]
                if len(cf) > 0:
                    d = np.hypot(r.x_m - cf["x_m"].values, r.y_m - cf["y_m"].values) / 1000.0
                    if d.min() > 50.0:
                        keep_corr.add(r.sample_id)
    te["in_gt50km_corr_fires"] = te["sample_id"].isin(keep_corr)

    models = [
        ("B1_max_B07_core", "b1_max_b07_core"),
        ("B1_max_B07_minus_B14_core", "b1_max_btd_core"),
        ("B2_max_dB07_core_minus_bg", "b2_max_db07_bg"),
        ("B2_max_dBTD_core_minus_bg", "b2_max_dbtd_bg"),
        ("B3_SpatialOnly_LR", "prob_b3_lr"),
        ("B3_SpatialOnly_LightGBM", "prob_b3_lgb"),
        ("LR_FUSION74", "prob_lr"),
        ("LightGBM_FUSION74", "prob_lgb"),
        ("MaskAwareSTCNN_4D", "prob_cnn"),
        ("MaskAwareSTTransformer_4D", "prob_trf"),
    ]
    subsets = [
        ("All_Pooled_TEST", np.ones(len(te), dtype=bool)),
        ("Fire_vs_Local", (te["binary_label"] == 1) | (te["source_pool"] == "NEG_LOCAL_MATCHED")),
        ("Fire_vs_Regional", (te["binary_label"] == 1) | (te["source_pool"] == "NEG_GLOBAL_STRATIFIED")),
        ("Strict_gt50km_corr_fires", te["in_gt50km_corr_fires"].to_numpy(bool)),
        ("Strict_gt50km_any_yr_fire", te["in_strict_gt50km_subset"].to_numpy(bool)),
    ]

    rows = []
    for sname, mask in subsets:
        sub = te[mask]
        y = sub["binary_label"].to_numpy(int)
        g = sub["split_anchor_group_id"].astype(str).to_numpy()
        for mname, col in models:
            res = eval_rank_ci(y, sub[col].to_numpy(float), g)
            rows.append({"subset": sname, "model": mname, **res})

    out = pd.DataFrame(rows)
    out.to_csv(BENCH_DIR / "v4_e2_gt50km_unified_comparison.csv", index=False)
    print(out[out["subset"].isin(["All_Pooled_TEST", "Fire_vs_Local", "Fire_vs_Regional", "Strict_gt50km_corr_fires"])].to_string(index=False))


if __name__ == "__main__":
    main()
