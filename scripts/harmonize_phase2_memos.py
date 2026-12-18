from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

V4_ROOT = Path(r"E:\Fire\标签制作\MCFire_Dataset_v2\MCFire_Dataset_v4_Unified")
HARD_V4 = V4_ROOT / "hardening_v4"
BENCH_DIR = HARD_V4 / "benchmarks"

loyo = pd.read_csv(BENCH_DIR / "v4_loyo_pooled_predictions.csv")
t_df = pd.read_csv(BENCH_DIR / "v4_transfer_loyo_and_era.csv")
lt_df = pd.read_csv(BENCH_DIR / "v4_e4a_leadtime_curve.csv")
lc_df = pd.read_csv(BENCH_DIR / "v4_e4a_learning_curve.csv")

# 1. Inspect exact unrounded 5-year LOYO EqMean vs mean-of-rounded
canonical = {}
for mname, pc in [
    ("LR_FUSION74", "prob_lr"),
    ("LightGBM_FUSION74", "prob_lgb"),
    ("MaskAwareSTCNN_4D", "prob_cnn"),
    ("MaskAwareSTTransformer_4D", "prob_trf"),
]:
    yr_aucs_raw = []
    yr_aps_raw = []
    for yr in [2021, 2022, 2023, 2024, 2025]:
        sub = loyo[loyo["year"] == yr]
        yr_aucs_raw.append(float(roc_auc_score(sub["binary_label"], sub[pc])))
        yr_aps_raw.append(float(average_precision_score(sub["binary_label"], sub[pc])))
    unrounded_mean_auc = float(np.mean(yr_aucs_raw))
    rounded_then_mean_auc = float(np.mean([round(x, 4) for x in yr_aucs_raw]))
    unrounded_mean_ap = float(np.mean(yr_aps_raw))
    canonical[mname] = {
        "per_year_auc_unrounded": [round(x, 6) for x in yr_aucs_raw],
        "unrounded_5yr_eqmean_auc": round(unrounded_mean_auc, 6),
        "canonical_4dp_auc": round(unrounded_mean_auc, 4),
        "mean_of_4dp_rounded_auc": round(rounded_then_mean_auc, 4),
        "canonical_4dp_ap": round(unrounded_mean_ap, 4),
    }

print("=== EXACT UNROUNDED 5-YR LOYO EQMEAN CHECK ===")
print(json.dumps(canonical, indent=2))

# Harmonize all three CSVs to the exact canonical single-rounding rule (mean of unrounded yearly floats, rounded once to 4dp)
for mname in canonical:
    val_auc = canonical[mname]["canonical_4dp_auc"]
    val_ap = canonical[mname]["canonical_4dp_ap"]
    t_df.loc[(t_df["scenario"] == "LOYO_5yr_EqMean") & (t_df["model"] == mname), "roc_auc"] = val_auc
    t_df.loc[(t_df["scenario"] == "LOYO_5yr_EqMean") & (t_df["model"] == mname), "ap"] = val_ap
    lt_df.loc[(lt_df["cutoff_min"] == 0) & (lt_df["model"] == mname), "loyo_eqmean_auc"] = val_auc
    lt_df.loc[(lt_df["cutoff_min"] == 0) & (lt_df["model"] == mname), "loyo_eqmean_ap"] = val_ap
    lc_df.loc[(lc_df["train_years_k"] == 4) & (lc_df["model"] == mname), "eqmean_auc"] = val_auc

t_df.to_csv(BENCH_DIR / "v4_transfer_loyo_and_era.csv", index=False)
lt_df.to_csv(BENCH_DIR / "v4_e4a_leadtime_curve.csv", index=False)
lc_df.to_csv(BENCH_DIR / "v4_e4a_learning_curve.csv", index=False)

# 2. Append the 3 new Phase 3 memos into v4_phase3_reporting_memos.json
memos_path = HARD_V4 / "v4_phase3_reporting_memos.json"
memos = json.loads(memos_path.read_text(encoding="utf-8"))

memos["memo_4_canonical_loyo_0min_precision"] = {
    "rule": (
        "All 5-year equal-weighted LOYO means across Task 2 (v4_transfer_loyo_and_era.csv), "
        "Task 3 lead-time 0 min row (v4_e4a_leadtime_curve.csv), and Task 3 learning curve k=4 row "
        "(v4_e4a_learning_curve.csv) are computed from the exact same v4_loyo_pooled_predictions.csv "
        "by averaging unrounded yearly floats and rounding ONCE to 4 decimal places, eliminating the "
        "0.0001 double-rounding discrepancy."
    ),
    "canonical_loyo_5yr_eqmean": {
        m: {
            "roc_auc": canonical[m]["canonical_4dp_auc"],
            "roc_auc_exact_6dp": canonical[m]["unrounded_5yr_eqmean_auc"],
            "ap": canonical[m]["canonical_4dp_ap"],
        }
        for m in canonical
    },
}

memos["memo_5_v4_model_params_and_seed_ci_ratios"] = {
    "MaskAwareSTCNN_4D_trainable_params": 78194,
    "MaskAwareSTTransformer_4D_trainable_params": 121458,
    "replaces_legacy_v3_param_text": "Replace old '6.2 x 10^4' with exact '78,194' (MaskAwareSTCNN) and '121,458' (MaskAwareSTTransformer).",
    "seed_sd_vs_test_ci_halfwidth_ratios": {
        "neural_4d_models_range": "~2.5-3.4x (MaskAwareSTCNN: 3.4x single-year / 2.5x pooled; MaskAwareSTTransformer: 2.7x single-year / 3.2x pooled)",
        "tabular_models_range": "~7-13x (LR_FUSION74: 10.9x single-year / 7.2x pooled; LightGBM_FUSION74: 12.2x single-year / 12.9x pooled)",
    },
}

memos["memo_6_modis_c61_overpass_physics_and_neg_endorsement"] = {
    "causal_3h_interpretation": (
        "5 km & causal 3 h [t0-3h, t0] TPR = 4.28% (78/1,824; TEST 4.10%) specifically measures "
        "pre-VIIRS polar-orbiting first-detection rate, which is physically constrained by the tight "
        "overpass-time proximity between Aqua MODIS (~13:30/01:30 LST) and SNPP/NOAA-20 VIIRS "
        "(~13:20-13:30 LST), plus Terra MODIS (~10:30/22:30 LST) preceding afternoon ignitions."
    ),
    "contemporaneous_sensitivity_interpretation": (
        "5 km & symmetric +/-3 h TPR = 18.53% (338/1,824; daytime 23.12%, nighttime 3.71%) and "
        "5 km & +/-24 h TPR = 25.00% (456/1,824) quantify true operational 1-km MODIS sensitivity "
        "to MCFire's compact small-to-moderate fire population on contemporaneous and daily scales "
        "(showing 75%-81% of MCFire fires fall below MODIS 1-km operational detection limits)."
    ),
    "negative_pool_cleanliness_endorsement": (
        "MODIS C6.1 FPR across all 7,021 ready negative controls is only 0.03% (2/7,021) at causal 3 h, "
        "0.04% (3/7,021) at +/-3 h, and 0.10% (7/7,021) at +/-24 h (Local 0.06%-0.09%, Regional 0.00%-0.11%), "
        "providing fully independent non-VIIRS endorsement of negative-control pool cleanliness."
    ),
}

memos_path.write_text(json.dumps(memos, indent=2), encoding="utf-8")
print("\n=== HARMONIZED CSV CHECK (0 min / k=4 / LOYO_5yr_EqMean) ===")
print("Transfer CSV:")
print(t_df[t_df["scenario"] == "LOYO_5yr_EqMean"][["model", "roc_auc", "ap"]].to_string(index=False))
print("Lead-time 0 min:")
print(lt_df[lt_df["cutoff_min"] == 0][["model", "loyo_eqmean_auc", "loyo_eqmean_ap"]].to_string(index=False))
print("Learning curve k=4:")
print(lc_df[lc_df["train_years_k"] == 4][["model", "eqmean_auc"]].to_string(index=False))
