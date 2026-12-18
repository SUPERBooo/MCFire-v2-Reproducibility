"""Refresh v4_2025_gap_sensitivity.csv using V4 Phase 2 4-model predictions (zero V3 numbers!)."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, matthews_corrcoef, roc_auc_score

V4_ROOT = Path(r"E:\Fire\标签制作\MCFire_Dataset_v2\MCFire_Dataset_v4_Unified")
HARD_V4 = V4_ROOT / "hardening_v4"
BENCH_V4 = HARD_V4 / "benchmarks"
sys.path.insert(0, str(V4_ROOT))
from v4_models import SEED, group_bootstrap_ci

meta = pd.read_csv(BENCH_V4 / "_cache/meta_v4_8845.csv", low_memory=False)
tp = pd.read_csv(BENCH_V4 / "v4_pooled_test_predictions.csv").merge(meta[["sample_id", "coverage_flag"]], on="sample_id")
loyo = pd.read_csv(BENCH_V4 / "v4_loyo_pooled_predictions.csv").merge(meta[["sample_id", "coverage_flag"]], on="sample_id")

old = pd.read_csv(HARD_V4 / "v4_2025_gap_sensitivity.csv")
inv_rows = old[old["category"] == "inventory_and_balance"].to_dict("records")

models = [
    ("LR_FUSION74", "prob_lr", "pred_lr"),
    ("LightGBM_FUSION74", "prob_lgb", "pred_lgb"),
    ("MaskAwareSTCNN_4D", "prob_cnn", "pred_cnn"),
    ("MaskAwareSTTransformer_4D", "prob_trf", "pred_trf"),
]

def eval_df(df, pc, yc):
    y = df["binary_label"].to_numpy(int)
    p = df[pc].to_numpy(float)
    yh = df[yc].to_numpy(int)
    g = df["split_anchor_group_id"].astype(str).to_numpy()
    ci = group_bootstrap_ci(y, p, g, yh=yh, seed=SEED)
    return {
        "ready_n": len(df), "fire_n": int(y.sum()),
        "roc_auc": round(float(roc_auc_score(y, p)), 4), "auc_lo": ci["auc_lo"], "auc_hi": ci["auc_hi"],
        "ap": round(float(average_precision_score(y, p)), 4), "ap_lo": ci["ap_lo"], "ap_hi": ci["ap_hi"],
        "balanced_accuracy": round(float(balanced_accuracy_score(y, yh)), 4), "ba_lo": ci["ba_lo"], "ba_hi": ci["ba_hi"],
        "mcc": round(float(matthews_corrcoef(y, yh)), 4),
    }

rows = list(inv_rows)
for cat, sc_all, sc_ex, df_src in [
    ("within_year_test_2025", "2025_TEST_all", "2025_TEST_excl_Oct_Nov", tp[tp["year"] == 2025]),
    ("pooled_test_5yr", "5yr_Pooled_TEST_all", "5yr_Pooled_TEST_excl_2025_Oct_Nov", tp),
    ("loyo_test_2025", "2025_LOYO_all", "2025_LOYO_excl_Oct_Nov", loyo[loyo["year"] == 2025]),
]:
    df_ex = df_src[df_src["coverage_flag"] != "GAP_2025_OCT_NOV"]
    for mname, pc, yc in models:
        rows.append({"category": cat, "scope": sc_all, "model": mname, **eval_df(df_src, pc, yc)})
        rows.append({"category": cat, "scope": sc_ex, "model": mname, **eval_df(df_ex, pc, yc)})

out = pd.DataFrame(rows)
out.to_csv(HARD_V4 / "v4_2025_gap_sensitivity.csv", index=False)
print(out[out["category"] == "pooled_test_5yr"][["scope", "model", "ready_n", "roc_auc", "auc_lo", "auc_hi", "ap"]].to_string(index=False))
