from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

V4_ROOT = Path(r"E:\Fire\标签制作\MCFire_Dataset_v2\MCFire_Dataset_v4_Unified")
AUX_DIR = V4_ROOT / "auxiliary_confusers"
BENCH_DIR = V4_ROOT / "hardening_v4/benchmarks"

idx_df = pd.read_csv(AUX_DIR / "auxiliary_confusers_ready_index.csv")
meta_main = pd.read_csv(BENCH_DIR / "_cache/meta_v4_8845.csv", usecols=["sample_id"])
preds = pd.read_csv(BENCH_DIR / "v4_e4b_confuser_predictions.csv")

# 1. Verify schema & isolation on sample + all NPZs
npz_files = sorted((AUX_DIR / "npz").glob("*.npz"))
bad_shape = 0
missing_geom = 0
bad_flag = 0
for p in npz_files:
    with np.load(p, allow_pickle=False) as z:
        if z["bt_k"].shape != (19, 3, 41, 41):
            bad_shape += 1
        for k in ("solar_zenith_deg", "solar_azimuth_deg", "satellite_zenith_deg"):
            if k not in z or z[k].shape != (19,) or z[k].dtype != np.float32:
                missing_geom += 1
        if not bool(z["hard_pool_flag"].item()):
            bad_flag += 1

overlap_main = len(set(idx_df["sample_id"].astype(str)) & set(meta_main["sample_id"].astype(str)))
by_yr_lbl = idx_df.groupby(["year", "aux_label"]).size().unstack(fill_value=0).to_dict(orient="index")

# 2. Compare vs main-set LOYO TPR and main-set LOYO background FPR
loyo_df = pd.read_csv(BENCH_DIR / "v4_transfer_loyo_and_era.csv")
loyo_p = loyo_df[loyo_df["scenario"] == "LOYO_5yr_Pooled"].set_index("model")
eval_df = pd.read_csv(BENCH_DIR / "v4_e4b_confuser_eval.csv")
eval_all = eval_df[eval_df["year"] == "ALL_5YR"].set_index("model")

comparison = {}
for m in ["LR_FUSION74", "LightGBM_FUSION74", "MaskAwareSTCNN_4D", "MaskAwareSTTransformer_4D"]:
    main_tpr = round(float(loyo_p.loc[m, "sensitivity"]) * 100.0, 2)
    main_fpr = round((1.0 - float(loyo_p.loc[m, "specificity"])) * 100.0, 2)
    comparison[m] = {
        "main_loyo_compact_fire_tpr_pct": main_tpr,
        "aux_large_complex_tpr_pct": float(eval_all.loc[m, "large_complex_tpr_pct"]),
        "main_loyo_bg_neg_fpr_pct": main_fpr,
        "aux_recurrent_source_fpr_pct": float(eval_all.loc[m, "recurrent_source_fpr_pct"]),
    }

# Total disk size of auxiliary_confusers/npz/
tot_mb = round(sum(p.stat().st_size for p in npz_files) / 1e6, 2)

report = {
    "sampled_manifest_n": 1000,
    "ready_npz_n": len(npz_files),
    "retention_pct": round(len(npz_files) / 1000.0 * 100.0, 2),
    "ready_counts_by_label": idx_df["aux_label"].value_counts().to_dict(),
    "ready_counts_by_year_and_label": {str(k): v for k, v in by_yr_lbl.items()},
    "total_npz_size_mb": tot_mb,
    "schema_audit": {
        "bad_shape_count": bad_shape,
        "missing_or_bad_geom_count": missing_geom,
        "bad_hard_pool_flag_count": bad_flag,
        "overlap_with_main_8845_count": overlap_main,
        "pass": bool(bad_shape == 0 and missing_geom == 0 and bad_flag == 0 and overlap_main == 0),
    },
    "comparison_with_main_loyo": comparison,
}

out_p = BENCH_DIR / "v4_e4b_confuser_eval_summary.json"
out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
