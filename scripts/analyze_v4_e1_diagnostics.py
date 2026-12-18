from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

V3_ROOT = Path(r"E:\Fire\标签制作\MCFire_Dataset_v2\MCFire_Dataset_v3_Unified")
V4_ROOT = Path(r"E:\Fire\标签制作\MCFire_Dataset_v2\MCFire_Dataset_v4_Unified")
HARD_V4 = V4_ROOT / "hardening_v4"

df_e1 = pd.read_csv(HARD_V4 / "v4_e1_control_s2_classified_1000.csv", low_memory=False)
tp = pd.read_csv(V3_ROOT / "benchmarks_v3/pooled_test_predictions.csv")
s2_pos = pd.read_csv(HARD_V4 / "S2_OPTICAL_CONFIRMATION_EVIDENCE_3000.csv", low_memory=False)
pos_strict = s2_pos[s2_pos["s03_independent_label_tier"] == "INDEPENDENT_STRICT"].copy()

# Load v4 S10 split CSVs to check S08 candidate_onset_detected / persistent_onset_detected across all 1000 audited controls & all 1824 fires
s10_frames = []
for yr in [2021, 2022, 2023, 2024, 2025]:
    p = list((V4_ROOT / "release" / f"MCFire_Dataset_v4_{yr}_RELEASE" / "splits").glob("D2_S10_*.csv"))[0]
    s10_frames.append(pd.read_csv(p, low_memory=False))
s10 = pd.concat(s10_frames, ignore_index=True)

m_s10 = df_e1.merge(
    s10[["sample_id", "candidate_onset_detected", "persistent_onset_detected", "binary_label"]],
    on="sample_id", how="left"
)
m_tp = df_e1.merge(tp[["sample_id", "prob_lgb", "pred_lgb", "prob_lr", "prob_cnn"]], on="sample_id", how="inner")

out = {
    "s08_thermal_onset_comparison": {},
    "test_prob_lgb_by_e1_class": {},
    "optical_severity_controls_vs_fires": {},
}

# 1. S08 thermal onset rate across E1 classes vs FIRE positives
fires_s10 = s10[s10["binary_label"] == 1]
out["s08_thermal_onset_comparison"]["ALL_READY_FIRES_1824"] = {
    "n": int(len(fires_s10)),
    "candidate_onset_pct": round(float(fires_s10["candidate_onset_detected"].astype(bool).mean() * 100), 2),
    "persistent_onset_pct": round(float(fires_s10["persistent_onset_detected"].astype(bool).mean() * 100), 2),
}
for cls in ["confirmed_scar", "subthreshold_scar", "no_scar", "insufficient_obs"]:
    sub = m_s10[(m_s10["e1_audit_class"] == cls) & m_s10["candidate_onset_detected"].notna()]
    out["s08_thermal_onset_comparison"][cls] = {
        "n_ready": int(len(sub)),
        "candidate_onset_n": int(sub["candidate_onset_detected"].astype(bool).sum()),
        "candidate_onset_pct": round(float(sub["candidate_onset_detected"].astype(bool).mean() * 100), 2),
        "persistent_onset_n": int(sub["persistent_onset_detected"].astype(bool).sum()),
        "persistent_onset_pct": round(float(sub["persistent_onset_detected"].astype(bool).mean() * 100), 2),
    }

# 2. TEST LightGBM probabilities by E1 class vs TEST FIRE positives & all TEST negatives
tp_fire = tp[tp["binary_label"] == 1]
tp_neg = tp[tp["binary_label"] == 0]
out["test_prob_lgb_by_e1_class"]["TEST_ALL_FIRES"] = {
    "n": int(len(tp_fire)),
    "prob_lgb_median": round(float(tp_fire["prob_lgb"].median()), 4),
    "prob_lgb_mean": round(float(tp_fire["prob_lgb"].mean()), 4),
    "pred_lgb_pos_rate_pct": round(float(tp_fire["pred_lgb"].mean() * 100), 2),
}
out["test_prob_lgb_by_e1_class"]["TEST_ALL_NEGATIVES"] = {
    "n": int(len(tp_neg)),
    "prob_lgb_median": round(float(tp_neg["prob_lgb"].median()), 4),
    "prob_lgb_mean": round(float(tp_neg["prob_lgb"].mean()), 4),
    "pred_lgb_pos_rate_pct": round(float(tp_neg["pred_lgb"].mean() * 100), 2),
}
for cls in ["confirmed_scar", "subthreshold_scar", "no_scar", "insufficient_obs"]:
    sub = m_tp[m_tp["e1_audit_class"] == cls]
    out["test_prob_lgb_by_e1_class"][f"TEST_AUDITED_{cls}"] = {
        "n": int(len(sub)),
        "prob_lgb_median": round(float(sub["prob_lgb"].median()), 4) if len(sub) else None,
        "prob_lgb_mean": round(float(sub["prob_lgb"].mean()), 4) if len(sub) else None,
        "pred_lgb_pos_n": int(sub["pred_lgb"].sum()),
        "pred_lgb_pos_rate_pct": round(float(sub["pred_lgb"].mean() * 100), 2) if len(sub) else None,
    }

# 3. Optical signal strength: confirmed_scar controls vs true STRICT positives (plus strict dNBR >= 0.20 / area >= 1 ha check)
ctrl_conf = df_e1[df_e1["e1_audit_class"] == "confirmed_scar"]
ctrl_comp = df_e1[df_e1["e1_audit_class"] != "insufficient_obs"]
dnbr_col_pos = "core500_dNBR_max" if "core500_dNBR_max" in pos_strict.columns else "viirs_prior_dNBR_max"
area_col_pos = "viirs_supported_connected_dnbr_anchor_area_ha" if "viirs_supported_connected_dnbr_anchor_area_ha" in pos_strict.columns else "connected_dnbr_anchor_area_ha_1500m"

out["optical_severity_controls_vs_fires"] = {
    "controls_confirmed_scar_n": int(len(ctrl_conf)),
    "controls_confirmed_dNBR_max_median": round(float(pd.to_numeric(ctrl_conf["core500_dNBR_max"], errors="coerce").median()), 4),
    "controls_confirmed_area_ha_median": round(float(pd.to_numeric(ctrl_conf["core500_connected_dnbr_anchor_area_ha"], errors="coerce").median()), 4),
    "controls_confirmed_with_dNBR_ge_0p25_and_area_ge_1ha_n": int(
        ((pd.to_numeric(ctrl_conf["core500_dNBR_max"], errors="coerce") >= 0.25)
         & (pd.to_numeric(ctrl_conf["core500_connected_dnbr_anchor_area_ha"], errors="coerce") >= 1.0)).sum()
    ),
    "controls_confirmed_with_dNBR_ge_0p25_and_area_ge_1ha_pct_of_computable": round(
        float(
            ((pd.to_numeric(ctrl_conf["core500_dNBR_max"], errors="coerce") >= 0.25)
             & (pd.to_numeric(ctrl_conf["core500_connected_dnbr_anchor_area_ha"], errors="coerce") >= 1.0)).sum()
            / len(ctrl_comp) * 100
        ), 2
    ),
    "controls_confirmed_thermal_and_optical_both_n": int(
        ((m_s10["e1_audit_class"] == "confirmed_scar") & (m_s10["candidate_onset_detected"] == True)).sum()
    ),
    "controls_confirmed_thermal_and_optical_both_pct_of_ready_computable": round(
        float(
            ((m_s10["e1_audit_class"] == "confirmed_scar") & (m_s10["candidate_onset_detected"] == True)).sum()
            / max(1, int(((m_s10["e1_audit_class"] != "insufficient_obs") & m_s10["candidate_onset_detected"].notna()).sum())) * 100
        ), 2
    ),
    "strict_fires_n": int(len(pos_strict)),
    "strict_fires_dNBR_max_median": round(float(pd.to_numeric(pos_strict[dnbr_col_pos], errors="coerce").median()), 4) if dnbr_col_pos in pos_strict.columns else None,
    "strict_fires_area_ha_median": round(float(pd.to_numeric(pos_strict[area_col_pos], errors="coerce").median()), 4) if area_col_pos in pos_strict.columns else None,
}

# Landcover breakdown of the 29 confirmed_scar in TEST
test_conf = m_tp[m_tp["e1_audit_class"] == "confirmed_scar"]
out["test_confirmed_29_by_landcover"] = test_conf["landcover_group"].value_counts().to_dict()

out_path = HARD_V4 / "v4_e1_thermal_optical_diagnostics.json"
out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
