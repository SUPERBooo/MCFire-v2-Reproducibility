"""
MCFire v4 — Phase 3 Task 0: Threshold-Free Audit of E4b (Compact FIRE vs RECURRENT_SOURCE)
Computes for all 4 paradigms using saved LOYO predictions:
  1. Threshold-free ROC-AUC [95% bootstrap CI] separating Compact FIRE (n=1,824) vs RECURRENT_SOURCE (n=434)
  2. Threshold-free ROC-AUC [95% bootstrap CI] separating LARGE_COMPLEX (n=439) vs RECURRENT_SOURCE (n=434)
  3. RECURRENT_SOURCE FPR [95% CI] at a unified fixed Compact FIRE TPR = 70.0% operating point
  4. Compact FIRE TPR & RECURRENT_SOURCE FPR at each model's native LOYO OOF threshold for direct comparison
Saves hardening_v4/benchmarks/v4_e4b_threshold_free_audit.csv & .json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

V4_ROOT = Path(r"E:\Fire\标签制作\MCFire_Dataset_v2\MCFire_Dataset_v4_Unified")
BENCH_DIR = V4_ROOT / "hardening_v4/benchmarks"
SEED = 20260829
N_BOOT = 2000


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    denom = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / denom
    h = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return round(max(0.0, c - h) * 100.0, 2), round(min(1.0, c + h) * 100.0, 2)


def boot_auc_ci(p_pos: np.ndarray, p_neg: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    y = np.concatenate([np.ones(len(p_pos), dtype=int), np.zeros(len(p_neg), dtype=int)])
    s = np.concatenate([p_pos, p_neg])
    auc_pt = float(roc_auc_score(y, s))
    aucs = []
    n1, n0 = len(p_pos), len(p_neg)
    for _ in range(n_boot):
        i1 = rng.integers(0, n1, size=n1)
        i0 = rng.integers(0, n0, size=n0)
        sb = np.concatenate([p_pos[i1], p_neg[i0]])
        aucs.append(float(roc_auc_score(y, sb)))
    return round(auc_pt, 4), round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)


def main():
    loyo = pd.read_csv(BENCH_DIR / "v4_loyo_pooled_predictions.csv")
    conf = pd.read_csv(BENCH_DIR / "v4_e4b_confuser_predictions.csv")

    fires = loyo[loyo["binary_label"] == 1].copy()
    bg_neg = loyo[loyo["binary_label"] == 0].copy()
    rs = conf[conf["aux_label"] == "RECURRENT_SOURCE"].copy()
    lc = conf[conf["aux_label"] == "LARGE_COMPLEX"].copy()

    specs = [
        ("LR_FUSION74", "prob_lr", "pred_lr"),
        ("LightGBM_FUSION74", "prob_lgb", "pred_lgb"),
        ("MaskAwareSTCNN_4D", "prob_cnn", "pred_cnn"),
        ("MaskAwareSTTransformer_4D", "prob_trf", "pred_trf"),
    ]

    rows = []
    for mname, pc, yc in specs:
        pf = fires[pc].to_numpy(float)
        pb = bg_neg[pc].to_numpy(float)
        pr = rs[pc].to_numpy(float)
        pl = lc[pc].to_numpy(float)

        # 1. Threshold-free ROC-AUC: Compact FIRE (1,824) vs RECURRENT_SOURCE (434)
        auc_fr, lo_fr, hi_fr = boot_auc_ci(pf, pr)
        # 2. Threshold-free ROC-AUC: LARGE_COMPLEX (439) vs RECURRENT_SOURCE (434)
        auc_lr, lo_lr, hi_lr = boot_auc_ci(pl, pr)

        # 3. Unified fixed Compact FIRE TPR = 70.0% operating point (30th percentile of fire probabilities)
        thr_70 = float(np.quantile(pf, 0.30))
        tpr_f_at70 = float((pf >= thr_70).mean() * 100.0)
        fpr_rs_at70_k = int((pr >= thr_70).sum())
        fpr_rs_at70 = float(fpr_rs_at70_k / len(pr) * 100.0)
        r70_lo, r70_hi = wilson_ci(fpr_rs_at70_k, len(pr))
        fpr_bg_at70 = float((pb >= thr_70).mean() * 100.0)
        tpr_lc_at70 = float((pl >= thr_70).mean() * 100.0)

        # Native LOYO threshold rates
        native_fire_tpr = float(fires[yc].mean() * 100.0)
        native_bg_fpr = float(bg_neg[yc].mean() * 100.0)
        native_rs_fpr = float(rs[yc].mean() * 100.0)
        native_lc_tpr = float(lc[yc].mean() * 100.0)

        rows.append({
            "model": mname,
            "n_compact_fire": len(pf),
            "n_recurrent_source": len(pr),
            "auc_compact_fire_vs_recurrent": auc_fr,
            "auc_compact_fire_vs_recurrent_lo": lo_fr,
            "auc_compact_fire_vs_recurrent_hi": hi_fr,
            "auc_large_complex_vs_recurrent": auc_lr,
            "auc_large_complex_vs_recurrent_lo": lo_lr,
            "auc_large_complex_vs_recurrent_hi": hi_lr,
            "thr_at_70pct_fire_tpr": round(thr_70, 4),
            "achieved_fire_tpr_pct": round(tpr_f_at70, 2),
            "bg_neg_fpr_at_70pct_fire_tpr": round(fpr_bg_at70, 2),
            "recurrent_fpr_at_70pct_fire_tpr": round(fpr_rs_at70, 2),
            "recurrent_fpr_at_70pct_ci95": f"[{r70_lo:.2f}, {r70_hi:.2f}]",
            "large_complex_tpr_at_70pct_fire_tpr": round(tpr_lc_at70, 2),
            "native_loyo_fire_tpr_pct": round(native_fire_tpr, 2),
            "native_loyo_bg_fpr_pct": round(native_bg_fpr, 2),
            "native_loyo_recurrent_fpr_pct": round(native_rs_fpr, 2),
            "native_loyo_large_complex_tpr_pct": round(native_lc_tpr, 2),
        })

    df = pd.DataFrame(rows)
    df.to_csv(BENCH_DIR / "v4_e4b_threshold_free_audit.csv", index=False)
    (BENCH_DIR / "v4_e4b_threshold_free_audit.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("=== TASK 0: E4b THRESHOLD-FREE AUDIT ===")
    print(df[[
        "model", "auc_compact_fire_vs_recurrent", "auc_compact_fire_vs_recurrent_lo", "auc_compact_fire_vs_recurrent_hi",
        "recurrent_fpr_at_70pct_fire_tpr", "recurrent_fpr_at_70pct_ci95", "bg_neg_fpr_at_70pct_fire_tpr",
        "native_loyo_fire_tpr_pct", "native_loyo_recurrent_fpr_pct",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
