"""
MCFire v4 — Task 1 (E2): Reference Baselines (B1, B2, B3 Spatial-Only)
Evaluates on exact V4 annual TEST (2021-2025), 5-yr equal-weighted mean, 5-yr pooled TEST,
Fire vs Local-only, Fire vs Regional-only, and strict >50 km same-month same-landcover subset.
All 95% CIs use 2,000-resample split_anchor_group_id cluster bootstrap (seed 20260829).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

V4_ROOT = Path(r"E:\Fire\标签制作\MCFire_Dataset_v2\MCFire_Dataset_v4_Unified")
BENCH_DIR = V4_ROOT / "hardening_v4/benchmarks"
CACHE_DIR = BENCH_DIR / "_cache"

SEED = 20260829
N_BOOT = 2000


def select_threshold_oof(y: np.ndarray, oof_p: np.ndarray) -> float:
    best_key = None
    best_thr = 0.5
    for thr in np.round(np.arange(0.05, 0.951, 0.005), 4):
        yh = (oof_p >= thr).astype(np.int8)
        ba = balanced_accuracy_score(y, yh)
        mcc = matthews_corrcoef(y, yh)
        key = (round(ba, 8), round(mcc, 8), -abs(thr - 0.5), -thr)
        if best_key is None or key > best_key:
            best_key = key
            best_thr = float(thr)
    return best_thr


def group_bootstrap_rank_and_cls(
    y: np.ndarray,
    score: np.ndarray,
    groups: np.ndarray,
    pred: np.ndarray | None = None,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict:
    """Cluster bootstrap over split_anchor_group_id for ROC-AUC, AP, and optional BalAcc/MCC."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    g2idx = {g: np.flatnonzero(groups == g) for g in uniq}
    idx_lists = [g2idx[g] for g in uniq]
    n_g = len(idx_lists)

    aucs, aps, bas, mccs = [], [], [], []
    for _ in range(n_boot):
        chosen = rng.integers(0, n_g, size=n_g)
        sel = np.concatenate([idx_lists[c] for c in chosen])
        yb = y[sel]
        if yb.min() == yb.max():
            continue
        sb = score[sel]
        aucs.append(float(roc_auc_score(yb, sb)))
        aps.append(float(average_precision_score(yb, sb)))
        if pred is not None:
            yhb = pred[sel]
            bas.append(float(balanced_accuracy_score(yb, yhb)))
            mccs.append(float(matthews_corrcoef(yb, yhb)))

    out = {
        "n": int(len(y)),
        "pos": int(y.sum()),
        "neg": int((y == 0).sum()),
        "n_groups": int(n_g),
        "roc_auc": round(float(roc_auc_score(y, score)), 4),
        "auc_lo": round(float(np.percentile(aucs, 2.5)), 4),
        "auc_hi": round(float(np.percentile(aucs, 97.5)), 4),
        "ap": round(float(average_precision_score(y, score)), 4),
        "ap_lo": round(float(np.percentile(aps, 2.5)), 4),
        "ap_hi": round(float(np.percentile(aps, 97.5)), 4),
    }
    if pred is not None:
        out.update({
            "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 4),
            "ba_lo": round(float(np.percentile(bas, 2.5)), 4),
            "ba_hi": round(float(np.percentile(bas, 97.5)), 4),
            "mcc": round(float(matthews_corrcoef(y, pred)), 4),
            "mcc_lo": round(float(np.percentile(mccs, 2.5)), 4),
            "mcc_hi": round(float(np.percentile(mccs, 97.5)), 4),
        })
    return out


def build_b3_features(meta: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Pure spatial-temporal prior features: ZERO thermal infrared information."""
    lc_cats = sorted(meta["landcover_group"].fillna("UNKNOWN").astype(str).unique().tolist())
    cols = {}
    cols["lon"] = meta["sample_lon"].astype(float).to_numpy()
    cols["lat"] = meta["sample_lat"].astype(float).to_numpy()
    cols["elevation_m"] = pd.to_numeric(meta["elevation_m"], errors="coerce").to_numpy()
    lc_s = meta["landcover_group"].fillna("UNKNOWN").astype(str)
    for cat in lc_cats:
        cols[f"wc_{cat}"] = (lc_s == cat).astype(np.float32).to_numpy()
    m = meta["ref_month_num"].astype(float).to_numpy()
    h = meta["lst_hour"].astype(float).to_numpy()
    cols["month_sin"] = np.sin(2.0 * np.pi * m / 12.0)
    cols["month_cos"] = np.cos(2.0 * np.pi * m / 12.0)
    cols["lst_sin"] = np.sin(2.0 * np.pi * h / 24.0)
    cols["lst_cos"] = np.cos(2.0 * np.pi * h / 24.0)
    names = list(cols.keys())
    X = np.column_stack([cols[k] for k in names]).astype(np.float32)
    return X, names


def fit_b3_lr(X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray):
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    best_score, best_cfg, best_oof = None, (0.1, None), None
    for C in [0.01, 0.1, 1.0, 10.0, 100.0]:
        for cw in [None, "balanced"]:
            oof = np.zeros(len(y_tr), dtype=np.float64)
            aucs = []
            for tr_i, va_i in sgkf.split(X_tr, y_tr, g_tr):
                pipe = Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                    ("clf", LogisticRegression(C=C, class_weight=cw, solver="liblinear", max_iter=3000, random_state=SEED)),
                ])
                pipe.fit(X_tr[tr_i], y_tr[tr_i])
                pv = pipe.predict_proba(X_tr[va_i])[:, 1]
                oof[va_i] = pv
                aucs.append(roc_auc_score(y_tr[va_i], pv))
            sc = float(np.mean(aucs))
            if best_score is None or sc > best_score:
                best_score, best_cfg, best_oof = sc, (C, cw), oof.copy()
    thr = select_threshold_oof(y_tr, best_oof)
    pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(C=best_cfg[0], class_weight=best_cfg[1], solver="liblinear", max_iter=3000, random_state=SEED)),
    ])
    pipe.fit(X_tr, y_tr)
    return pipe, thr


def fit_b3_lgb(X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray):
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    grid = [
        {"num_leaves": 15, "min_child_samples": 20, "learning_rate": 0.05, "n_estimators": 200, "subsample": 0.8, "colsample_bytree": 0.8, "class_weight": None},
        {"num_leaves": 15, "min_child_samples": 20, "learning_rate": 0.05, "n_estimators": 200, "subsample": 0.8, "colsample_bytree": 0.8, "class_weight": "balanced"},
        {"num_leaves": 31, "min_child_samples": 30, "learning_rate": 0.03, "n_estimators": 300, "subsample": 0.8, "colsample_bytree": 0.7, "class_weight": "balanced"},
    ]
    best_score, best_cfg, best_oof = None, None, None
    for cfg in grid:
        oof = np.zeros(len(y_tr), dtype=np.float64)
        aucs = []
        for tr_i, va_i in sgkf.split(X_tr, y_tr, g_tr):
            clf = lgb.LGBMClassifier(**cfg, random_state=SEED, n_jobs=-1, verbose=-1)
            clf.fit(X_tr[tr_i], y_tr[tr_i])
            pv = clf.predict_proba(X_tr[va_i])[:, 1]
            oof[va_i] = pv
            aucs.append(roc_auc_score(y_tr[va_i], pv))
        sc = float(np.mean(aucs))
        if best_score is None or sc > best_score:
            best_score, best_cfg, best_oof = sc, cfg, oof.copy()
    thr = select_threshold_oof(y_tr, best_oof)
    clf = lgb.LGBMClassifier(**best_cfg, random_state=SEED, n_jobs=-1, verbose=-1)
    clf.fit(X_tr, y_tr)
    return clf, thr


def main():
    t0 = time.time()
    meta = pd.read_csv(CACHE_DIR / "meta_v4_8845.csv", low_memory=False)
    y_all = meta["binary_label"].astype(int).to_numpy()
    g_all = meta["split_anchor_group_id"].astype(str).to_numpy()
    X_b3, b3_names = build_b3_features(meta)
    print(f"=== Task 1 (E2): B1/B2/B3 Reference Baselines | B3 features ({len(b3_names)}): {b3_names} ===", flush=True)

    rows = []

    # 1. B1 & B2 parameter-free physical threshold baselines
    phys_specs = [
        ("B1_max_B07_core", "b1_max_b07_core"),
        ("B1_max_B07_minus_B14_core", "b1_max_btd_core"),
        ("B2_max_dB07_core_minus_bg", "b2_max_db07_bg"),
        ("B2_max_dBTD_core_minus_bg", "b2_max_dbtd_bg"),
    ]
    te_all = meta[meta["split"] == "TEST"].copy()

    for bname, col in phys_specs:
        yr_aucs, yr_aps = [], []
        for yr in [2021, 2022, 2023, 2024, 2025]:
            sub = te_all[(te_all["year"] == yr) & te_all[col].notna()]
            res = group_bootstrap_rank_and_cls(
                sub["binary_label"].to_numpy(int),
                sub[col].to_numpy(float),
                sub["split_anchor_group_id"].astype(str).to_numpy(),
            )
            yr_aucs.append(res["roc_auc"])
            yr_aps.append(res["ap"])
            rows.append({"baseline": bname, "scope": f"TEST_{yr}_valid_t0", **res})

        rows.append({
            "baseline": bname, "scope": "5yr_EqMean_valid_t0",
            "n": int(te_all[col].notna().sum()), "pos": int(te_all.loc[te_all[col].notna(), "binary_label"].sum()),
            "neg": int((te_all.loc[te_all[col].notna(), "binary_label"] == 0).sum()),
            "n_groups": int(te_all.loc[te_all[col].notna(), "split_anchor_group_id"].nunique()),
            "roc_auc": round(float(np.mean(yr_aucs)), 4),
            "auc_lo": round(float(np.min(yr_aucs)), 4), "auc_hi": round(float(np.max(yr_aucs)), 4),
            "ap": round(float(np.mean(yr_aps)), 4),
            "ap_lo": round(float(np.min(yr_aps)), 4), "ap_hi": round(float(np.max(yr_aps)), 4),
        })

        # Pooled TEST (valid t=0 AND full TEST with minimum-score fill for missing t=0)
        sub_v = te_all[te_all[col].notna()]
        res_v = group_bootstrap_rank_and_cls(
            sub_v["binary_label"].to_numpy(int),
            sub_v[col].to_numpy(float),
            sub_v["split_anchor_group_id"].astype(str).to_numpy(),
        )
        rows.append({"baseline": bname, "scope": "5yr_Pooled_TEST_valid_t0", **res_v})

        min_fill = float(sub_v[col].min()) - 1.0
        s_full = te_all[col].fillna(min_fill).to_numpy(float)
        res_f = group_bootstrap_rank_and_cls(
            te_all["binary_label"].to_numpy(int),
            s_full,
            te_all["split_anchor_group_id"].astype(str).to_numpy(),
        )
        rows.append({"baseline": bname, "scope": "5yr_Pooled_TEST_all1309", **res_f})

        # Pool & >50km breakdown on valid t=0
        for tag, mask in [
            ("Fire_vs_Local", (sub_v["binary_label"] == 1) | (sub_v["source_pool"] == "NEG_LOCAL_MATCHED")),
            ("Fire_vs_Regional", (sub_v["binary_label"] == 1) | (sub_v["source_pool"] == "NEG_GLOBAL_STRATIFIED")),
            ("Strict_gt50km_same_month_lc", sub_v["in_strict_gt50km_subset"].astype(bool)),
        ]:
            s_m = sub_v[mask]
            rm = group_bootstrap_rank_and_cls(
                s_m["binary_label"].to_numpy(int),
                s_m[col].to_numpy(float),
                s_m["split_anchor_group_id"].astype(str).to_numpy(),
            )
            rows.append({"baseline": bname, "scope": tag, **rm})

    # 2. B3 Spatial-only prior baselines (L2-LR and LightGBM)
    b3_preds = []
    for yr in [2021, 2022, 2023, 2024, 2025]:
        i_tr = np.flatnonzero((meta["year"] == yr) & (meta["split"] == "TRAIN"))
        i_te = np.flatnonzero((meta["year"] == yr) & (meta["split"] == "TEST"))
        lr_pipe, thr_lr = fit_b3_lr(X_b3[i_tr], y_all[i_tr], g_all[i_tr])
        lgb_clf, thr_lgb = fit_b3_lgb(X_b3[i_tr], y_all[i_tr], g_all[i_tr])

        p_lr = lr_pipe.predict_proba(X_b3[i_te])[:, 1]
        p_lgb = lgb_clf.predict_proba(X_b3[i_te])[:, 1]

        pf = meta.iloc[i_te][["sample_id", "year", "split_anchor_group_id", "binary_label", "source_pool", "landcover_group", "in_strict_gt50km_subset", "disjoint_gt70km_or_gt3h"]].copy()
        pf["prob_b3_lr"] = p_lr
        pf["pred_b3_lr"] = (p_lr >= thr_lr).astype(int)
        pf["prob_b3_lgb"] = p_lgb
        pf["pred_b3_lgb"] = (p_lgb >= thr_lgb).astype(int)
        b3_preds.append(pf)

        for bname, p, yh in [
            ("B3_SpatialOnly_LR", p_lr, (p_lr >= thr_lr).astype(int)),
            ("B3_SpatialOnly_LightGBM", p_lgb, (p_lgb >= thr_lgb).astype(int)),
        ]:
            res = group_bootstrap_rank_and_cls(y_all[i_te], p, g_all[i_te], yh)
            rows.append({"baseline": bname, "scope": f"TEST_{yr}", **res})

    b3_df = pd.concat(b3_preds, ignore_index=True)
    b3_df.to_csv(BENCH_DIR / "b3_pooled_test_predictions.csv", index=False)

    for bname, pcol, ycol in [
        ("B3_SpatialOnly_LR", "prob_b3_lr", "pred_b3_lr"),
        ("B3_SpatialOnly_LightGBM", "prob_b3_lgb", "pred_b3_lgb"),
    ]:
        # Equal-weighted 5-yr mean
        yr_sub = [r for r in rows if r["baseline"] == bname and r["scope"].startswith("TEST_20")]
        rows.append({
            "baseline": bname, "scope": "5yr_EqMean",
            "n": len(b3_df), "pos": int(b3_df["binary_label"].sum()), "neg": int((b3_df["binary_label"] == 0).sum()),
            "n_groups": int(b3_df["split_anchor_group_id"].nunique()),
            "roc_auc": round(float(np.mean([r["roc_auc"] for r in yr_sub])), 4),
            "auc_lo": round(float(np.min([r["roc_auc"] for r in yr_sub])), 4),
            "auc_hi": round(float(np.max([r["roc_auc"] for r in yr_sub])), 4),
            "ap": round(float(np.mean([r["ap"] for r in yr_sub])), 4),
            "ap_lo": round(float(np.min([r["ap"] for r in yr_sub])), 4),
            "ap_hi": round(float(np.max([r["ap"] for r in yr_sub])), 4),
            "balanced_accuracy": round(float(np.mean([r["balanced_accuracy"] for r in yr_sub])), 4),
            "mcc": round(float(np.mean([r["mcc"] for r in yr_sub])), 4),
        })
        for scope, mask in [
            ("5yr_Pooled_TEST", np.ones(len(b3_df), dtype=bool)),
            ("Fire_vs_Local", (b3_df["binary_label"] == 1) | (b3_df["source_pool"] == "NEG_LOCAL_MATCHED")),
            ("Fire_vs_Regional", (b3_df["binary_label"] == 1) | (b3_df["source_pool"] == "NEG_GLOBAL_STRATIFIED")),
            ("Strict_gt50km_same_month_lc", b3_df["in_strict_gt50km_subset"].astype(bool)),
            ("Disjoint_gt70km_or_gt3h", b3_df["disjoint_gt70km_or_gt3h"].astype(bool)),
        ]:
            sub = b3_df[mask]
            res = group_bootstrap_rank_and_cls(
                sub["binary_label"].to_numpy(int),
                sub[pcol].to_numpy(float),
                sub["split_anchor_group_id"].astype(str).to_numpy(),
                sub[ycol].to_numpy(int),
            )
            rows.append({"baseline": bname, "scope": scope, **res})

    out_df = pd.DataFrame(rows)
    out_df.to_csv(BENCH_DIR / "v4_e2_b1_b2_b3_baselines.csv", index=False)
    print(f"=== Task 1 (E2) COMPLETE in {time.time()-t0:.1f}s ===", flush=True)
    summary_scopes = ["5yr_Pooled_TEST_valid_t0", "5yr_Pooled_TEST_all1309", "5yr_Pooled_TEST", "Fire_vs_Local", "Fire_vs_Regional", "Strict_gt50km_same_month_lc"]
    print(out_df[out_df["scope"].isin(summary_scopes)][["baseline", "scope", "n", "pos", "roc_auc", "auc_lo", "auc_hi", "ap", "ap_lo", "ap_hi"]].to_string(index=False))


if __name__ == "__main__":
    main()
