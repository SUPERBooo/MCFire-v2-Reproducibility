import os
"""
MCFire v3 Unified — Complete S08/S09/S10/S11 + Multi-Paradigm Benchmark Suite
Supports both:
  --dataset v3   (reads MCFire_Dataset_v3_Unified/release/MCFire_Dataset_v3_YEAR_RELEASE + 2023)
  --dataset v2   (reads existing v2 releases for dry-run / before-after comparison)

Benchmarks produced (strictly leak-free, group-aware by split_anchor_group_id):
  1. Annual within-year FUSION74 L2 Logistic Regression + Feature-subset Ablation
     (T0_SPATIAL16, COMPACT26, SPATIAL48, FUSION74) + 2,000 Group-Bootstrap 95% CIs
     + Local vs Regional control disaggregation.
  2. Annual within-year LightGBM on FUSION74.
  3. Annual within-year MaskAwareSTCNN (PyTorch CUDA, directly consuming 19x3x81x81 NPZ tensors).
  4. Leave-One-Year-Out (LOYO) Cross-Year Transfer (5 folds) for LR, LightGBM, MaskAwareSTCNN.
  5. Cross-Sensor Transfer: Himawari-8 (2021-2022) -> Himawari-9 (2023-2025) and H09 -> H08.
  6. Stratified Subgroup Evaluation (Landcover group, Domain class, Day vs Night)
     + Spatial-Temporal TRAIN/TEST Footprint Overlap Audit + Radiometric Stability Audit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pyproj import Transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

BASE = Path(os.environ.get("MCFIRE_DATA_ROOT", ".")).resolve()
MULTI_ROOT = BASE / "MCFire_Dataset_v2_MultiYear"
PUB_ROOT = MULTI_ROOT / "MCFire_ScientificData_Final/MCFire_Public_Reproducibility"
V3_ROOT = BASE / "MCFire_Dataset_v3_Unified"

sys.path.insert(0, str(PUB_ROOT))
from src.historical.train_val_baselines import (
    _extract_one as extract_compact26,
    _feature_names as compact_feature_names,
)
from src.historical.compact_spatial_physics_fusion import (
    _extract_spatial48,
    _spatial_feature_names,
)

V2_RELS = {
    2021: BASE / "MCFire_Dataset_v2_2021/data/release/MCFire_Dataset_v2_2021_RELEASE",
    2022: BASE / "MCFire_Dataset_v2_MultiYear/data/release/MCFire_Dataset_v2.1_2022_RELEASE",
    2023: BASE / "MCFire_Dataset_v2_2023/data/release/MCFire_Dataset_v2_2023_RELEASE",
    2024: BASE / "MCFire_Dataset_v2_2024/data/release/MCFire_Dataset_v2_2024_RELEASE",
    2025: BASE / "MCFire_Dataset_v2_2025/data/release/MCFire_Dataset_v2_2025_RELEASE",
}
V3_RELS = {
    2021: V3_ROOT / "release/MCFire_Dataset_v3_2021_RELEASE",
    2022: V3_ROOT / "release/MCFire_Dataset_v3_2022_RELEASE",
    2023: V2_RELS[2023],  # 2023 already built with exact Pandas 2.x nanoseconds (0.960 coverage, 99.75% exact match)
    2024: V3_ROOT / "release/MCFire_Dataset_v3_2024_RELEASE",
    2025: V3_ROOT / "release/MCFire_Dataset_v3_2025_RELEASE",
}

OFFSETS = (-20, -10, 0)
OFFSETS_19 = np.arange(-180, 1, 10, dtype=np.int16)
SEED = 20260829


def get_feature_names() -> tuple[list[str], list[str], list[str], list[str]]:
    c26 = list(compact_feature_names(OFFSETS_19)[0])
    s48 = list(_spatial_feature_names(OFFSETS))
    t0_16 = [f for f in s48 if f.endswith("_t0") or "_t0_" in f or "offset_0" in f or "t0m" in f]
    if len(t0_16) != 16:
        # Spatial48 has 3 offsets (-20, -10, 0) x 16 features; last 16 correspond to offset 0
        t0_16 = s48[-16:]
    f74 = c26 + s48
    return t0_16, c26, s48, f74


def make_group_aware_splits(df: pd.DataFrame, seed: int = SEED) -> pd.Series:
    """Atomic 70/15/15 group-aware partition by split_anchor_group_id (stratified by anchor fire presence)."""
    rng = np.random.default_rng(seed)
    grp_df = (
        df.groupby("split_anchor_group_id", sort=True)
        .agg(n=("sample_id", "size"), has_fire=("binary_label", "max"))
        .reset_index()
    )
    order = rng.permutation(len(grp_df))
    grp_df = grp_df.iloc[order].reset_index(drop=True)
    # Sort stably by has_fire to keep fire ratio balanced
    split_map: dict[str, str] = {}
    for _, sub in grp_df.groupby("has_fire", sort=True):
        total = int(sub["n"].sum())
        t_tr, t_va = 0.70 * total, 0.85 * total
        cum = 0
        for r in sub.itertuples(index=False):
            if cum < t_tr:
                sp = "TRAIN"
            elif cum < t_va:
                sp = "VAL"
            else:
                sp = "TEST"
            split_map[str(r.split_anchor_group_id)] = sp
            cum += int(r.n)
    return df["split_anchor_group_id"].astype(str).map(split_map)


def compute_metrics(y: np.ndarray, p: np.ndarray, thr: float) -> dict[str, Any]:
    yh = (p >= thr).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)),
        "pos": int(y.sum()),
        "threshold": float(thr),
        "accuracy": float(accuracy_score(y, yh)),
        "balanced_accuracy": float(balanced_accuracy_score(y, yh)),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "ap": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "mcc": float(matthews_corrcoef(y, yh)) if len(np.unique(y)) == 2 else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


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


def group_bootstrap_ci(
    y: np.ndarray,
    p: np.ndarray,
    groups: np.ndarray,
    thr: float,
    n_boot: int = 2000,
    seed: int = SEED,
) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    g2idx = {g: np.flatnonzero(groups == g) for g in uniq}
    aucs, aps, bas, mccs = [], [], [], []
    for _ in range(n_boot):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([g2idx[g] for g in chosen])
        yb, pb = y[idx], p[idx]
        if len(np.unique(yb)) < 2:
            continue
        yh = (pb >= thr).astype(np.int8)
        aucs.append(roc_auc_score(yb, pb))
        aps.append(average_precision_score(yb, pb))
        bas.append(balanced_accuracy_score(yb, yh))
        mccs.append(matthews_corrcoef(yb, yh))
    return {
        "roc_auc": (float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))),
        "ap": (float(np.percentile(aps, 2.5)), float(np.percentile(aps, 97.5))),
        "balanced_accuracy": (float(np.percentile(bas, 2.5)), float(np.percentile(bas, 97.5))),
        "mcc": (float(np.percentile(mccs, 2.5)), float(np.percentile(mccs, 97.5))),
    }


def extract_one_sample(args: tuple[Path, str, list[str]]) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """
    Loads one NPZ and returns:
      - sample_id
      - fusion74 float32[74]
      - cnn_tensor float16[19, 5, 41, 41] (center 41x41 crop covering ~82x82 km > full 35km extraction circle!
        Channels: B07, B14, B15, B07-B14, all_valid_mask)
      - slot_valid bool[19]
      - radiometric summary dict (for H08 vs H09 audit)
    """
    npz_path, sid, _ = args
    with np.load(npz_path, allow_pickle=False) as z:
        bt = np.asarray(z["bt_k"], dtype=np.float32)  # [19, 3, 81, 81]
        all_valid = np.asarray(z["all_band_valid_mask"], dtype=bool)
        slot_valid = np.asarray(z["slot_valid_mask"], dtype=bool)
        core = np.asarray(z["core_5km_mask"], dtype=bool)
        background = np.asarray(z["background_10_30km_mask"], dtype=bool)
        distance = np.asarray(z["distance_km"], dtype=np.float32)
        extraction = np.asarray(z["extraction_35km_mask"], dtype=bool)
        offsets = np.asarray(z["slot_offset_min"], dtype=np.int16)

    tensor = {
        "bt_k": bt, "bt": bt, "all_valid": all_valid, "slot_valid": slot_valid,
        "core": core, "background": background, "extraction": extraction,
        "offsets": offsets, "distance": distance,
    }
    c26, _, _ = extract_compact26(tensor, min_core=3, min_bg=10)
    s48, _ = _extract_spatial48(tensor, OFFSETS, min_region=3, min_bg=10)
    f74 = np.concatenate([c26, s48]).astype(np.float32)

    # Center 41x41 crop (indices 20..61 around center pixel 40: covers +/-20 native px ~ +/-45 km, encompassing full 35 km extraction!)
    s0, s1 = 20, 61
    btc = bt[:, :, s0:s1, s0:s1]  # [19, 3, 41, 41]
    avc = all_valid[:, s0:s1, s0:s1].astype(np.float32)  # [19, 41, 41]
    core_c = core[:, s0:s1, s0:s1].astype(np.float32)
    dist_c = np.clip(np.where(np.isfinite(distance[:, s0:s1, s0:s1]), distance[:, s0:s1, s0:s1] / 35.0, 1.0), 0.0, 1.0).astype(np.float32)
    btd = btc[:, 0] - btc[:, 1]  # [19, 41, 41]

    # Per-frame background-subtracted anomaly channels (pure spatial context normalization within each patch)
    db07 = np.full_like(btd, np.nan)
    dbtd = np.full_like(btd, np.nan)
    for t in range(19):
        if not slot_valid[t]:
            continue
        bm = background[t] & all_valid[t]
        if bm.sum() >= 10:
            med07 = float(np.median(bt[t, 0][bm]))
            medtd = float(np.median(bt[t, 0][bm] - bt[t, 1][bm]))
            db07[t] = btc[t, 0] - med07
            dbtd[t] = btd[t] - medtd

    # 8 channels: [B07, B14, B15, B07-B14, dB07_bg, dBTD_bg, all_valid_mask, core_5km_mask, dist_norm] -> 9 channels!
    cnn_raw = np.stack([btc[:, 0], btc[:, 1], btc[:, 2], btd, db07, dbtd, avc, core_c, dist_c], axis=1).astype(np.float32)

    # Radiometric summary on valid extraction pixels
    cm = extraction & all_valid
    rad = {
        "valid_slots": int(slot_valid.sum()),
        "b07_med": float(np.nanmedian(bt[:, 0][cm])) if cm.any() else float("nan"),
        "b14_med": float(np.nanmedian(bt[:, 1][cm])) if cm.any() else float("nan"),
        "b15_med": float(np.nanmedian(bt[:, 2][cm])) if cm.any() else float("nan"),
        "b14_lt265_frac": float((bt[:, 1][cm] < 265.0).mean()) if cm.any() else float("nan"),
    }
    return sid, f74, cnn_raw, slot_valid, rad


def fit_lr_pipeline(X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray):
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    best_score = None
    best_cfg = (0.1, None)
    best_oof = None
    for C in [0.01, 0.1, 1.0, 10.0, 100.0]:
        for cw in [None, "balanced"]:
            oof = np.zeros(len(y_tr), dtype=np.float64)
            aucs, aps, bas = [], [], []
            for tr_i, va_i in sgkf.split(X_tr, y_tr, g_tr):
                pipe = Pipeline([
                    ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                    ("sc", StandardScaler()),
                    ("clf", LogisticRegression(C=C, class_weight=cw, solver="liblinear", max_iter=3000, random_state=SEED)),
                ])
                pipe.fit(X_tr[tr_i], y_tr[tr_i])
                pv = pipe.predict_proba(X_tr[va_i])[:, 1]
                oof[va_i] = pv
                aucs.append(roc_auc_score(y_tr[va_i], pv))
                aps.append(average_precision_score(y_tr[va_i], pv))
                bas.append(balanced_accuracy_score(y_tr[va_i], (pv >= 0.5).astype(int)))
            key = (round(float(np.mean(aucs)), 6), round(float(np.mean(aps)), 6), round(float(np.mean(bas)), 6))
            if best_score is None or key > best_score:
                best_score = key
                best_cfg = (C, cw)
                best_oof = oof.copy()
    thr = select_threshold_oof(y_tr, best_oof)
    final_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median", add_indicator=True)),
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(C=best_cfg[0], class_weight=best_cfg[1], solver="liblinear", max_iter=3000, random_state=SEED)),
    ])
    final_pipe.fit(X_tr, y_tr)
    return final_pipe, thr, best_cfg


def fit_lgbm_pipeline(X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray):
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    best_score = None
    best_cfg = None
    best_oof = None
    grid = [
        {"num_leaves": 15, "min_child_samples": 20, "learning_rate": 0.05, "n_estimators": 200, "subsample": 0.8, "colsample_bytree": 0.8, "class_weight": None},
        {"num_leaves": 15, "min_child_samples": 20, "learning_rate": 0.05, "n_estimators": 200, "subsample": 0.8, "colsample_bytree": 0.8, "class_weight": "balanced"},
        {"num_leaves": 31, "min_child_samples": 30, "learning_rate": 0.03, "n_estimators": 300, "subsample": 0.8, "colsample_bytree": 0.7, "class_weight": "balanced"},
    ]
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
            best_score = sc
            best_cfg = cfg
            best_oof = oof.copy()
    thr = select_threshold_oof(y_tr, best_oof)
    final_clf = lgb.LGBMClassifier(**best_cfg, random_state=SEED, n_jobs=-1, verbose=-1)
    final_clf.fit(X_tr, y_tr)
    return final_clf, thr, best_cfg


class MaskAwareSTCNN(nn.Module):
    """Physics-informed center-aware 2D spatial + 1D temporal CNN directly consuming 19x9x41x41 thermal tensors."""
    def __init__(self, in_ch: int = 9, d_model: int = 64):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(in_ch, 24, kernel_size=3, stride=1, padding=1),  # 41x41
            nn.BatchNorm2d(24),
            nn.GELU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),     # 21x21
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.Conv2d(48, d_model, kernel_size=3, stride=2, padding=1),# 11x11 (center pixel at [5,5])
            nn.BatchNorm2d(d_model),
            nn.GELU(),
        )
        # Pool center-core 5x5 region (covers ~10 km around anchor!) + global context mean -> 3*d_model
        self.proj = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.tcn = nn.Sequential(
            nn.Conv1d(d_model + 1, d_model, kernel_size=3, padding=1),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )
        self.attn = nn.Linear(d_model, 1)
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(d_model * 2, 1),
        )

    def forward(self, x: torch.Tensor, slot_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C, H, W], slot_mask: [B, T] float
        B, T, C, H, W = x.shape
        xf = x.reshape(B * T, C, H, W)
        feat = self.spatial(xf)  # [B*T, D, 11, 11]
        # Center-core 5x5 window around center [3:8, 3:8] (aligned to fire anchor!)
        core_feat = feat[:, :, 3:8, 3:8]
        f_core_max = core_feat.amax(dim=(2, 3))
        f_core_avg = core_feat.mean(dim=(2, 3))
        f_ctx_avg = feat.mean(dim=(2, 3))
        f = self.proj(torch.cat([f_core_max, f_core_avg, f_ctx_avg], dim=1)).reshape(B, T, -1)  # [B, T, D]
        f = f * slot_mask.unsqueeze(-1)
        tc_in = torch.cat([f, slot_mask.unsqueeze(-1)], dim=-1).transpose(1, 2)  # [B, D+1, T]
        h = self.tcn(tc_in).transpose(1, 2)  # [B, T, D]
        scores = self.attn(h).squeeze(-1).masked_fill(slot_mask < 0.5, -1e9)
        w = torch.softmax(scores, dim=1).unsqueeze(-1)
        h_attn = (h * w).sum(dim=1)
        h_last = h[:, -1, :]
        return self.head(torch.cat([h_attn, h_last], dim=1)).squeeze(-1)


def compute_cnn_channel_stats_chunked(X_all: np.ndarray, indices: np.ndarray, chunk_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Compute TRAIN-only per-channel mean/std for channels 0..5 without copying X_all."""
    cnt = np.zeros(6, dtype=np.float64)
    s1 = np.zeros(6, dtype=np.float64)
    s2 = np.zeros(6, dtype=np.float64)
    for start in range(0, len(indices), chunk_size):
        sub = np.asarray(X_all[indices[start:start + chunk_size]], dtype=np.float32)
        mask = sub[:, :, 6, :, :] > 0.5
        for c in range(6):
            ch = sub[:, :, c, :, :]
            v = ch[mask & np.isfinite(ch)]
            if v.size:
                v64 = v.astype(np.float64)
                cnt[c] += v64.size
                s1[c] += float(v64.sum())
                s2[c] += float((v64 * v64).sum())
    mu = np.zeros(6, dtype=np.float32)
    sd = np.ones(6, dtype=np.float32)
    for c in range(6):
        if cnt[c] > 0:
            m = s1[c] / cnt[c]
            var = max(0.0, s2[c] / cnt[c] - m * m)
            mu[c] = float(m)
            sd[c] = max(float(np.sqrt(var)), 1e-3)
    return mu, sd


def norm_batch_gpu(xb: torch.Tensor, mu_t: torch.Tensor, sd_t: torch.Tensor) -> torch.Tensor:
    """Normalize channels 0..5 in-place on GPU using TRAIN-only stats; keep mask/geom channels 6..8."""
    valid = (xb[:, :, 6:7, :, :] > 0.5) & torch.isfinite(xb[:, :, :6, :, :])
    normed = torch.where(valid, (xb[:, :, :6, :, :] - mu_t) / sd_t, torch.zeros_like(xb[:, :, :6, :, :]))
    return torch.cat([normed, xb[:, :, 6:, :, :]], dim=2)


def fit_and_predict_stcnn_indexed(
    X_all: np.ndarray,
    M_all: np.ndarray,
    y_all: np.ndarray,
    g_all: np.ndarray,
    i_tr: np.ndarray,
    i_te: np.ndarray,
    epochs: int = 35,
    batch_size: int = 64,
    seed: int = SEED,
) -> tuple[np.ndarray, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Inner TRAIN group holdout (80/20) for early stopping & threshold selection (ZERO VAL/TEST leakage!)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    fit_rel, hold_rel = next(sgkf.split(np.zeros(len(i_tr)), y_all[i_tr], g_all[i_tr]))
    fit_idx = i_tr[fit_rel]
    hold_idx = i_tr[hold_rel]

    mu, sd = compute_cnn_channel_stats_chunked(X_all, fit_idx)
    mu_t = torch.from_numpy(mu).to(device).view(1, 1, 6, 1, 1)
    sd_t = torch.from_numpy(sd).to(device).view(1, 1, 6, 1, 1)

    pos_w = float((y_all[fit_idx] == 0).sum() / max((y_all[fit_idx] == 1).sum(), 1))
    model = MaskAwareSTCNN(in_ch=9, d_model=64).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=device))

    best_auc = -1.0
    best_state = None
    best_hold_p = None
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(fit_idx)
        for i in range(0, len(perm), batch_size):
            bidx = perm[i:i + batch_size]
            xb = norm_batch_gpu(torch.from_numpy(np.asarray(X_all[bidx], dtype=np.float32)).to(device), mu_t, sd_t)
            mb = torch.from_numpy(M_all[bidx].astype(np.float32)).to(device)
            yb = torch.from_numpy(y_all[bidx].astype(np.float32)).to(device)
            opt.zero_grad()
            logits = model(xb, mb)
            loss = loss_fn(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        hold_ps = []
        with torch.no_grad():
            for i in range(0, len(hold_idx), 128):
                bidx = hold_idx[i:i + 128]
                xb = norm_batch_gpu(torch.from_numpy(np.asarray(X_all[bidx], dtype=np.float32)).to(device), mu_t, sd_t)
                mb = torch.from_numpy(M_all[bidx].astype(np.float32)).to(device)
                hold_ps.append(torch.sigmoid(model(xb, mb)).cpu().numpy())
        hp = np.concatenate(hold_ps)
        auc = roc_auc_score(y_all[hold_idx], hp)
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_hold_p = hp.copy()

    thr = select_threshold_oof(y_all[hold_idx], best_hold_p)
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    te_ps = []
    with torch.no_grad():
        for i in range(0, len(i_te), 128):
            bidx = i_te[i:i + 128]
            xb = norm_batch_gpu(torch.from_numpy(np.asarray(X_all[bidx], dtype=np.float32)).to(device), mu_t, sd_t)
            mb = torch.from_numpy(M_all[bidx].astype(np.float32)).to(device)
            te_ps.append(torch.sigmoid(model(xb, mb)).cpu().numpy())
    return np.concatenate(te_ps), thr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["v2", "v3"], default="v3")
    parser.add_argument("--out-dir", type=str, default="")
    args = parser.parse_args()

    rels = V3_RELS if args.dataset == "v3" else V2_RELS
    out_dir = Path(args.out_dir) if args.out_dir else (V3_ROOT / f"benchmarks_{args.dataset}")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0_all = time.time()

    t0_16, c26, s48, f74_names = get_feature_names()
    idx_t0 = [f74_names.index(c) for c in t0_16]
    idx_c26 = [f74_names.index(c) for c in c26]
    idx_s48 = [f74_names.index(c) for c in s48]
    idx_f74 = list(range(74))

    print(f"=== Loading {args.dataset.upper()} 5-year metadata & extracting features + 4D CNN tensors ===", flush=True)
    meta_list = []
    for yr in [2021, 2022, 2023, 2024, 2025]:
        rel = rels[yr]
        lbl = pd.read_csv(rel / f"labels/D2_S05_FINAL_BINARY_MASTER_{yr}.csv", low_memory=False)
        idx = pd.read_csv(rel / f"tensors/D2_S07_MASK_FIRST_SAMPLE_INDEX_{yr}.csv", low_memory=False)
        spl_path = rel / f"splits/D2_S10_GROUP_AWARE_SPLIT_MASTER_{yr}.csv"
        if spl_path.exists():
            spl = pd.read_csv(spl_path, low_memory=False)
            df = idx.merge(lbl, on="sample_id", suffixes=("", "_lbl")).merge(spl[["sample_id", "split"]], on="sample_id")
        else:
            df = idx.merge(lbl, on="sample_id", suffixes=("", "_lbl"))
            df["split"] = make_group_aware_splits(df, seed=SEED)
            spl_path.parent.mkdir(parents=True, exist_ok=True)
            df[["sample_id", "split_anchor_group_id", "final_label", "binary_label", "source_pool", "split", "tensor_file", "tensor_relpath", "tensor_sha256", "valid_slots", "missing_slots"]].to_csv(spl_path, index=False, encoding="utf-8-sig")
        df["year"] = yr
        dt = pd.to_datetime(df["reference_time_utc"], utc=True)
        df["lst_hour"] = ((dt.dt.hour + dt.dt.minute / 60.0 + dt.dt.second / 3600.0) + df["sample_lon"] / 15.0) % 24.0
        df["diurnal"] = np.where((df["lst_hour"] >= 6.0) & (df["lst_hour"] < 18.0), "DAY", "NIGHT")
        meta_list.append(df)

    total_n = sum(len(d) for d in meta_list)
    X_f74 = np.zeros((total_n, 74), dtype=np.float32)
    M_slot = np.zeros((total_n, 19), dtype=bool)
    mm_path = out_dir / "_x_cnn_memmap.dat"
    X_cnn = np.memmap(mm_path, dtype=np.float32, mode="w+", shape=(total_n, 19, 9, 41, 41))

    cursor = 0
    for yr_i, yr in enumerate([2021, 2022, 2023, 2024, 2025]):
        rel = rels[yr]
        df = meta_list[yr_i]
        t_yr = time.time()
        jobs = [(rel / str(r.tensor_relpath), str(r.sample_id), f74_names) for r in df.itertuples(index=False)]
        rad_rows = [None] * len(df)

        with ThreadPoolExecutor(max_workers=8) as ex:
            for i, (_, f74, cnn_raw, sv, rad) in enumerate(ex.map(extract_one_sample, jobs)):
                X_f74[cursor + i] = f74
                X_cnn[cursor + i] = cnn_raw
                M_slot[cursor + i] = sv
                rad_rows[i] = rad
        X_cnn.flush()
        rad_df = pd.DataFrame(rad_rows)
        for col in rad_df.columns:
            df[col] = rad_df[col].values
        cursor += len(df)
        print(f"  [{yr}] loaded n={len(df)} (FIRE={(df['binary_label']==1).sum()}, Local={(df['source_pool']=='NEG_LOCAL_MATCHED').sum()}, Regional={(df['source_pool']=='NEG_GLOBAL_STRATIFIED').sum()}) in {time.time()-t_yr:.1f}s", flush=True)

    meta = pd.concat(meta_list, ignore_index=True)
    y_all = meta["binary_label"].astype(int).to_numpy()
    g_all = meta["split_anchor_group_id"].astype(str).to_numpy()

    # --- 1. WITHIN-YEAR BENCHMARKS (LR + Ablation + LightGBM + MaskAwareSTCNN) ---
    print("\n=== 1. WITHIN-YEAR BENCHMARKS (2021-2025) ===", flush=True)
    annual_rows = []
    ablation_rows = []
    test_pred_frames = []

    for yr in [2021, 2022, 2023, 2024, 2025]:
        m_tr = (meta["year"] == yr) & (meta["split"] == "TRAIN")
        m_te = (meta["year"] == yr) & (meta["split"] == "TEST")
        i_tr, i_te = np.flatnonzero(m_tr), np.flatnonzero(m_te)

        # Ablation for Logistic Regression
        for rep_name, col_idx in [("T0_SPATIAL16", idx_t0), ("COMPACT26", idx_c26), ("SPATIAL48", idx_s48), ("FUSION74", idx_f74)]:
            pipe, thr, cfg = fit_lr_pipeline(X_f74[i_tr][:, col_idx], y_all[i_tr], g_all[i_tr])
            p_te = pipe.predict_proba(X_f74[i_te][:, col_idx])[:, 1]
            met = compute_metrics(y_all[i_te], p_te, thr)
            ci = group_bootstrap_ci(y_all[i_te], p_te, g_all[i_te], thr)
            ablation_rows.append({"year": yr, "representation": rep_name, **met, "auc_lo": ci["roc_auc"][0], "auc_hi": ci["roc_auc"][1], "ba_lo": ci["balanced_accuracy"][0], "ba_hi": ci["balanced_accuracy"][1]})
            if rep_name == "FUSION74":
                # Disaggregate local vs regional
                te_pools = meta.iloc[i_te]["source_pool"].to_numpy()
                m_loc = (y_all[i_te] == 1) | (te_pools == "NEG_LOCAL_MATCHED")
                m_reg = (y_all[i_te] == 1) | (te_pools == "NEG_GLOBAL_STRATIFIED")
                auc_loc = float(roc_auc_score(y_all[i_te][m_loc], p_te[m_loc]))
                auc_reg = float(roc_auc_score(y_all[i_te][m_reg], p_te[m_reg]))
                annual_rows.append({"year": yr, "model": "LR_FUSION74", **met, "auc_lo": ci["roc_auc"][0], "auc_hi": ci["roc_auc"][1], "ba_lo": ci["balanced_accuracy"][0], "ba_hi": ci["balanced_accuracy"][1], "auc_local": auc_loc, "auc_regional": auc_reg})
                p_lr_te, thr_lr = p_te, thr

        # LightGBM on FUSION74
        clf_lgb, thr_lgb, _ = fit_lgbm_pipeline(X_f74[i_tr], y_all[i_tr], g_all[i_tr])
        p_lgb = clf_lgb.predict_proba(X_f74[i_te])[:, 1]
        met_lgb = compute_metrics(y_all[i_te], p_lgb, thr_lgb)
        ci_lgb = group_bootstrap_ci(y_all[i_te], p_lgb, g_all[i_te], thr_lgb)
        te_pools = meta.iloc[i_te]["source_pool"].to_numpy()
        m_loc = (y_all[i_te] == 1) | (te_pools == "NEG_LOCAL_MATCHED")
        m_reg = (y_all[i_te] == 1) | (te_pools == "NEG_GLOBAL_STRATIFIED")
        annual_rows.append({
            "year": yr, "model": "LightGBM_FUSION74", **met_lgb,
            "auc_lo": ci_lgb["roc_auc"][0], "auc_hi": ci_lgb["roc_auc"][1],
            "ba_lo": ci_lgb["balanced_accuracy"][0], "ba_hi": ci_lgb["balanced_accuracy"][1],
            "auc_local": float(roc_auc_score(y_all[i_te][m_loc], p_lgb[m_loc])),
            "auc_regional": float(roc_auc_score(y_all[i_te][m_reg], p_lgb[m_reg])),
        })

        # PyTorch MaskAwareSTCNN on 4D tensors (zero-copy memmap + GPU norm)
        p_cnn, thr_cnn = fit_and_predict_stcnn_indexed(X_cnn, M_slot, y_all, g_all, i_tr, i_te)
        met_cnn = compute_metrics(y_all[i_te], p_cnn, thr_cnn)
        ci_cnn = group_bootstrap_ci(y_all[i_te], p_cnn, g_all[i_te], thr_cnn)
        annual_rows.append({
            "year": yr, "model": "MaskAwareSTCNN_4D", **met_cnn,
            "auc_lo": ci_cnn["roc_auc"][0], "auc_hi": ci_cnn["roc_auc"][1],
            "ba_lo": ci_cnn["balanced_accuracy"][0], "ba_hi": ci_cnn["balanced_accuracy"][1],
            "auc_local": float(roc_auc_score(y_all[i_te][m_loc], p_cnn[m_loc])),
            "auc_regional": float(roc_auc_score(y_all[i_te][m_reg], p_cnn[m_reg])),
        })

        print(f"  [{yr}] TEST n={len(i_te)} | LR AUC={annual_rows[-3]['roc_auc']:.4f} BA={annual_rows[-3]['balanced_accuracy']:.4f} | LGBM AUC={met_lgb['roc_auc']:.4f} BA={met_lgb['balanced_accuracy']:.4f} | STCNN AUC={met_cnn['roc_auc']:.4f} BA={met_cnn['balanced_accuracy']:.4f}", flush=True)

        pf = meta.iloc[i_te][["sample_id", "year", "split_anchor_group_id", "binary_label", "source_pool", "landcover_group", "domain_class", "diurnal"]].copy()
        pf["prob_lr"] = p_lr_te
        pf["pred_lr"] = (p_lr_te >= thr_lr).astype(int)
        pf["prob_lgb"] = p_lgb
        pf["pred_lgb"] = (p_lgb >= thr_lgb).astype(int)
        pf["prob_cnn"] = p_cnn
        pf["pred_cnn"] = (p_cnn >= thr_cnn).astype(int)
        test_pred_frames.append(pf)

    annual_df = pd.DataFrame(annual_rows)
    ablation_df = pd.DataFrame(ablation_rows)
    test_preds = pd.concat(test_pred_frames, ignore_index=True)

    # --- 2. LEAVE-ONE-YEAR-OUT (LOYO) & CROSS-SENSOR (H08 <-> H09) TRANSFER ---
    print("\n=== 2. LEAVE-ONE-YEAR-OUT (LOYO) & H08 <-> H09 CROSS-SENSOR TRANSFER ===", flush=True)
    transfer_rows = []
    scenarios = [(f"LOYO_test_{yr}", meta["year"] != yr, meta["year"] == yr) for yr in [2021, 2022, 2023, 2024, 2025]]
    scenarios.append(("H08_to_H09", meta["year"].isin([2021, 2022]), meta["year"].isin([2023, 2024, 2025])))
    scenarios.append(("H09_to_H08", meta["year"].isin([2023, 2024, 2025]), meta["year"].isin([2021, 2022])))

    for name, m_tr, m_te in scenarios:
        i_tr, i_te = np.flatnonzero(m_tr), np.flatnonzero(m_te)
        # LR
        pipe, thr, _ = fit_lr_pipeline(X_f74[i_tr], y_all[i_tr], g_all[i_tr])
        p_lr = pipe.predict_proba(X_f74[i_te])[:, 1]
        m1 = compute_metrics(y_all[i_te], p_lr, thr)
        transfer_rows.append({"scenario": name, "model": "LR_FUSION74", **m1})
        # LightGBM
        clf, thr2, _ = fit_lgbm_pipeline(X_f74[i_tr], y_all[i_tr], g_all[i_tr])
        p_lgb = clf.predict_proba(X_f74[i_te])[:, 1]
        m2 = compute_metrics(y_all[i_te], p_lgb, thr2)
        transfer_rows.append({"scenario": name, "model": "LightGBM_FUSION74", **m2})
        # STCNN (zero-copy memmap + GPU norm)
        p_cnn, thr3 = fit_and_predict_stcnn_indexed(X_cnn, M_slot, y_all, g_all, i_tr, i_te, epochs=30)
        m3 = compute_metrics(y_all[i_te], p_cnn, thr3)
        transfer_rows.append({"scenario": name, "model": "MaskAwareSTCNN_4D", **m3})
        print(f"  [{name:12s}] n_te={len(i_te):4d} | LR AUC={m1['roc_auc']:.4f} | LGBM AUC={m2['roc_auc']:.4f} | STCNN AUC={m3['roc_auc']:.4f}", flush=True)

    transfer_df = pd.DataFrame(transfer_rows)

    # --- 3. STRATIFIED SUBGROUP EVALUATION (LANDCOVER & DIURNAL) ---
    sub_rows = []
    for col in ["landcover_group", "domain_class", "diurnal"]:
        for val, g in test_preds.groupby(col):
            if len(g) < 15 or g["binary_label"].nunique() < 2:
                continue
            for mname, pcol, ycol in [("LR_FUSION74", "prob_lr", "pred_lr"), ("LightGBM_FUSION74", "prob_lgb", "pred_lgb"), ("MaskAwareSTCNN_4D", "prob_cnn", "pred_cnn")]:
                y = g["binary_label"].to_numpy()
                p = g[pcol].to_numpy()
                yh = g[ycol].to_numpy()
                tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
                sub_rows.append({
                    "axis": col, "subgroup": val, "model": mname,
                    "n": len(g), "pos": int(y.sum()), "pos_pct": round(y.mean() * 100, 1),
                    "roc_auc": float(roc_auc_score(y, p)),
                    "ap": float(average_precision_score(y, p)),
                    "balanced_accuracy": float(balanced_accuracy_score(y, yh)),
                    "mcc": float(matthews_corrcoef(y, yh)),
                    "sensitivity": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
                    "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
                })
    subgroup_df = pd.DataFrame(sub_rows)

    # --- 4. SPATIAL-TEMPORAL OVERLAP & RADIOMETRIC SUMMARY ---
    tr_proj = Transformer.from_crs("EPSG:4326", "EPSG:3577", always_xy=True)
    meta["x_m"], meta["y_m"] = tr_proj.transform(meta["sample_lon"].values, meta["sample_lat"].values)
    meta["ts_s"] = [int(pd.Timestamp(t).timestamp()) for t in meta["reference_time_utc"]]
    overlap_rows = []
    for yr, g in meta.groupby("year"):
        tg = g[g["split"] == "TRAIN"]
        eg = g[g["split"] == "TEST"]
        dist = np.hypot(eg["x_m"].values[:, None] - tg["x_m"].values[None, :], eg["y_m"].values[:, None] - tg["y_m"].values[None, :]) / 1000.0
        dth = np.abs(eg["ts_s"].values[:, None] - tg["ts_s"].values[None, :]) / 3600.0
        overlap_rows.append({
            "year": yr, "n_ready": len(g), "n_test": len(eg),
            "pct_19_of_19": round((g["valid_slots"] == 19).mean() * 100, 2),
            "pct_18_of_19": round((g["valid_slots"] == 18).mean() * 100, 2),
            "b07_med_k": round(float(g["b07_med"].median()), 2),
            "b14_med_k": round(float(g["b14_med"].median()), 2),
            "b15_med_k": round(float(g["b15_med"].median()), 2),
            "b14_lt265_mean_pct": round(float(g["b14_lt265_frac"].mean() * 100), 2),
            "overlap_70km_3h_pct": round(float(((dist <= 70) & (dth <= 3)).any(1).mean() * 100), 2),
            "overlap_35km_24h_pct": round(float(((dist <= 35) & (dth <= 24)).any(1).mean() * 100), 2),
            "overlap_70km_24h_pct": round(float(((dist <= 70) & (dth <= 24)).any(1).mean() * 100), 2),
        })
    overlap_df = pd.DataFrame(overlap_rows)

    # Save all CSVs
    annual_df.to_csv(out_dir / "annual_benchmarks.csv", index=False)
    ablation_df.to_csv(out_dir / "ablation_benchmarks.csv", index=False)
    transfer_df.to_csv(out_dir / "transfer_loyo_sensor.csv", index=False)
    subgroup_df.to_csv(out_dir / "subgroup_benchmarks.csv", index=False)
    overlap_df.to_csv(out_dir / "quality_radiometry_overlap.csv", index=False)
    test_preds.to_csv(out_dir / "pooled_test_predictions.csv", index=False)

    print(f"\n=== ALL BENCHMARKS SAVED to {out_dir} in {(time.time()-t0_all)/60:.2f} min ===", flush=True)
    print("\n--- 5-Year Mean Annual Performance ---")
    print(annual_df.groupby("model")[["roc_auc", "ap", "balanced_accuracy", "mcc", "sensitivity", "specificity"]].mean().round(4))
    print("\n--- LOYO 5-Year Mean & Cross-Sensor ---")
    loyo = transfer_df[transfer_df["scenario"].str.startswith("LOYO_")].groupby("model")[["roc_auc", "ap", "balanced_accuracy", "mcc"]].mean().round(4)
    print("LOYO Mea<MCFIRE_DATA_ROOT>", loyo)
    print("Cross-Senso<MCFIRE_DATA_ROOT>", transfer_df[~transfer_df["scenario"].str.startswith("LOYO_")][["scenario", "model", "roc_auc", "ap", "balanced_accuracy", "mcc"]].to_string(index=False))

    del X_cnn
    try:
        mm_path.unlink(missing_ok=True)
    except Exception:
        pass


if __name__ == "__main__":
    main()
