"""
MCFire v4 — Shared Four-Paradigm Model Definitions & Evaluation Helpers
Strictly thermal-infrared + mask inputs only (ZERO lon/lat/landcover features).
Includes:
  - L2 Logistic Regression (FUSION74 + feature subsets)
  - LightGBM (FUSION74)
  - MaskAwareSTCNN (4D native 41x41, PyTorch AMP fp16)
  - MaskAwareSTTransformer (4D native 41x41, 2D spatial stem + 2-layer slot-masked temporal Transformer, ~121k params, AMP fp16)
  - Cluster bootstrap 95% CI over split_anchor_group_id (2,000 resamples, seed 20260829)
"""
from __future__ import annotations

import time
from typing import Any

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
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

SEED = 20260829
N_BOOT = 2000


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def compute_metrics(y: np.ndarray, p: np.ndarray, thr: float) -> dict[str, Any]:
    yh = (p >= thr).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)),
        "pos": int(y.sum()),
        "neg": int((y == 0).sum()),
        "threshold": round(float(thr), 4),
        "accuracy": round(float(accuracy_score(y, yh)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, yh)), 4),
        "sensitivity": round(float(tp / (tp + fn)), 4) if (tp + fn) else float("nan"),
        "specificity": round(float(tn / (tn + fp)), 4) if (tn + fp) else float("nan"),
        "roc_auc": round(float(roc_auc_score(y, p)), 4) if len(np.unique(y)) == 2 else float("nan"),
        "ap": round(float(average_precision_score(y, p)), 4) if len(np.unique(y)) == 2 else float("nan"),
        "mcc": round(float(matthews_corrcoef(y, yh)), 4) if len(np.unique(y)) == 2 else float("nan"),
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
    yh: np.ndarray | None = None,
    thr: float | None = None,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_lists = [np.flatnonzero(groups == g) for g in uniq]
    n_g = len(idx_lists)
    if yh is None:
        assert thr is not None
        yh = (p >= thr).astype(np.int8)

    aucs, aps, bas, mccs = [], [], [], []
    for _ in range(n_boot):
        chosen = rng.integers(0, n_g, size=n_g)
        sel = np.concatenate([idx_lists[c] for c in chosen])
        yb = y[sel]
        if yb.min() == yb.max():
            continue
        pb = p[sel]
        yhb = yh[sel]
        aucs.append(float(roc_auc_score(yb, pb)))
        aps.append(float(average_precision_score(yb, pb)))
        bas.append(float(balanced_accuracy_score(yb, yhb)))
        mccs.append(float(matthews_corrcoef(yb, yhb)))

    return {
        "n_groups": int(n_g),
        "auc_lo": round(float(np.percentile(aucs, 2.5)), 4),
        "auc_hi": round(float(np.percentile(aucs, 97.5)), 4),
        "ap_lo": round(float(np.percentile(aps, 2.5)), 4),
        "ap_hi": round(float(np.percentile(aps, 97.5)), 4),
        "ba_lo": round(float(np.percentile(bas, 2.5)), 4),
        "ba_hi": round(float(np.percentile(bas, 97.5)), 4),
        "mcc_lo": round(float(np.percentile(mccs, 2.5)), 4),
        "mcc_hi": round(float(np.percentile(mccs, 97.5)), 4),
    }


def fit_lr_pipeline(X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray, seed: int = SEED):
    t0 = time.time()
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    best_score, best_cfg, best_oof = None, (0.1, None), None
    for C in [0.01, 0.1, 1.0, 10.0, 100.0]:
        for cw in [None, "balanced"]:
            oof = np.zeros(len(y_tr), dtype=np.float64)
            aucs, aps, bas = [], [], []
            for tr_i, va_i in sgkf.split(X_tr, y_tr, g_tr):
                pipe = Pipeline([
                    ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                    ("sc", StandardScaler()),
                    ("clf", LogisticRegression(C=C, class_weight=cw, solver="liblinear", max_iter=3000, random_state=seed)),
                ])
                pipe.fit(X_tr[tr_i], y_tr[tr_i])
                pv = pipe.predict_proba(X_tr[va_i])[:, 1]
                oof[va_i] = pv
                aucs.append(roc_auc_score(y_tr[va_i], pv))
                aps.append(average_precision_score(y_tr[va_i], pv))
                bas.append(balanced_accuracy_score(y_tr[va_i], (pv >= 0.5).astype(int)))
            key = (round(float(np.mean(aucs)), 6), round(float(np.mean(aps)), 6), round(float(np.mean(bas)), 6))
            if best_score is None or key > best_score:
                best_score, best_cfg, best_oof = key, (C, cw), oof.copy()
    thr = select_threshold_oof(y_tr, best_oof)
    final_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median", add_indicator=True)),
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(C=best_cfg[0], class_weight=best_cfg[1], solver="liblinear", max_iter=3000, random_state=seed)),
    ])
    final_pipe.fit(X_tr, y_tr)
    return final_pipe, thr, best_cfg, time.time() - t0


def fit_lgbm_pipeline(X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray, seed: int = SEED):
    t0 = time.time()
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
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
            clf = lgb.LGBMClassifier(**cfg, random_state=seed, n_jobs=-1, verbose=-1)
            clf.fit(X_tr[tr_i], y_tr[tr_i])
            pv = clf.predict_proba(X_tr[va_i])[:, 1]
            oof[va_i] = pv
            aucs.append(roc_auc_score(y_tr[va_i], pv))
        sc = float(np.mean(aucs))
        if best_score is None or sc > best_score:
            best_score, best_cfg, best_oof = sc, cfg, oof.copy()
    thr = select_threshold_oof(y_tr, best_oof)
    final_clf = lgb.LGBMClassifier(**best_cfg, random_state=seed, n_jobs=-1, verbose=-1)
    final_clf.fit(X_tr, y_tr)
    return final_clf, thr, best_cfg, time.time() - t0


class MaskAwareSTCNN(nn.Module):
    """Physics-informed center-aware 2D spatial + 1D temporal CNN on native 41x41 thermal tensors."""
    def __init__(self, in_ch: int = 9, d_model: int = 64):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(in_ch, 24, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(24),
            nn.GELU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.Conv2d(48, d_model, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(d_model),
            nn.GELU(),
        )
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
        B, T, C, H, W = x.shape
        xf = x.reshape(B * T, C, H, W)
        feat = self.spatial(xf)  # [B*T, D, 11, 11]
        core_feat = feat[:, :, 3:8, 3:8]
        f_core_max = core_feat.amax(dim=(2, 3))
        f_core_avg = core_feat.mean(dim=(2, 3))
        f_ctx_avg = feat.mean(dim=(2, 3))
        f = self.proj(torch.cat([f_core_max, f_core_avg, f_ctx_avg], dim=1)).reshape(B, T, -1)
        f = f * slot_mask.unsqueeze(-1)
        tc_in = torch.cat([f, slot_mask.unsqueeze(-1)], dim=-1).transpose(1, 2)
        h = self.tcn(tc_in).transpose(1, 2)
        # Compute attention softmax in fp32 to avoid fp16 overflow
        scores = self.attn(h).squeeze(-1).float().masked_fill(slot_mask < 0.5, -1e9)
        w = torch.softmax(scores, dim=1).to(h.dtype).unsqueeze(-1)
        h_attn = (h * w).sum(dim=1)
        h_last = h[:, -1, :]
        return self.head(torch.cat([h_attn, h_last], dim=1)).squeeze(-1)


class MaskAwareSTTransformer(nn.Module):
    """Lightweight 2D spatial Conv Stem + 2-layer slot-masked Temporal Transformer (~121k params)."""
    def __init__(
        self,
        in_ch: int = 9,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.2,
        max_len: int = 19,
    ):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(in_ch, 24, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(24),
            nn.GELU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.Conv2d(48, d_model, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(d_model),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.mask_embed = nn.Linear(1, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm_out = nn.LayerNorm(d_model)
        self.attn = nn.Linear(d_model, 1)
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(d_model * 2, 1),
        )

    def forward(self, x: torch.Tensor, slot_mask: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x.shape
        xf = x.reshape(B * T, C, H, W)
        feat = self.spatial(xf)  # [B*T, D, 11, 11]
        core_feat = feat[:, :, 3:8, 3:8]
        f_core_max = core_feat.amax(dim=(2, 3))
        f_core_avg = core_feat.mean(dim=(2, 3))
        f_ctx_avg = feat.mean(dim=(2, 3))
        f = self.proj(torch.cat([f_core_max, f_core_avg, f_ctx_avg], dim=1)).reshape(B, T, -1)
        f = f * slot_mask.unsqueeze(-1)
        tokens = f + self.pos_embed[:, :T, :] + self.mask_embed(slot_mask.unsqueeze(-1))

        # Key padding mask: True = ignore slot; ensure at least one slot unmasked per row
        pad_mask = slot_mask < 0.5
        all_pad = pad_mask.all(dim=1)
        if all_pad.any():
            pad_mask = pad_mask.clone()
            pad_mask[all_pad, -1] = False

        h = self.norm_out(self.encoder(tokens, src_key_padding_mask=pad_mask))
        scores = self.attn(h).squeeze(-1).float().masked_fill(pad_mask, -1e9)
        w = torch.softmax(scores, dim=1).to(h.dtype).unsqueeze(-1)
        h_attn = (h * w).sum(dim=1)
        h_last = h[:, -1, :]
        return self.head(torch.cat([h_attn, h_last], dim=1)).squeeze(-1)


def compute_channel_stats_chunked(X_all: np.ndarray, indices: np.ndarray, n_slots: int = 19, chunk_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    cnt = np.zeros(6, dtype=np.float64)
    s1 = np.zeros(6, dtype=np.float64)
    s2 = np.zeros(6, dtype=np.float64)
    for start in range(0, len(indices), chunk_size):
        sub = np.asarray(X_all[indices[start:start + chunk_size], :n_slots], dtype=np.float32)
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
    valid = (xb[:, :, 6:7, :, :] > 0.5) & torch.isfinite(xb[:, :, :6, :, :])
    normed = torch.where(valid, (xb[:, :, :6, :, :] - mu_t) / sd_t, torch.zeros_like(xb[:, :, :6, :, :]))
    return torch.cat([normed, xb[:, :, 6:, :, :]], dim=2)


def build_neural_model(arch: str) -> nn.Module:
    if arch == "stcnn":
        return MaskAwareSTCNN(in_ch=9, d_model=64)
    if arch == "sttransformer":
        return MaskAwareSTTransformer(in_ch=9, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.2)
    raise ValueError(f"Unknown arch: {arch}")


def fit_and_predict_neural(
    arch: str,
    X_all: np.ndarray,
    M_all: np.ndarray,
    y_all: np.ndarray,
    g_all: np.ndarray,
    i_tr: np.ndarray,
    i_te: np.ndarray,
    n_slots: int = 19,
    epochs: int = 35,
    batch_size: int = 64,
    seed: int = SEED,
    return_bundle: bool = False,
):
    """Train MaskAwareSTCNN or MaskAwareSTTransformer with PyTorch AMP (fp16) and zero TEST leakage."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if use_amp:
        torch.cuda.reset_peak_memory_stats(device)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    fit_rel, hold_rel = next(sgkf.split(np.zeros(len(i_tr)), y_all[i_tr], g_all[i_tr]))
    fit_idx = i_tr[fit_rel]
    hold_idx = i_tr[hold_rel]

    # Preload fit & hold slices into contiguous RAM once (eliminates 35x random disk memmap I/O!)
    X_fit = np.asarray(X_all[fit_idx, :n_slots], dtype=np.float16)
    M_fit = M_all[fit_idx, :n_slots].astype(np.float32)
    y_fit = y_all[fit_idx].astype(np.float32)
    X_hold = np.asarray(X_all[hold_idx, :n_slots], dtype=np.float16)
    M_hold = M_all[hold_idx, :n_slots].astype(np.float32)
    y_hold = y_all[hold_idx]

    # Compute channel stats directly on in-RAM X_fit (super fast!)
    cnt = np.zeros(6, dtype=np.float64)
    s1 = np.zeros(6, dtype=np.float64)
    s2 = np.zeros(6, dtype=np.float64)
    for start in range(0, len(X_fit), 512):
        sub = X_fit[start:start + 512].astype(np.float32)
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
    mu_t = torch.from_numpy(mu).to(device).view(1, 1, 6, 1, 1)
    sd_t = torch.from_numpy(sd).to(device).view(1, 1, 6, 1, 1)

    pos_w = float((y_all[fit_idx] == 0).sum() / max((y_all[fit_idx] == 1).sum(), 1))
    model = build_neural_model(arch).to(device)
    lr = 1.5e-3 if arch == "stcnn" else 1.0e-3
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=device))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_auc = -1.0
    best_state = None
    best_hold_p = None
    n_fit = len(X_fit)
    n_hold = len(X_hold)

    for _ in range(epochs):
        model.train()
        perm = rng.permutation(n_fit)
        for i in range(0, n_fit, batch_size):
            bidx = perm[i:i + batch_size]
            xb_raw = torch.from_numpy(X_fit[bidx]).to(device, non_blocking=True).float()
            xb = norm_batch_gpu(xb_raw, mu_t, sd_t)
            mb = torch.from_numpy(M_fit[bidx]).to(device, non_blocking=True)
            yb = torch.from_numpy(y_fit[bidx]).to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(xb, mb)
                loss = loss_fn(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
        sched.step()

        model.eval()
        hold_ps = []
        with torch.no_grad():
            for i in range(0, n_hold, 128):
                xb_raw = torch.from_numpy(X_hold[i:i + 128]).to(device, non_blocking=True).float()
                xb = norm_batch_gpu(xb_raw, mu_t, sd_t)
                mb = torch.from_numpy(M_hold[i:i + 128]).to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits = model(xb, mb)
                hold_ps.append(torch.sigmoid(logits.float()).cpu().numpy())
        hp = np.concatenate(hold_ps)
        auc = float(roc_auc_score(y_hold, hp))
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_hold_p = hp.copy()

    del X_fit, X_hold
    thr = select_threshold_oof(y_hold, best_hold_p)
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    te_ps = []
    with torch.no_grad():
        for i in range(0, len(i_te), 128):
            bidx = i_te[i:i + 128]
            xb_raw = torch.from_numpy(np.asarray(X_all[bidx, :n_slots], dtype=np.float16)).to(device, non_blocking=True).float()
            xb = norm_batch_gpu(xb_raw, mu_t, sd_t)
            mb = torch.from_numpy(M_all[bidx, :n_slots].astype(np.float32)).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(xb, mb)
            te_ps.append(torch.sigmoid(logits.float()).cpu().numpy())

    elapsed = time.time() - t0
    peak_gb = round(torch.cuda.max_memory_allocated(device) / 1e9, 3) if use_amp else 0.0
    preds = np.concatenate(te_ps)
    if return_bundle:
        bundle = {
            "arch": arch,
            "state_dict": best_state,
            "mu": mu,
            "sd": sd,
            "thr": float(thr),
            "n_params": count_parameters(model),
            "train_sec": round(elapsed, 2),
            "peak_vram_gb": peak_gb,
        }
        return preds, thr, elapsed, peak_gb, bundle
    return preds, thr, elapsed, peak_gb


def predict_neural_bundle(bundle: dict, X_eval: np.ndarray, M_eval: np.ndarray, batch_size: int = 128) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    model = build_neural_model(bundle["arch"]).to(device)
    model.load_state_dict({k: v.to(device) for k, v in bundle["state_dict"].items()})
    model.eval()
    mu_t = torch.from_numpy(bundle["mu"]).to(device).view(1, 1, 6, 1, 1)
    sd_t = torch.from_numpy(bundle["sd"]).to(device).view(1, 1, 6, 1, 1)
    out = []
    with torch.no_grad():
        for i in range(0, len(X_eval), batch_size):
            xb = norm_batch_gpu(
                torch.from_numpy(np.asarray(X_eval[i:i + batch_size], dtype=np.float32)).to(device),
                mu_t, sd_t,
            )
            mb = torch.from_numpy(M_eval[i:i + batch_size].astype(np.float32)).to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(xb, mb)
            out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out)
