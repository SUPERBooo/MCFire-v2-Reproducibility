import os
"""
MCFire v3 Unified — Master Publication Figure Generator (Nature / Scientific Data Style)
Generates / upgrades all publication figures (300 DPI PNG + vector PDF & SVG):
  - Figure 1: Quantitative PRISMA-style Construction & Attrition Flowchart
  - Figure 2: Kept from verified MCFire_VIIRS_Event_Construction.{png,pdf,svg}
  - Figure 3: Crystal-clear Sentinel-2 Optical Evidence for V23_019644 (already rendered)
  - Figure 4: Himawari Thermal Patches & Trajectories for V23_019644 vs N23_L_000745 + 5-yr Pooled Curves
  - Figure 5: NSW Annual Spatial Distribution (2021-2025 + Australia Inset + 200 km Scale Bar)
  - Figure 6: Annual Sample Retention & 2025 Monthly Observation Availability
  - Figure 7: Multi-Paradigm Benchmarks (LR, LightGBM, 4D STCNN), Ablation, LOYO/H08-H09 & Subgroups
  - Figure 8: Dataset Composition, Diurnal Balance, H08->H09 Radiometry & JMA Housekeeping Completeness
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(os.environ.get("MCFIRE_DATA_ROOT", ".")).resolve()
V3_ROOT = BASE / "MCFire_Dataset_v3_Unified"
OUT_FIG = V3_ROOT / "figures"
OUT_FIG.mkdir(parents=True, exist_ok=True)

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
    2023: V2_RELS[2023],
    2024: V3_ROOT / "release/MCFire_Dataset_v3_2024_RELEASE",
    2025: V3_ROOT / "release/MCFire_Dataset_v3_2025_RELEASE",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_FIRE = "#c94c24"
C_LOCAL = "#1b786d"
C_GLOBAL = "#4c72b0"
C_DARK = "#1f2933"
C_MUTED = "#6b7280"


def save_all(fig, stem: str):
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT_FIG / f"{stem}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {stem}.{{png,pdf,svg}}", flush=True)


def make_figure1_prisma(counts: dict):
    """Quantitative PRISMA-style flowchart with exact 5-year counts and orthogonal routing."""
    fig, ax = plt.subplots(figsize=(9.2, 10.6), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12.2)
    ax.axis("off")

    def box(cx, cy, w, h, title, body, fc="#eef3f6", ec="#334e68", lw=1.2):
        rect = mpatches.FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
        )
        ax.add_patch(rect)
        n_lines = body.count("\n") + 1
        ty = cy + h * (0.28 if n_lines >= 3 else 0.21)
        by = cy - h * (0.14 if n_lines >= 3 else 0.17)
        ax.text(cx, ty, title, ha="center", va="center", fontsize=9.3, fontweight="bold", color="#102a43", zorder=4)
        ax.text(cx, by, body, ha="center", va="center", fontsize=8.1, color="#334e68", zorder=4, linespacing=1.22)

    def arrow(x0, y0, x1, y1, color="#486581"):
        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32", color=color, lw=1.25),
            zorder=2
        )

    # Row 1: VIIRS
    box(5.0, 11.4, 4.4, 0.95, "VIIRS Active-Fire Detections (2021–2025)", "488,964 QC-passed S-NPP & NOAA-20 pixels (NSW)")
    arrow(5.0, 10.86, 5.0, 10.22)
    ax.text(5.22, 10.55, "Space–time DBSCAN (1.5 km / 24 h)", ha="left", va="center", fontsize=7.8, color=C_MUTED)

    # Row 2: Candidate events + Risk audit
    box(5.0, 9.65, 4.4, 1.0, "Candidate Events & Scientific-Risk Audit", "90,092 candidates → 83,360 eligible (P1–P3)\nStratified optical queue: 3,000 events (600 / yr)")
    # Side HOLD box
    box(8.65, 9.65, 2.3, 0.95, "Held (Not NON_FIRE)", "6,732 HIGH risk\n(recurrent / chaining)", fc="#f4f5f7", ec="#829ab1")
    arrow(7.26, 9.65, 7.44, 9.65)
    arrow(5.0, 9.09, 5.0, 8.42)

    # Row 3: Optical assessment
    box(1.5, 7.8, 2.55, 1.05, "Optical & Land-Cover", "Sentinel-2 SR + CS+\nWorldCover v200\n(retrospective only)", fc="#f0f7f4", ec="#2b6cb0")
    box(5.0, 7.8, 3.6, 1.05, "Sentinel-2 Optical Confirmation", "dNBR-anchored 2-of-3 change\n≥2 post dates; ≥3 connected px")
    box(8.5, 7.8, 2.55, 1.05, "Excluded (Unresolved)", "1,023 candidates\n(159 supportive;\n864 weak/insufficient)", fc="#f4f5f7", ec="#829ab1")
    arrow(2.84, 7.8, 3.14, 7.8)
    arrow(6.86, 7.8, 7.16, 7.8)
    arrow(5.0, 7.21, 5.0, 6.55)

    # Row 4: Accepted FIRE + Screened Controls
    n_fire = counts["s05_fire"]
    n_loc = counts["s05_local"]
    n_reg = counts["s05_global"]
    n_s05 = counts["s05_total"]
    box(3.25, 5.95, 3.3, 1.05, "Strict FIRE Events", f"{n_fire:,} evidence-supported events\n(anchor timestamps & land cover)", fc="#fdf2ee", ec=C_FIRE)
    box(7.35, 5.95, 3.6, 1.05, "Screened NON_FIRE Controls", f"{n_loc:,} local (12–35 km) + {n_reg:,} regional\nVIIRS exclusion (±24 h/10 km; ±168 h/5 km)", fc="#eef6f6", ec=C_LOCAL)
    arrow(4.96, 5.95, 5.49, 5.95)
    # Orthogonal join into Row 5
    ax.plot([3.25, 3.25], [5.36, 4.95], color="#486581", lw=1.25)
    ax.plot([7.35, 7.35], [5.36, 4.95], color="#486581", lw=1.25)
    ax.plot([3.25, 7.35], [4.95, 4.95], color="#486581", lw=1.25)
    arrow(5.0, 4.95, 5.0, 4.58)

    # Row 5: Frozen Binary Inventory
    box(5.0, 4.02, 4.6, 0.98, "Consolidated Binary Label Inventory (S05)", f"{n_s05:,} labelled records ({n_fire:,} FIRE; {n_loc+n_reg:,} NON_FIRE)\nAnchor-group lineage frozen prior to Himawari assembly")
    arrow(5.0, 3.47, 5.0, 2.86)

    # Row 6: Himawari Thermal Assembly
    n_ready = counts["ready_total"]
    n_excl = n_s05 - n_ready
    n_rf = counts["ready_fire"]
    n_rl = counts["ready_local"]
    n_rg = counts["ready_global"]
    box(1.5, 2.25, 2.55, 1.05, "Himawari-8/9 AHI HSD", "NOAA AWS R20 (S08/S09)\nChannels B07, B14, B15\nNative geostationary grid", fc="#eef2fb", ec="#3b5998")
    box(5.0, 2.25, 3.6, 1.05, "Thermal Sequence Assembly", "19 nominal 10-min slots (−180…0 min)\nMASK_FIRST_18_OF_19_T0_NEAR2\nNo temporal interpolation")
    box(8.5, 2.25, 2.55, 1.05, "Input Exclusions", f"{n_excl:,} records excluded\n(archive gaps / spatial QC;\nlabels unchanged)", fc="#f4f5f7", ec="#829ab1")
    arrow(2.84, 2.25, 3.14, 2.25)
    arrow(6.86, 2.25, 7.16, 2.25)
    arrow(5.0, 1.66, 5.0, 1.15)

    # Row 7: Final Release
    box(5.0, 0.58, 6.8, 0.96, "MCFire Tensor-Ready Release (2021–2025)", f"{n_ready:,} NPZ tensors [19 × 3 × 81 × 81 K] ({n_rf:,} FIRE; {n_rl:,} local; {n_rg:,} regional)\nValidity masks, relational CSVs, grouped 70/15/15 splits & multi-model benchmarks", fc="#e6f0f5", ec="#102a43", lw=1.5)

    save_all(fig, "Figure1_Data_Construction_PRISMA")


def make_figure4_thermal_v23(rels: dict[int, Path]):
    """Upgraded Figure 4: V23_019644 vs N23_L_000745 thermal onset + 5-year pooled trajectories."""
    rel23 = rels[2023]
    spl23 = pd.read_csv(rel23 / "splits/D2_S10_GROUP_AWARE_SPLIT_MASTER_2023.csv")
    r_fire = spl23[spl23["sample_id"] == "V23_019644"].iloc[0]
    r_ctrl = spl23[spl23["sample_id"] == "N23_L_000745"].iloc[0]

    with np.load(rel23 / r_fire["tensor_relpath"], allow_pickle=False) as df_f:
        bt_f = np.asarray(df_f["bt_k"], np.float32)
        dist_f = np.asarray(df_f["distance_km"], np.float32)
        av_f = np.asarray(df_f["all_band_valid_mask"], bool)
        sv_f = np.asarray(df_f["slot_valid_mask"], bool)
        core_f = np.asarray(df_f["core_5km_mask"], bool)
        bg_f = np.asarray(df_f["background_10_30km_mask"], bool)
        offs = np.asarray(df_f["slot_offset_min"], np.int16)

    with np.load(rel23 / r_ctrl["tensor_relpath"], allow_pickle=False) as df_c:
        bt_c = np.asarray(df_c["bt_k"], np.float32)
        av_c = np.asarray(df_c["all_band_valid_mask"], bool)
        sv_c = np.asarray(df_c["slot_valid_mask"], bool)
        core_c = np.asarray(df_c["core_5km_mask"], bool)
        bg_c = np.asarray(df_c["background_10_30km_mask"], bool)

    def traj(bt, av, sv, core, bg):
        b07_p95 = np.full(19, np.nan)
        btd_con = np.full(19, np.nan)
        for i in range(19):
            if not sv[i]:
                continue
            cm = core[i] & av[i]
            bm = bg[i] & av[i]
            if cm.sum() >= 3 and bm.sum() >= 10:
                b07_p95[i] = np.percentile(bt[i, 0][cm], 95)
                btd_con[i] = np.percentile(bt[i, 0][cm] - bt[i, 1][cm], 95) - np.median(bt[i, 0][bm] - bt[i, 1][bm])
        return b07_p95, btd_con

    f_b07, f_con = traj(bt_f, av_f, sv_f, core_f, bg_f)
    c_b07, c_con = traj(bt_c, av_c, sv_c, core_c, bg_c)

    # Compute pooled 5-year trajectories across all ready samples (8-thread parallel)
    from concurrent.futures import ThreadPoolExecutor
    pool_vals = {"INDEPENDENT_STRICT": [], "NEG_LOCAL_MATCHED": [], "NEG_GLOBAL_STRATIFIED": []}
    jobs = []
    for yr in [2021, 2022, 2023, 2024, 2025]:
        rel = rels[yr]
        idx = pd.read_csv(rel / f"tensors/D2_S07_MASK_FIRST_SAMPLE_INDEX_{yr}.csv", low_memory=False)
        for row in idx.itertuples(index=False):
            jobs.append((rel / str(row.tensor_relpath), str(row.source_pool)))

    def _one_traj(item):
        p, pool = item
        with np.load(p, allow_pickle=False) as z:
            bt = np.asarray(z["bt_k"], np.float32)
            av = np.asarray(z["all_band_valid_mask"], bool)
            sv = np.asarray(z["slot_valid_mask"], bool)
            core = np.asarray(z["core_5km_mask"], bool)
            bg = np.asarray(z["background_10_30km_mask"], bool)
        arr = np.full(19, np.nan, dtype=np.float32)
        for i in range(19):
            if not sv[i]:
                continue
            cm = core[i] & av[i]
            bm = bg[i] & av[i]
            if cm.sum() >= 3 and bm.sum() >= 10:
                arr[i] = np.percentile(bt[i, 0][cm] - bt[i, 1][cm], 95) - np.median(bt[i, 0][bm] - bt[i, 1][bm])
        return pool, arr

    with ThreadPoolExecutor(max_workers=8) as ex:
        for pool, arr in ex.map(_one_traj, jobs):
            pool_vals[pool].append(arr)

    # Crop 41x41 around center (rows/cols 20..61 -> offsets -20..+20 px) for sharp visibility of 5/10/30 km rings!
    sl = slice(20, 61)
    show_idx = [6, 13, 16, 18]  # -120, -50 (onset), -20 (peak), 0 min (03:10 UTC)
    show_lbl = ["−120 min\n01:10 UTC", "−50 min (onset)\n02:20 UTC", "−20 min\n02:50 UTC", "0 min\n03:10 UTC"]

    fig = plt.figure(figsize=(11.6, 12.6), dpi=300)
    gs = fig.add_gridspec(4, 5, height_ratios=[1.05, 1.05, 1.08, 1.15], width_ratios=[1, 1, 1, 1, 0.08], hspace=0.58, wspace=0.34)

    # Row a: B07
    v07_min, v07_max = 300.0, 345.0
    for k, (si, lbl) in enumerate(zip(show_idx, show_lbl)):
        ax = fig.add_subplot(gs[0, k])
        img = np.where(av_f[si, sl, sl], bt_f[si, 0, sl, sl], np.nan)
        im07 = ax.imshow(img, extent=[-20, 20, 20, -20], cmap="inferno", vmin=v07_min, vmax=v07_max)
        dgrid = dist_f[si, sl, sl]
        ax.contour(np.linspace(-20, 20, 41), np.linspace(-20, 20, 41), dgrid, levels=[5.0], colors="white", linewidths=1.1)
        ax.contour(np.linspace(-20, 20, 41), np.linspace(-20, 20, 41), dgrid, levels=[10.0, 30.0], colors="white", linewidths=0.75, linestyles="--", alpha=0.85)
        ax.set_title(lbl, fontsize=9.0, fontweight="bold")
        ax.set_xticks([-20, 0, 20]); ax.set_yticks([-20, 0, 20])
        if k > 0: ax.set_yticklabels([])
        else: ax.set_ylabel("Row offset (px)")
        if k == 0:
            ax.text(-0.22, 1.32, "a   B07 brightness temperature (V23_019644)", transform=ax.transAxes, fontsize=10.5, fontweight="bold", ha="left")
    cb1 = fig.colorbar(im07, cax=fig.add_subplot(gs[0, 4]))
    cb1.set_label("B07 (K)")

    # Row b: B07 - B14
    vb_min, vb_max = 0.0, 32.0
    for k, (si, lbl) in enumerate(zip(show_idx, show_lbl)):
        ax = fig.add_subplot(gs[1, k])
        img = np.where(av_f[si, sl, sl], bt_f[si, 0, sl, sl] - bt_f[si, 1, sl, sl], np.nan)
        imb = ax.imshow(img, extent=[-20, 20, 20, -20], cmap="viridis", vmin=vb_min, vmax=vb_max)
        dgrid = dist_f[si, sl, sl]
        ax.contour(np.linspace(-20, 20, 41), np.linspace(-20, 20, 41), dgrid, levels=[5.0], colors="white", linewidths=1.1)
        ax.contour(np.linspace(-20, 20, 41), np.linspace(-20, 20, 41), dgrid, levels=[10.0, 30.0], colors="white", linewidths=0.75, linestyles="--", alpha=0.85)
        ax.set_xticks([-20, 0, 20]); ax.set_yticks([-20, 0, 20])
        ax.set_xlabel("Col offset (px)")
        if k > 0: ax.set_yticklabels([])
        else: ax.set_ylabel("Row offset (px)")
        if k == 0:
            ax.text(-0.22, 1.14, "b   B07 − B14 brightness-temperature difference", transform=ax.transAxes, fontsize=10.5, fontweight="bold", ha="left")
    cb2 = fig.colorbar(imb, cax=fig.add_subplot(gs[1, 4]))
    cb2.set_label("B07 − B14 (K)")

    # Row c: Event vs local matched control
    ax_c1 = fig.add_subplot(gs[2, 0:2])
    ax_c2 = fig.add_subplot(gs[2, 2:4])
    for ax, yf, yc, ylab, sub_t in [
        (ax_c1, f_b07, c_b07, "Core P95 B07 (K)", "Core B07 95th percentile"),
        (ax_c2, f_con, c_con, "Core−bg B07−B14 (K)", "Core-to-background B07−B14 contrast"),
    ]:
        ax.plot(offs, yf, "-o", color=C_FIRE, lw=2.0, ms=4.0, label="FIRE: V23_019644")
        ax.plot(offs, yc, "--s", color=C_LOCAL, lw=1.7, ms=3.5, label="Local control: N23_L_000745")
        ax.axvspan(-34, -26, color="#e5e7eb", alpha=0.8, label="02:40 UTC JMA housekeeping gap")
        ax.set_xlim(-185, 5)
        ax.set_xticks([-180, -150, -120, -90, -60, -30, 0])
        ax.set_xlabel("Offset from terminal nominal scan (min)")
        ax.set_ylabel(ylab)
        ax.set_title(sub_t, fontsize=9.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
    ax_c1.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.9)
    ax_c1.text(-0.14, 1.14, "c   Paired event and local control trajectories (V23_019644 vs N23_L_000745)", transform=ax_c1.transAxes, fontsize=10.5, fontweight="bold", ha="left")

    # Row d: Pooled 5-year medians and IQRs
    ax_d = fig.add_subplot(gs[3, 0:4])
    for pool, col, ls, lbl in [
        ("INDEPENDENT_STRICT", C_FIRE, "-", "FIRE"),
        ("NEG_LOCAL_MATCHED", C_LOCAL, "--", "Local matched controls"),
        ("NEG_GLOBAL_STRATIFIED", C_GLOBAL, "-.", "Regional stratified controls"),
    ]:
        arr = np.vstack(pool_vals[pool])
        med = np.nanmedian(arr, axis=0)
        p25 = np.nanpercentile(arr, 25, axis=0)
        p75 = np.nanpercentile(arr, 75, axis=0)
        ax_d.plot(offs, med, linestyle=ls, color=col, lw=2.2, label=f"{lbl} (n = {len(arr):,})")
        ax_d.fill_between(offs, p25, p75, color=col, alpha=0.14)
    ax_d.set_xlim(-185, 5)
    ax_d.set_xticks([-180, -150, -120, -90, -60, -30, 0])
    ax_d.set_xlabel("Offset from terminal nominal scan (min)")
    ax_d.set_ylabel("B07 − B14 contrast (K)")
    ax_d.grid(axis="y", alpha=0.3)
    ax_d.legend(loc="upper left", fontsize=8.5, frameon=True, framealpha=0.92)
    ax_d.text(-0.07, 1.10, "d   All five annual cohorts (2021–2025): pooled median and interquartile range", transform=ax_d.transAxes, fontsize=10.5, fontweight="bold", ha="left")

    save_all(fig, "Figure4_Thermal_Showcase_V23_019644")


def make_figure7_benchmarks(bench_dir: Path):
    """Rich 3-panel benchmark figure: Annual multi-model + Feature Ablation + LOYO/Cross-Sensor & Subgroups."""
    ann = pd.read_csv(bench_dir / "annual_benchmarks.csv")
    abl = pd.read_csv(bench_dir / "ablation_benchmarks.csv")
    trf = pd.read_csv(bench_dir / "transfer_loyo_sensor.csv")
    sub = pd.read_csv(bench_dir / "subgroup_benchmarks.csv")

    fig = plt.figure(figsize=(13.5, 4.6), dpi=300)
    gs = fig.add_gridspec(1, 3, wspace=0.28)

    # Panel a: Annual ROC-AUC across 3 model families
    ax1 = fig.add_subplot(gs[0, 0])
    years = [2021, 2022, 2023, 2024, 2025]
    x = np.arange(len(years))
    styles = [
        ("LR_FUSION74", C_GLOBAL, "o", -0.22, "LR (FUSION74)"),
        ("LightGBM_FUSION74", C_LOCAL, "s", 0.0, "LightGBM (FUSION74)"),
        ("MaskAwareSTCNN_4D", C_FIRE, "^", 0.22, "4D ST-CNN (Tensors)"),
    ]
    for mname, col, mk, dx, lbl in styles:
        g = ann[ann["model"] == mname].set_index("year").loc[years]
        yval = g["roc_auc"].to_numpy()
        yerr = np.vstack([yval - g["auc_lo"].to_numpy(), g["auc_hi"].to_numpy() - yval])
        ax1.errorbar(x + dx, yval, yerr=yerr, fmt=mk, color=col, capsize=3, lw=1.3, ms=5.5, label=lbl)
    ax1.set_xticks(x); ax1.set_xticklabels(years)
    ax1.set_ylim(0.65, 0.96)
    ax1.set_ylabel("Test ROC-AUC (with 95% group-bootstrap CI)")
    ax1.set_title("Within-year test performance", fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True)
    ax1.text(-0.15, 1.06, "a", transform=ax1.transAxes, fontsize=12, fontweight="bold")

    # Panel b: 5-year mean feature ablation (ROC-AUC & Balanced Accuracy)
    ax2 = fig.add_subplot(gs[0, 1])
    reps = ["T0_SPATIAL16", "COMPACT26", "SPATIAL48", "FUSION74"]
    rlbl = ["T0\n(16, t=0)", "COMPACT\n(26, 19-slot)", "SPATIAL\n(48, 3-slot)", "FUSION\n(74, all)"]
    g_abl = abl.groupby("representation")[["roc_auc", "balanced_accuracy", "ap"]].mean().loc[reps]
    xb = np.arange(len(reps))
    w = 0.26
    ax2.bar(xb - w, g_abl["roc_auc"], width=w, color=C_GLOBAL, label="Mean ROC-AUC")
    ax2.bar(xb, g_abl["balanced_accuracy"], width=w, color=C_LOCAL, label="Mean Bal. Acc.")
    ax2.bar(xb + w, g_abl["ap"], width=w, color=C_FIRE, label="Mean AP")
    for i, r in enumerate(reps):
        ax2.text(i - w, g_abl.loc[r, "roc_auc"] + 0.008, f"{g_abl.loc[r, 'roc_auc']:.3f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    ax2.set_xticks(xb); ax2.set_xticklabels(rlbl, fontsize=7.6)
    ax2.set_ylim(0.55, 0.94)
    ax2.set_ylabel("5-year equal-weighted mean score")
    ax2.set_title("Feature-subset ablation (LR)", fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True)
    ax2.text(-0.15, 1.06, "b", transform=ax2.transAxes, fontsize=12, fontweight="bold")

    # Panel c: Cross-year (LOYO) & Cross-sensor (H08<->H09) Transfer
    ax3 = fig.add_subplot(gs[0, 2])
    loyo_m = trf[trf["scenario"].str.startswith("LOYO_")].groupby("model")["roc_auc"].mean()
    h89 = trf[trf["scenario"] == "H08_to_H09"].set_index("model")["roc_auc"]
    h98 = trf[trf["scenario"] == "H09_to_H08"].set_index("model")["roc_auc"]
    cats = ["LOYO\n(5-yr mean)", "H08 → H09\n(21–22 → 23–25)", "H09 → H08\n(23–25 → 21–22)"]
    xc = np.arange(len(cats))
    for k, (mname, col, _, _, lbl) in enumerate(styles):
        vals = [loyo_m[mname], h89[mname], h98[mname]]
        offs_x = (k - 1) * 0.25
        bars = ax3.bar(xc + offs_x, vals, width=0.24, color=col, label=lbl)
        for b, v in zip(bars, vals):
            ax3.text(b.get_x() + b.get_width()/2, v + 0.007, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    ax3.set_xticks(xc); ax3.set_xticklabels(cats, fontsize=7.8)
    ax3.set_ylim(0.65, 1.00)
    ax3.set_ylabel("Out-of-year / cross-sensor ROC-AUC")
    ax3.set_title("Cross-year & cross-sensor transfer", fontweight="bold")
    ax3.grid(axis="y", alpha=0.3)
    ax3.legend(loc="upper right", fontsize=7.4, frameon=True)
    ax3.text(-0.15, 1.06, "c", transform=ax3.transAxes, fontsize=12, fontweight="bold")

    save_all(fig, "Figure7_MultiParadigm_Benchmarks")


def make_figure8_diagnostics(rels: dict[int, Path], bench_dir: Path):
    """4-panel Dataset Quality Diagnostics: Diurnal, Landcover Balance, H08-H09 Radiometry, 19/19 vs 18/19 Completeness."""
    dfs = []
    for yr in [2021, 2022, 2023, 2024, 2025]:
        rel = rels[yr]
        lbl = pd.read_csv(rel / f"labels/D2_S05_FINAL_BINARY_MASTER_{yr}.csv", low_memory=False)
        idx = pd.read_csv(rel / f"tensors/D2_S07_MASK_FIRST_SAMPLE_INDEX_{yr}.csv", low_memory=False)
        m = idx.merge(lbl, on="sample_id", suffixes=("", "_l"))
        m["year"] = yr
        dt = pd.to_datetime(m["reference_time_utc"], utc=True)
        m["lst"] = ((dt.dt.hour + dt.dt.minute / 60.0) + m["sample_lon"] / 15.0) % 24.0
        dfs.append(m)
    full = pd.concat(dfs, ignore_index=True)
    qdf = pd.read_csv(bench_dir / "quality_radiometry_overlap.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2), dpi=300)
    plt.subplots_adjust(hspace=0.36, wspace=0.24)

    # Panel a: Local Solar Hour distribution by pool (proving VIIRS overpass alignment!)
    ax = axes[0, 0]
    bins = np.arange(0, 25, 1)
    for pool, col, lbl in [
        ("INDEPENDENT_STRICT", C_FIRE, "FIRE"),
        ("NEG_LOCAL_MATCHED", C_LOCAL, "Local matched"),
        ("NEG_GLOBAL_STRATIFIED", C_GLOBAL, "Regional stratified"),
    ]:
        vals = full.loc[full["source_pool"] == pool, "lst"].to_numpy()
        hist, _ = np.histogram(vals, bins=bins, density=True)
        ax.plot(bins[:-1] + 0.5, hist * 100, "-o", lw=1.8, ms=3.5, color=col, label=f"{lbl} (n={len(vals):,})")
    ax.axvspan(0, 4, color="#e5e7eb", alpha=0.5, label="VIIRS night/day overpass bands")
    ax.axvspan(12, 16, color="#e5e7eb", alpha=0.5)
    ax.set_xlim(0, 24); ax.set_xticks([0, 4, 8, 12, 16, 20, 24])
    ax.set_xlabel("Local solar hour (UTC + lon/15)")
    ax.set_ylabel("Share of cohort (% per hour)")
    ax.set_title("Diurnal & VIIRS overpass alignment", fontweight="bold")
    ax.legend(fontsize=7.6, frameon=True)
    ax.grid(alpha=0.25)
    ax.text(-0.12, 1.06, "a", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # Panel b: Landcover balance across the 3 pools
    ax = axes[0, 1]
    lcs = ["OPEN_WILDLAND", "WOODY_WILDLAND", "CROPLAND"]
    pools = ["INDEPENDENT_STRICT", "NEG_LOCAL_MATCHED", "NEG_GLOBAL_STRATIFIED"]
    plbls = ["FIRE", "Local matched", "Regional stratified"]
    xb = np.arange(len(lcs))
    w = 0.25
    max_p = 0.0
    for k, (pool, col, lbl) in enumerate(zip(pools, [C_FIRE, C_LOCAL, C_GLOBAL], plbls)):
        sub = full[full["source_pool"] == pool]
        pcts = [(sub["landcover_group"] == lc).mean() * 100 for lc in lcs]
        max_p = max(max_p, max(pcts))
        bars = ax.bar(xb + (k - 1) * w, pcts, width=w, color=col, label=lbl)
        for b, v in zip(bars, pcts):
            ax.text(b.get_x() + b.get_width()/2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.3)
    ax.set_xticks(xb); ax.set_xticklabels(["Open\nWildland", "Woody\nWildland", "Cropland"])
    ax.set_ylim(0, max(52, max_p * 1.18))
    ax.set_ylabel("Share within pool (%)")
    ax.set_title("Land-cover balance across pools (2021–2025)", fontweight="bold")
    ax.legend(fontsize=8.0, frameon=True)
    ax.grid(axis="y", alpha=0.25)
    ax.text(-0.12, 1.06, "b", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # Panel c: H08 -> H09 Radiometric continuity across years
    ax = axes[1, 0]
    yrs = qdf["year"].to_numpy()
    ax.plot(yrs, qdf["b07_med_k"], "-o", color=C_FIRE, lw=2.0, ms=6, label="B07 (3.9 µm)")
    ax.plot(yrs, qdf["b14_med_k"], "-s", color=C_LOCAL, lw=2.0, ms=6, label="B14 (11.2 µm)")
    ax.plot(yrs, qdf["b15_med_k"], "-^", color=C_GLOBAL, lw=2.0, ms=6, label="B15 (12.4 µm)")
    ax.axvline(2022.95, color="#111111", linestyle="--", lw=1.3)
    ax.text(2022.90, 304.2, "H08 ←", ha="right", va="top", fontsize=8.3, fontweight="bold")
    ax.text(2023.02, 304.2, "→ H09 (13 Dec 2022)", ha="left", va="top", fontsize=8.3, fontweight="bold")
    ax.set_xticks(yrs)
    ax.set_ylim(282, 305.5)
    ax.set_xlabel("Release year")
    ax.set_ylabel("Median brightness temperature (K)")
    ax.set_title("Multiyear H08 → H09 radiometric continuity", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)
    ax.grid(alpha=0.25)
    ax.text(-0.12, 1.06, "c", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # Panel d: 19/19 vs 18/19 slot completeness (JMA housekeeping scan signature)
    ax = axes[1, 1]
    xd = np.arange(len(yrs))
    ax.bar(xd, qdf["pct_19_of_19"], color=C_LOCAL, label="19/19 complete slots")
    ax.bar(xd, qdf["pct_18_of_19"], bottom=qdf["pct_19_of_19"], color="#93c5fd", label="18/19 (1 missing slot; >97% at 02:40/14:40 UTC)")
    for i, (p19, p18) in enumerate(zip(qdf["pct_19_of_19"], qdf["pct_18_of_19"])):
        ax.text(i, p19 / 2, f"{p19:.1f}%", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
        ax.text(i, p19 + p18 / 2, f"{p18:.1f}%", ha="center", va="center", color="#1e3a8a", fontsize=8.2, fontweight="bold")
    ax.set_xticks(xd); ax.set_xticklabels(yrs)
    ax.set_ylim(0, 114)
    ax.set_xlabel("Release year")
    ax.set_ylabel("Share of tensor-ready cohort (%)")
    ax.set_title("Temporal completeness & JMA housekeeping gaps", fontweight="bold")
    ax.legend(loc="upper center", fontsize=7.6, frameon=True, ncol=1)
    ax.grid(axis="y", alpha=0.25)
    ax.text(-0.12, 1.06, "d", transform=ax.transAxes, fontsize=12, fontweight="bold")

    save_all(fig, "Figure8_Dataset_Diagnostics")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["v2", "v3"], default="v3")
    parser.add_argument("--bench-dir", type=str, default="")
    args = parser.parse_args()
    rels = V3_RELS if args.dataset == "v3" else V2_RELS
    bench_dir = Path(args.bench_dir) if args.bench_dir else (V3_ROOT / f"benchmarks_{args.dataset}")

    # Aggregate S05 & S07 counts
    counts = {"s05_total": 0, "s05_fire": 0, "s05_local": 0, "s05_global": 0, "ready_total": 0, "ready_fire": 0, "ready_local": 0, "ready_global": 0}
    for yr in [2021, 2022, 2023, 2024, 2025]:
        s05 = pd.read_csv(rels[yr] / f"labels/D2_S05_FINAL_BINARY_MASTER_{yr}.csv", low_memory=False)
        idx = pd.read_csv(rels[yr] / f"tensors/D2_S07_MASK_FIRST_SAMPLE_INDEX_{yr}.csv", low_memory=False)
        counts["s05_total"] += len(s05)
        counts["s05_fire"] += int((s05["binary_label"] == 1).sum())
        counts["s05_local"] += int((s05["source_pool"] == "NEG_LOCAL_MATCHED").sum())
        counts["s05_global"] += int((s05["source_pool"] == "NEG_GLOBAL_STRATIFIED").sum())
        counts["ready_total"] += len(idx)
        counts["ready_fire"] += int((idx["binary_label"] == 1).sum())
        counts["ready_local"] += int((idx["source_pool"] == "NEG_LOCAL_MATCHED").sum())
        counts["ready_global"] += int((idx["source_pool"] == "NEG_GLOBAL_STRATIFIED").sum())

    make_figure1_prisma(counts)
    make_figure4_thermal_v23(rels)
    if (bench_dir / "annual_benchmarks.csv").exists():
        make_figure7_benchmarks(bench_dir)
        make_figure8_diagnostics(rels, bench_dir)
    print("Done generating publication figures!", flush=True)
