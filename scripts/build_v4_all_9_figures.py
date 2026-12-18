"""
MCFire v4 — Master 9-Figure Publication Generator (Nature / Scientific Data Style)
Outputs 600 DPI PNG + vector PDF & SVG for all 9 figures into MCFire_Dataset_v4_Unified/figures/:
  - Figure 1: Quantitative PRISMA-style Construction & Attrition Flowchart (V4 41x41 + 3 geom scalars + 873 aux + 3000 S2)
  - Figure 2: VIIRS Event Construction & Risk Holds (synced/600-DPI from verified vector source)
  - Figure 3: Sentinel-2 Optical Confirmation for V23_019644 (legend moved outside imagery, 11 VIIRS on b/c)
  - Figure 4: Himawari V4 41x41 Thermal Context & Trajectories (extend='both' on B07, hatched -30 min housekeeping gap)
  - Figure 5: NSW Annual Spatial Distribution & Stacked Pool Proportions (a-f bold lowercase, n + Fire/Loc/Reg %)
  - Figure 6: Annual Retention & 2025 Monthly Gap (panel b dual-axis with absolute excluded counts + Dec 'No archive gap')
  - Figure 7: Multi-Paradigm 4-Model Benchmarks (a: 4 models annual + CI, b: LR ablation + B1/B2 dashed lines, c: LOYO & H08<->H09 + CI)
  - Figure 8: 6-Panel Quality, Parallel H8/H9 Radiometry & Solar Geometry (a-d + e: E3 paired H9-H8 bias + f: SZA t=0)
  - Figure 9: E4a Lead-Time Truncation Curve (a) & 1-4 Year Sample-Size Learning Curve (b)
"""
from __future__ import annotations

import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from pyproj import Transformer
from shapely.geometry import shape

BASE = Path(r"E:\Fire\标签制作\MCFire_Dataset_v2")
V3_ROOT = BASE / "MCFire_Dataset_v3_Unified"
V4_ROOT = BASE / "MCFire_Dataset_v4_Unified"
HARD_V4 = V4_ROOT / "hardening_v4"
BENCH_V4 = HARD_V4 / "benchmarks"
OUT_FIG = V4_ROOT / "figures"
OUT_FIG.mkdir(parents=True, exist_ok=True)

V4_RELS = {yr: V4_ROOT / f"release/MCFire_Dataset_v4_{yr}_RELEASE" for yr in [2021, 2022, 2023, 2024, 2025]}
BOUNDARY_PATH = BASE / "MCFire_Dataset_v2_MultiYear/data/reference/boundaries/NSW_ASGS2021_STE.geojson"
FIG2_SRC = BASE / "MCFire_Dataset_v2_MultiYear/MCFire_ScientificData_Final/figure_enhancement_20261109"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

C_FIRE = "#c94c24"
C_LOCAL = "#1b786d"
C_GLOBAL = "#4c72b0"
C_PURPLE = "#7b4ea3"
C_AMBER = "#d97706"
C_DARK = "#1f2933"
C_MUTED = "#6b7280"


def save_all(fig, stem: str):
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT_FIG / f"{stem}.{ext}", dpi=600 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {stem}.{{png (600 DPI),pdf,svg}}", flush=True)


# ------------------------------------------------------------------
# FIGURE 1: Quantitative PRISMA-style Construction Flowchart (V4)
# ------------------------------------------------------------------
def make_figure1_prisma(counts: dict):
    fig, ax = plt.subplots(figsize=(9.6, 11.2), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.35, 12.25)
    ax.axis("off")

    def box(cx, cy, w, h, title, body, fc="#eef3f6", ec="#334e68", lw=1.2, title_fs=9.1, body_fs=7.9):
        rect = mpatches.FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
        )
        ax.add_patch(rect)
        n_lines = body.count("\n") + 1
        ty = cy + h * (0.30 if n_lines >= 3 else 0.22)
        by = cy - h * (0.14 if n_lines >= 3 else 0.17)
        ax.text(cx, ty, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color="#102a43", zorder=4)
        ax.text(cx, by, body, ha="center", va="center", fontsize=body_fs, color="#334e68", zorder=4, linespacing=1.22)

    def arrow(x0, y0, x1, y1, color="#486581"):
        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32", color=color, lw=1.25),
            zorder=2,
        )

    # Row 1: VIIRS
    box(5.0, 11.45, 4.6, 0.92, "VIIRS Active-Fire Detections (2021–2025)", "488,964 QC-passed S-NPP & NOAA-20 pixels (NSW)")
    arrow(5.0, 10.92, 5.0, 10.28)
    ax.text(5.22, 10.62, "Space–time DBSCAN (1.5 km / 24 h)", ha="left", va="center", fontsize=7.8, color=C_MUTED)

    # Row 2: Candidate events + Risk audit
    box(5.0, 9.70, 4.6, 1.00, "Candidate Events & Scientific-Risk Audit", "90,092 candidates → 83,360 eligible (P1–P3)\nStratified optical queue: 3,000 events (600 / yr)")
    box(8.70, 9.70, 2.35, 1.00, "Held (Not NON_FIRE)", "6,732 HIGH risk\n(4,723 recurrent; 1,568 chain;\n441 both) → E4b pool", fc="#f4f5f7", ec="#829ab1", body_fs=7.4)
    arrow(7.36, 9.70, 7.47, 9.70)
    arrow(5.0, 9.14, 5.0, 8.48)

    # Row 3: Optical assessment
    box(1.40, 7.82, 2.55, 1.10, "Optical & Land Cover", "Sentinel-2 SR + CS+\nESA WorldCover v200\n(retrospective only)", fc="#f0f7f4", ec="#2b6cb0")
    box(5.0, 7.82, 3.65, 1.10, "Sentinel-2 Optical Confirmation", "dNBR-anchored 2-of-3 change\n≥2 post dates; ≥3 connected px\n(3,000-event evidence archived)")
    box(8.62, 7.82, 2.58, 1.10, "Excluded (Unresolved)", "1,023 candidates\n(159 supportive; 453 weak /\n245 cloud-limited / 166 non-decisive)", fc="#f4f5f7", ec="#829ab1", body_fs=7.2)
    arrow(2.74, 7.82, 3.11, 7.82)
    arrow(6.89, 7.82, 7.27, 7.82)
    arrow(5.0, 7.21, 5.0, 6.56)

    # Row 4: Confirmed FIRE + No-Active-Fire Controls
    n_fire = counts["s05_fire"]
    n_loc = counts["s05_local"]
    n_reg = counts["s05_global"]
    n_s05 = counts["s05_total"]
    box(3.15, 5.96, 3.45, 1.05, "Confirmed FIRE Events", f"{n_fire:,} optically confirmed events\n(anchor timestamps & land cover)", fc="#fdf2ee", ec=C_FIRE)
    box(7.35, 5.96, 3.75, 1.05, "No-Active-Fire Controls (NON_FIRE)", f"{n_loc:,} local (12–35 km) + {n_reg:,} regional\nVIIRS exclusion (±24 h/10 km; ±168 h/5 km)", fc="#eef6f6", ec=C_LOCAL)
    arrow(4.94, 5.96, 5.41, 5.96)
    ax.plot([3.15, 3.15], [5.38, 4.96], color="#486581", lw=1.25)
    ax.plot([7.35, 7.35], [5.38, 4.96], color="#486581", lw=1.25)
    ax.plot([3.15, 7.35], [4.96, 4.96], color="#486581", lw=1.25)
    arrow(5.0, 4.96, 5.0, 4.60)

    # Row 5: Frozen Binary Inventory
    box(5.0, 4.04, 5.2, 0.96, "Consolidated Binary Label Inventory", f"{n_s05:,} labelled records ({n_fire:,} confirmed FIRE; {n_loc+n_reg:,} controls)\nAnchor-group lineage fixed before thermal assembly")
    arrow(5.0, 3.50, 5.0, 2.90)

    # Row 6: Himawari Thermal Assembly
    n_ready = counts["ready_total"]
    n_excl = n_s05 - n_ready
    n_rf = counts["ready_fire"]
    n_rl = counts["ready_local"]
    n_rg = counts["ready_global"]
    box(1.40, 2.26, 2.55, 1.08, "Himawari-8/9 AHI HSD", "NOAA AWS R20 (Segs. 8 & 9)\nChannels B07, B14, B15\nNative geostationary grid", fc="#eef2fb", ec="#3b5998")
    box(5.0, 2.26, 3.65, 1.08, "Thermal Sequence Assembly", "19 nominal 10-min slots (−180…0 min)\n≥18/19 valid slots (t = 0 required)\nNo temporal interpolation")
    box(8.62, 2.26, 2.58, 1.08, "Input Exclusions", f"{n_excl:,} thermal exclusions\ndo not alter labels\n(archive gaps / spatial QC)", fc="#f4f5f7", ec="#829ab1", body_fs=7.6)
    arrow(2.74, 2.26, 3.11, 2.26)
    arrow(6.89, 2.26, 7.27, 2.26)
    arrow(5.0, 1.66, 5.0, 1.18)

    # Row 7: Final V4 Release
    box(
        5.0, 0.44, 8.2, 1.24,
        "MCFire v4.0.0 Tensor-Ready Release (2021–2025)",
        f"{n_ready:,} NPZ tensors [19 × 3 × 41 × 41 K] + 3 geometry scalars [19] ({n_rf:,} FIRE; {n_rl:,} local; {n_rg:,} regional)\n"
        "Zero-loss 41×41 native grid (0.850 GB NPZs), validity masks, relational CSVs & grouped 70/15/15 splits\n"
        "Companion archives: auxiliary_confusers (873 ready NPZs, separate) & 3,000-candidate S2 evidence archive",
        fc="#e6f0f5", ec="#102a43", lw=1.5, title_fs=9.3, body_fs=7.8,
    )

    save_all(fig, "Figure1_Data_Construction_PRISMA_v4")


# ------------------------------------------------------------------
# FIGURE 2: Verified VIIRS Event Construction (synced to v4 folder)
# ------------------------------------------------------------------
def sync_figure2():
    for ext in ["pdf", "svg"]:
        shutil.copy2(FIG2_SRC / f"MCFire_VIIRS_Event_Construction.{ext}", OUT_FIG / f"Figure2_VIIRS_Event_Construction_v4.{ext}")
    # Re-render 600 DPI PNG cleanly from PDF if PyMuPDF available, else upscale/copy high-res PNG
    png_dst = OUT_FIG / "Figure2_VIIRS_Event_Construction_v4.png"
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(str(OUT_FIG / "Figure2_VIIRS_Event_Construction_v4.pdf"))
        pix = doc[0].get_pixmap(dpi=600)
        pix.save(str(png_dst))
        doc.close()
        print("  Rendered Figure2_VIIRS_Event_Construction_v4.png at 600 DPI from vector PDF", flush=True)
    except Exception:
        # Check existing PNG resolution and copy
        src_png = FIG2_SRC / "MCFire_VIIRS_Event_Construction.png"
        im = Image.open(src_png)
        im.save(png_dst, dpi=(600, 600))
        print(f"  Copied Figure2_VIIRS_Event_Construction_v4.png ({im.size})", flush=True)


# ------------------------------------------------------------------
# FIGURE 3: Sentinel-2 Optical Confirmation (legend moved outside imagery!)
# ------------------------------------------------------------------
def make_figure3_s2():
    img_pre = np.array(Image.open(V3_ROOT / "figures/Fig3_V23_019644_pre.png"))
    img_post = np.array(Image.open(V3_ROOT / "figures/Fig3_V23_019644_post.png"))
    img_dnbr = np.array(Image.open(V3_ROOT / "figures/Fig3_V23_019644_dnbr.png"))

    lon, lat = 149.1235427272727, -31.73896727272728
    tr = Transformer.from_crs("EPSG:4326", "EPSG:3577", always_xy=True)
    cx, cy = tr.transform(lon, lat)

    s01_ev = pd.read_csv(
        BASE / "MCFire_Dataset_v2_2023/data/intermediate/S01_VIIRS/D2_S01_VIIRS_PIXELS_2023.csv",
        low_memory=False,
    )
    dt = pd.to_datetime(s01_ev["acquisition_time_utc"], utc=True)
    t_ref = pd.Timestamp("2023-11-01T03:18:00Z")
    t_end = pd.Timestamp("2023-11-01T14:36:00Z")
    px, py = tr.transform(s01_ev["longitude"].to_numpy(float), s01_ev["latitude"].to_numpy(float))
    mask_v = (
        (dt >= t_ref - pd.Timedelta(minutes=5))
        & (dt <= t_end + pd.Timedelta(minutes=5))
        & (np.hypot(px - cx, py - cy) <= 2000.0)
    )
    v_pts = s01_ev.loc[mask_v].copy()
    v_pts["dx_km"] = (px[mask_v] - cx) / 1000.0
    v_pts["dy_km"] = (py[mask_v] - cy) / 1000.0

    fig = plt.figure(figsize=(12.4, 4.95), dpi=300)
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.055], wspace=0.14)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    cax = fig.add_subplot(gs[0, 3])

    extent = [-2.5, 2.5, -2.5, 2.5]
    panel_labels = ["a", "b", "c"]
    titles = [
        "Pre-event composite (B12–B8A–B4)\n2023-10-19, 10-24, 10-29",
        "Post-event composite (B12–B8A–B4)\n2023-11-13, 11-18",
        "dNBR = NBR(pre) − NBR(post)\nThreshold = 0.067 | Max = 0.595",
    ]

    for idx, (ax, im, pl, title) in enumerate(zip(axes, [img_pre, img_post, img_dnbr], panel_labels, titles)):
        ax.imshow(im, extent=extent, origin="upper")
        c500 = plt.Circle((0, 0), 0.5, fill=False, edgecolor="#ffffff" if idx < 2 else "#111111", linestyle="--", linewidth=1.25)
        c1500 = plt.Circle((0, 0), 1.5, fill=False, edgecolor="#e5e7eb" if idx < 2 else "#555555", linestyle=":", linewidth=0.95, alpha=0.88)
        ax.add_patch(c500)
        ax.add_patch(c1500)
        if idx >= 1 and len(v_pts) > 0:
            ax.scatter(
                v_pts["dx_km"], v_pts["dy_km"],
                s=24, marker="o", facecolor="#ffd60a" if idx == 1 else "#111111",
                edgecolor="#111111" if idx == 1 else "#ffffff", linewidth=0.6, zorder=5,
            )
        ax.plot(0, 0, "+", color="#00e5ff" if idx < 2 else "#000000", markersize=9, markeredgewidth=1.8, zorder=6)
        ax.set_xlim(-2.5, 2.5); ax.set_ylim(-2.5, 2.5)
        ax.set_xlabel("Easting offset (km)")
        if idx == 0:
            ax.set_ylabel("Northing offset (km)")
        else:
            ax.set_yticklabels([])
        ax.set_xticks([-2, -1, 0, 1, 2]); ax.set_yticks([-2, -1, 0, 1, 2])
        ax.set_title(title, fontsize=9.6, fontweight="bold", pad=6)
        ax.text(-0.08, 1.07, pl, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom", ha="left")
        ax.spines["top"].set_visible(True); ax.spines["right"].set_visible(True)

    # 1 km scale bar on panel a
    axes[0].plot([-2.2, -1.2], [-2.15, -2.15], color="white", linewidth=2.5)
    axes[0].text(-1.7, -2.02, "1 km", color="white", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Clean figure-level legend placed BELOW all 3 panels (completely outside burn-scar imagery!)
    leg_handles = [
        mpl.lines.Line2D([], [], color="#111111", linestyle="--", lw=1.3, label="500 m VIIRS support radius"),
        mpl.lines.Line2D([], [], color="#555555", linestyle=":", lw=1.1, label="1.5 km search radius"),
        mpl.lines.Line2D([], [], marker="o", linestyle="None", markersize=6, markerfacecolor="#ffd60a", markeredgecolor="#111111", label=f"VIIRS detections on b, c (n = {len(v_pts)})"),
        mpl.lines.Line2D([], [], marker="+", linestyle="None", markersize=8, markeredgewidth=1.8, color="#0097a7", label="Event centroid"),
    ]
    fig.legend(
        handles=leg_handles, loc="lower center", ncol=4, frameon=True,
        facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.4, bbox_to_anchor=(0.48, 0.01),
    )

    cmap = mpl.colors.LinearSegmentedColormap.from_list("dnbr", ["#2166ac", "#67a9cf", "#f7f7f7", "#fddbc7", "#ef8a62", "#b2182b"])
    norm = mpl.colors.Normalize(vmin=-0.20, vmax=0.60)
    cb = mpl.colorbar.ColorbarBase(cax, cmap=cmap, norm=norm, orientation="vertical")
    cb.set_label("dNBR (unitless; dashed line: T = 0.067)", fontsize=9.0, labelpad=8)
    cb.ax.axhline(0.0669, color="#111111", linewidth=1.6, linestyle="--")

    fig.subplots_adjust(left=0.06, right=0.90, top=0.84, bottom=0.20)
    save_all(fig, "Figure3_Sentinel2_V23_019644_v4")


# ------------------------------------------------------------------
# FIGURE 4: V4 41x41 Himawari Thermal Context & Trajectories
# ------------------------------------------------------------------
def make_figure4_thermal():
    rel23 = V4_RELS[2023]
    spl23 = pd.read_csv(rel23 / "splits/D2_S10_GROUP_AWARE_SPLIT_MASTER_2023.csv")
    r_fire = spl23[spl23["sample_id"] == "V23_019644"].iloc[0]
    r_ctrl = spl23[spl23["sample_id"] == "N23_L_000745"].iloc[0]

    with np.load(rel23 / r_fire["tensor_relpath"], allow_pickle=False) as df_f:
        bt_f = np.asarray(df_f["bt_k"], np.float32)       # native 41x41!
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

    # Pooled 5-year trajectories across all 8,845 V4 native 41x41 NPZs
    pool_vals = {"INDEPENDENT_STRICT": [], "NEG_LOCAL_MATCHED": [], "NEG_GLOBAL_STRATIFIED": []}
    jobs = []
    for yr in [2021, 2022, 2023, 2024, 2025]:
        rel = V4_RELS[yr]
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

    show_idx = [6, 13, 16, 18]
    show_lbl = ["−120 min\n01:10 UTC", "−50 min (onset)\n02:20 UTC", "−20 min\n02:50 UTC", "0 min\n03:10 UTC"]

    fig = plt.figure(figsize=(11.8, 12.8), dpi=300)
    gs = fig.add_gridspec(4, 5, height_ratios=[1.05, 1.05, 1.08, 1.15], width_ratios=[1, 1, 1, 1, 0.085], hspace=0.58, wspace=0.32)

    # Row a: B07 with extend='both'
    v07_min, v07_max = 300.0, 345.0
    for k, (si, lbl) in enumerate(zip(show_idx, show_lbl)):
        ax = fig.add_subplot(gs[0, k])
        img = np.where(av_f[si], bt_f[si, 0], np.nan)
        im07 = ax.imshow(img, extent=[-20, 20, 20, -20], cmap="inferno", vmin=v07_min, vmax=v07_max)
        dgrid = dist_f[si]
        ax.contour(np.linspace(-20, 20, 41), np.linspace(-20, 20, 41), dgrid, levels=[5.0], colors="white", linewidths=1.1)
        ax.contour(np.linspace(-20, 20, 41), np.linspace(-20, 20, 41), dgrid, levels=[10.0, 30.0], colors="white", linewidths=0.75, linestyles="--", alpha=0.85)
        ax.set_title(lbl, fontsize=9.0, fontweight="bold")
        ax.set_xticks([-20, 0, 20]); ax.set_yticks([-20, 0, 20])
        ax.spines["top"].set_visible(True); ax.spines["right"].set_visible(True)
        if k > 0:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Row offset (px)")
            ax.text(-0.22, 1.32, "a   B07 brightness temperature (V23_019644; native 41 × 41 grid)", transform=ax.transAxes, fontsize=10.5, fontweight="bold", ha="left")
    cb1 = fig.colorbar(im07, cax=fig.add_subplot(gs[0, 4]), extend="both")
    cb1.set_label("B07 (K)")

    # Row b: B07 - B14
    vb_min, vb_max = 0.0, 32.0
    for k, (si, lbl) in enumerate(zip(show_idx, show_lbl)):
        ax = fig.add_subplot(gs[1, k])
        img = np.where(av_f[si], bt_f[si, 0] - bt_f[si, 1], np.nan)
        imb = ax.imshow(img, extent=[-20, 20, 20, -20], cmap="viridis", vmin=vb_min, vmax=vb_max)
        dgrid = dist_f[si]
        ax.contour(np.linspace(-20, 20, 41), np.linspace(-20, 20, 41), dgrid, levels=[5.0], colors="white", linewidths=1.1)
        ax.contour(np.linspace(-20, 20, 41), np.linspace(-20, 20, 41), dgrid, levels=[10.0, 30.0], colors="white", linewidths=0.75, linestyles="--", alpha=0.85)
        ax.set_xticks([-20, 0, 20]); ax.set_yticks([-20, 0, 20])
        ax.set_xlabel("Col offset (px)")
        ax.spines["top"].set_visible(True); ax.spines["right"].set_visible(True)
        if k > 0:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Row offset (px)")
            ax.text(-0.22, 1.14, "b   B07 − B14 brightness-temperature difference", transform=ax.transAxes, fontsize=10.5, fontweight="bold", ha="left")
    cb2 = fig.colorbar(imb, cax=fig.add_subplot(gs[1, 4]), extend="both")
    cb2.set_label("B07 − B14 (K)")

    # Row c: Event vs local matched control with hatched -30 min housekeeping gap
    ax_c1 = fig.add_subplot(gs[2, 0:2])
    ax_c2 = fig.add_subplot(gs[2, 2:4])
    for ax, yf, yc, ylab, sub_t in [
        (ax_c1, f_b07, c_b07, "Core P95 B07 (K)", "Core B07 95th percentile"),
        (ax_c2, f_con, c_con, "Core−bg B07−B14 (K)", "Core-to-background B07−B14 contrast"),
    ]:
        ax.plot(offs, yf, "-o", color=C_FIRE, lw=2.0, ms=4.0, label="Confirmed FIRE: V23_019644")
        ax.plot(offs, yc, "--s", color=C_LOCAL, lw=1.7, ms=3.5, label="Local control: N23_L_000745")
        ax.axvspan(-34.5, -25.5, facecolor="#e5e7eb", edgecolor="#64748b", hatch="///", alpha=0.65, lw=0.7, label="02:40 UTC JMA housekeeping gap (−30 min)")
        ax.set_xlim(-185, 5)
        ax.set_xticks([-180, -150, -120, -90, -60, -30, 0])
        ax.set_xlabel("Offset from terminal nominal scan (min)")
        ax.set_ylabel(ylab)
        ax.set_title(sub_t, fontsize=9.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
    ax_c1.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.92)
    ax_c1.text(-0.14, 1.14, "c   Paired event and local control trajectories (V23_019644 vs N23_L_000745)", transform=ax_c1.transAxes, fontsize=10.5, fontweight="bold", ha="left")

    # Row d: Pooled 5-year medians and IQRs
    ax_d = fig.add_subplot(gs[3, 0:4])
    for pool, col, ls, lbl in [
        ("INDEPENDENT_STRICT", C_FIRE, "-", "Confirmed FIRE"),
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

    save_all(fig, "Figure4_Thermal_Showcase_V23_019644_v4")


# ------------------------------------------------------------------
# FIGURE 5: NSW Annual Spatial Distribution + Stacked Proportions (a-f)
# ------------------------------------------------------------------
def make_figure5_map():
    gj = json.loads(BOUNDARY_PATH.read_text(encoding="utf-8"))
    nsw_geom = shape(gj["features"][0]["geometry"]) if "features" in gj else shape(gj["geometry"])

    def plot_geom(ax, geom, fc="#ffffff", ec="#475569", lw=0.85):
        polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
        for poly in polys:
            x, y = poly.exterior.xy
            ax.fill(x, y, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=1)

    fig, axes = plt.subplots(3, 2, figsize=(10.5, 12.3), dpi=300)
    axes_flat = axes.ravel()
    years = [2021, 2022, 2023, 2024, 2025]
    labels = ["a", "b", "c", "d", "e"]

    f_cnts, l_cnts, r_cnts = [], [], []
    total_n = 0
    for idx_i, (yr, pl) in enumerate(zip(years, labels)):
        ax = axes_flat[idx_i]
        rel = V4_RELS[yr]
        lbl = pd.read_csv(rel / f"labels/D2_S05_FINAL_BINARY_MASTER_{yr}.csv", low_memory=False)
        s07 = pd.read_csv(rel / f"tensors/D2_S07_MASK_FIRST_SAMPLE_INDEX_{yr}.csv", low_memory=False)
        df = s07.merge(lbl[["sample_id", "sample_lon", "sample_lat", "source_pool"]], on="sample_id", suffixes=("", "_l"))
        total_n += len(df)

        ax.set_facecolor("#eef2f6")
        plot_geom(ax, nsw_geom)

        reg = df[df["source_pool"] == "NEG_GLOBAL_STRATIFIED"]
        loc = df[df["source_pool"] == "NEG_LOCAL_MATCHED"]
        fire = df[df["source_pool"] == "INDEPENDENT_STRICT"]
        f_cnts.append(len(fire)); l_cnts.append(len(loc)); r_cnts.append(len(reg))

        ax.scatter(reg["sample_lon"], reg["sample_lat"], s=7.5, c=C_GLOBAL, alpha=0.45, marker="o", linewidths=0, zorder=2, label="No-active-fire: regional stratified")
        ax.scatter(loc["sample_lon"], loc["sample_lat"], s=11.0, c=C_LOCAL, alpha=0.68, marker="^", linewidths=0, zorder=3, label="No-active-fire: local matched")
        ax.scatter(fire["sample_lon"], fire["sample_lat"], s=9.5, c=C_FIRE, alpha=0.78, marker="o", linewidths=0, zorder=4, label="Confirmed FIRE")

        ax.set_xlim(140.4, 154.2); ax.set_ylim(-38.0, -27.7)
        ax.set_xticks([142, 146, 150, 154]); ax.set_xticklabels(["142°E", "146°E", "150°E", "154°E"], fontsize=8.2)
        ax.set_yticks([-36, -32, -28]); ax.set_yticklabels(["36°S", "32°S", "28°S"], fontsize=8.2)
        ax.set_title(f"{yr}   n = {len(df):,} ({len(fire)} FIRE / {len(loc)} local / {len(reg)} reg.)", fontsize=9.1, fontweight="bold", pad=5)
        ax.text(-0.09, 1.05, pl, transform=ax.transAxes, fontsize=12, fontweight="bold", ha="left", va="bottom")
        ax.grid(alpha=0.25, linestyle=":")
        ax.spines["top"].set_visible(True); ax.spines["right"].set_visible(True)

        if idx_i == 0:
            ax.plot([141.2, 143.33], [-37.15, -37.15], color="#111111", lw=2.2, zorder=6)
            ax.text(142.26, -36.95, "200 km", ha="center", va="bottom", fontsize=7.8, fontweight="bold", zorder=6)
            ax.annotate("N", xy=(153.2, -28.4), xytext=(153.2, -29.8),
                        arrowprops=dict(arrowstyle="-|>", color="#111111", lw=1.3),
                        ha="center", va="center", fontsize=8.5, fontweight="bold", zorder=6)

    # Panel f: Stacked bar with annual total n AND explicit three-pool % inside bars!
    axf = axes_flat[5]
    x = np.arange(5)
    f_arr, l_arr, r_arr = np.array(f_cnts), np.array(l_cnts), np.array(r_cnts)
    t_arr = f_arr + l_arr + r_arr
    axf.bar(x, f_arr, width=0.62, color=C_FIRE, label="Confirmed FIRE")
    axf.bar(x, l_arr, width=0.62, bottom=f_arr, color=C_LOCAL, label="No-active-fire: local matched")
    axf.bar(x, r_arr, width=0.62, bottom=f_arr + l_arr, color=C_GLOBAL, label="No-active-fire: regional stratified")
    for i in range(5):
        tot = t_arr[i]
        pf, pl_p, pr = f_arr[i] / tot * 100, l_arr[i] / tot * 100, r_arr[i] / tot * 100
        axf.text(i, tot + 35, f"n = {tot:,}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_DARK)
        axf.text(i, f_arr[i] / 2, f"{pf:.1f}%", ha="center", va="center", fontsize=7.5, fontweight="bold", color="white")
        axf.text(i, f_arr[i] + l_arr[i] / 2, f"{pl_p:.1f}%", ha="center", va="center", fontsize=7.5, fontweight="bold", color="white")
        axf.text(i, f_arr[i] + l_arr[i] + r_arr[i] / 2, f"{pr:.1f}%", ha="center", va="center", fontsize=7.5, fontweight="bold", color="white")
    axf.set_xticks(x); axf.set_xticklabels(years, fontsize=8.8)
    axf.set_ylim(0, t_arr.max() * 1.18)
    axf.set_ylabel("Tensor-ready sequences")
    axf.set_title(f"Five-year cohort inventory (Total n = {total_n:,})", fontsize=9.1, fontweight="bold", pad=5)
    axf.text(-0.09, 1.05, "f", transform=axf.transAxes, fontsize=12, fontweight="bold", ha="left", va="bottom")
    axf.grid(axis="y", alpha=0.25)

    handles, leg_labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", ncol=3, frameon=False, fontsize=9.2, markerscale=1.8, bbox_to_anchor=(0.5, 0.01))
    plt.subplots_adjust(left=0.07, right=0.98, top=0.95, bottom=0.06, hspace=0.28, wspace=0.18)
    save_all(fig, "Figure5_Annual_Spatial_Distribution_v4")


# ------------------------------------------------------------------
# FIGURE 6: Retention & 2025 Gap (Dual-Axis + Dec 'No archive gap')
# ------------------------------------------------------------------
def make_figure6_retention():
    years = [2021, 2022, 2023, 2024, 2025]
    s05_n, s07_n, ret_pct = [], [], []
    for yr in years:
        s05 = pd.read_csv(V4_RELS[yr] / f"labels/D2_S05_FINAL_BINARY_MASTER_{yr}.csv", low_memory=False)
        s07 = pd.read_csv(V4_RELS[yr] / f"tensors/D2_S07_MASK_FIRST_SAMPLE_INDEX_{yr}.csv", low_memory=False)
        s05_n.append(len(s05)); s07_n.append(len(s07)); ret_pct.append(len(s07) / len(s05) * 100.0)

    s05_25 = pd.read_csv(V4_RELS[2025] / "labels/D2_S05_FINAL_BINARY_MASTER_2025.csv", low_memory=False)
    s07_25 = pd.read_csv(V4_RELS[2025] / "tensors/D2_S07_MASK_FIRST_SAMPLE_INDEX_2025.csv", low_memory=False)
    ready_ids = set(s07_25["sample_id"].astype(str))
    s05_25["is_ready"] = s05_25["sample_id"].astype(str).isin(ready_ids)
    m_ret = s05_25.groupby("reference_month")["is_ready"].agg(["count", "sum", "mean"]).reindex(range(1, 13)).fillna(0)
    excl_cnt = (m_ret["count"] - m_ret["sum"]).to_numpy(int)
    excl_pct = np.where(m_ret["count"] > 0, (1.0 - m_ret["mean"]) * 100.0, 0.0)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.8, 7.6), dpi=300)
    plt.subplots_adjust(hspace=0.40)

    x = np.arange(5)
    w = 0.34
    ax1.bar(x - w / 2, s05_n, width=w, color="#94a3b8", label="Consolidated binary labels")
    ax1.bar(x + w / 2, s07_n, width=w, color=C_LOCAL, label="Tensor-ready sequences")
    for i in range(5):
        ax1.text(i - w / 2, s05_n[i] + 35, f"{s05_n[i]:,}", ha="center", va="bottom", fontsize=8.3)
        ax1.text(i + w / 2, s07_n[i] + 35, f"{s07_n[i]:,}\n({ret_pct[i]:.1f}%)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0f4c45")
    ax1.set_xticks(x); ax1.set_xticklabels(years)
    ax1.set_ylim(0, max(s05_n) * 1.34)
    ax1.set_ylabel("Sample records")
    ax1.set_title("Annual label-to-ready sample retention (2021–2025; five-year pooled: 91.70%)", fontweight="bold")
    ax1.legend(loc="upper left", ncol=2, frameon=False, fontsize=8.8)
    ax1.grid(axis="y", alpha=0.25)
    ax1.text(-0.08, 1.06, "a", transform=ax1.transAxes, fontsize=12, fontweight="bold")

    # Panel b: Dual axis (Left: excluded %, Right: absolute excluded count bars)
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    xm = np.arange(12)
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_visible(True)
    ax2_r.spines["right"].set_color("#94a3b8")

    bars = ax2_r.bar(xm, excl_cnt, width=0.52, color="#cbd5e1", alpha=0.65, label="Excluded records (count, right axis)", zorder=1)
    line = ax2.plot(xm, excl_pct, "-o", color=C_FIRE, lw=2.2, ms=6, label="Excluded labelled samples (%, left axis)", zorder=3)
    ax2.fill_between(xm, 0, excl_pct, color=C_FIRE, alpha=0.10, zorder=2)

    ax2.annotate(
        f"{excl_pct[9]:.1f}%\n(n = {excl_cnt[9]})", (9, excl_pct[9]),
        xytext=(-14, 10), textcoords="offset points", ha="right", fontsize=8.2, fontweight="bold", color=C_FIRE,
    )
    ax2.annotate(
        f"{excl_pct[10]:.1f}%\n(n = {excl_cnt[10]})", (10, excl_pct[10]),
        xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.2, fontweight="bold", color=C_FIRE,
    )
    # Explicitly label Dec 0% as 'No archive gap' in clean right-margin whitespace
    ax2.annotate(
        "0.0% (n = 0)\nNo archive gap", (11, excl_pct[11]),
        xytext=(6, 26), textcoords="offset points", ha="left", fontsize=7.6, fontweight="bold", color=C_LOCAL,
        arrowprops=dict(arrowstyle="-|>", color=C_LOCAL, lw=1.0),
    )

    ax2.set_xticks(xm); ax2.set_xticklabels(months)
    ax2.set_xlim(-0.55, 13.35)
    ax2.set_ylim(0, max(excl_pct.max() * 1.32, 25))
    ax2_r.set_ylim(0, max(excl_cnt.max() * 1.32, 30))
    ax2.set_xlabel("Sample reference month in 2025")
    ax2.set_ylabel("Excluded labelled samples (%)", color=C_FIRE)
    ax2_r.set_ylabel("Excluded labelled samples (count)", color="#475569")
    ax2.set_title("Monthly impact of 2025 Himawari-9 AWS archive gaps (Oct–Nov accounts for 236 / 295 = 80.0%)", fontweight="bold")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=8.4)
    ax2.grid(axis="y", alpha=0.25)
    ax2.text(-0.08, 1.06, "b", transform=ax2.transAxes, fontsize=12, fontweight="bold")

    save_all(fig, "Figure6_Observation_Availability_v4")


# ------------------------------------------------------------------
# FIGURE 7: 4-Paradigm Multi-Model Benchmarks (a: 4 models + CI, b: LR ablation + B1/B2 lines, c: LOYO & H8<->H9 + CI)
# ------------------------------------------------------------------
def make_figure7_benchmarks():
    ann = pd.read_csv(BENCH_V4 / "v4_annual_benchmarks.csv")
    abl = pd.read_csv(BENCH_V4 / "v4_ablation_benchmarks.csv")
    trf = pd.read_csv(BENCH_V4 / "v4_transfer_loyo_and_era.csv")
    e2 = pd.read_csv(BENCH_V4 / "v4_e2_b1_b2_b3_baselines.csv")

    b1_auc = float(e2[(e2["baseline"] == "B1_max_B07_core") & (e2["scope"] == "5yr_Pooled_TEST_all1309")]["roc_auc"].iloc[0])
    b2_auc = float(e2[(e2["baseline"] == "B2_max_dB07_core_minus_bg") & (e2["scope"] == "5yr_Pooled_TEST_all1309")]["roc_auc"].iloc[0])

    fig = plt.figure(figsize=(14.4, 4.9), dpi=300)
    gs = fig.add_gridspec(1, 3, wspace=0.28)

    styles = [
        ("LR_FUSION74", C_GLOBAL, "o", -0.27, "LR (FUSION74)"),
        ("LightGBM_FUSION74", C_LOCAL, "s", -0.09, "LightGBM (FUSION74)"),
        ("MaskAwareSTCNN_4D", C_FIRE, "^", 0.09, "4D ST-CNN"),
        ("MaskAwareSTTransformer_4D", C_PURPLE, "D", 0.27, "4D ST-Transformer"),
    ]

    # Panel a: Within-year annual TEST ROC-AUC + 95% cluster CI for all 4 models
    ax1 = fig.add_subplot(gs[0, 0])
    years = ["2021", "2022", "2023", "2024", "2025"]
    x = np.arange(5)
    for mname, col, mk, dx, lbl in styles:
        g = ann[(ann["model"] == mname) & (ann["year"].isin(years))].set_index("year").loc[years]
        yval = g["roc_auc"].to_numpy(float)
        yerr = np.vstack([yval - g["auc_lo"].to_numpy(float), g["auc_hi"].to_numpy(float) - yval])
        ax1.errorbar(x + dx, yval, yerr=yerr, fmt=mk, color=col, capsize=2.8, lw=1.25, ms=5.0, label=lbl)
    ax1.set_xticks(x); ax1.set_xticklabels(years)
    ax1.set_ylim(0.60, 0.96)
    ax1.set_ylabel("Test ROC-AUC (95% cluster-bootstrap CI)")
    ax1.set_title("Within-year test performance (4 models)", fontweight="bold")
    ax1.grid(axis="y", alpha=0.28)
    ax1.legend(loc="lower left", fontsize=7.4, frameon=True, ncol=2)
    ax1.text(-0.15, 1.06, "a", transform=ax1.transAxes, fontsize=12, fontweight="bold")

    # Panel b: L2-LR feature-subset ablation + B1/B2 physical reference lines
    ax2 = fig.add_subplot(gs[0, 1])
    reps = ["T0_SPATIAL16", "COMPACT26", "SPATIAL48", "FUSION74"]
    rlbl = ["T0\n(16, t=0)", "COMPACT\n(26, 19-slot)", "SPATIAL\n(48, 3-slot)", "FUSION\n(74, all)"]
    g_abl = abl[abl["year"] == "5yr_EqMean"].set_index("representation").loc[reps]
    xb = np.arange(len(reps))
    w = 0.25
    ax2.bar(xb - w, g_abl["roc_auc"], width=w, color=C_GLOBAL, label="Mean ROC-AUC")
    ax2.bar(xb, g_abl["balanced_accuracy"], width=w, color=C_LOCAL, label="Mean Bal. Acc.")
    ax2.bar(xb + w, g_abl["ap"], width=w, color=C_FIRE, label="Mean AP")
    for i, r in enumerate(reps):
        ax2.text(i - w, g_abl.loc[r, "roc_auc"] + 0.008, f"{g_abl.loc[r, 'roc_auc']:.4f}", ha="center", va="bottom", fontsize=6.7, rotation=90)

    ax2.axhline(b2_auc, color="#b45309", linestyle="--", lw=1.35, label=f"B2 ΔB07_bg AUC ({b2_auc:.4f})")
    ax2.axhline(b1_auc, color="#475569", linestyle=":", lw=1.35, label=f"B1 B07_core AUC ({b1_auc:.4f})")
    ax2.set_xticks(xb); ax2.set_xticklabels(rlbl, fontsize=7.6)
    ax2.set_ylim(0.50, 0.96)
    ax2.set_ylabel("Five-year equal-weighted mean score")
    ax2.set_title("Feature-subset ablation (L2-LR) & B1/B2", fontweight="bold")
    ax2.grid(axis="y", alpha=0.28)
    ax2.legend(loc="upper left", fontsize=6.9, frameon=True, ncol=2)
    ax2.text(-0.15, 1.06, "b", transform=ax2.transAxes, fontsize=12, fontweight="bold")

    # Panel c: 4 models LOYO (5-yr Pooled) & H08 <-> H09 with FULL 95% CI error bars!
    ax3 = fig.add_subplot(gs[0, 2])
    scen_keys = ["LOYO_5yr_Pooled", "H08_to_H09", "H09_to_H08"]
    cats = ["LOYO\n(5-yr pooled)", "H08 → H09 era\n(21–22 → 23–25)", "H09 → H08 era\n(23–25 → 21–22)"]
    xc = np.arange(len(cats))
    bw = 0.19
    for k, (mname, col, _, _, lbl) in enumerate(styles):
        sub = trf[(trf["model"] == mname) & (trf["scenario"].isin(scen_keys))].set_index("scenario").loc[scen_keys]
        vals = sub["roc_auc"].to_numpy(float)
        lo = sub["auc_lo"].to_numpy(float)
        hi = sub["auc_hi"].to_numpy(float)
        yerr = np.vstack([vals - lo, hi - vals])
        offs_x = (k - 1.5) * bw
        bars = ax3.bar(xc + offs_x, vals, width=bw - 0.015, color=col, label=lbl, alpha=0.90)
        ax3.errorbar(xc + offs_x, vals, yerr=yerr, fmt="none", ecolor="#111111", elinewidth=1.0, capsize=2.2, zorder=5)
        for b, v, h_top in zip(bars, vals, hi):
            ax3.text(b.get_x() + b.get_width() / 2, h_top + 0.005, f"{v:.4f}", ha="center", va="bottom", fontsize=6.2, rotation=90)
    ax3.set_xticks(xc); ax3.set_xticklabels(cats, fontsize=7.8)
    ax3.set_ylim(0.70, 0.995)
    ax3.set_ylabel("Transfer ROC-AUC (95% cluster-bootstrap CI)")
    ax3.set_title("Cross-year (LOYO) & cross-era transfer", fontweight="bold")
    ax3.grid(axis="y", alpha=0.28)
    ax3.legend(loc="upper right", fontsize=7.0, frameon=True, ncol=2)
    ax3.text(-0.15, 1.06, "c", transform=ax3.transAxes, fontsize=12, fontweight="bold")

    save_all(fig, "Figure7_MultiParadigm_Benchmarks_v4")


# ------------------------------------------------------------------
# FIGURE 8: 6-Panel Dataset Diagnostics, E3 Parallel H8/H9 Radiometry & Solar Geometry (a-f)
# ------------------------------------------------------------------
def make_figure8_diagnostics():
    meta = pd.read_csv(BENCH_V4 / "_cache/meta_v4_8845.csv", low_memory=False)
    qdf = pd.read_csv(V3_ROOT / "benchmarks_v3/quality_radiometry_overlap.csv")
    e3 = pd.read_csv(HARD_V4 / "v4_e3_h8_h9_paired_radiometry.csv")

    fig, axes = plt.subplots(3, 2, figsize=(12.4, 12.2), dpi=300)
    plt.subplots_adjust(hspace=0.40, wspace=0.26)

    # Panel a: Diurnal & VIIRS overpass alignment
    ax = axes[0, 0]
    bins = np.arange(0, 25, 1)
    for pool, col, lbl in [
        ("INDEPENDENT_STRICT", C_FIRE, "Confirmed FIRE"),
        ("NEG_LOCAL_MATCHED", C_LOCAL, "Local matched"),
        ("NEG_GLOBAL_STRATIFIED", C_GLOBAL, "Regional stratified"),
    ]:
        vals = meta.loc[meta["source_pool"] == pool, "lst_hour"].to_numpy(float)
        hist, _ = np.histogram(vals, bins=bins, density=True)
        ax.plot(bins[:-1] + 0.5, hist * 100, "-o", lw=1.8, ms=3.4, color=col, label=f"{lbl} (n = {len(vals):,})")
    ax.axvspan(0, 4, color="#e5e7eb", alpha=0.55, label="VIIRS overpass bands")
    ax.axvspan(12, 16, color="#e5e7eb", alpha=0.55)
    ax.set_xlim(0, 24); ax.set_xticks([0, 4, 8, 12, 16, 20, 24])
    ax.set_xlabel("Local solar hour (UTC + lon / 15)")
    ax.set_ylabel("Share of cohort (% per hour)")
    ax.set_title("Diurnal & VIIRS overpass alignment", fontweight="bold")
    ax.legend(fontsize=7.5, frameon=True)
    ax.grid(alpha=0.25)
    ax.text(-0.12, 1.06, "a", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # Panel b: Five-year pooled land-cover balance (matching Table 5!)
    ax = axes[0, 1]
    lcs = ["OPEN_WILDLAND", "WOODY_WILDLAND", "CROPLAND"]
    pools = ["INDEPENDENT_STRICT", "NEG_LOCAL_MATCHED", "NEG_GLOBAL_STRATIFIED"]
    plbls = ["Confirmed FIRE", "Local matched", "Regional stratified"]
    xb = np.arange(len(lcs))
    w = 0.25
    max_p = 0.0
    for k, (pool, col, lbl) in enumerate(zip(pools, [C_FIRE, C_LOCAL, C_GLOBAL], plbls)):
        sub = meta[meta["source_pool"] == pool]
        pcts = [(sub["landcover_group"] == lc).mean() * 100 for lc in lcs]
        max_p = max(max_p, max(pcts))
        bars = ax.bar(xb + (k - 1) * w, pcts, width=w, color=col, label=lbl)
        for b, v in zip(bars, pcts):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.3)
    ax.set_xticks(xb); ax.set_xticklabels(["Open\nWildland", "Woody\nWildland", "Cropland"])
    ax.set_ylim(0, max(52, max_p * 1.18))
    ax.set_ylabel("Share within pool (%)")
    ax.set_title("Five-year pooled land-cover balance (2021–2025)", fontweight="bold")
    ax.legend(fontsize=7.8, frameon=True)
    ax.grid(axis="y", alpha=0.25)
    ax.text(-0.12, 1.06, "b", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # Panel c: Annual cohort median BT (x-axis='Year'; reflects climate & cloud composition)
    ax = axes[1, 0]
    yrs = qdf["year"].to_numpy()
    ax.plot(yrs, qdf["b07_med_k"], "-o", color=C_FIRE, lw=2.0, ms=6, label="B07 (3.9 µm)")
    ax.plot(yrs, qdf["b14_med_k"], "-s", color=C_LOCAL, lw=2.0, ms=6, label="B14 (11.2 µm)")
    ax.plot(yrs, qdf["b15_med_k"], "-^", color=C_GLOBAL, lw=2.0, ms=6, label="B15 (12.4 µm)")
    ax.axvline(2022.95, color="#111111", linestyle="--", lw=1.3)
    ax.text(2022.90, 304.2, "H08 ←", ha="right", va="top", fontsize=8.2, fontweight="bold")
    ax.text(2023.02, 304.2, "→ H09 (13 Dec 2022)", ha="left", va="top", fontsize=8.2, fontweight="bold")
    ax.set_xticks(yrs)
    ax.set_ylim(282, 305.5)
    ax.set_xlabel("Year")
    ax.set_ylabel("Cohort median brightness temperature (K)")
    ax.set_title("Annual cohort median brightness temperatures", fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.8, frameon=True)
    ax.grid(alpha=0.25)
    ax.text(-0.12, 1.06, "c", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # Panel d: 19/19 vs 18/19 slot completeness
    ax = axes[1, 1]
    xd = np.arange(len(yrs))
    ax.bar(xd, qdf["pct_19_of_19"], color=C_LOCAL, label="19/19 complete slots")
    ax.bar(xd, qdf["pct_18_of_19"], bottom=qdf["pct_19_of_19"], color="#93c5fd", label="18/19 (1 missing; >97% at 02:40/14:40 UTC)")
    for i, (p19, p18) in enumerate(zip(qdf["pct_19_of_19"], qdf["pct_18_of_19"])):
        ax.text(i, p19 / 2, f"{p19:.1f}%", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
        ax.text(i, p19 + p18 / 2, f"{p18:.1f}%", ha="center", va="center", color="#1e3a8a", fontsize=8.2, fontweight="bold")
    ax.set_xticks(xd); ax.set_xticklabels(yrs)
    ax.set_ylim(0, 114)
    ax.set_xlabel("Year")
    ax.set_ylabel("Share of tensor-ready cohort (%)")
    ax.set_title("Temporal completeness & JMA housekeeping gaps", fontweight="bold")
    ax.legend(loc="upper center", fontsize=7.5, frameon=True)
    ax.grid(axis="y", alpha=0.25)
    ax.text(-0.12, 1.06, "d", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # Panel e (NEW — E3): Parallel H8/H9 Paired Bias (BT_H9 - BT_H8) by BT bin + Diurnal summary callout
    ax = axes[2, 0]
    bt_order = ["<240 K", "240–270 K", "270–290 K", "290–305 K", "305–320 K", ">=320 K"]
    xbt = np.arange(len(bt_order))
    for band, col, mk, lbl in [
        ("B07", C_FIRE, "o", "B07 (all: +1.14 K; Day +1.66 / Night +0.34 K)"),
        ("B14", C_LOCAL, "s", "B14 (all: −0.03 K; RMSD 0.81 K)"),
        ("B15", C_GLOBAL, "^", "B15 (all: +0.04 K; RMSD 0.74 K)"),
    ]:
        sub = e3[(e3["stratum_type"] == "bt_bin") & (e3["band"] == band)].set_index("stratum")
        xs, ys, p25s, p75s = [], [], [], []
        for idx_b, b_lbl in enumerate(bt_order):
            if b_lbl in sub.index:
                xs.append(idx_b)
                ys.append(float(sub.loc[b_lbl, "mean_bias_k"]))
                p25s.append(float(sub.loc[b_lbl, "p25_k"]))
                p75s.append(float(sub.loc[b_lbl, "p75_k"]))
        ax.plot(xs, ys, f"-{mk}", color=col, lw=1.9, ms=5.5, label=lbl)
        ax.fill_between(xs, p25s, p75s, color=col, alpha=0.12)
    ax.axhline(0.0, color="#111111", linestyle="--", lw=1.0, alpha=0.7)
    ax.set_xticks(xbt); ax.set_xticklabels(["<240", "240–270", "270–290", "290–305", "305–320", "≥320"], fontsize=8.0)
    ax.set_ylim(-1.2, 4.6)
    ax.set_xlabel("Himawari-8 brightness-temperature bin (K)")
    ax.set_ylabel("BT(H09) − BT(H08) (K; mean & IQR)")
    ax.set_title("H08/H09 parallel-period bias (24 scans; 3.54M pairs/band)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.0, frameon=True)
    ax.grid(alpha=0.25)
    ax.text(-0.12, 1.06, "e", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # Panel f (NEW): t=0 Solar Zenith Angle (solar_zenith_deg_t0) distribution across pools
    ax = axes[2, 1]
    sza_bins = np.arange(0, 185, 5)
    for pool, col, lbl in [
        ("INDEPENDENT_STRICT", C_FIRE, "Confirmed FIRE"),
        ("NEG_LOCAL_MATCHED", C_LOCAL, "Local matched"),
        ("NEG_GLOBAL_STRATIFIED", C_GLOBAL, "Regional stratified"),
    ]:
        vals = meta.loc[meta["source_pool"] == pool, "solar_zenith_deg_t0"].dropna().to_numpy(float)
        hist, _ = np.histogram(vals, bins=sza_bins, density=True)
        day_pct = float((vals < 90.0).mean() * 100.0)
        ax.plot(sza_bins[:-1] + 2.5, hist * 5 * 100, "-", lw=1.9, color=col, label=f"{lbl} ({day_pct:.1f}% SZA < 90°)")
        ax.fill_between(sza_bins[:-1] + 2.5, 0, hist * 5 * 100, color=col, alpha=0.08)
    ax.axvline(90.0, color="#111111", linestyle="--", lw=1.25)
    ax.set_ylim(0, 14.8)
    ax.text(87.0, 8.2, "← Daytime\n(sunlit; B07\nsolar refl.)", ha="right", va="top", fontsize=7.6, color="#334155")
    ax.text(93.0, 8.2, "Nighttime →\n(pure thermal)", ha="left", va="top", fontsize=7.6, color="#334155")
    ax.set_xlim(0, 180); ax.set_xticks([0, 30, 60, 90, 120, 150, 180])
    ax.set_xlabel("Solar zenith angle at t = 0 (deg)")
    ax.set_ylabel("Share of pool (% per 5° bin)")
    ax.set_title("Solar illumination geometry at reference scan (t = 0)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.3, frameon=True)
    ax.grid(alpha=0.25)
    ax.text(-0.12, 1.06, "f", transform=ax.transAxes, fontsize=12, fontweight="bold")

    save_all(fig, "Figure8_Dataset_Diagnostics_v4")


# ------------------------------------------------------------------
# FIGURE 9 (NEW): E4a Lead-Time Truncation Curve (a) & Learning Curve (b)
# ------------------------------------------------------------------
def make_figure9_e4a_curves():
    lt = pd.read_csv(BENCH_V4 / "v4_e4a_leadtime_curve.csv")
    lc = pd.read_csv(BENCH_V4 / "v4_e4a_learning_curve.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=300)
    plt.subplots_adjust(wspace=0.26)

    # Panel a: Lead-time truncation curve (LOYO pooled ROC-AUC with 95% CI bands)
    for mname, col, mk, lbl in [
        ("LightGBM_FUSION74", C_LOCAL, "s", "LightGBM (FUSION74)"),
        ("MaskAwareSTCNN_4D", C_FIRE, "^", "MaskAwareSTCNN (4D tensors)"),
    ]:
        sub = lt[lt["model"] == mname].sort_values("cutoff_min")
        xs = sub["cutoff_min"].to_numpy(int)
        ys = sub["loyo_pooled_auc"].to_numpy(float)
        lo = sub["loyo_pooled_auc_lo"].to_numpy(float)
        hi = sub["loyo_pooled_auc_hi"].to_numpy(float)
        ax1.plot(xs, ys, f"-{mk}", color=col, lw=2.1, ms=6.2, label=lbl, zorder=4)
        ax1.fill_between(xs, lo, hi, color=col, alpha=0.14, zorder=2)

    # Annotate key physics callouts (-60 min non-overlapping gain +0.0341; -10 min CNN ~ 0 min LGB)
    ax1.annotate(
        "−60 min: +0.0341\n(non-overlapping 95% CIs)",
        xy=(-60, 0.7267), xytext=(-108, 0.785),
        fontsize=7.8, fontweight="bold", color=C_FIRE,
        arrowprops=dict(arrowstyle="-|>", color=C_FIRE, lw=1.1),
        bbox=dict(boxstyle="round,pad=0.25", fc="#fff7ed", ec=C_FIRE, lw=0.7),
    )
    ax1.axhline(0.8409, color=C_LOCAL, linestyle=":", lw=1.1, alpha=0.75)
    ax1.annotate(
        "−10 min 4D ST-CNN (0.8348 pooled / 0.8481 eq.)\napproaches 0 min LightGBM (0.8409 / 0.8485)",
        xy=(-10, 0.8348), xytext=(-118, 0.862),
        fontsize=7.5, color="#1f2933",
        arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", fc="#f8fafc", ec="#94a3b8", lw=0.7),
    )

    ax1.set_xticks([-120, -90, -60, -30, -10, 0])
    ax1.set_xticklabels(["−120\n(7)", "−90\n(10)", "−60\n(13)", "−30\n(16)", "−10\n(18)", "0\n(19)"])
    ax1.set_xlim(-128, 8)
    ax1.set_ylim(0.64, 0.915)
    ax1.set_xlabel("Observation cutoff before VIIRS reference time (min; slots in parentheses)")
    ax1.set_ylabel("5-fold LOYO pooled ROC-AUC (95% cluster CI)")
    ax1.set_title("Pre-detection lead-time truncation curve", fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.2, frameon=True)
    ax1.grid(alpha=0.28)
    ax1.text(-0.13, 1.06, "a", transform=ax1.transAxes, fontsize=12, fontweight="bold")

    # Panel b: Training sample-size learning curve (k = 1..4 years, 4 models)
    styles = [
        ("LR_FUSION74", C_GLOBAL, "o", "LR (FUSION74)"),
        ("LightGBM_FUSION74", C_LOCAL, "s", "LightGBM (FUSION74)"),
        ("MaskAwareSTCNN_4D", C_FIRE, "^", "MaskAwareSTCNN (4D)"),
        ("MaskAwareSTTransformer_4D", C_PURPLE, "D", "MaskAwareSTTransformer (4D)"),
    ]
    for mname, col, mk, lbl in styles:
        sub = lc[lc["model"] == mname].sort_values("train_years_k")
        xs = sub["train_years_k"].to_numpy(int)
        ys = sub["eqmean_auc"].to_numpy(float)
        ax2.plot(xs, ys, f"-{mk}", color=col, lw=2.1, ms=6.2, label=lbl, zorder=4)

    ax2.axvline(2.0, color="#475569", linestyle="--", lw=1.2, alpha=0.75)
    ax2.annotate(
        "Neural–tree crossover\n(k = 2 yr, ~3.5k samples)",
        xy=(2.0, 0.8337), xytext=(0.98, 0.870),
        fontsize=7.9, fontweight="bold", color="#334155",
        arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.25", fc="#f8fafc", ec="#94a3b8", lw=0.7),
    )
    ax2.set_xticks([1, 2, 3, 4])
    ax2.set_xticklabels(["1 yr\n(~1.8k)", "2 yr\n(~3.5k)", "3 yr\n(~5.3k)", "4 yr\n(~7.1k)"])
    ax2.set_xlim(0.8, 4.25)
    ax2.set_ylim(0.75, 0.90)
    ax2.set_xlabel("Training set size (number of training years & mean sample count)")
    ax2.set_ylabel("Cross-year 5-fold equal-weighted ROC-AUC")
    ax2.set_title("Multi-year training-scale learning curve", fontweight="bold")
    ax2.legend(loc="lower right", fontsize=7.8, frameon=True)
    ax2.grid(alpha=0.28)
    ax2.text(-0.13, 1.06, "b", transform=ax2.transAxes, fontsize=12, fontweight="bold")

    save_all(fig, "Figure9_LeadTime_and_Learning_Curves_v4")


def main():
    t0 = time.time()
    print("=== Generating ALL 9 V4 Publication Figures (600 DPI PNG + PDF + SVG) ===", flush=True)
    counts = {"s05_total": 0, "s05_fire": 0, "s05_local": 0, "s05_global": 0, "ready_total": 0, "ready_fire": 0, "ready_local": 0, "ready_global": 0}
    for yr in [2021, 2022, 2023, 2024, 2025]:
        s05 = pd.read_csv(V4_RELS[yr] / f"labels/D2_S05_FINAL_BINARY_MASTER_{yr}.csv", low_memory=False)
        idx = pd.read_csv(V4_RELS[yr] / f"tensors/D2_S07_MASK_FIRST_SAMPLE_INDEX_{yr}.csv", low_memory=False)
        counts["s05_total"] += len(s05)
        counts["s05_fire"] += int((s05["binary_label"] == 1).sum())
        counts["s05_local"] += int((s05["source_pool"] == "NEG_LOCAL_MATCHED").sum())
        counts["s05_global"] += int((s05["source_pool"] == "NEG_GLOBAL_STRATIFIED").sum())
        counts["ready_total"] += len(idx)
        counts["ready_fire"] += int((idx["binary_label"] == 1).sum())
        counts["ready_local"] += int((idx["source_pool"] == "NEG_LOCAL_MATCHED").sum())
        counts["ready_global"] += int((idx["source_pool"] == "NEG_GLOBAL_STRATIFIED").sum())

    make_figure1_prisma(counts)
    sync_figure2()
    make_figure3_s2()
    make_figure4_thermal()
    make_figure5_map()
    make_figure6_retention()
    make_figure7_benchmarks()
    make_figure8_diagnostics()
    make_figure9_e4a_curves()
    print(f"=== ALL 9 V4 FIGURES COMPLETE in {time.time()-t0:.1f}s -> {OUT_FIG} ===", flush=True)


if __name__ == "__main__":
    main()
