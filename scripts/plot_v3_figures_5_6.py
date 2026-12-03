import os
"""
Generate upgraded Figure 5 (NSW Annual Spatial Distribution + Scale Bar + North Arrow + Australia Inset)
and upgraded Figure 6 (Annual Retention & 2025 Monthly Observation Availability) for MCFire v3.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely.geometry import shape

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

BOUNDARY_PATH = BASE / "MCFire_Dataset_v2_MultiYear/data/reference/boundaries/NSW_ASGS2021_STE.geojson"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.linewidth": 0.8,
})

C_FIRE = "#c94c24"
C_LOCAL = "#1b786d"
C_GLOBAL = "#4c72b0"


def plot_geom(ax, geom, fc="#f8fafc", ec="#64748b", lw=0.8):
    if geom.geom_type == "Polygon":
        polys = [geom]
    else:
        polys = list(geom.geoms)
    for poly in polys:
        x, y = poly.exterior.xy
        ax.fill(x, y, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=1)


def make_figure5_map(rels: dict[int, Path]):
    gj = json.loads(BOUNDARY_PATH.read_text(encoding="utf-8"))
    nsw_geom = shape(gj["features"][0]["geometry"]) if "features" in gj else shape(gj["geometry"])

    fig, axes = plt.subplots(3, 2, figsize=(10.2, 12.0), dpi=300)
    axes_flat = axes.ravel()
    years = [2021, 2022, 2023, 2024, 2025]
    labels = ["a", "b", "c", "d", "e"]

    total_n = 0
    for idx_i, (yr, pl) in enumerate(zip(years, labels)):
        ax = axes_flat[idx_i]
        rel = rels[yr]
        lbl = pd.read_csv(rel / f"labels/D2_S05_FINAL_BINARY_MASTER_{yr}.csv", low_memory=False)
        s07 = pd.read_csv(rel / f"tensors/D2_S07_MASK_FIRST_SAMPLE_INDEX_{yr}.csv", low_memory=False)
        df = s07.merge(lbl[["sample_id", "sample_lon", "sample_lat", "source_pool"]], on="sample_id", suffixes=("", "_l"))
        total_n += len(df)

        ax.set_facecolor("#eef2f6")
        plot_geom(ax, nsw_geom, fc="#ffffff", ec="#475569", lw=0.85)

        reg = df[df["source_pool"] == "NEG_GLOBAL_STRATIFIED"]
        loc = df[df["source_pool"] == "NEG_LOCAL_MATCHED"]
        fire = df[df["source_pool"] == "INDEPENDENT_STRICT"]

        # Plot Regional first (soft), then Local (crisp triangles), then FIRE (smaller semi-transparent circles) to minimize occlusion
        ax.scatter(reg["sample_lon"], reg["sample_lat"], s=7.5, c=C_GLOBAL, alpha=0.45, marker="o", linewidths=0, zorder=2, label="NON_FIRE: regional stratified")
        ax.scatter(loc["sample_lon"], loc["sample_lat"], s=11.0, c=C_LOCAL, alpha=0.68, marker="^", linewidths=0, zorder=3, label="NON_FIRE: local matched")
        ax.scatter(fire["sample_lon"], fire["sample_lat"], s=9.5, c=C_FIRE, alpha=0.78, marker="o", linewidths=0, zorder=4, label="FIRE (strict)")

        ax.set_xlim(140.4, 154.2)
        ax.set_ylim(-38.0, -27.7)
        ax.set_xticks([142, 146, 150, 154])
        ax.set_xticklabels(["142°E", "146°E", "150°E", "154°E"], fontsize=8.2)
        ax.set_yticks([-36, -32, -28])
        ax.set_yticklabels(["36°S", "32°S", "28°S"], fontsize=8.2)
        ax.set_title(f"({pl}) {yr}   n = {len(df):,} ({len(fire)} FIRE / {len(loc)} local / {len(reg)} reg.)", fontsize=9.4, fontweight="bold", pad=5)
        ax.grid(alpha=0.25, linestyle=":")

        # Add 200 km scale bar (~2.13 deg lon at 33S) and N arrow on panel (a)
        if idx_i == 0:
            ax.plot([141.2, 143.33], [-37.15, -37.15], color="#111111", lw=2.2, zorder=6)
            ax.text(142.26, -36.95, "200 km", ha="center", va="bottom", fontsize=7.8, fontweight="bold", zorder=6)
            ax.annotate("N", xy=(153.2, -28.4), xytext=(153.2, -29.8),
                        arrowprops=dict(arrowstyle="-|>", color="#111111", lw=1.3),
                        ha="center", va="center", fontsize=8.5, fontweight="bold", zorder=6)

    # Panel (f): Summary bar of annual cohort balance by source pool (clean, zero external Australia shapefile dependency)
    axf = axes_flat[5]
    axf.spines["top"].set_visible(False)
    axf.spines["right"].set_visible(False)
    x = np.arange(5)
    f_cnts, l_cnts, r_cnts = [], [], []
    for yr in years:
        s07 = pd.read_csv(rels[yr] / f"tensors/D2_S07_MASK_FIRST_SAMPLE_INDEX_{yr}.csv", low_memory=False)
        f_cnts.append(int((s07["source_pool"] == "INDEPENDENT_STRICT").sum()))
        l_cnts.append(int((s07["source_pool"] == "NEG_LOCAL_MATCHED").sum()))
        r_cnts.append(int((s07["source_pool"] == "NEG_GLOBAL_STRATIFIED").sum()))
    axf.bar(x, f_cnts, color=C_FIRE, label="FIRE (strict)")
    axf.bar(x, l_cnts, bottom=f_cnts, color=C_LOCAL, label="NON_FIRE: local matched")
    axf.bar(x, r_cnts, bottom=np.array(f_cnts) + np.array(l_cnts), color=C_GLOBAL, label="NON_FIRE: regional stratified")
    for i in range(5):
        tot = f_cnts[i] + l_cnts[i] + r_cnts[i]
        axf.text(i, tot + 35, f"{tot:,}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axf.set_xticks(x); axf.set_xticklabels(years)
    axf.set_ylim(0, max(np.array(f_cnts) + np.array(l_cnts) + np.array(r_cnts)) * 1.15)
    axf.set_ylabel("Tensor-ready samples")
    axf.set_title(f"(f) Five-year cohort inventory (Total n = {total_n:,})", fontsize=9.4, fontweight="bold", pad=5)
    axf.grid(axis="y", alpha=0.25)

    handles, leg_labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", ncol=3, frameon=False, fontsize=9.2, markerscale=1.8, bbox_to_anchor=(0.5, 0.01))
    plt.subplots_adjust(left=0.07, right=0.98, top=0.95, bottom=0.06, hspace=0.26, wspace=0.16)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT_FIG / f"Figure5_Annual_Spatial_Distribution_v3.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved Figure5_Annual_Spatial_Distribution_v3 (total n={total_n:,})", flush=True)


def make_figure6_retention(rels: dict[int, Path]):
    years = [2021, 2022, 2023, 2024, 2025]
    s05_n, s07_n, ret_pct = [], [], []
    for yr in years:
        s05 = pd.read_csv(rels[yr] / f"labels/D2_S05_FINAL_BINARY_MASTER_{yr}.csv", low_memory=False)
        s07 = pd.read_csv(rels[yr] / f"tensors/D2_S07_MASK_FIRST_SAMPLE_INDEX_{yr}.csv", low_memory=False)
        s05_n.append(len(s05))
        s07_n.append(len(s07))
        ret_pct.append(len(s07) / len(s05) * 100.0)

    # Monthly retention for 2025 (showing Oct-Nov H09 AWS archive gap!)
    s05_25 = pd.read_csv(rels[2025] / "labels/D2_S05_FINAL_BINARY_MASTER_2025.csv", low_memory=False)
    s07_25 = pd.read_csv(rels[2025] / "tensors/D2_S07_MASK_FIRST_SAMPLE_INDEX_2025.csv", low_memory=False)
    ready_ids = set(s07_25["sample_id"].astype(str))
    s05_25["is_ready"] = s05_25["sample_id"].astype(str).isin(ready_ids)
    m_ret = s05_25.groupby("reference_month")["is_ready"].agg(["count", "sum", "mean"]).reindex(range(1, 13))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.4, 7.2), dpi=300)
    plt.subplots_adjust(hspace=0.38)
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    x = np.arange(5)
    w = 0.34
    ax1.bar(x - w/2, s05_n, width=w, color="#94a3b8", label="Consolidated binary labels (S05)")
    ax1.bar(x + w/2, s07_n, width=w, color=C_LOCAL, label="Tensor-ready cohort (S07)")
    for i in range(5):
        ax1.text(i - w/2, s05_n[i] + 35, f"{s05_n[i]:,}", ha="center", va="bottom", fontsize=8.3)
        ax1.text(i + w/2, s07_n[i] + 35, f"{s07_n[i]:,}\n({ret_pct[i]:.1f}%)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0f4c45")
    ax1.set_xticks(x); ax1.set_xticklabels(years)
    ax1.set_ylim(0, max(s05_n) * 1.34)
    ax1.set_ylabel("Sample records")
    ax1.set_title("Annual label-to-ready sample retention (2021–2025)", fontweight="bold")
    ax1.legend(loc="upper left", ncol=2, frameon=False, fontsize=8.8)
    ax1.grid(axis="y", alpha=0.25)
    ax1.text(-0.08, 1.06, "a", transform=ax1.transAxes, fontsize=12, fontweight="bold")

    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    xm = np.arange(12)
    excl_pct = (1.0 - m_ret["mean"].fillna(1.0).to_numpy()) * 100.0
    ax2.plot(xm, excl_pct, "-o", color=C_FIRE, lw=2.2, ms=6, label="2025 samples excluded by temporal/archive gaps (%)")
    ax2.fill_between(xm, 0, excl_pct, color=C_FIRE, alpha=0.12)
    for i in [9, 10]:  # Oct, Nov
        ax2.annotate(f"{excl_pct[i]:.1f}%", (i, excl_pct[i]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold", color=C_FIRE)
    ax2.set_xticks(xm); ax2.set_xticklabels(months)
    ax2.set_ylim(0, max(excl_pct.max() * 1.25, 25))
    ax2.set_xlabel("Sample reference month in 2025")
    ax2.set_ylabel("Excluded labelled samples (%)")
    ax2.set_title("Monthly impact of 2025 Himawari-9 AWS archive gaps (Oct–Nov concentration)", fontweight="bold")
    ax2.legend(loc="upper left", frameon=False, fontsize=8.8)
    ax2.grid(axis="y", alpha=0.25)
    ax2.text(-0.08, 1.06, "b", transform=ax2.transAxes, fontsize=12, fontweight="bold")

    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT_FIG / f"Figure6_Observation_Availability_v3.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print("  Saved Figure6_Observation_Availability_v3.{png,pdf,svg}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["v2", "v3"], default="v3")
    args = parser.parse_args()
    rels = V3_RELS if args.dataset == "v3" else V2_RELS
    make_figure5_map(rels)
    make_figure6_retention(rels)
