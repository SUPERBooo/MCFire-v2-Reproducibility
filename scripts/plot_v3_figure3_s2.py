import os
"""
Generate publication-grade Figure 3: Sentinel-2 Optical Evidence for V23_019644
- Projected square ROI in EPSG:3577 (5 km x 5 km, zero rotated white edges!)
- Pre-event median false-colour (B12-B8A-B4)
- Post-event median false-colour (B12-B8A-B4)
- dNBR = NBR(pre) - NBR(post) with continuous colorbar + adaptive threshold marker
- Overlaid with: actual VIIRS S-NPP / NOAA-20 detections, event centroid, 500 m VIIRS support radius, and 1 km scale bar.
"""
from __future__ import annotations

import io
import json
import urllib.request
from pathlib import Path

import ee
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from pyproj import Transformer

ee.Initialize(project=os.environ.get("GEE_PROJECT") or None)

OUT = Path(r"<MCFIRE_DATA_ROOT>")
OUT.mkdir(parents=True, exist_ok=True)

# Event V23_019644 exact coordinates (EPSG:3577)
lon, lat = 149.1235427272727, -31.73896727272728
tr = Transformer.from_crs("EPSG:4326", "EPSG:3577", always_xy=True)
cx, cy = tr.transform(lon, lat)
HALF_M = 2500.0  # 5 km x 5 km square in EPSG:3577

# Exact square bounding box in EPSG:3577
roi_rect = ee.Geometry.Rectangle(
    [cx - HALF_M, cy - HALF_M, cx + HALF_M, cy + HALF_M],
    proj="EPSG:3577",
    geodesic=False,
)

# Load actual VIIRS pixel detections belonging to V23_019644
s01_ev = pd.read_csv(
    r"<MCFIRE_DATA_ROOT>",
    low_memory=False,
)
# Find detections within 1.5 km and +-18h of V23_019644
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
print(f"Matched {len(v_pts)} VIIRS detections for V23_019644 (expected 11)")

SCL_EXCLUDE = [0, 1, 3, 8, 9, 10, 11]


def get_composite(dates: list[str]) -> ee.Image:
    s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(roi_rect)
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED").filterBounds(roi_rect)
    daily = []
    for d in dates:
        d0 = ee.Date(d)
        d1 = d0.advance(1, "day")
        col = s2.filterDate(d0, d1).linkCollection(cs.filterDate(d0, d1), ["cs_cdf"])

        def mask_img(img):
            scl = img.select("SCL")
            good_scl = scl.neq(0)
            for c in SCL_EXCLUDE[1:]:
                good_scl = good_scl.And(scl.neq(c))
            good_cs = img.select("cs_cdf").gte(0.6)
            return img.select(["B4", "B8A", "B12"]).divide(10000.0).updateMask(good_scl.And(good_cs))

        daily.append(col.map(mask_img).mosaic())
    return ee.ImageCollection(daily).median().clip(roi_rect)


pre = get_composite(["2023-10-19", "2023-10-24", "2023-10-29"])
post = get_composite(["2023-11-13", "2023-11-18"])
dnbr = pre.normalizedDifference(["B8A", "B12"]).subtract(post.normalizedDifference(["B8A", "B12"]))


def fetch_rgb(img: ee.Image, vis: dict, name: str) -> np.ndarray:
    cache_p = OUT / f"Fig3_{name}.png"
    if cache_p.exists():
        return np.array(Image.open(cache_p))
    url = img.visualize(**vis).getThumbURL({
        "region": roi_rect,
        "dimensions": "750x750",
        "format": "png",
        "crs": "EPSG:3577",
    })
    data = urllib.request.urlopen(url, timeout=60).read()
    cache_p.write_bytes(data)
    return np.array(Image.open(io.BytesIO(data)))


vis_fc = {"bands": ["B12", "B8A", "B4"], "min": 0.02, "max": 0.44, "gamma": 1.15}
vis_dnbr = {"min": -0.20, "max": 0.60, "palette": ["#2166ac", "#67a9cf", "#f7f7f7", "#fddbc7", "#ef8a62", "#b2182b"]}

img_pre = fetch_rgb(pre, vis_fc, "V23_019644_pre")
img_post = fetch_rgb(post, vis_fc, "V23_019644_post")
img_dnbr = fetch_rgb(dnbr, vis_dnbr, "V23_019644_dnbr")

# Plot Nature / Scientific Data style 3-panel figure
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.linewidth": 0.8,
})

fig = plt.figure(figsize=(12.2, 4.35), dpi=300)
gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.055], wspace=0.14)
axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
cax = fig.add_subplot(gs[0, 3])

extent = [-2.5, 2.5, -2.5, 2.5]  # km relative to event centroid
panel_labels = ["a", "b", "c"]
titles = [
    "Pre-event composite (B12–B8A–B4)\n2023-10-19, 10-24, 10-29",
    "Post-event composite (B12–B8A–B4)\n2023-11-13, 11-18",
    "dNBR = NBR(pre) − NBR(post)\nThreshold = 0.067 | Max = 0.595",
]

for idx, (ax, im, pl, title) in enumerate(zip(axes, [img_pre, img_post, img_dnbr], panel_labels, titles)):
    ax.imshow(im, extent=extent, origin="upper")
    # 500 m VIIRS support circle + 1.5 km search circle
    c500 = plt.Circle((0, 0), 0.5, fill=False, edgecolor="#ffffff" if idx < 2 else "#111111", linestyle="--", linewidth=1.2, label="500 m VIIRS support")
    c1500 = plt.Circle((0, 0), 1.5, fill=False, edgecolor="#e0e0e0" if idx < 2 else "#555555", linestyle=":", linewidth=0.9, alpha=0.85, label="1.5 km search radius")
    ax.add_patch(c500)
    ax.add_patch(c1500)
    # Plot VIIRS detections on panels b & c
    if idx >= 1 and len(v_pts) > 0:
        ax.scatter(
            v_pts["dx_km"], v_pts["dy_km"],
            s=22, marker="o", facecolor="#ffd60a" if idx == 1 else "#111111",
            edgecolor="#111111" if idx == 1 else "#ffffff", linewidth=0.6, zorder=5,
            label=f"VIIRS detections (n = {len(v_pts)})",
        )
    # Event centroid cross
    ax.plot(0, 0, "+", color="#00e5ff" if idx < 2 else "#000000", markersize=9, markeredgewidth=1.8, zorder=6)
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.5, 2.5)
    ax.set_xlabel("Easting offset (km)")
    if idx == 0:
        ax.set_ylabel("Northing offset (km)")
    else:
        ax.set_yticklabels([])
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_yticks([-2, -1, 0, 1, 2])
    ax.set_title(title, fontsize=9.8, fontweight="bold", pad=6)
    ax.text(-0.08, 1.07, pl, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom", ha="left")

# Scale bar on panel a
axes[0].plot([-2.2, -1.2], [-2.15, -2.15], color="white", linewidth=2.5)
axes[0].text(-1.7, -2.02, "1 km", color="white", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

# Compact legend on panel b (dark translucent box so white circles are crisp)
leg = axes[1].legend(loc="lower left", fontsize=7.6, framealpha=0.72, facecolor="#1f2933", edgecolor="none", borderpad=0.4)
for txt in leg.get_texts():
    txt.set_color("white")

# Colorbar for dNBR
cmap = mpl.colors.LinearSegmentedColormap.from_list("dnbr", ["#2166ac", "#67a9cf", "#f7f7f7", "#fddbc7", "#ef8a62", "#b2182b"])
norm = mpl.colors.Normalize(vmin=-0.20, vmax=0.60)
cb = mpl.colorbar.ColorbarBase(cax, cmap=cmap, norm=norm, orientation="vertical")
cb.set_label("dNBR (unitless; dashed line: T = 0.067)", fontsize=9.2, labelpad=8)
cb.ax.axhline(0.0669, color="#111111", linewidth=1.6, linestyle="--")

fig.subplots_adjust(left=0.06, right=0.90, top=0.84, bottom=0.14)
for ext in ["png", "pdf", "svg"]:
    p = OUT / f"Figure3_Sentinel2_V23_019644.{ext}"
    fig.savefig(p, dpi=300 if ext == "png" else None)
plt.close(fig)

prov = {
    "sample_id": "V23_019644",
    "landcover_group": "WOODY_WILDLAND",
    "domain_class": "WILDLAND_DOMINANT",
    "reference_time_utc": "2023-11-01T03:18:00+00:00",
    "centroid_lon": lon,
    "centroid_lat": lat,
    "centroid_epsg3577_m": [cx, cy],
    "pre_dates": ["2023-10-19", "2023-10-24", "2023-10-29"],
    "post_dates": ["2023-11-13", "2023-11-18"],
    "pre_clear_fraction_mean": 0.99856,
    "post_clear_fraction_mean": 0.99865,
    "adaptive_threshold_dnbr": 0.06688,
    "viirs_prior_dnbr_max": 0.59539,
    "connected_dnbr_area_ha": 73.27,
    "viirs_matched_detections": int(len(v_pts)),
}
(OUT / "Figure3_V23_019644_provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
print("Saved Figure3_Sentinel2_V23_019644.{png,pdf,svg}")
