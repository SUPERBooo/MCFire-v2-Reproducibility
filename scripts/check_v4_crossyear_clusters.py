from __future__ import annotations

import json
import math
from pathlib import Path
import pandas as pd

V4_ROOT = Path(r"E:\Fire\标签制作\MCFire_Dataset_v2\MCFire_Dataset_v4_Unified")
REL_DIR = V4_ROOT / "release"
HARD_V4 = V4_ROOT / "hardening_v4"


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(min(1.0, a)))


def main():
    frames = []
    for yr in [2021, 2022, 2023, 2024, 2025]:
        rdir = REL_DIR / f"MCFire_Dataset_v4_{yr}_RELEASE"
        s10 = list((rdir / "splits").glob("D2_S10_*.csv"))[0]
        s05 = list((rdir / "labels").glob("D2_S05_*.csv"))[0]
        df = pd.read_csv(s10, low_memory=False)
        df_s05 = pd.read_csv(s05, low_memory=False)
        lat_c = next(c for c in ["sample_lat", "center_lat", "lat", "latitude"] if c in df_s05.columns)
        lon_c = next(c for c in ["sample_lon", "center_lon", "lon", "longitude"] if c in df_s05.columns)
        df = df.merge(df_s05[["sample_id", lat_c, lon_c]].rename(columns={lat_c: "sample_lat", lon_c: "sample_lon"}), on="sample_id", how="left")
        df["release_year"] = yr
        frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)
    fires = all_df[all_df["binary_label"] == 1].copy()
    fires["ref_dt"] = pd.to_datetime(fires["reference_time_utc"], utc=True)

    lat_col = next(c for c in ["sample_lat", "center_lat", "lat", "latitude"] if c in fires.columns)
    lon_col = next(c for c in ["sample_lon", "center_lon", "lon", "longitude"] if c in fires.columns)
    split_col = next((c for c in ["split", "dataset_split"] if c in fires.columns), None)

    report = {
        "total_ready_fires": int(len(fires)),
        "thresholds": {},
    }

    for col, label in [
        ("unique_fire_cluster_id_5km_72h", "5km_72h"),
        ("unique_fire_cluster_id_10km_168h", "10km_168h"),
    ]:
        annual_counts = {}
        for yr in [2021, 2022, 2023, 2024, 2025]:
            sub = fires[fires["release_year"] == yr]
            annual_counts[str(yr)] = int(sub[col].nunique())
        sum_annual = sum(annual_counts.values())
        global_unique = int(fires[col].nunique())
        diff = sum_annual - global_unique

        cross_year_clusters = []
        for cid, grp in fires.groupby(col):
            yrs = sorted(grp["release_year"].unique().tolist())
            if len(yrs) > 1:
                grp_s = grp.sort_values("ref_dt")
                events = []
                for _, r in grp_s.iterrows():
                    events.append({
                        "sample_id": str(r["sample_id"]),
                        "release_year": int(r["release_year"]),
                        "reference_time_utc": str(r["reference_time_utc"]),
                        "lat": round(float(r[lat_col]), 6),
                        "lon": round(float(r[lon_col]), 6),
                        "split": str(r[split_col]) if split_col else "",
                    })
                # Pairwise max/min distance and time span
                dists = []
                for i in range(len(events)):
                    for j in range(i + 1, len(events)):
                        dists.append(haversine_km(events[i]["lat"], events[i]["lon"], events[j]["lat"], events[j]["lon"]))
                dt_hours = (grp_s["ref_dt"].iloc[-1] - grp_s["ref_dt"].iloc[0]).total_seconds() / 3600.0
                cross_year_clusters.append({
                    "cluster_id": str(cid),
                    "years_spanned": yrs,
                    "n_events": int(len(grp_s)),
                    "pairwise_distance_km": [round(d, 3) for d in dists],
                    "time_span_hours": round(float(dt_hours), 3),
                    "events": events,
                })

        report["thresholds"][label] = {
            "column": col,
            "annual_unique_counts": annual_counts,
            "sum_of_annual_counts": int(sum_annual),
            "global_5yr_unique_count": int(global_unique),
            "difference_sum_minus_global": int(diff),
            "cross_year_cluster_count": int(len(cross_year_clusters)),
            "cross_year_clusters": cross_year_clusters,
            "explained_exactly_by_cross_year_boundary": bool(
                diff == sum(len(c["years_spanned"]) - 1 for c in cross_year_clusters)
            ),
        }

    out_path = HARD_V4 / "v4_unique_fire_clusters_crossyear_audit.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
