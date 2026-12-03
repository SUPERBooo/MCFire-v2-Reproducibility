import os
"""
MCFire v3 Unified — Fixed S04 Negative Control Construction (2021, 2022, 2024, 2025)
Fixes:
  1. Pandas 3.0 timestamp unit bug in VIIRS exclusion (uses POSIX seconds via .timestamp(),
     100% unit-independent across Pandas 2.x ns and Pandas 3.x us).
  2. Regional control selection prioritizes EXACT_GROUP before BROAD_DOMAIN_FALLBACK,
     matching local control behavior.
  3. Writes all outputs into isolated MCFire_Dataset_v3_Unified without mutating any v2 files.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.neighbors import BallTree

sys.path.insert(0, r"<MCFIRE_DATA_ROOT>")
from src import negative_sampling as ns
from src.common import sha256_file, utc_now_iso, write_json

BASE = Path(os.environ.get("MCFIRE_DATA_ROOT", ".")).resolve()
V3_ROOT = BASE / "MCFire_Dataset_v3_Unified"
YEAR_DIRS = {
    2021: BASE / "MCFire_Dataset_v2_2021",
    2022: BASE / "MCFire_Dataset_v2_MultiYear",
    2024: BASE / "MCFire_Dataset_v2_2024",
    2025: BASE / "MCFire_Dataset_v2_2025",
}


def screen_against_viirs_fixed(
    proposals: pd.DataFrame,
    viirs_pixels: pd.DataFrame,
    cfg: dict,
    year: int,
) -> pd.DataFrame:
    scfg = cfg["s04"]
    projected_crs = str(scfg["projected_crs"])
    rules = list(scfg["fire_exclusion"]["rules"])

    p = proposals.copy()
    p["reference_time_utc"] = pd.to_datetime(p["reference_time_utc"], utc=True, errors="raise")

    v = viirs_pixels.copy()
    v["acquisition_time_utc"] = pd.to_datetime(v["acquisition_time_utc"], utc=True, errors="coerce")
    v = v.loc[v["acquisition_time_utc"].notna()].copy()
    vlon = pd.to_numeric(v["longitude"], errors="coerce").to_numpy(float)
    vlat = pd.to_numeric(v["latitude"], errors="coerce").to_numpy(float)
    valid = np.isfinite(vlon) & np.isfinite(vlat)
    v = v.loc[valid].reset_index(drop=True)
    vx, vy = ns._project_xy(vlon[valid], vlat[valid], projected_crs)
    tree = BallTree(np.column_stack([vx, vy]), metric="euclidean")

    max_radius_m = max(float(r["radius_km"]) * 1000.0 for r in rules)
    max_time_hours = max(float(r["time_hours"]) for r in rules)

    qxy = p[["candidate_x_m", "candidate_y_m"]].to_numpy(float)
    ind_arr, dist_arr = tree.query_radius(qxy, r=max_radius_m, return_distance=True, sort_results=True)

    # Unit-safe POSIX seconds (avoids Pandas 3.0 microsecond vs nanosecond bug)
    vt_s = np.fromiter((t.timestamp() for t in v["acquisition_time_utc"]), dtype=np.float64, count=len(v))
    pt_s = np.fromiter((t.timestamp() for t in p["reference_time_utc"]), dtype=np.float64, count=len(p))

    start_s = pd.Timestamp(f"{year}-01-01T00:00:00Z").timestamp() + max_time_hours * 3600.0
    end_s = pd.Timestamp(f"{year + 1}-01-01T00:00:00Z").timestamp() - max_time_hours * 3600.0
    edge_complete = (pt_s >= start_s) & (pt_s < end_s)

    pass_flags = np.ones(len(p), dtype=bool)
    reasons = np.full(len(p), "PASS", dtype=object)
    hit_counts = np.zeros(len(p), dtype=int)
    nearest_km = np.full(len(p), np.nan, dtype=float)
    nearest_dt_h = np.full(len(p), np.nan, dtype=float)

    for i in range(len(p)):
        if not edge_complete[i]:
            pass_flags[i] = False
            reasons[i] = "YEAR_EDGE_INCOMPLETE_VIIRS_EXCLUSION"
            continue

        inds = ind_arr[i]
        dists = dist_arr[i]
        if len(inds) == 0:
            continue

        dt_h = np.abs(vt_s[inds] - pt_s[i]) / 3600.0
        nearest_km[i] = float(dists[0] / 1000.0)
        nearest_dt_h[i] = float(dt_h[0])

        triggered: list[str] = []
        total_hits = 0
        for ridx, rule in enumerate(rules, start=1):
            radius_m = float(rule["radius_km"]) * 1000.0
            hours = float(rule["time_hours"])
            mask = (dists <= radius_m) & (dt_h <= hours)
            n = int(mask.sum())
            if n > 0:
                total_hits += n
                triggered.append(f"R{ridx}_{float(rule['radius_km']):g}KM_{hours:g}H")

        hit_counts[i] = total_hits
        if triggered:
            pass_flags[i] = False
            reasons[i] = "VIIRS_EXCLUSION:" + "+".join(triggered)

    p["s04_temporal_exclusion_complete"] = edge_complete
    p["s04_viirs_exclusion_pass"] = pass_flags
    p["s04_viirs_exclusion_reason"] = reasons
    p["s04_viirs_exclusion_hit_count"] = hit_counts
    p["s04_nearest_viirs_within_max_radius_km"] = nearest_km
    p["s04_nearest_viirs_within_max_radius_abs_dt_hours"] = nearest_dt_h
    return p


def select_global_exact_first(
    screened: pd.DataFrame,
    target: pd.DataFrame,
    cfg: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    gcfg = cfg["s04"]["global"]
    seed = int(cfg["s04"].get("random_seed", 42)) + 409
    grid_km = float(gcfg.get("spatial_grid_km", 25.0))
    grid_m = grid_km * 1000.0

    p = screened.copy()
    p["target_broad_landcover_domain"] = p["target_landcover_group"].map(ns._broad_landcover_domain)
    p["worldcover_broad_domain"] = p["worldcover_group"].map(ns._broad_landcover_domain)
    p["s04_landcover_exact_match"] = p["worldcover_group"].astype(str).eq(p["target_landcover_group"].astype(str))
    p["s04_landcover_broad_match"] = p["worldcover_broad_domain"].astype(str).eq(
        p["target_broad_landcover_domain"].astype(str)
    )
    p["s04_preselection_eligible"] = p["s04_viirs_exclusion_pass"] & (
        p["s04_landcover_exact_match"] | p["s04_landcover_broad_match"]
    )
    p["s04_selection_hash_rank"] = ns._stable_hash_rank(p["proposal_id"], seed)
    grid_x = pd.Series(np.floor(p["candidate_x_m"].to_numpy(dtype=float) / grid_m).astype(np.int64), index=p.index).astype(str)
    grid_y = pd.Series(np.floor(p["candidate_y_m"].to_numpy(dtype=float) / grid_m).astype(np.int64), index=p.index).astype(str)
    p["s04_spatial_grid_id"] = "G" + grid_x + "_" + grid_y

    selected_parts: list[pd.DataFrame] = []
    audit_rows: list[dict[str, Any]] = []

    for tr in target.itertuples(index=False):
        month = int(tr.target_reference_month)
        group = str(tr.target_landcover_group)
        need = int(tr.target_global_negative_count)
        sub_all = p.loc[
            p["target_reference_month"].eq(month) & p["target_landcover_group"].astype(str).eq(group)
        ].copy()
        sub = sub_all.loc[sub_all["s04_preselection_eligible"]].copy()
        sub["s04_landcover_match_level"] = np.where(
            sub["s04_landcover_exact_match"], "EXACT_GROUP", "BROAD_DOMAIN_FALLBACK"
        )
        # Prioritize EXACT_GROUP first, then deterministic hash rank
        exact_sub = sub.loc[sub["s04_landcover_exact_match"]].sort_values("s04_selection_hash_rank")
        broad_sub = sub.loc[~sub["s04_landcover_exact_match"]].sort_values("s04_selection_hash_rank")

        chosen_parts = []
        used_grids = set()
        # Pass 1: exact match, one per 25 km grid
        e1 = exact_sub.drop_duplicates("s04_spatial_grid_id", keep="first").head(need)
        if not e1.empty:
            chosen_parts.append(e1)
            used_grids.update(e1["s04_spatial_grid_id"].tolist())
        rem = need - sum(len(x) for x in chosen_parts)
        # Pass 2: remaining exact match
        if rem > 0:
            used_ids = set(pd.concat(chosen_parts)["proposal_id"]) if chosen_parts else set()
            e2 = exact_sub.loc[~exact_sub["proposal_id"].isin(used_ids)].head(rem)
            if not e2.empty:
                chosen_parts.append(e2)
                used_grids.update(e2["s04_spatial_grid_id"].tolist())
        rem = need - sum(len(x) for x in chosen_parts)
        # Pass 3: broad fallback (preferring unused 25 km grids first)
        if rem > 0 and not broad_sub.empty:
            b1 = broad_sub.loc[~broad_sub["s04_spatial_grid_id"].isin(used_grids)].drop_duplicates("s04_spatial_grid_id", keep="first").head(rem)
            if not b1.empty:
                chosen_parts.append(b1)
            rem = need - sum(len(x) for x in chosen_parts)
            if rem > 0:
                used_ids = set(pd.concat(chosen_parts)["proposal_id"]) if chosen_parts else set()
                b2 = broad_sub.loc[~broad_sub["proposal_id"].isin(used_ids)].head(rem)
                if not b2.empty:
                    chosen_parts.append(b2)

        chosen = pd.concat(chosen_parts, ignore_index=True) if chosen_parts else sub.iloc[0:0].copy()
        if not chosen.empty:
            chosen = chosen.head(need).copy()
            chosen["s04_selection_rank_within_stratum"] = np.arange(1, len(chosen) + 1)
            selected_parts.append(chosen)

        audit_rows.append({
            "target_reference_month": month,
            "target_landcover_group": group,
            "proposal_count": int(len(sub_all)),
            "viirs_pass_count": int(sub_all["s04_viirs_exclusion_pass"].sum()),
            "exact_landcover_match_count": int((sub_all["s04_viirs_exclusion_pass"] & sub_all["s04_landcover_exact_match"]).sum()),
            "target_count": need,
            "selected_count": int(len(chosen)),
            "selected_exact_count": int((chosen["s04_landcover_match_level"] == "EXACT_GROUP").sum()) if not chosen.empty else 0,
            "target_met": bool(len(chosen) >= need),
        })

    selected = pd.concat(selected_parts, ignore_index=True) if selected_parts else p.iloc[0:0].copy()
    return selected, pd.DataFrame(audit_rows)


def run_year(year: int) -> dict[str, Any]:
    t0 = time.time()
    src_root = YEAR_DIRS[year]
    cfg = yaml.safe_load((src_root / "config.yaml").read_text(encoding="utf-8"))
    out_dir = V3_ROOT / f"year_{year}" / "S04_NEGATIVE_SAMPLES"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy existing worldcover cache if present to avoid re-querying cached points
    old_cache = src_root / "data/intermediate/S04_NEGATIVE_SAMPLES/cache" / f"D2_S04_WORLDCOVER_PROPOSAL_CACHE_{year}.csv"
    new_cache_dir = out_dir / "cache"
    new_cache_dir.mkdir(parents=True, exist_ok=True)
    new_cache = new_cache_dir / f"D2_S04_WORLDCOVER_PROPOSAL_CACHE_{year}.csv"
    if old_cache.exists() and not new_cache.exists():
        import shutil
        shutil.copy2(old_cache, new_cache)

    s03_path = src_root / f"data/intermediate/S03_EVIDENCE_FUSION/D2_S03_INDEPENDENT_LABEL_MASTER_{year}.csv"
    viirs_path = src_root / f"data/intermediate/S01_VIIRS/D2_S01_VIIRS_PIXELS_{year}.csv"
    boundary_path = src_root / "data/reference/boundaries/NSW_ASGS2021_STE.geojson"

    s03 = pd.read_csv(s03_path, encoding="utf-8-sig", low_memory=False)
    pixels = pd.read_csv(viirs_path, encoding="utf-8-sig", low_memory=False)
    strict_mask = s03["s03_independent_label_tier"].eq("INDEPENDENT_STRICT") & ns._as_bool_series(s03["s03_positive_pool_eligible"])
    positives = s03.loc[strict_mask].copy().reset_index(drop=True)
    positives["reference_time_utc"] = pd.to_datetime(positives["reference_time_utc"], utc=True, errors="raise")
    positives["s04_target_landcover_group"] = positives["worldcover_mode_code"].map(ns._landcover_group)

    projected_crs = str(cfg["s04"]["projected_crs"])
    _, boundary_projected = ns._prepare_boundary_projected(boundary_path, projected_crs)

    print(f"\n========== [v3 S04 | {year}] anchors={len(positives)} | viirs={len(pixels):,} ==========", flush=True)
    local_prop = ns._generate_local_proposals(positives, boundary_projected, projected_crs, cfg, year)
    global_prop, global_target = ns._generate_global_proposals(positives, boundary_projected, projected_crs, cfg, year)
    proposals = pd.concat([local_prop, global_prop], ignore_index=True)

    print(f"  [{year}] Screening {len(proposals):,} proposals with unit-safe VIIRS exclusion...", flush=True)
    screened = screen_against_viirs_fixed(proposals, pixels, cfg, year)
    pass_sub = screened.loc[screened["s04_viirs_exclusion_pass"]].copy()
    print(f"  [{year}] VIIRS pass: {len(pass_sub):,} / {len(screened):,} ({len(pass_sub)/len(screened)*100:.1f}%) | max_dt_h={screened['s04_nearest_viirs_within_max_radius_abs_dt_hours'].max():.1f}h", flush=True)

    print(f"  [{year}] Querying WorldCover on GEE for {len(pass_sub):,} passing proposals...", flush=True)
    wc = ns._query_worldcover(pass_sub, out_dir, cfg, year)
    screened = screened.merge(
        wc[["proposal_id", "worldcover_mode_code", "worldcover_mode_name", "worldcover_group"]],
        how="left",
        on="proposal_id",
        validate="one_to_one",
    )
    screened["worldcover_mode_name"] = screened["worldcover_mode_name"].fillna("NOT_QUERIED")
    screened["worldcover_group"] = screened["worldcover_group"].fillna("NOT_QUERIED")

    local_sel, local_audit = ns._select_local(
        screened.loc[screened["negative_pool"].eq("NEG_LOCAL_MATCHED")], positives, cfg
    )
    global_sel, global_audit = select_global_exact_first(
        screened.loc[screened["negative_pool"].eq("NEG_GLOBAL_STRATIFIED")], global_target, cfg
    )
    local_sel, global_sel = ns._assign_control_ids(local_sel, global_sel, year, cfg)
    for frame in [local_sel, global_sel]:
        frame["s04_rule_version"] = "S04_v3_UNIT_SAFE_EXACT_FIRST"
        frame["s04_candidate_label"] = "CONTROL_NON_FIRE_CANDIDATE"
        frame["s04_binary_label"] = np.nan
        frame["s04_himawari_used"] = False

    master = pd.concat([local_sel, global_sel], ignore_index=True)

    # Save outputs
    screened.to_csv(out_dir / f"D2_S04_PROPOSAL_AUDIT_{year}.csv", index=False, encoding="utf-8-sig")
    local_sel.to_csv(out_dir / f"D2_S04_NEG_LOCAL_MATCHED_{year}.csv", index=False, encoding="utf-8-sig")
    global_sel.to_csv(out_dir / f"D2_S04_NEG_GLOBAL_STRATIFIED_{year}.csv", index=False, encoding="utf-8-sig")
    master.to_csv(out_dir / f"D2_S04_NEGATIVE_CANDIDATE_MASTER_{year}.csv", index=False, encoding="utf-8-sig")
    local_audit.to_csv(out_dir / f"D2_S04_LOCAL_ANCHOR_AUDIT_{year}.csv", index=False, encoding="utf-8-sig")
    global_audit.to_csv(out_dir / f"D2_S04_GLOBAL_STRATA_AUDIT_{year}.csv", index=False, encoding="utf-8-sig")

    loc_tgt = int(len(positives) * int(cfg["s04"]["local"]["negatives_per_positive"]))
    glb_tgt = int(global_target["target_global_negative_count"].sum())
    loc_cov = len(local_sel) / loc_tgt
    glb_cov = len(global_sel) / glb_tgt
    loc_exact = float((local_sel["s04_landcover_match_level"] == "EXACT_GROUP").mean()) if len(local_sel) else 0.0
    glb_exact = float((global_sel["s04_landcover_match_level"] == "EXACT_GROUP").mean()) if len(global_sel) else 0.0
    fire_crop = float((positives["s04_target_landcover_group"] == "CROPLAND").mean())
    loc_crop = float((local_sel["worldcover_group"] == "CROPLAND").mean())
    glb_crop = float((global_sel["worldcover_group"] == "CROPLAND").mean())

    summary = {
        "year": year,
        "generated_utc": utc_now_iso(),
        "rule_version": "S04_v3_UNIT_SAFE_EXACT_FIRST",
        "strict_positives": int(len(positives)),
        "total_proposals": int(len(screened)),
        "viirs_pass_proposals": int(len(pass_sub)),
        "viirs_pass_rate": round(len(pass_sub) / len(screened), 4),
        "max_nearest_dt_hours": round(float(screened["s04_nearest_viirs_within_max_radius_abs_dt_hours"].max()), 2),
        "local_target": loc_tgt,
        "local_selected": int(len(local_sel)),
        "local_coverage": round(loc_cov, 4),
        "local_exact_match_rate": round(loc_exact, 4),
        "global_target": glb_tgt,
        "global_selected": int(len(global_sel)),
        "global_coverage": round(glb_cov, 4),
        "global_exact_match_rate": round(glb_exact, 4),
        "combined_coverage": round((len(local_sel) + len(global_sel)) / (loc_tgt + glb_tgt), 4),
        "cropland_pct_fire": round(fire_crop * 100, 2),
        "cropland_pct_local": round(loc_crop * 100, 2),
        "cropland_pct_global": round(glb_crop * 100, 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    write_json(out_dir / f"D2_S04_V3_SUMMARY_{year}.json", summary)
    print(
        f"  [{year}] DONE in {summary['elapsed_s']}s | "
        f"Local={len(local_sel)}/{loc_tgt} ({loc_cov*100:.1f}%, exact={loc_exact*100:.1f}%) | "
        f"Global={len(global_sel)}/{glb_tgt} ({glb_cov*100:.1f}%, exact={glb_exact*100:.1f}%) | "
        f"Cropland%: FIRE={fire_crop*100:.1f}% Local={loc_crop*100:.1f}% Global={glb_crop*100:.1f}%",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    V3_ROOT.mkdir(parents=True, exist_ok=True)
    all_summaries = []
    for yr in [2021, 2022, 2024, 2025]:
        all_summaries.append(run_year(yr))
    write_json(V3_ROOT / "S04_V3_ALL_YEARS_SUMMARY.json", {"years": all_summaries})
    print("\n=== ALL 4 YEARS S04 V3 COMPLETE ===", flush=True)
    print(pd.DataFrame(all_summaries).to_string(index=False), flush=True)
