import os
"""Build canonical v3 S10 group-aware splits (merging unified S08/S09 DEM diagnostics) and TRAIN-only S11 normalization stats."""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

V3_ROOT = Path(os.environ.get("MCFIRE_V3_ROOT", ".")).resolve()
sys.path.insert(0, str(V3_ROOT))
import run_v3_benchmarks as b


def band_sums_one(npz_path: Path):
    with np.load(npz_path, allow_pickle=False) as z:
        bt = np.asarray(z["bt_k"], dtype=np.float64)  # [19, 3, 81, 81]
        out = []
        for bi in range(3):
            v = bt[:, bi]
            m = np.isfinite(v)
            vals = v[m]
            out.append((int(vals.size), float(vals.sum()), float((vals * vals).sum())))
    return out


def build_all():
    s0809_dir = V3_ROOT / "s08_s09_unified"
    for yr in (2021, 2022, 2024, 2025):
        rel = b.V3_RELS[yr]
        lbl = pd.read_csv(rel / f"labels/D2_S05_FINAL_BINARY_MASTER_{yr}.csv", low_memory=False)
        idx = pd.read_csv(rel / f"tensors/D2_S07_MASK_FIRST_SAMPLE_INDEX_{yr}.csv", low_memory=False)
        df = idx.merge(lbl, on="sample_id", suffixes=("", "_lbl"))
        df["split"] = b.make_group_aware_splits(df, seed=b.SEED)

        # Verify zero duplicate IDs and zero cross-split anchor-group leakage
        assert df["sample_id"].is_unique, f"[{yr}] duplicate sample_id!"
        n_leak = int(df.groupby("split_anchor_group_id")["split"].nunique().gt(1).sum())
        assert n_leak == 0, f"[{yr}] cross-split anchor leakage = {n_leak}!"

        # Merge unified S08/S09 Copernicus DEM diagnostics if present
        diag_p = s0809_dir / f"S08_S09_UNIFIED_{yr}.csv"
        diag_cols = [
            "candidate_onset_detected", "persistent_onset_detected",
            "possible_spatial_mismatch", "possible_parallax_risk",
            "elevation_m", "local_relief_m", "view_zenith_angle_deg", "terrain_parallax_proxy_km",
        ]
        if diag_p.exists():
            diag = pd.read_csv(diag_p, low_memory=False)
            keep_d = ["sample_id"] + [c for c in diag_cols if c in diag.columns]
            df = df.merge(diag[keep_d], on="sample_id", how="left")

        cols = [
            "sample_id", "split_anchor_group_id", "final_label", "binary_label",
            "source_pool", "reference_time_utc", "reference_month", "split",
            "tensor_file", "tensor_relpath", "tensor_sha256",
            "valid_slots", "missing_slots",
            "core_all_band_valid_pixels", "background_all_band_valid_pixels",
            "tensor_bytes", "source_fingerprint_sha256",
        ] + [c for c in diag_cols if c in df.columns]
        cols = [c for c in cols if c in df.columns]

        sp = rel / f"splits/D2_S10_GROUP_AWARE_SPLIT_MASTER_{yr}.csv"
        sp.parent.mkdir(parents=True, exist_ok=True)
        df[cols].to_csv(sp, index=False, encoding="utf-8-sig")

        # Compute strictly TRAIN-only per-band normalization statistics (S11)
        tr_df = df[df["split"] == "TRAIN"]
        paths = [rel / str(r.tensor_relpath) for r in tr_df.itertuples(index=False)]
        tot_n = [0, 0, 0]
        tot_s = [0.0, 0.0, 0.0]
        tot_sq = [0.0, 0.0, 0.0]
        with ThreadPoolExecutor(max_workers=8) as ex:
            for res in ex.map(band_sums_one, paths):
                for bi in range(3):
                    tot_n[bi] += res[bi][0]
                    tot_s[bi] += res[bi][1]
                    tot_sq[bi] += res[bi][2]
        band_stats = {}
        for bi, bname in enumerate(["B07", "B14", "B15"]):
            n = tot_n[bi]
            mean_k = tot_s[bi] / n
            var_k = max(0.0, tot_sq[bi] / n - mean_k * mean_k)
            band_stats[bname] = {
                "finite_pixels": n,
                "mean_k": round(mean_k, 6),
                "std_population_k": round(float(np.sqrt(var_k)), 6),
            }
        s11 = {
            "year": yr,
            "schema_version": "S11_v3_UNIFIED",
            "train_samples": int(len(tr_df)),
            "band_stats": band_stats,
        }
        s11_p = rel / f"splits/D2_S11_TRAIN_NORMALIZATION_STATS_{yr}.json"
        s11_p.write_text(json.dumps(s11, indent=2), encoding="utf-8")
        print(
            f"[S10/S11 {yr}] n={len(df)} splits={df['split'].value_counts().to_dict()} "
            f"leak={n_leak} | B07={band_stats['B07']['mean_k']:.2f}K B14={band_stats['B14']['mean_k']:.2f}K",
            flush=True,
        )


if __name__ == "__main__":
    build_all()
