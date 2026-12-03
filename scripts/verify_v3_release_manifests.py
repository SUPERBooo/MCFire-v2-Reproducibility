import os
"""Generate CURRENT_FILE_MANIFEST.json for v3 annual releases (2021, 2022, 2024, 2025) and verify 5-year integrity."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

V3_ROOT = Path(os.environ.get("MCFIRE_V3_ROOT", ".")).resolve()
V2_2023_REL = Path(os.environ.get("MCFIRE_V3_ROOT", ".")).resolve() / "release/MCFire_Dataset_v3_2023_RELEASE"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run():
    summary = {}
    for yr in (2021, 2022, 2024, 2025):
        rel = V3_ROOT / f"release/MCFire_Dataset_v3_{yr}_RELEASE"
        lbl = pd.read_csv(rel / f"labels/D2_S05_FINAL_BINARY_MASTER_{yr}.csv", low_memory=False)
        idx = pd.read_csv(rel / f"tensors/D2_S07_MASK_FIRST_SAMPLE_INDEX_{yr}.csv", low_memory=False)
        spl = pd.read_csv(rel / f"splits/D2_S10_GROUP_AWARE_SPLIT_MASTER_{yr}.csv", low_memory=False)

        assert lbl["sample_id"].is_unique, f"[{yr}] duplicate S05 sample_id"
        assert idx["sample_id"].is_unique, f"[{yr}] duplicate S07 sample_id"
        assert spl["sample_id"].is_unique, f"[{yr}] duplicate S10 sample_id"
        assert set(idx["sample_id"]) == set(spl["sample_id"]), f"[{yr}] S07 vs S10 mismatch"
        assert set(idx["sample_id"]).issubset(set(lbl["sample_id"])), f"[{yr}] S07 not subset of S05"
        leak = int(spl.groupby("split_anchor_group_id")["split"].nunique().gt(1).sum())
        assert leak == 0, f"[{yr}] anchor group leakage = {leak}"

        # Build CURRENT_FILE_MANIFEST.json for all non-manifest files in release
        files_meta = []
        for p in sorted(rel.rglob("*")):
            if not p.is_file() or p.name == "CURRENT_FILE_MANIFEST.json":
                continue
            rpath = p.relative_to(rel).as_posix()
            files_meta.append({
                "relpath": rpath,
                "bytes": int(p.stat().st_size),
                "sha256": sha256_file(p),
            })

        manifest = {
            "release_version": f"MCFire_v3_{yr}",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "file_count": len(files_meta),
            "total_bytes": sum(f["bytes"] for f in files_meta),
            "ready_samples": len(spl),
            "cross_split_anchor_leakage": leak,
            "files": files_meta,
        }
        mf_path = rel / "CURRENT_FILE_MANIFEST.json"
        mf_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        summary[yr] = {
            "ready_samples": len(spl),
            "file_count": len(files_meta),
            "total_mb": round(manifest["total_bytes"] / 1e6, 2),
            "leakage": leak,
            "manifest_sha256": sha256_file(mf_path),
        }
        print(f"[Manifest {yr}] {summary[yr]}", flush=True)

    # Also verify manuscript DOCX SHA256
    docx_p = V3_ROOT / "manuscript/MCFire_ScientificData_v3_Polished.docx"
    docx_sha = sha256_file(docx_p)
    summary["manuscript_v3_docx"] = {
        "path": str(docx_p),
        "bytes": int(docx_p.stat().st_size),
        "sha256": docx_sha,
    }
    out_p = V3_ROOT / "V3_FINAL_RELEASE_AUDIT.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Manuscript DOCX SHA256: {docx_sha}", flush=True)
    print(f"Saved audit summary: {out_p}", flush=True)


if __name__ == "__main__":
    run()
