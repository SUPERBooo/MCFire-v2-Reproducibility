"""
MCFire v4.0.0 — Upload-Ready Zenodo & GitHub Release Packager
Creates MCFire_Dataset_v4_Unified/release_v4_upload_ready/ containing:
  A. Zenodo Dataset Deposit Files (CC BY 4.0; New Version of Concept DOI 10.5281/zenodo.23665897):
     1. MCFire_Dataset_v4_2021_RELEASE.tar.gz
     2. MCFire_Dataset_v4_2022_RELEASE.tar.gz
     3. MCFire_Dataset_v4_2023_RELEASE.tar.gz
     4. MCFire_Dataset_v4_2024_RELEASE.tar.gz
     5. MCFire_Dataset_v4_2025_RELEASE.tar.gz
     6. S2_OPTICAL_CONFIRMATION_EVIDENCE_3000.csv
     7. MCFire_v4_Auxiliary_Confusers_873.zip (873 ready 41x41 NPZs + manifests + README)
     8. MCFire_v4_Benchmarks_and_Diagnostics_Preview.zip (all verified hardening_v4 CSV/JSONs)
     9. README_ZENODO_V4.md
    10. SHA256SUMS.txt & CURRENT_FILE_MANIFEST.json

  B. GitHub Reproducibility Code Release (MIT; Tag v4.0.0 of SUPERBooo/MCFire-v2-Reproducibility):
     - github_v4_reproducibility/ directory AND MCFire_Reproducibility_v4.0.0_MIT.zip
       containing LICENSE (MIT), CITATION.cff, README.md, requirements.txt, scripts/*.py,
       notebooks/*.ipynb, and results_v4/ (lightweight verified summary CSV/JSONs).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
import time
import zipfile
from pathlib import Path

V4_ROOT = Path(r"E:\Fire\标签制作\MCFire_Dataset_v2\MCFire_Dataset_v4_Unified")
HARD_V4 = V4_ROOT / "hardening_v4"
BENCH_V4 = HARD_V4 / "benchmarks"
AUX_V4 = V4_ROOT / "auxiliary_confusers"
REL_SRC = V4_ROOT / "release"
OUT = V4_ROOT / "release_v4_upload_ready"
GH_DIR = OUT / "github_v4_reproducibility"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_annual_tarballs() -> list[Path]:
    tars = []
    for yr in [2021, 2022, 2023, 2024, 2025]:
        src_dir = REL_SRC / f"MCFire_Dataset_v4_{yr}_RELEASE"
        if not src_dir.exists():
            raise FileNotFoundError(f"Missing release dir: {src_dir}")
        tar_path = OUT / f"MCFire_Dataset_v4_{yr}_RELEASE.tar.gz"
        print(f"  Packing {tar_path.name} ...", flush=True)
        with tarfile.open(tar_path, "w:gz", compresslevel=1) as tf:
            tf.add(src_dir, arcname=src_dir.name)
        print(f"    -> {tar_path.stat().st_size / 1e6:.2f} MB", flush=True)
        tars.append(tar_path)
    return tars


def build_auxiliary_confusers_zip() -> Path:
    zpath = OUT / "MCFire_v4_Auxiliary_Confusers_873.zip"
    readme = (
        "# MCFire v4.0.0 — Isolated Auxiliary Confuser Evaluation Pack (873 Ready NPZs)\n\n"
        "This archive contains 873 tensor-ready 41 x 41 Himawari-8/9 thermal sequences sampled from the "
        "6,732 scientific-risk HELD VIIRS candidates (2021–2025): 434 RECURRENT_SOURCE (spatially persistent "
        "recurrent thermal sources without site-level ground attribution) and 439 LARGE_COMPLEX (prolonged or "
        "large-footprint fire complexes).\n\n"
        "## Strict Isolation Rule\n"
        "These sequences are intended strictly for out-of-distribution stress testing (Experiment E4b). "
        "Every NPZ carries `aux_label` and `hard_pool_flag = True`, has zero sample-ID overlap with the "
        "8,845 main-benchmark records, and MUST NOT be merged into main-benchmark training or test splits.\n"
    )
    print(f"  Packing {zpath.name} ...", flush=True)
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("README_AUXILIARY_CONFUSERS.md", readme)
        for fname in ["auxiliary_confusers_ready_index.csv", "auxiliary_confusers_manifest_1000.csv", "confuser_sampling_summary.json"]:
            fp = AUX_V4 / fname
            if fp.exists():
                zf.write(fp, arcname=fname)
        npz_files = sorted((AUX_V4 / "npz").glob("*.npz"))
        assert len(npz_files) == 873, f"Expected 873 aux NPZs, found {len(npz_files)}"
        for nf in npz_files:
            zf.write(nf, arcname=f"npz/{nf.name}")
    print(f"    -> {zpath.stat().st_size / 1e6:.2f} MB ({len(npz_files)} NPZs)", flush=True)
    return zpath


def build_benchmarks_preview_zip() -> Path:
    zpath = OUT / "MCFire_v4_Benchmarks_and_Diagnostics_Preview.zip"
    print(f"  Packing {zpath.name} ...", flush=True)
    skip_dirs = {"_cache", "saved_loyo_models", "external_modis"}
    added = 0
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(HARD_V4.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(HARD_V4)
            if any(part in skip_dirs for part in rel.parts):
                continue
            if p.name == "S2_OPTICAL_CONFIRMATION_EVIDENCE_3000.csv":
                continue  # uploaded standalone at top level of Zenodo deposit
            zf.write(p, arcname=str(rel).replace("\\", "/"))
            added += 1
    print(f"    -> {zpath.stat().st_size / 1e6:.2f} MB ({added} verified CSV/JSON files)", flush=True)
    return zpath


def build_zenodo_readme() -> Path:
    rpath = OUT / "README_ZENODO_V4.md"
    txt = """# MCFire Dataset v4.0.0: Multi-year Himawari-8/9 Geostationary Thermal Sequence Benchmark over New South Wales, Australia (2021–2025)

- **Version**: `4.0.0` (CC BY 4.0 International)
- **Permanent All-Versions Concept DOI**: `https://doi.org/10.5281/zenodo.23665897`
- **Companion Reproducibility Code (MIT)**: `https://github.com/SUPERBooo/MCFire-v2-Reproducibility` (tag `v4.0.0`; Concept DOI `https://doi.org/10.5281/zenodo.23672253`)

## What Is New in v4.0.0
1. **Zero-loss native `41 × 41` spatial tensors**: Exhaustive audit of all 8,845 ready sequences confirmed that every pixel within the 35 km geodesic extraction radius lies within `±14` rows and `±17` columns. Cropping to `41 × 41` (half-width 20 px) preserves 100% of valid pixels (0 lost), raises valid-pixel density from `10.24%` to `39.97%`, cuts compressed NPZ volume by `38.67%` (`0.850 GB`), and reduces uncompressed memory footprint by `74.35%` (`6.79 GB`).
2. **Per-slot solar & ECEF viewing geometry**: Every NPZ includes `solar_zenith_deg`, `solar_azimuth_deg`, and WGS-84 ECEF `satellite_zenith_deg` (`float32 [19]`; NSW VZA `33.82°–44.45°`, mean `38.52°`), plus `t = 0` geometry and `coverage_flag` (`FULL_ARCHIVE` vs `GAP_2025_OCT_NOV`) in annual split CSVs.
3. **Full 3,000-candidate Sentinel-2 optical evidence table**: `S2_OPTICAL_CONFIRMATION_EVIDENCE_3000.csv` (2.85 MB) documents pre/post dates, clear fractions, `dNBR`/`dNDVI`/`dMIRBI`, adaptive thresholds, connected area, and confirmation status for all 3,000 queued VIIRS candidates.
4. **Isolated 873-sequence auxiliary confuser pack**: `MCFire_v4_Auxiliary_Confusers_873.zip` provides 434 `RECURRENT_SOURCE` and 439 `LARGE_COMPLEX` sequences in identical `41 × 41` schema (`hard_pool_flag = True`, zero overlap with the 8,845 main benchmark) for out-of-distribution stress testing.
5. **Comprehensive validation tables**: `MCFire_v4_Benchmarks_and_Diagnostics_Preview.zip` bundles verified E1 (1,000-control S2 optical audit), E2 (B1/B2/B3 reference baselines), E3 (24-scan H8/H9 parallel-period radiometry, 3.54M pairs/band), E4a (lead-time & learning curves), E4b (confuser & threshold-free audit), 4-paradigm benchmarks (LR, LightGBM, 4D ST-CNN, 4D ST-Transformer), and external MODIS C6.1 comparison tables.

## Deposit Contents
- `MCFire_Dataset_v4_{2021..2025}_RELEASE.tar.gz` — Five annual release archives (`8,845` ready NPZs + labels, tensor indices, grouped splits, normalization stats, and SHA256 manifests).
- `S2_OPTICAL_CONFIRMATION_EVIDENCE_3000.csv` — Complete 3,000-candidate Sentinel-2 optical confirmation log.
- `MCFire_v4_Auxiliary_Confusers_873.zip` — Isolated auxiliary confuser stress-test pack (`873` ready NPZs).
- `MCFire_v4_Benchmarks_and_Diagnostics_Preview.zip` — Verified summary CSV/JSON validation tables.
- `SHA256SUMS.txt` & `CURRENT_FILE_MANIFEST.json` — Deposit checksums and file inventory.

## Quick Start
```python
import numpy as np, pandas as pd
splits = pd.read_csv("MCFire_Dataset_v4_2023_RELEASE/splits/D2_S10_GROUP_AWARE_SPLIT_MASTER_2023.csv")
z = np.load("MCFire_Dataset_v4_2023_RELEASE/tensors/samples/2023/V23_019644.npz", allow_pickle=False)
bt_k = z["bt_k"]                       # float32 [19, 3, 41, 41] in Kelvin (B07, B14, B15)
sza = z["solar_zenith_deg"]            # float32 [19]
vza = z["satellite_zenith_deg"]        # float32 [19]
valid = z["all_band_valid_mask"]       # bool [19, 41, 41]
```
"""
    rpath.write_text(txt, encoding="utf-8")
    return rpath


def build_github_reproducibility() -> Path:
    if GH_DIR.exists():
        shutil.rmtree(GH_DIR)
    (GH_DIR / "scripts").mkdir(parents=True, exist_ok=True)
    (GH_DIR / "notebooks").mkdir(parents=True, exist_ok=True)
    (GH_DIR / "results_v4").mkdir(parents=True, exist_ok=True)

    # 1. MIT LICENSE
    (GH_DIR / "LICENSE").write_text(
        "MIT License\n\nCopyright (c) 2026 MCFire Authors\n\n"
        "Permission is hereby granted, free of charge, to any person obtaining a copy\n"
        "of this software and associated documentation files (the \"Software\"), to deal\n"
        "in the Software without restriction, including without limitation the rights\n"
        "to use, copy, modify, merge, publish, distribute, sublicense, and/or sell\n"
        "copies of the Software, and to permit persons to whom the Software is\n"
        "furnished to do so, subject to the following conditions:\n\n"
        "The above copyright notice and this permission notice shall be included in all\n"
        "copies or substantial portions of the Software.\n\n"
        "THE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR\n"
        "IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,\n"
        "FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE\n"
        "AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER\n"
        "LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,\n"
        "OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE\n"
        "SOFTWARE.\n",
        encoding="utf-8",
    )

    # 2. CITATION.cff
    (GH_DIR / "CITATION.cff").write_text(
        "cff-version: 1.2.0\n"
        "title: \"MCFire v4 Public Reproducibility Code\"\n"
        "message: \"If you use this software or benchmark scripts, please cite the MCFire dataset and code release.\"\n"
        "type: software\n"
        "version: \"4.0.0\"\n"
        "date-released: \"2026-12-16\"\n"
        "license: MIT\n"
        "repository-code: \"https://github.com/SUPERBooo/MCFire-v2-Reproducibility\"\n"
        "identifiers:\n"
        "  - type: doi\n"
        "    value: \"10.5281/zenodo.23672253\"\n"
        "    description: \"All-versions Concept DOI for MCFire Reproducibility Code\"\n"
        "  - type: doi\n"
        "    value: \"10.5281/zenodo.23665897\"\n"
        "    description: \"All-versions Concept DOI for MCFire Dataset\"\n",
        encoding="utf-8",
    )

    # 3. requirements.txt
    (GH_DIR / "requirements.txt").write_text(
        "numpy>=1.26\npandas>=2.2\nscipy>=1.12\nscikit-learn>=1.4\nlightgbm>=4.3\n"
        "torch>=2.2\npyproj>=3.6\nshapely>=2.0\nmatplotlib>=3.8\nPillow>=10.0\n"
        "python-docx>=1.1\nboto3>=1.34\nearthengine-api>=0.1.400\n",
        encoding="utf-8",
    )

    # 4. README.md
    (GH_DIR / "README.md").write_text(
        "# MCFire v4.0.0 — Reproducibility Code & Validation Suite\n\n"
        "Official reproduction code for **MCFire: a 10-minute Himawari-8/9 thermal sequence benchmark for fire discrimination in New South Wales** "
        "(Dataset Concept DOI: `https://doi.org/10.5281/zenodo.23665897`, Code Concept DOI: `https://doi.org/10.5281/zenodo.23672253`).\n\n"
        "## Repository Layout\n"
        "- `scripts/` — End-to-end V4 release builder (`run_v4_task2_build_release.py`), E1 GEE 1,000-control optical audit (`run_v4_task3_e1_control_s2_audit.py`), "
        "E3 parallel H8/H9 radiometry (`run_v4_task4_e3_h8_h9_radiometry.py`), E2 B1/B2/B3 baselines (`run_v4_task1_e2_baselines.py`), "
        "4-paradigm models & benchmarks (`v4_models.py`, `run_v4_task2_four_paradigms.py`), E4a lead-time & learning curves (`run_v4_task3_e4a_curves.py`), "
        "E4b confuser & threshold-free audit (`run_v4_task4_e4b_eval.py`, `run_v4_task0_e4b_threshold_free.py`), MODIS C6.1 external validation (`run_v4_task5_modis_eval.py`), "
        "all 9 publication figures (`build_v4_all_9_figures.py`), and automated submission verifier (`verify_v4_submission.py`).\n"
        "- `notebooks/` — Google Colab streaming HSD extractor for auxiliary confuser sequences (`MCFire_v4_E4b_Confusers_Colab.ipynb`).\n"
        "- `results_v4/` — Verified summary CSV and JSON tables supporting Tables 3–8, Supplementary Tables S1–S5, and Figures 1–9.\n\n"
        "## License\n"
        "Code is released under the **MIT License**; MCFire Dataset v4.0.0 is released under **CC BY 4.0**.\n",
        encoding="utf-8",
    )

    # 5. Copy all V4 Python scripts
    py_cnt = 0
    for pyf in sorted(V4_ROOT.glob("*.py")):
        shutil.copy2(pyf, GH_DIR / "scripts" / pyf.name)
        py_cnt += 1

    # 6. Copy notebooks
    nb_src = AUX_V4 / "MCFire_v4_E4b_Confusers_Colab.ipynb"
    if nb_src.exists():
        shutil.copy2(nb_src, GH_DIR / "notebooks" / nb_src.name)

    # 7. Copy lightweight verified summary CSV/JSONs (<= 5 MB each, excluding raw prediction dumps & caches)
    skip_dirs = {"_cache", "saved_loyo_models", "external_modis"}
    skip_large = {"v4_pooled_test_predictions.csv", "v4_loyo_pooled_predictions.csv", "S2_OPTICAL_CONFIRMATION_EVIDENCE_3000.csv"}
    res_cnt = 0
    for p in sorted(HARD_V4.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(HARD_V4)
        if any(part in skip_dirs for part in rel.parts) or p.name in skip_large:
            continue
        dst = GH_DIR / "results_v4" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        res_cnt += 1

    # 8. Zip GitHub release asset
    gh_zip = OUT / "MCFire_Reproducibility_v4.0.0_MIT.zip"
    with zipfile.ZipFile(gh_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(GH_DIR.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=str(p.relative_to(GH_DIR)).replace("\\", "/"))
    print(f"  Built GitHub v4.0.0 package: {py_cnt} scripts, {res_cnt} summary tables -> {gh_zip.name} ({gh_zip.stat().st_size/1e6:.2f} MB)", flush=True)
    return gh_zip


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    print("=== Packaging MCFire v4.0.0 Upload-Ready Zenodo & GitHub Releases ===", flush=True)

    # 1. Annual tar.gz archives
    zenodo_files = build_annual_tarballs()

    # 2. Standalone 3,000-candidate S2 optical evidence CSV
    s2_dst = OUT / "S2_OPTICAL_CONFIRMATION_EVIDENCE_3000.csv"
    shutil.copy2(HARD_V4 / "S2_OPTICAL_CONFIRMATION_EVIDENCE_3000.csv", s2_dst)
    zenodo_files.append(s2_dst)

    # 3. Auxiliary confusers 873 ZIP
    zenodo_files.append(build_auxiliary_confusers_zip())

    # 4. Benchmarks & diagnostics preview ZIP
    zenodo_files.append(build_benchmarks_preview_zip())

    # 5. Zenodo README
    zenodo_files.append(build_zenodo_readme())

    # 6. GitHub reproducibility directory & MIT ZIP (separate from Zenodo deposit manifest!)
    gh_zip = build_github_reproducibility()

    # 7. SHA256SUMS.txt & CURRENT_FILE_MANIFEST.json for Zenodo deposit
    manifest_entries = []
    sha_lines = []
    for fp in zenodo_files:
        digest = sha256_file(fp)
        sz = fp.stat().st_size
        sha_lines.append(f"{digest}  {fp.name}")
        manifest_entries.append({
            "filename": fp.name,
            "size_bytes": sz,
            "size_mb": round(sz / 1e6, 3),
            "sha256": digest,
        })

    sha_path = OUT / "SHA256SUMS.txt"
    sha_path.write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    man_path = OUT / "CURRENT_FILE_MANIFEST.json"
    man_obj = {
        "dataset": "MCFire Dataset v4.0.0",
        "version": "4.0.0",
        "license": "CC BY 4.0",
        "concept_doi": "10.5281/zenodo.23665897",
        "zenodo_deposit_files": manifest_entries,
        "total_zenodo_deposit_gb": round(sum(e["size_bytes"] for e in manifest_entries) / 1e9, 4),
        "github_code_release_zip": {
            "filename": gh_zip.name,
            "license": "MIT",
            "size_bytes": gh_zip.stat().st_size,
            "size_mb": round(gh_zip.stat().st_size / 1e6, 3),
            "sha256": sha256_file(gh_zip),
        },
    }
    man_path.write_text(json.dumps(man_obj, indent=2), encoding="utf-8")

    print(f"=== COMPLETE in {time.time()-t0:.1f}s | Zenodo deposit total = {man_obj['total_zenodo_deposit_gb']:.4f} GB -> {OUT} ===", flush=True)
    for e in manifest_entries:
        print(f"  [Zenodo] {e['filename']:50s} {e['size_mb']:8.2f} MB | {e['sha256'][:16]}...")
    g = man_obj["github_code_release_zip"]
    print(f"  [GitHub] {g['filename']:50s} {g['size_mb']:8.2f} MB | {g['sha256'][:16]}...")


if __name__ == "__main__":
    main()
