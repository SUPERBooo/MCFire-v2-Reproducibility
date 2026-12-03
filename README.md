# MCFire v3 Reproducibility Code (2021–2025)

Official public reproducibility repository for **MCFire v3**: a multi-year (2021–2025) Himawari-8/9 AHI geostationary brightness-temperature sequence dataset for event-window wildfire detection over New South Wales, Australia.

- **Dataset Archive (Zenodo v3.0.0, CC BY 4.0)**: https://doi.org/10.5281/zenodo.24786317 (Concept DOI for all versions: https://doi.org/10.5281/zenodo.23665897)
- **Code License**: MIT (`Copyright (c) 2026 Bo Ru`)

## Highlights of v3.0.0
- **Unit-Safe Control Sampling (`scripts/run_v3_s04_controls.py`)**: Uses explicit POSIX-second timestamps (`±24 h / 10 km` and `±168 h / 5 km`) with exact-match-first WorldCover land-cover stratification, achieving 96.0%–97.7% control coverage and 1:1 cropland balance across all five years (**9,646** labels → **8,845** ready NPZ tensors).
- **Cloud-Ready HSD Streaming (`notebooks/MCFire_v3_Colab_Extractor.ipynb`)**: Native full-disk Himawari-8/9 R20 calibration (`src/hsd_core.py`) directly from NOAA AWS public buckets (`noaa-himawari8`, `noaa-himawari9`) with automatic checkpointing.
- **Unified S08/S09 Copernicus DEM Audit (`scripts/run_v3_s08_s09_dem.py`)**: Consistent thermal-onset and Copernicus DEM GLO-90 parallax screening across 2021–2025.
- **Multi-Paradigm Zero-Leakage Benchmarks (`scripts/run_v3_benchmarks.py`)**:
  - Within-year TEST (5-yr mean, *n* = 1,309): `LightGBM` ROC-AUC **0.8176** (AP 0.6683) | `LR (FUSION74)` **0.7968** | `4D ST-CNN` **0.7841**.
  - Leave-One-Year-Out (LOYO, 5-yr mean): **9-ch physics-informed `MaskAwareSTCNN` 0.8783** (AP 0.7678, MCC 0.5531) > `LightGBM` 0.8485 > `LR` 0.7991.
  - Cross-Sensor Transfer (`H08 ↔ H09`, no recalibration): `H08 → H09` up to **0.8308**; `H09 → H08` up to **0.8721** (`MaskAwareSTCNN`).
- **Publication Figures (`scripts/plot_v3_*.py`)**: End-to-end scripts for Figures 1 and 3–8 (300 DPI PNG + vector PDF/SVG).

## Quick Start
```bash
pip install -r requirements.txt

# Point to the directory containing the extracted MCFire_Dataset_v3_202X_RELEASE folders
export MCFIRE_V3_ROOT=/path/to/MCFire_v3
export GEE_PROJECT=your-gee-project-id   # only needed for S04 / S09 GEE queries

# 1. Verify release integrity & zero cross-split anchor leakage
python scripts/verify_v3_release_manifests.py

# 2. Reproduce full multi-paradigm benchmarks (GPU recommended for MaskAwareSTCNN)
python scripts/run_v3_benchmarks.py --dataset v3

# 3. Reproduce publication figures
python scripts/plot_v3_figures_1_4_7_8.py --dataset v3
python scripts/plot_v3_figures_5_6.py --dataset v3
```

## Verified Reference Results
Pre-computed v3 benchmark CSVs and five-year audit summaries are included under `results_v3/` for immediate verification against manuscript Tables 6–10.
