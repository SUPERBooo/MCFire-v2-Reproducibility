# MCFire v4.0.0 — Reproducibility Code & Validation Suite

Official reproduction code for **MCFire: a 10-minute Himawari-8/9 thermal sequence benchmark for fire discrimination in New South Wales** (Dataset Concept DOI: `https://doi.org/10.5281/zenodo.23665897`, Code Concept DOI: `https://doi.org/10.5281/zenodo.23672253`).

## Repository Layout
- `scripts/` — End-to-end V4 release builder (`run_v4_task2_build_release.py`), E1 GEE 1,000-control optical audit (`run_v4_task3_e1_control_s2_audit.py`), E3 parallel H8/H9 radiometry (`run_v4_task4_e3_h8_h9_radiometry.py`), E2 B1/B2/B3 baselines (`run_v4_task1_e2_baselines.py`), 4-paradigm models & benchmarks (`v4_models.py`, `run_v4_task2_four_paradigms.py`), E4a lead-time & learning curves (`run_v4_task3_e4a_curves.py`), E4b confuser & threshold-free audit (`run_v4_task4_e4b_eval.py`, `run_v4_task0_e4b_threshold_free.py`), MODIS C6.1 external validation (`run_v4_task5_modis_eval.py`), all 9 publication figures (`build_v4_all_9_figures.py`), and automated submission verifier (`verify_v4_submission.py`).
- `notebooks/` — Google Colab streaming HSD extractor for auxiliary confuser sequences (`MCFire_v4_E4b_Confusers_Colab.ipynb`).
- `results_v4/` — Verified summary CSV and JSON tables supporting Tables 3–8, Supplementary Tables S1–S5, and Figures 1–9.

## License
Code is released under the **MIT License**; MCFire Dataset v4.0.0 is released under **CC BY 4.0**.
