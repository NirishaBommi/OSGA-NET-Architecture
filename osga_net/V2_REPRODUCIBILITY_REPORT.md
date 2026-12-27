# OSGA-Net V2 Controlled Experiment & Reproducibility Report

**Date:** 2026-12-24  
**Scope:** Implementation and verification of controlled research upgrades (`E1–E10`) without altering existing checkpoints, legacy runs, or dashboard defaults.

---

## 1. Scientific Integrity & Disclosures
- **Dataset Restriction:** Uses **only** RSNA Pediatric Bone Age radiographs (`12,611` labeled training images, `200` unlabeled Kaggle test images) and the Escobar et al. (2019) / Uniandes `[20]` 17-keypoint JSON archive. **No RHPE, no external bone-age images, no synthetic X-rays, no fabricated labels/coordinates.**
- **Backbone Initialization:** ImageNet (`EfficientNet_V2_S_Weights.IMAGENET1K_V1`).
- **Chronological Age:** Absent in RSNA CSVs; FiLM uses **sex only** (`[male, 0, 0]`). Bone age is never used as chronological age.
- **Official Split Gap:** Active `data/splits.csv` is a leakage-free development split (`10,214 / 1,262 / 1,135`, `0` overlap). Official `1,425` validation PNGs are absent; official `200` test `Boneage` labels are absent (`official_test_200_mae = NOT AVAILABLE`).
- **Escobar-17 vs. 13-Node Mapping Discrepancy:**
  - Verified visually across 5 radiographs (`3146, 8050, 10588, 11225, 14686`).
  - `9` unique direct TW-RUS matches supervised (`v=1`): `3←f5_2 (CMC1)`, `6←f5_1 (MCP1)`, `7←f3_2 (MCP3)`, `8←f1_2 (MCP5)`, `9←f3_1 (PIP3)`, `10←f1_1 (PIP5)`, `11←f5_0 (IP1)`, `12←f3_0 (DIP3)`, `13←f1_0 (DIP5)`.
  - `4` unavailable/unseparated channels masked (`NaN, v=0`, verified zero gradient): `1 (radius_distal)`, `2 (ulna_distal)`, `4 (mc3 shared w/ 7)`, `5 (mc5 shared w/ 8)`.
  - Paper Sec. IV-B/IV-L references 4 separate carpal clusters, which are absent in Escobar-17 (only 1 central carpal `anchor_0` exists).

---

## 2. Backup & Deliverables Created
- **Pre-V2 Source Backup:** `scratch/backup_osga_net_pre_v2` (`531` source files; excludes `.venv`, `raw`, `runs`, `*.pt`).
- **Phase 1 Audit:** `PROJECT_AUDIT_V2.md` (verified all 13 items, `6.23–6.56 mo` baseline range, duplicate SHA256 `317578d05468` across `osga`/`osga_full`/`osga_original`, and config drift in `osga_rus13`).
- **Phase 2 Mapping & ROI Extraction:**
  - `data/rsna_escobar17_to_rus13_mapping.json` (preserves `data/rsna_17_to_rus13_mapping.json` untouched).
  - `data/escobar_rus13_train.csv` (`12,611` rows, `12,598` valid on each of the 9 mapped joints, `0` duplicated/copied channels).
  - `data/escobar_roi_train.csv` (`12,611` valid anatomical hand boxes, `12,598` valid upright angles) & `data/escobar_roi_test.csv` (`200` inference-only boxes).
  - Visual checks: `results/v2_audit/escobar_20sample_validation.png` + `.json` (`max_roundtrip_err_px = 0.0`, `oob = 0`, `duplicates = 0`, masked channels strictly zero) and `results/v2_audit/preprocessing_comparison.png` (verified full `[-180, 180]°` upright fix on upside-down radiographs `5270, 6692, 8728, 6936`).
- **Phase 3–8 Modular Upgrades (100% backward compatible):**
  - `osga/dataset.py`: Escobar anatomical crop, full `[-180, 180]°` upright rotation (exact invertible affine matrix), `contrast_mode` (`clahe | grayscale | percentile_clahe | gamma_clahe`), `aug_mode="strong"` (shear, gamma, noise, RandomErasing; no vertical flip; equivariant horizontal flip).
  - `osga/losses.py`: Optional `age_loss_weight * L_age` (`smooth_l1` / `l1` in years on expected ordinal age), separate per-term logging (`main, age, heat, coord`), verified zero gradient on masked `v=0` heatmap channels.
  - `osga/model.py`: Opt-in `use_global_branch` (`gem`/`gap`), `pool_source="c4"` (stride-16), `pool_mode="soft_heatmap"` (Paper Sec. III-E), `late_sex_embed`, `learnable_adj_alpha`, `drop_path_rate`. All legacy defaults preserved (`strict=True` loading verified on `runs/osga_rus13/best.pt`).
  - `osga/engine.py`: `ModelEMA` + deterministic TTA (`none | flip | full`).
  - `train.py` & `evaluate.py`: Stores/reuses `preprocess_cfg` inside checkpoints so train/val/test preprocessing is identical.
  - `scripts/posthoc_calibrate_and_ensemble.py`: Leakage-free validation-only temperature scaling (`T`), optional per-sex median bias shift, and SLSQP simplex ensemble weights.
  - `scripts/run_v2_kaggle_colab.sh`: Full `E1–E10` reproducible runner for Kaggle/Colab (`T4`/`L4`/`A100`).
  - `results/v2_experiment_comparison.csv`: Pre-seeded with verified E0/calibration/TTA measurements; `E1–E10` marked `PENDING`.

---

## 3. Verified Measurements Obtained Immediately (Zero Retraining)
| Experiment | Val MAE / MCE | Test MAE (`n=1,135`) / MCE | Key Result |
|---|---|---|---|
| `E0_512` (`runs/osga_full`) | `6.4539` / `0.0717` (`False`) | `6.2332` / `0.0777` (`False`) | Baseline uncalibrated |
| `E0_512` + Val Temp Scale (`T=0.7728`) | `6.4170` / `0.0308` (**`True`**) | **`6.2064`** / `0.0437` (**`True`**) | Calibrated & `-0.027` mo |
| `E0_512` + `flip` TTA (`val` only) | **`6.4238`** (RMSE `8.606`) | — | `-0.030` MAE / `-0.074` RMSE |
| `E0_rus13` + Val Temp Scale (`T=0.8689`) | `6.7413` / `0.0314` (**`True`**) | `6.5507` / `0.0396` (**`True`**) | Calibrated `< 5%` gap |
| `base_ensemble` + Val Temp Scale (`T=0.6618`) | `6.2161` / `0.0314` (**`True`**) | **`6.0169`** / `0.0433` (**`True`**) | Calibrated & `-0.042` mo |

---

## 4. Running `E1–E10` on Kaggle / Colab (Recommended)
Local GPU (`NVIDIA GeForce RTX 2050`, `4.00 GB` VRAM) takes `~8.6 min/epoch` at `512×512` (`bs=6`). Run the full controlled suite on a Kaggle/Colab `T4`, `L4`, or `A100`:

1. Upload `osga_net/` plus `data/escobar_rus13_train.csv`, `data/escobar_roi_train.csv`, and `data/splits.csv` (keep RSNA images in `data/raw/`).
2. Execute:
   ```bash
   cd osga_net
   bash scripts/run_v2_kaggle_colab.sh
   ```
3. Only evaluate the final validation-selected winner **once** on the held-out `1,135`-image dev test split (`--split test`). Update `results/v2_experiment_comparison.csv` from saved `metrics_val.json` / `metrics_test.json` files.
