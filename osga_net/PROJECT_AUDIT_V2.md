# OSGA-Net Phase 1 Project Audit Report (V2 — Controlled Research Experiments)

**Audit Date:** 2026-12-24  
**Scope:** Read-only verification of codebase, splits, saved logs, metrics, checkpoints, hardware, and external `RSNA_Annotations` archive prior to implementing controlled experiments `E0–E10`.  
**Existing Checkpoints Modified:** None.

---

## 1. Current Architecture

- **Primary module:** `osga/model.py` (`OSGANet`)
- **Backbone:** `torchvision.models.efficientnet_v2_s(weights=IMAGENET1K_V1).features` (ImageNet initialization — **disclosed**)
  - Feature map at `384×384`: `[B, 1280, 12, 12]` (stride 32).
  - Feature map at `512×512`: `[B, 1280, 16, 16]` (stride 32).
- **Landmark head (13 nodes):**
  - `standard` (`ablation_osga_full`, `osga_full`): 2× bilinear upsample conv decoder on stride-32 (`28,089,666` total params; heatmap `[B, 13, H/8, W/8]`).
  - `multiscale` (`osga_rus13`): top-down FPN over strides `8/16/32` (`c3=64, c4=160, c5=1280`) + CoordConv (`26,501,762` total params).
- **Regional feature extraction:** `torchvision.ops.roi_align` on stride-32 `feat` with `roi_frac=0.17` (`output_size=2`, then `mean((2,3))`) + `coord_embed(coords)`. **No global GAP/GeM branch.** At `384×384`, `half = 0.17 × 12 = 2.04` cells (~`130×130 px` overlapping boxes).
- **Metadata conditioning:** Sex-only FiLM (`[male, 0, 0]` because `chron_months` is absent in RSNA CSVs) with per-node learned embeddings (`node_emb`, `[13, 128]`).
- **Graph reasoning:** 2-layer × 4-head pure-PyTorch `GATLayer` (`gat_dim=256`, output `1024`) over fixed anatomical adjacency.
- **Ordinal head:** Softmax over `228` monthly bins (`1..228`), expected age `E[y] = Σ k·p[k]`, uncertainty `std = √Var(p)`.

---

## 2. Dataset Counts, Splits & Leakage Verification

- **On disk (`data/raw/`):**
  - `boneage-training-dataset/`: `12,611` labeled PNGs (`boneage-training-dataset.csv`: `1.0–228.0` mo, `0` nulls, **no chronological age**).
  - `boneage-test-dataset/`: `200` PNGs (`boneage-test-dataset.csv`: columns `['Case ID', 'Sex']` only — **no `boneage` ground-truth labels**).
  - **Official `1,425` RSNA validation PNGs:** Absent from disk.
- **Active split (`data/splits.csv` — development split, NOT official Table II):**
  - `train`: `10,214` (Male: `5,534`, Female: `4,680`), 5 folds: `{0:2043, 1:2043, 2:2043, 3:2043, 4:2042}`
  - `val`: `1,262` (Male: `684`, Female: `578`)
  - `test`: `1,135` (Male: `615`, Female: `520`)
  - Overlaps (`train∩val`, `train∩test`, `val∩test`): **`0 / 0 / 0`**.
- **Official Table IV 200-image test MAE:** **NOT AVAILABLE** (labels absent in RSNA Kaggle CSV and `RSNA_Gender_Testing.csv`).

---

## 3. Hardware, Training Hyperparameters & Completed Runs

- **GPU:** `NVIDIA GeForce RTX 2050` (**`4.00 GB` VRAM**), CUDA `12.4`, PyTorch `2.6.0+cu124`.
- **Preprocessing defaults:** `trim_border=False`, `normalize_orientation=False`, CLAHE `(clipLimit=2.0, tileGridSize=(8,8))`, median square pad, ImageNet RGB normalization. Augmentation includes `cv2.flip(sq, 1)` (`p=0.5`, mirrored `x → 1 - x`), `±15°` rotation, `0.9–1.1` scale, `±5%` translation, linear brightness/contrast jitter.

| Run | Res | Eff. BS | Opt / LR / BB× / WD | `lam` / `coord_w` / `σ` | Ep (S1+S2) | Time (min) | Checkpoints |
|---|---:|---:|---|---|---:|---:|---|
| `osga` = `osga_full` = `osga_original`* | 512 | `6×5=30` | AdamW / `7.5e-5` / `1.0` / `1e-4` | `0.3` / `0` / `6.0` | `0+10` | `91.3` | `best.pt`, `last.pt` |
| `osga_512` | 512 | `6×5=30` | AdamW / `1.0e-4` / `1.0` / `1e-4` | `0.3` / `0` / `6.0` | `0+19` | `163.9` | `best.pt`, `last.pt` |
| `osga_rus13` *(default)* | 384 | `8×4=32` | AdamW / `1.8e-4` / `0.25` / `1e-4` | **`20.0`** / **`2.5`** / `6.0` | `4+10` | `139.9` | `best/last`, `stage1/2` |
| `ablation_osga_full` | 384 | `8×4=32` | AdamW / `1.5e-4` / `1.0` / `1e-4` | `0.3` / `0` / `6.0` | `10+23` | `615.7` | `best.pt`, `last.pt` |
| `ablation_no_gat` | 384 | `8×4=32` | AdamW / `1.5e-4` / `1.0` / `1e-4` | `0.3` / `0` / `6.0` | `10+22` | `175.3` | `best.pt`, `last.pt` |
| `ablation_no_film` | 384 | `8×4=32` | AdamW / `1.5e-4` / `1.0` / `1e-4` | `0.3` / `0` / `6.0` | `10+30` | `226.3` | `best.pt`, `last.pt` |
| `ablation_no_ordinal` | 384 | `8×4=32` | AdamW / `1.5e-4` / `1.0` / `1e-4` | `0.3` / `0` / `6.0` | `10+30` | `288.3` | `best.pt`, `last.pt` |
| `ablation_no_landmark` | 384 | `8×4=32` | AdamW / `1.5e-4` / `1.0` / `1e-4` | `0.0` / `0` / `6.0` | `0+31` | `236.6` | `best.pt`, `last.pt` |
| `base_effnet_concat` | 384 | `8×4=32` | AdamW / `3.0e-4` / `0.1` / `1e-4` | `0.0` / `0` / `6.0` | `0+30` | `165.0` | `best.pt`, `last.pt` |
| `base_effnet_xattn` | 384 | `8×4=32` | AdamW / `1.5e-4` / `1.0` / `1e-4` | `0.0` / `0` / `6.0` | `0+10` | `76.5` | `best/last`, `stage2` |
| `base_attn_cnn` | 384 | `8×4=32` | AdamW / `1.5e-4` / `1.0` / `1e-4` | `0.0` / `0` / `6.0` | `0+10` | `77.0` | `best/last`, `stage2` |
| `base_transformer` | 384 | `8×4=32` | AdamW / `1.5e-4` / `1.0` / `1e-4` | `0.0` / `0` / `6.0` | `0+10` | `77.9` | `best/last`, `stage2` |

*\*Identical SHA256 (`317578d05468`): `osga`, `osga_full`, and `osga_original` contain duplicate copies of the same `512×512` checkpoint.*  
*Config drift note: `configs/osga_rus13.json` lists `lam=15.0, coord_w=2.0, lr=1.5e-4`, whereas actual `runs/osga_rus13/config.json` recorded `lam=20.0, coord_w=2.5, lr=1.8e-4`.*

---

## 4. Verified Metrics (`6.23–6.56 mo` Confirmed on Disk)

| Run | Val MAE (`n=1,262`) | Val RMSE | Test MAE (`n=1,135`) | Test RMSE | Test `r` | `±6m` / `±12m` | Test Male / Female MAE | `var_r` / `mce` (cal) |
|---|---:|---:|---:|---:|---:|---|---|---|
| `base_ensemble` | `6.269` | `8.656` | **`6.059`** | `8.397` | `0.9792` | `61.2%` / `88.2%` | `5.719` / `6.460` | `0.303` / `0.0936` (`False`) |
| `osga` / `osga_full` | `6.454` | `8.680` | **`6.233`** | `8.482` | `0.9787` | `59.6%` / `87.0%` | `5.938` / `6.582` | `0.120` / `0.0777` (`False`) |
| `ablation_no_gat` | `6.453` | `8.758` | `6.284` | `8.486` | `0.9786` | `59.3%` / `87.8%` | `6.053` / `6.558` | `0.276` / `0.0874` (`False`) |
| `base_transformer` | `6.357` | `8.662` | `6.316` | `8.652` | `0.9782` | `59.3%` / `86.4%` | `5.908` / `6.800` | — |
| `ablation_no_ordinal` | `6.430` | `8.840` | `6.356` | `9.003` | `0.9760` | `60.6%` / `85.6%` | `6.110` / `6.646` | — |
| `ablation_osga_full` | `6.527` | `10.084` | `6.399` | `8.776` | `0.9773` | `58.8%` / `86.1%` | `5.925` / `6.958` | `0.288` / `0.0841` (`False`) |
| `ablation_no_film` | `6.427` | `8.830` | `6.437` | `8.726` | `0.9774` | `58.1%` / `85.0%` | `6.140` / `6.789` | `0.187` / `0.0524` (`False`) |
| `base_attn_cnn` | `6.783` | `9.089` | `6.491` | `8.766` | `0.9772` | `58.4%` / `86.1%` | `6.108` / `6.944` | `0.248` / `0.0823` (`False`) |
| `base_effnet_xattn` | `6.707` | `9.012` | `6.519` | `8.799` | `0.9775` | `58.9%` / `85.8%` | `6.036` / `7.090` | — |
| `osga_rus13` | `6.745` | `9.129` | `6.557` | `8.896` | `0.9766` | `58.3%` / `83.5%` | `6.071` / `7.133` | `0.092` / `0.0596` (`False`) |
| `base_effnet_concat` | `6.619` | `8.958` | `6.567` | `8.866` | `0.9771` | `56.9%` / `86.4%` | `6.132` / `7.082` | — |
| `ablation_no_landmark` | `6.775` | `9.301` | `6.640` | `8.990` | `0.9761` | `57.4%` / `84.0%` | `6.260` / `7.090` | `0.250` / `0.0232` (`True`) |

**Landmark validation (`runs/osga_rus13/`):** `anatomical_accuracy_established: false` (template pseudo-landmarks only); `max_transform_roundtrip_err_px: 0.0`; `duplicate_landmark_cases: 0` (20-sample) / `7` (1,135-test).

---

## 5. Exact Performance Bottlenecks Identified

1. **Severe overfitting:** `osga_512` `train_loss` fell to `0.139` while `val_mae` stalled at `6.621–6.699`; `osga_rus13` `train_mae` fell `6.80 → 4.97` while `val_mae` stalled at `6.745`.
2. **Missing direct regression loss + overly wide `σ=6.0`:** Pure KL loss optimizes smoothed distributions without penalizing `|E[y] - y|`.
3. **Coarse uncropped `384px` input + huge stride-32 RoIAlign boxes:** `trim_border=False` wastes resolution on dark borders/markers; `roi_frac=0.17` on `12×12` pools `~130×130 px` overlapping blobs and lacks any global feature stream.
4. **Heuristic pseudo-landmarks & excessive `lam=20.0, coord_w=2.5` in `osga_rus13`:** Forced the backbone to imitate Otsu templates instead of real Escobar-17 keypoints (`6.557` vs `6.233 mo`).
5. **Uncalibrated intervals (`mce=0.052–0.094`):** Ordinal PMF quantiles are conservative/miscalibrated without post-hoc validation temperature scaling.
6. **Persistent `0.6–1.1 mo` sex gap:** Female MAE consistently exceeds Male MAE across every model.
7. **Compute bottleneck (`4 GB` RTX 2050):** `~8.6 min/epoch` at `512×512`, `bs=6`; full `E0–E10` + 5-fold CV belongs on Kaggle/Colab (`T4`/`L4`/`A100`).
8. **Dataset/label gap vs. Table IV:** `10,214` single-rater train images (vs `12,611`), absent chronological age, absent `1,425` official val PNGs, absent `200` official test `Boneage` labels.
