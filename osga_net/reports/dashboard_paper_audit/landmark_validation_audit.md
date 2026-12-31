# Landmark Validation Audit — `OSGA-Net`

> **Scope:** Read-only audit of all 13-channel landmark pipelines, Escobar-17 mapping, ground-truth coverage, and real 50-image validation metrics. No coordinates were fabricated, shifted, or copied across channels.

---

## 1. Tensor & Pipeline Verification

| Property | `osga_full/best.pt` (Tab 8 default) | `osga_rus13/best.pt` (Tabs 6–7) | `local_384_rus13_v2_emd/best_joint.pt` (unwired) |
|---|---|---|---|
| Scheme | `legacy13` (paper 4-carpal) | `rus13` (TW-RUS 13, 0 carpals) | `rus13` (TW-RUS 13, 0 carpals) |
| Input size | `512 × 512` (padded square) | `384 × 384` (padded square) | `384 × 384` (Escobar crop) |
| `heat_mode` | `standard` | `multiscale` (FPN C3/C4/C5) | `multiscale` (FPN C3/C4/C5) |
| Heatmap tensor shape | `[B, 13, 64, 64]` | `[B, 13, 48, 48]` | `[B, 13, 48, 48]` |
| Decoding | `soft_argmax` (`β = 30.0`) | `soft_argmax` (`β = 30.0`) | `soft_argmax` (`β = 30.0`) |
| `pool_mode` | `roi_align` (`2×2`) | `roi_align` (`2×2`) | `soft_heatmap` (`c4`) |
| Landmark supervision | Weak Otsu template (`mean` loss) | Weak Otsu template (`lam=20, coord=2.5`) | Escobar-17 QA CSV (`sum_hw_ref48, lam=0.3`) |
| `data/landmark_annotations.csv` | Missing (`false`) | Missing (`false`) | Uses `data/qa_filtered/escobar_rus13_train_qa.csv` |

*Note:* All 3 checkpoints run `osga/model.py::OSGANet.soft_argmax_with_stats`, returning exact normalized `[0,1]` coordinates mapped back to original pixel space via `meta.to_original_px(...)`.

---

## 2. Critical Scheme Mismatch: Paper `legacy13` vs. TW-RUS `rus13`

- **Paper specification (`legacy13`):** 2 forearm (`radius_distal`, `ulna_distal`), 4 carpals (`scaphoid_lunate`, `capitate`, `hamate`, `triquetrum`), 5 metacarpals (`MC1–MC5`), 2 phalanges (`thumb_prox`, `mid_prox`).
- **Active Tab 6 & Tab 7 model (`osga_rus13`):** TW-RUS 13 (`radius_distal`, `ulna_distal`, `mc1`, `mc3`, `mc5`, `prox_phalanx_1/3/5`, `mid_phalanx_3/5`, `dist_phalanx_1/3/5`) — **0 carpal nodes**.
- **Do not treat `rus13` as equivalent to paper `legacy13`.**

---

## 3. Ground-Truth Annotation Coverage (Escobar-17 Archive)

Verified from [step5_17to13_mapping_report.md](file:///c:/Users/Hemanth/Downloads/OSGA-NET-Architecture-main/OSGA-NET-Architecture-main/osga_net/reports/step5/step5_17to13_mapping_report.md) and [step5_heatmap_validation.json](file:///c:/Users/Hemanth/Downloads/OSGA-NET-Architecture-main/OSGA-NET-Architecture-main/osga_net/reports/step5/step5_heatmap_validation.json):

| Scheme | Uniquely Mapped Nodes | Masked / Unsupported Nodes (`v = 0`) | Heatmap Validation (30 imgs) |
|---|---:|---|---|
| Paper `legacy13` | **7 / 13** (incl. single-carpal proxy `anchor_0` → `capitate`) | **6 / 13**: `[0:radius_distal, 1:ulna_distal, 2:carpal_scaphoid_lunate, 4:carpal_hamate, 5:carpal_triquetrum, 12:phalanx_mid_prox]` | Shape `[30,13,48,48]`, `0` OOB, `1` upstream dup (`ID 8728`, `4.27 px`) |
| TW-RUS `rus13` | **9 / 13** (`[2, 5, 6, 7, 8, 9, 10, 11, 12]`) | **4 / 13**: `[0:radius_distal, 1:ulna_distal, 3:mc3, 4:mc5]` | Shape `[30,13,48,48]`, `0` OOB, `0` dups |

- **Anatomical disclosure (`mc1`, point 3):** In [rsna_escobar17_to_rus13_mapping.json](file:///c:/Users/Hemanth/Downloads/OSGA-NET-Architecture-main/OSGA-NET-Architecture-main/osga_net/data/rsna_escobar17_to_rus13_mapping.json), `mc1` maps to `f5_2` (CMC1 / **proximal** base epiphysis of the 1st metacarpal — anatomically accurate for the thumb; earlier prompt text wrote "distal" in error).
- **Upstream orientation defect documented:** 12 upside-down images, 19 non-monotonic ray-order cases, 150 reversed-chirality flags, 13 all-missing train images (`12,546` eligible / `65` masked in `escobar_rus13_train_qa.csv`).
- **Verdict:** **All 13 landmarks are NOT expert-verified** in any scheme or checkpoint.

---

## 4. Quantitative 50-Image Validation Evaluation (Original Image Pixels)

Evaluated strictly read-only on the first `50` RSNA `val` images (`450` valid Escobar-17 GT landmarks across the `9` supported `rus13` nodes; **4 masked nodes `[0, 1, 3, 4]` excluded — no fabricated GT**). Normalization for PCK: `err_px / max(orig_w, orig_h)`.

| Metric | `osga_rus13/best.pt` (Tabs 6–7) | `local_384_rus13_v2_emd/best_joint.pt` (unwired) | `osga_full/best.pt` (Tab 8 default) |
|---|---:|---:|---:|
| Scheme | `rus13` | `rus13` | `legacy13` |
| Valid GT landmarks evaluated | `450` (9 nodes × 50) | `450` (9 nodes × 50) | `N/A` (no `legacy13` CSV match in loop) |
| **MRE (orig px)** | **`73.78 px`** | **`11.74 px`** | `N/A` |
| **Median Error (orig px)** | **`56.32 px`** | **`8.20 px`** | `N/A` |
| **PCK@0.02** | `30.22%` | **`98.22%`** | `N/A` |
| **PCK@0.05** | `73.78%` | **`98.89%`** | `N/A` |
| **PCK@0.10** | `89.11%` | **`99.56%`** | `N/A` |
| **Duplicate/collapsed images (`d < 0.012`)** | `0 / 50` | **`11 / 50`** *(4 unmasked-drift nodes)* | **`50 / 50` (100% collapsed!)** |
| Mean coord spread (norm) | `0.1522` | `0.1721` | `0.2052` *(inflated by corner + center split)* |

### Per-Node Localization Error (9 Supported `rus13` Nodes, orig px)

| Node Idx | Name (`rus13`) | `osga_rus13` MRE / Median (px) | `local_384_rus13_v2_emd` MRE / Median (px) |
|---:|---|---:|---:|
| `2` | `mc1` (`f5_2`, CMC1 proximal base) | **`239.56 / 234.46`** | `8.45 / 7.85` |
| `5` | `prox_phalanx_1` (`f5_1`) | `87.04 / 86.89` | `12.87 / 7.82` |
| `6` | `prox_phalanx_3` (`f3_2`) | `35.21 / 30.01` | `8.81 / 9.05` |
| `7` | `prox_phalanx_5` (`f1_2`) | `31.30 / 25.80` | `13.50 / 8.13` |
| `8` | `mid_phalanx_3` (`f3_1`) | `50.32 / 49.14` | `10.88 / 8.27` |
| `9` | `mid_phalanx_5` (`f1_1`) | `55.22 / 52.39` | `13.21 / 8.56` |
| `10` | `dist_phalanx_1` (`f5_0`) | `26.82 / 21.05` | `10.31 / 8.67` |
| `11` | `dist_phalanx_3` (`f3_0`) | `70.84 / 69.08` | `9.41 / 8.53` |
| `12` | `dist_phalanx_5` (`f1_0`) | `67.74 / 68.62` | `18.20 / 8.53` |
| `0, 1, 3, 4` | `radius`, `ulna`, `mc3`, `mc5` | **EXCLUDED (no unique Escobar-17 GT)** | **EXCLUDED (no unique Escobar-17 GT)** |

---

## 5. Single-Image Coordinate & Clustering Audit (`RSNA #14686`, `1440×1561 px`)

- **`osga_full/best.pt` (`512px`, `legacy13`, Tab 8 default) — `QC: FAIL` (`needs_review: True`):**
  - **9 of 13 nodes clustered in top-left corner** (`x_norm: 0.016–0.116`, `y_norm: 0.016–0.104`).
  - **3 out-of-bounds nodes:** `0:radius_distal` `(-35.0, 25.0) px`, `1:ulna_distal` `(-30.5, 29.6) px`, `9:mc4_epiphysis` `(-24.0, 35.2) px`.
  - **5 collapsed pairs (`d < 0.012`):** `(0,1), (0,9), (1,9), (3,10), (7,12)`.
  - **High spatial dispersion (`σ_xy > 0.09`):** nodes `[2, 5, 8, 9]`, peaking at `0.277` (`mc3_epiphysis`).
  - **Readout collapse onto unlocalized nodes:** `carpal_hamate` (`0.4477`) + `carpal_triquetrum` (`0.3836`) = **`83.1%`** of readout weight!
- **`osga_rus13/best.pt` (`384px`, `rus13`, Tabs 6–7) — heuristic `QC: PASS`, but weak accuracy:**
  - Visually ordered along forearm, palm, and finger rays (`0` collapsed pairs), raw peaks `0.802–0.935`, `σ_xy = 0.0068–0.0128`.
  - **HOWEVER:** readout weight places **`83.5%`** on the two *unsupervised* forearm nodes (`radius_distal = 0.4580`, `ulna_distal = 0.3772`) and `0.000` on 7 phalangeal nodes (`6–12`).
  - Against Escobar-17 GT on 50 val images, `osga_rus13` misses `mc1` by **`239.56 px`** mean error because it was trained on weak Otsu templates, not Escobar-17.

---

## 6. Key Findings & Audit Verdict

1. **`REQ-03` = `FAIL`:** Paper `legacy13` is NOT implemented cleanly in any trained checkpoint (`osga_full` collapses `50/50`); Tabs 6–7 silently substitute `rus13`.
2. **`REQ-06` = `FAIL`:** Missing ground truth for `6/13` `legacy13` nodes and `4/13` `rus13` nodes.
3. **`REQ-21` = `FAIL`:** `osga_rus13` has high pixel error (`73.78 px` MRE vs Escobar-17), while `local_384_rus13_v2_emd` (`11.74 px`) suffers masked-node drift (`11/50` duplicate pairs) and is not connected to the dashboard.
4. **Tab 6 Mode D gap:** Dashboard reads `data/landmark_annotations.csv` (missing) instead of `data/qa_filtered/escobar_rus13_train_qa.csv`, and Tab 6 displays no aggregate validation MRE/PCK summary.
