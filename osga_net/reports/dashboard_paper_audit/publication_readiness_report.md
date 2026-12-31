# Publication Readiness Report — `OSGA-Net` Paper-to-Dashboard Audit

> **Audit Verdict:** **`NOT PUBLICATION-READY`** (strong real prediction infrastructure & verified metrics, **8 FAIL + 3 NOT AVAILABLE** blockers prevent claiming faithful IEEE paper reproduction on the live dashboard).  
> **Audit Scope:** Strictly read-only — **0** source code, checkpoint, dataset, split, label, or active-model changes made. **0** training jobs launched. **0** fabricated metrics.

---

## Summary Scorecard (`paper_to_dashboard_mapping.csv`)

| Metric | Count | Share |
|---|---:|---:|
| **Total Paper Requirements Audited** | **`28`** | `100.0%` |
| **`PASS`** | **`6`** | `21.4%` |
| **`PARTIAL`** | **`11`** | `39.3%` |
| **`FAIL`** | **`8`** | `28.6%` |
| **`NOT AVAILABLE`** | **`3`** | `10.7%` |

- **`PASS` (6):** `REQ-05` Soft-argmax decoding · `REQ-07` RoIAlign/soft-heatmap code · `REQ-09` FiLM architecture · `REQ-13` 228-bin ordinal head · `REQ-14` Expected-age soft-argmax · `REQ-15` Predictive variance & intervals.
- **`PARTIAL` (11):** `REQ-01` Backbone (`3-ch`, `512px`) · `REQ-02` Input (`3-ch`, `512px`) · `REQ-04` Heatmap res (`48/64` vs `12`) · `REQ-11` Graph (`rus13` shown) · `REQ-12` GAT (pure PyTorch, `osga_rus13` readout skewed) · `REQ-16` Combined loss (legacy vs `sum_hw_ref48`) · `REQ-17` Two-stage schedule · `REQ-19` Tab 8 workflow · `REQ-23` Eval metrics/metadata · `REQ-24` Subgroups (6 of 8 shown) · `REQ-27` Literature API.
- **`FAIL` (8):** `REQ-03` Paper `legacy13` landmarks · `REQ-06` Complete 13-node GT supervision · `REQ-08` ROI boxes & feature vector UI · `REQ-20` Model identity consistency · `REQ-21` Landmark MRE/PCK validation · `REQ-25` Uncertainty calibration & warning · `REQ-26` Table V ablation validity · `REQ-28` Scientific provenance/UI disclosure.
- **`NOT AVAILABLE` (3):** `REQ-10` Chronological age metadata · `REQ-18` Official RSNA 1,425 val / 200 6-rater consensus test labels · `REQ-22` Global-local fusion & Grad-CAM explainability.

---

## Section A — Implemented, Connected & Verified Correctly
- Exact EfficientNetV2-S → `soft_argmax` → `RoIAlign`/`soft_heatmap` → zero-init per-node `FiLM` → 2-layer 4-head `GAT` → 228-bin ordinal distribution pipeline in `osga/model.py`.
- Reproducible metrics: recomputed `preds_{val,test}.csv` match `metrics_{val,test}.json` with **`max_diff = 0.00000000`** across `osga_ensemble_best` (`5.93m / 8.19m` test), `osga_full` (`6.23m / 8.48m`), `osga_rus13` (`6.56m / 8.90m`), and `ablation_osga_full` (`6.40m / 8.78m`).
- Split integrity verified: `10,214 / 1,262 / 1,135` (`12,611` total), **`0` overlaps, `0` corrupt/missing PNGs**.
- Live Tab 8 inference is 100% genuine (`BoneAgePredictor` ↔ `POST /api/predict` exact parity on `#14686`: `81.69m`, `σ=8.73m`, `sum(PMF)=1.0`, `358 ms`).

## Section B — Implemented in Backend Only (Not Rendered in Dashboard)
- 13 regional feature bounding boxes (`regions`: `box_norm`, `box_orig_px` from `POST /api/predict`).
- Paired bootstrap significance testing (`POST /api/statistics/bootstrap`).
- `younger_band` & `older_band` subgroup rows (computed by backend, hidden in Tab 11).
- `GET /api/landmarks/validate` endpoint (needs `landmark_csv`).
- `GET /api/research/literature` endpoint (hidden from `ResearchWorkstation` nav).
- `split_protocol`, `is_calibrated`, and `interval_calibration.note` warning text (stripped or omitted from Tabs 6, 7, 9, 12).
- `local_384_rus13_v2_emd/best_joint.pt` (`MRE = 11.74 px`, `PCK@0.05 = 98.89%` on 9 nodes, `use_global_branch=True`) — exists on disk, NOT exposed in dashboard dropdowns.

## Section C — Partially Supported / Unverified Landmarks & Protocols
- **Paper `legacy13`:** Escobar-17 covers only **`7/13`** unique nodes (`6` unsupported: `[0,1,2,4,5,12]`, `anchor_0` is a single-carpal proxy).
- **TW-RUS `rus13`:** Escobar-17 covers only **`9/13`** nodes (`4` masked: `[0,1,3,4]`; `mc1` is proximal CMC1 base).
- **`osga_rus13` (Tabs 6–7):** passes heuristic QC but scores **`73.78 px` MRE / `73.78%` PCK@0.05** vs Escobar-17 (`mc1 = 239.56 px`) and puts **`83.5%`** readout weight on 2 unsupervised forearm nodes.
- **No checkpoint has expert-verified ground truth across all 13 nodes.**

## Section D — Missing in Both Backend & Frontend
- Expert ground-truth annotations for unsupported `legacy13` nodes `[0,1,2,4,5,12]` (and `rus13` nodes `[0,1,3,4]`).
- Chronological age metadata (`chron_months`) — absent from RSNA.
- Official RSNA `1,425` validation PNGs and `200` 6-rater consensus test labels.
- Post-hoc temperature scaling / conformal calibration for ordinal PMF intervals.
- Grad-CAM & global-local fusion visualization API + UI.

## Section E — Paper-vs-Dashboard Mismatches
- **`legacy13` (paper) vs `rus13` (Tabs 6–7) vs `osga_ensemble_best` (KPIs/Tabs 9/11/12) vs `osga_full` `512px` (Tab 8).**
- Input `[B, 3, 512, 512]` RGB-replicated vs paper `1×384×384`.
- Heatmaps `48×48` / `64×64` vs paper `12×12`.
- Pure-PyTorch dense GAT vs paper PyG mention.
- Sex-only FiLM vs paper `(sex, chronological age)`.
- Dev split single-rater test (`1,135`) vs paper Table II `200` 6-rater consensus test.

## Section F — Critical Scientific & Publication Blockers
1. **Landmark collapse in active default checkpoint (`osga_full/best.pt`):** `50/50` val images collapsed; `#14686` places 9/13 dots in top-left corner and 3 OOB (`QC: FAIL`).
2. **Incomplete 13-node anatomical ground truth:** `6/13` `legacy13` nodes unsupported; `osga_rus13` (`73.78 px` MRE) cannot represent the paper's 4-carpal graph.
3. **3-model silent split & stripped provenance labels:** Breaks reproducibility and causes misattribution across Overview, Tabs 6–7, Tab 8, and Tab 9.
4. **False `calibrated: true` API bug + missing `UNCALIBRATED` badge:** Active models have MCE **`6.0%–9.6%`** (`is_calibrated: false`), yet `/api/predict` returns `calibrated: true` and Case `3100.0` shows a 204-month interval (`[3, 207]`).
5. **Non-monotonic Table V ablations:** `−GAT` (`6.28m`) and `−Ordinal` (`6.36m`) beat `ablation_osga_full` (`6.40m`), `−FiLM` adds `+1.47M` params, and `osga_original` (`512px`, byte-identical to `osga`/`osga_full`/`osga_aug_512`) is mixed into the table.
6. **Missing chronological age & official consensus test labels:** Must be explicitly disclosed in any manuscript (cannot claim exact Table II reproduction).

## Section G — Priority-Ordered Fixes & Exact Dashboard Additions/Corrections (DO NOT APPLY UNTIL APPROVED)
1. **P0 — Fix checkpoint routing & restore provenance banners:** Unify or visibly label the exact model on every tab (Tabs 1, 6, 7, 8, 9), stop silent `osga_ensemble_best → osga_rus13` fallback, fix Overview `training` KPI to scope to `activeRunId`, and expose `osga_rus13` + `local_384_rus13_v2_emd` honestly (or separate Paper-13 vs RUS-13 tracks).
2. **P0 — Fix `calibrated` bug & add `UNCALIBRATED` UI badge + temp scaling:** Fix `inference_service.py:187` to read `interval_calibration.is_calibrated` (not `threshold is not None`), add validation-fit temperature scaling, display `UNCALIBRATED` badge when `MCE > 5%`, and guard extreme heavy-tail intervals.
3. **P0 — Fix Tab 8 overlay coordinate space & default checkpoint:** Map `x_orig_px, y_orig_px` with exact aspect-ratio container (matching Tab 6 Mode A), show Original + Preprocessed side-by-side, show both signed error and `|Err|`, disable/hide `Chron. Age` when `use_chron=False`, and replace collapsed `osga_full/best.pt` default once a validated checkpoint exists.
4. **P1 — Add missing paper outputs to Tabs 6–7 & 9–11:** Render the 13 `regions` RoIAlign boxes + feature dimensions on Tab 6 (flagging OOB boxes), wire Escobar-17 QA GT read-only into Mode D (excluding masked nodes `[0,1,3,4]`), display aggregate MRE/median/PCK@0.02/0.05/0.10 + masked-node notice, add `younger_band`/`older_band` rows to Tab 11, restore `split_protocol` + SHA-256 + eval timestamp to Tab 9, and fix `is_placeholder: true` on ensembles & `img_size: 512` bug on `/api/model/architecture?run=osga_rus13`.
5. **P1 — Resolve Table V ablations & remove duplicate aliasing:** Re-run matched `384px` STEP-4 (`sum_hw_ref48`, `lam=0.3`, isolated gradients, parameter-matched `−FiLM`) ablations without mixing duplicate `512px` `osga_original`, and display paired-bootstrap p-values in Tab 10.
6. **P2 — Complete paper-required datasets (external effort):** Obtain expert radiologist annotations for unsupported `legacy13` nodes `[0,1,2,4,5,12]` (+ `capitate` review) and evaluate on official 6-rater consensus test labels when permitted.

---

## Companion Deliverables (`reports/dashboard_paper_audit/`)
1. [paper_to_dashboard_mapping.csv](file:///c:/Users/Hemanth/Downloads/OSGA-NET-Architecture-main/OSGA-NET-Architecture-main/osga_net/reports/dashboard_paper_audit/paper_to_dashboard_mapping.csv)
2. [dashboard_output_inventory.csv](file:///c:/Users/Hemanth/Downloads/OSGA-NET-Architecture-main/OSGA-NET-Architecture-main/osga_net/reports/dashboard_paper_audit/dashboard_output_inventory.csv)
3. [landmark_validation_audit.md](file:///c:/Users/Hemanth/Downloads/OSGA-NET-Architecture-main/OSGA-NET-Architecture-main/osga_net/reports/dashboard_paper_audit/landmark_validation_audit.md)
4. [model_architecture_audit.md](file:///c:/Users/Hemanth/Downloads/OSGA-NET-Architecture-main/OSGA-NET-Architecture-main/osga_net/reports/dashboard_paper_audit/model_architecture_audit.md)
5. [prediction_output_audit.md](file:///c:/Users/Hemanth/Downloads/OSGA-NET-Architecture-main/OSGA-NET-Architecture-main/osga_net/reports/dashboard_paper_audit/prediction_output_audit.md)
6. [evaluation_metrics_audit.md](file:///c:/Users/Hemanth/Downloads/OSGA-NET-Architecture-main/OSGA-NET-Architecture-main/osga_net/reports/dashboard_paper_audit/evaluation_metrics_audit.md)
7. [subgroup_metrics_audit.md](file:///c:/Users/Hemanth/Downloads/OSGA-NET-Architecture-main/OSGA-NET-Architecture-main/osga_net/reports/dashboard_paper_audit/subgroup_metrics_audit.md)
8. [calibration_audit.md](file:///c:/Users/Hemanth/Downloads/OSGA-NET-Architecture-main/OSGA-NET-Architecture-main/osga_net/reports/dashboard_paper_audit/calibration_audit.md)
9. [ablation_audit.md](file:///c:/Users/Hemanth/Downloads/OSGA-NET-Architecture-main/OSGA-NET-Architecture-main/osga_net/reports/dashboard_paper_audit/ablation_audit.md)
10. [frontend_backend_consistency.md](file:///c:/Users/Hemanth/Downloads/OSGA-NET-Architecture-main/OSGA-NET-Architecture-main/osga_net/reports/dashboard_paper_audit/frontend_backend_consistency.md)
11. [publication_readiness_report.md](file:///c:/Users/Hemanth/Downloads/OSGA-NET-Architecture-main/OSGA-NET-Architecture-main/osga_net/reports/dashboard_paper_audit/publication_readiness_report.md)
