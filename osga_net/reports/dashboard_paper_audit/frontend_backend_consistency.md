# Frontend–Backend Consistency & Provenance Audit — `OSGA-Net`

> **Target:** Live `http://127.0.0.1:8000/` (`dist/assets/index-B_lj9R3f.js`, `0` console errors, `0` HTTP `>=400` in browser; `23/25` API probes OK — `2` expected HTTP `503`s confirmed below).

---

## 1. Confirmed Frontend–Backend Desynchronizations

| # | Severity | Issue | Backend Evidence | Frontend Location / Behavior |
|---|---|---|---|---|
| 1 | **CRITICAL** | **Silent 3-model split under 1 dropdown selection** | `GET /api/landmarks/14686?run=osga_ensemble_best` → **HTTP `503`**; `GET /api/graph-attention/14686?run=osga_ensemble_best` → **HTTP `503`**; `GET /api/model/status` → **`osga_full/best.pt`** | `ResearchWorkstation.tsx:154` sets `singleCkptRunId = "osga_rus13"` for Tabs 3–7; Tab 8 sends `ckpt_path: null` → `osga_full/best.pt`; Tabs 1/9/11/12 display `osga_ensemble_best`. |
| 2 | **CRITICAL** | **Removed provenance disclosures** | API supplies `split_protocol` on `/api/research/evaluation` | Prior user-requested edits stripped `Using osga_rus13/best.pt...` (Tabs 6–7), `split_protocol` (Tab 9), and Dataset subtitle (Tab 2). Users can no longer tell which model generated each tab. |
| 3 | **CRITICAL** | **Contradictory calibration flag** | `GET /api/uncertainty/calibration?run=osga_full&split=test` → `is_calibrated: false` (`MCE=7.77%`); **`POST /api/predict` → `calibrated: true`** | `inference_service.py:187` checks `threshold is not None` (`calibration.json` p90 threshold) instead of `is_calibrated`. Tab 12 shows NO `UNCALIBRATED` badge. |
| 4 | **HIGH** | **Cross-run Overview KPI contamination** | `/api/dashboard/overview?run=osga_ensemble_best` returns `training.run_id: "osga"`, `stage: 2`, `epoch: 10/18`, `last_train_loss: 0.3876` | `ResearchWorkstation.tsx:378-379` prints `Stage 2 · Ep 10/18` and `0.388` right beside `Active Run: osga_ensemble_best`. |
| 5 | **HIGH** | **Wrong resolution in `/api/model/architecture?run=osga_rus13`** | Returns `img_size: 512`, `total_params: null` | Inherits `osga_full`'s `512px` default from `get_status()` instead of reading `osga_rus13/best.pt` (`384px`). |
| 6 | **HIGH** | **False `is_placeholder: true` on `osga_ensemble_best` API** | `GET /api/evaluation/metrics?run=osga_ensemble_best` returns `checkpoint_present: false, is_placeholder: true` | `evaluation_service.py:182` treats any folder without `best.pt` as a placeholder, even with `1,262 / 1,135` real predictions. |
| 7 | **MEDIUM** | **Overview (8 bands) vs Tab 11 (6 bands)** | API returns all 8 `stratified` keys | `AnalyticsPanels.tsx:332` omits `younger_band` & `older_band`. |
| 8 | **MEDIUM** | **Missing ROI boxes & Grad-CAM UI** | `POST /api/predict` returns 13 `regions` (`box_norm`, `box_orig_px`) | `InterpretabilityPanels.tsx` and Tab 8 render ZERO ROI boxes, ZERO feature dims, and NO Grad-CAM. |
| 9 | **MEDIUM** | **Tab 8 coordinate-space overlay mismatch** | `x_norm, y_norm` are **padded square** coords | Tab 8 draws `viewBox="0 0 100 100"` directly over unpadded `object-contain` `<img>`. |
| 10 | **MEDIUM** | **Silent ignored `Chron. Age` input** | `OSGANet.forward` zeros out `chron` when `use_chron=False` | Tab 8 still accepts `Chron. Age (yrs, optional)`. |
| 11 | **LOW** | **Hardcoded fallback `1425` in Tab 2** | API provides `paper_reference.val.total = 1425` | `DatasetExplorerPanel.tsx:104`: `?? 1425` static fallback. |
| 12 | **LOW** | **Legacy `Re-Run Eval` fails on ensemble** | `evaluation.py:41` checks `runs/{run_id}/best.pt` | Button active on Tab 9 even for `osga_ensemble_best` (would 404). |
| 13 | **LOW** | **Float-formatted case IDs (`3100.0`) & scatter cap (`400`)** | Full `1,135` rows returned by API | Pandas float coercion renders `3100.0` in Tab 12; Tab 9 scatter slices `.slice(0, 400)`. |

---

## 2. Provenance Category Breakdown (`dashboard_output_inventory.csv`, 47 Outputs Audited)

| Provenance Category | Count | Examples |
|---|---:|---|
| `1. REAL MODEL OUTPUT` | `12` | Tab 8 bone-age/PMF/landmarks (`osga_full`), Tabs 6–7 heatmaps/GAT/FiLM (`osga_rus13`), GPU telemetry |
| `2. REAL SAVED EXPERIMENT RESULT` | `12` | `osga_ensemble_best` MAE/RMSE, `data/splits.csv` counts, Table V metrics, RSNA sample images |
| `3. COMPUTED FROM SAVED PREDICTIONS` | `12` | Overview subgroup/tolerance bars, Tab 9 scatter/histogram/table, Tab 11 subgroups, Tab 12 reliability/coverage |
| `4. STATIC INFORMATION` | `4` | Split toggle, Otsu template prior (`×`), `1425` Table II ref fallback, `/api/research/literature` seeds |
| `5. MOCK OR PLACEHOLDER` | `3` | `Chron. Age` input (ignored by `use_chron=False`), `calibrated=True` API flag, unused `build_demo_result` (`demo-infer`) |
| `6. NOT AVAILABLE` | `4` | Mode D expert GT CSV, 13 ROI boxes UI, Grad-CAM/global-local map, Tab 9 hash/timestamp/split disclosure |

*(Total rows in `dashboard_output_inventory.csv`: `12 + 12 + 12 + 4 + 3 + 4 = 47`.)*
