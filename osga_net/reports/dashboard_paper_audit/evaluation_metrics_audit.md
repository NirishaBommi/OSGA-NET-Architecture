# Evaluation Metrics & Split Integrity Audit — `OSGA-Net`

> **Scope:** Independent recomputation of evaluation metrics directly from saved `preds_{val,test}.csv` files and comparison against `metrics_{val,test}.json`, live API responses, and Tab 9 UI display.

---

## 1. Dataset Split Integrity (`data/splits.csv`)

| Split | Images (`n`) | Male (`n`) | Female (`n`) | Age Range (mo) | Mean ± SD (mo) | `chron_months` col? | Cross-Split Overlaps |
|---|---:|---:|---:|---|---:|---|---|
| `train` | `10,214` | `5,534` (`54.2%`) | `4,680` | `1.0 – 228.0` | `127.4 ± 41.1` | `false` | `tr ∩ va = 0` |
| `val` | `1,262` | `684` (`54.2%`) | `578` | `4.0 – 228.0` | `127.0 ± 41.6` | `false` | `tr ∩ te = 0` |
| `test` *(dev)* | `1,135` | `615` (`54.2%`) | `520` | `9.0 – 228.0` | `127.4 ± 41.3` | `false` | `va ∩ te = 0` |
| **Total labeled** | **`12,611`** | `6,833` | `5,778` | `1.0 – 228.0` | — | **`false`** | **0 overlaps / 0 leaks** |

- Deep manifest checks (`/api/dataset/summary`): `duplicate_id_count=0`, `split_leakage_count=0`, `missing_images=0`, `corrupt_images=0`, `out_of_range_ages=0`, `invalid_sex_encoding=0`.
- **Official RSNA Kaggle `200` test PNGs:** present on disk (`100` M / `100` F), **`labeled: false`** (cannot compute MAE/RMSE).
- **Official RSNA `1,425` validation PNGs:** **absent** locally. Therefore **Table II exact reproduction is NOT POSSIBLE**.

---

## 2. Independent Recomputation Parity (`preds_*.csv` vs. `metrics_*.json`)

Every number was recomputed directly via NumPy from the saved prediction CSVs and diffed against `metrics_*.json`:

| Run | Split | `n` | MAE (m) | RMSE (m) | `R²` | Pearson `r` | Median AE | `±6m` | `±12m` | Max Abs Diff vs JSON |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `osga_ensemble_best` | `val` | `1,262` | `6.0429` | `8.3441` | `0.9597` | `0.9797` | `4.4204` | `61.41%` | `87.00%` | **`0.00000000`** |
| `osga_ensemble_best` | `test` | `1,135` | `5.9306` | `8.1891` | `0.9606` | `0.9802` | `4.4321` | `61.41%` | `89.16%` | **`0.00000000`** |
| `osga_full` (`512px`) | `val` | `1,262` | `6.4539` | `8.6798` | `0.9564` | — | — | `57.53%` | `85.02%` | **`0.00000000`** |
| `osga_full` (`512px`) | `test` | `1,135` | `6.2332` | `8.4821` | `0.9577` | — | — | `59.65%` | `86.96%` | **`0.00000000`** |
| `osga_rus13` (`384px`) | `val` | `1,262` | `6.7452` | `9.1286` | — | — | — | `57.05%` | `84.31%` | **`0.00000000`** |
| `osga_rus13` (`384px`) | `test` | `1,135` | `6.5574` | `8.8956` | — | — | — | `58.33%` | `83.52%` | **`0.00000000`** |
| `ablation_osga_full` | `val` | `1,262` | `6.5270` | **`10.0837`** | `0.9412` | — | — | `60.14%` | `85.74%` | **`0.00000000`** |
| `ablation_osga_full` | `test` | `1,135` | `6.3986` | `8.7765` | `0.9547` | — | — | `58.77%` | `86.08%` | **`0.00000000`** |

*`95%` bootstrap MAE CI (`osga_ensemble_best`):* `val [5.7244, 6.3525]`, `test [5.5925, 6.2484]`.  
*Mean signed error (`osga_ensemble_best`):* `val −0.2022m`, `test −0.1590m`; `min_ae = 0.0026m`, `max_ae = 47.1946m` (`test`).

---

## 3. Issues Found in Evaluation API & Tab 9 (`Model Evaluation`)

1. **False `is_placeholder: True` flag on API:** `evaluation_service.py:182` marks `is_placeholder = (not checkpoint_present) or (n_samples < 100)`. Because `osga_ensemble_best` has no single `best.pt`, `GET /api/evaluation/metrics?run=osga_ensemble_best` returns **`checkpoint_present: false, is_placeholder: true`**, even though it contains `1,262` / `1,135` real evaluated predictions!
2. **Missing provenance header on Tab 9:** `split_protocol` (showing *"development split - Bayes L1 PMF-median..."*) was removed from `AnalyticsPanels.tsx` by prior user request; checkpoint SHA-256 and evaluation timestamp are also not displayed.
3. **Chart & table truncation (minor, undocumented on scatter):** Both scatter plots render `preds.slice(0, 400)` of `1,135` cases (not random sample, first 400 rows only!); the UI table caps display at `120` rows (CSV button downloads full split).
4. **Re-Run Eval button hazard:** Clicking `Re-Run Eval` on `osga_ensemble_best` fails with HTTP `404` because `runs/osga_ensemble_best/best.pt` does not exist (`evaluation.py:41`).
5. **Anomaly note:** `ablation_osga_full` `val RMSE = 10.0837m` (outlier spike vs `test RMSE = 8.7765m` and `osga_full val RMSE = 8.6798m`).
6. **Note on `LITERATURE_SEEDS`:** `GET /api/evaluation/literature` populates `OSGA-Net (Proposed)` with `osga` **`val` MAE (`6.45m`)** alongside published *test* benchmarks (unused in `ResearchWorkstation`).
