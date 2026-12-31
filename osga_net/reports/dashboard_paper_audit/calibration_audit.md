# Uncertainty Calibration Audit — `OSGA-Net`

> **Scope:** Audit of empirical prediction-interval coverage, dispersion correlation, temperature-scaling status, and frontend/backend calibration flags.

---

## 1. Saved & Live Calibration Summary Across Key Runs

*Calibration threshold definition in `osga/metrics.py::interval_calibration`:* `is_calibrated = (mean_calibration_error <= 0.05)` across `[50%, 80%, 90%, 95%]` central PMF quantiles. **NO temperature scaling or post-hoc conformal scaling is applied anywhere in the codebase.**

| Model / Run | Split | `r(σ, \|Err\|)` | `r(σ², \|Err\|)` | 50% Cov (gap) | 80% Cov (gap) | 90% Cov (gap) | 95% Cov (gap) | Mean Width (90%) | MCE | `is_calibrated` |
|---|---|---:|---:|---|---|---|---|---:|---:|---|
| `osga_ensemble_best` | `test` | `0.216` | `0.161` | `68.46%` (`+18.46%`) | `91.54%` (`+11.54%`) | `96.04%` (`+6.04%`) | `97.53%` (`+2.53%`) | `31.77 m` | **`9.64%`** | **`false`** |
| `osga_ensemble_best` | `val` | `0.228` | `0.136` | `67.51%` (`+17.51%`) | `89.46%` (`+9.46%`) | `95.88%` (`+5.88%`) | `98.02%` (`+3.02%`) | `32.05 m` | **`8.97%`** | **`false`** |
| `osga_full` (`512px`) | `test` | `0.169` | `0.120` | `65.46%` (`+15.46%`) | `89.60%` (`+9.60%`) | `94.36%` (`+4.36%`) | `96.65%` (`+1.65%`) | `31.13 m` | **`7.77%`** | **`false`** |
| `osga_full` (`512px`) | `val` | — | — | `63.87%` (`+13.87%`) | `87.40%` (`+7.40%`) | `95.48%` (`+5.48%`) | `97.54%` (`+2.54%`) | `31.55 m` | **`7.32%`** | **`false`** |
| `osga_rus13` (`384px`) | `test` | `0.191` | `0.092` | `63.17%` (`+13.17%`) | `85.55%` (`+5.55%`) | `93.48%` (`+3.48%`) | `96.65%` (`+1.65%`) | `30.58 m` | **`5.96%`** | **`false`** |
| `osga_rus13` (`384px`) | `val` | — | — | `63.00%` (`+13.00%`) | `85.90%` (`+5.90%`) | `92.71%` (`+2.71%`) | `96.43%` (`+1.43%`) | `30.90 m` | **`5.76%`** | **`false`** |
| `ablation_osga_full` | `val` | — | — | `65.21%` (`+15.21%`) | `88.83%` (`+8.83%`) | `94.53%` (`+4.53%`) | `97.07%` (`+2.07%`) | `32.21 m` | **`7.66%`** | **`false`** |
| `ablation_no_gat` | `val` | — | — | `65.85%` (`+15.85%`) | `89.06%` (`+9.06%`) | `95.40%` (`+5.40%`) | `98.34%` (`+3.34%`) | `32.33 m` | **`8.41%`** | **`false`** |
| `ablation_no_film` | `val` | — | — | `63.63%` (`+13.63%`) | `86.93%` (`+6.93%`) | `93.11%` (`+3.11%`) | `96.75%` (`+1.75%`) | `29.37 m` | **`6.35%`** | **`false`** |
| `ablation_no_ordinal` | `val` | — | — | N/A | N/A | N/A | N/A | N/A | `null` | `null` *(no PMF)* |
| `ablation_no_landmark` | `val` | — | — | `58.56%` (`+8.56%`) | `79.24%` (`-0.76%`) | `88.35%` (`-1.65%`) | `92.95%` (`-2.05%`) | `26.78 m` | **`3.25%`** | `true` *(uncalibrated raw PMF)* |
| `local_384_rus13_v2_emd` | `val` | — | — | `59.19%` (`+9.19%`) | `84.15%` (`+4.15%`) | `93.11%` (`+3.11%`) | `96.20%` (`+1.20%`) | `29.13 m` | **`4.41%`** | `true` *(uncalibrated raw PMF)* |

---

## 2. Critical Contradictions & Defects

1. **Direct backend contradiction (`calibrated: true` vs. `is_calibrated: false`):**
   - `osga/predictor.py:38` loads ONLY `uncertainty_threshold_p90` from `calibration.json` (ignoring `interval_calibration.is_calibrated`).
   - `backend/app/services/inference_service.py:187` sets `calibrated = predictor.threshold is not None`.
   - As a result, **`POST /api/predict` returns `"calibrated": true`** for `osga_full/best.pt`, directly contradicting **`GET /api/uncertainty/calibration?run=osga_full&split=test`** which reports **`is_calibrated: false` (`MCE = 7.77%`)**!
2. **Missing `UNCALIBRATED` warning in Tab 12 UI:** Confirmed visually in [final_step_157.png](file:///C:/Users/Hemanth/.gemini/antigravity/brain/93a90aac-a4f0-4cb6-bbce-87627b482b6d/browser_evidence/24fb9c69-e504-47d9-ad83-351bc111ce5b/final_step_157.png): the green Observed Coverage curve lies far above the dashed ideal line (`50% → 68.46%`, **over-conservative / under-confident Gaussian-smoothed targets!**), MCE displays `9.6%`, yet **no `UNCALIBRATED` or temperature-scaling status badge appears** anywhere on Tab 12.
3. **Weak uncertainty-error correlation:** `r(σ, |Err|) = 0.216` (`osga_ensemble_best` test), `0.191` (`osga_rus13`), `0.169` (`osga_full`) — raw PMF variance explains only `~3–5%` of error variance (`r² ≈ 0.047`).
4. **Extreme heavy-tail PMF interval observed in live UI:** On `osga_ensemble_best`, Tab 12's Top-8 uncertainty table shows Case **`3100.0`** (`male`, Actual `15m`, Pred `15.6m`, SD `20.21m`) with **`90% PI = [3, 207]`** (`204` months wide on a 15-month-old infant!). ID also renders as float `3100.0`.
5. **Reliability diagram scale mismatch (minor):** Tab 12 Reliability Diagram plots `mean_abs_err` (`3.55–7.36m`) alongside `mean_std` (`8.10–11.83m`) on the same y-axis — visually confirming predicted `σ` (`~9.9m` avg) runs `~1.7×` wider than actual MAE (`~5.93m`, expected for Gaussian `√(π/2) ≈ 1.25×` of RMSE `8.19m` only when calibrated).
6. **Cause of over-coverage:** Training with soft Gaussian target `σ = 6.0` months inherently broadens the predicted PMF, inflating central coverage on `50%` and `80%` quantiles (`local_384_rus13_v2_emd` with adaptive `σ = 2.5–6.0` narrows MCE from `5.76%` → `4.41%`!).
