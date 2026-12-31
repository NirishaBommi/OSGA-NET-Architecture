# Subgroup Metrics Audit — `OSGA-Net`

> **Active Model:** `osga_ensemble_best` (`dev_test`, `n = 1,135`) · **Exact Cutoffs Verified in `osga/metrics.py::stratified`:**  
> Female: `younger_female` ≤ **`132.0 m` (`11 y`)**, `older_female` > **`132.0 m`** · Male: `younger_male` ≤ **`156.0 m` (`13 y`)**, `older_male` > **`156.0 m`**.

---

## 1. Held-Out Dev Test Subgroups (`n = 1,135`, All 8 Bands Verified)

| Subgroup | `n` | MAE (m) | RMSE (m) | `R²` | Pearson `r` | Median AE | Bias (`pred − true`) | `±6m` | `±12m` | Shown on Tab 11? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `male` | `615` | `5.52` | `7.80` | `0.9657` | `0.9828` | `4.11` | `+0.50m` | `65.9%` | `90.4%` | Yes |
| `female` | `520` | `6.41` | `8.62` | `0.9487` | `0.9744` | `5.08` | `-0.94m` | `56.2%` | `87.7%` | Yes |
| `younger_band` (`F≤11y ∪ M≤13y`) | `768` | `6.52` | `8.81` | `0.9358` | `0.9685` | `5.13` | `+0.73m` | `56.0%` | `86.8%` | **NO (omitted!)** |
| `older_band` (`F>11y ∪ M>13y`) | `367` | `4.70` | `6.69` | `0.8599` | `0.9443` | `3.44` | `-2.02m` | `72.8%` | `94.0%` | **NO (omitted!)** |
| `younger_female` (`≤132m`) | `350` | **`6.77`** | **`8.99`** | `0.9024` | `0.9518` | `5.53` | `+0.05m` | `52.9%` | `86.6%` | Yes |
| `older_female` (`>132m`) | `170` | `5.67` | `7.82` | **`0.7546`** | `0.9099` | `3.98` | **`-2.98m`** | `62.9%` | `90.0%` | Yes |
| `younger_male` (`≤156m`) | `418` | `6.30` | `8.67` | `0.9453` | `0.9734` | `4.85` | `+1.31m` | `58.6%` | `87.1%` | Yes |
| `older_male` (`>156m`) | `197` | **`3.86`** | **`5.54`** | `0.8764` | `0.9450` | `2.87` | `-1.20m` | **`81.2%`** | **`97.5%`** | Yes |

*(Parity check: `615 + 520 = 1,135`; `768 + 367 = 1,135`; `350 + 170 = 520`; `418 + 197 = 615`.)*

---

## 2. Validation Split Subgroups (`osga_ensemble_best`, `n = 1,262`)

| Subgroup | `n` | MAE (m) | RMSE (m) | `R²` | Bias | `±6m` | `±12m` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `male` | `684` | `5.77` | `8.08` | `0.9646` | `-0.10m` | `63.2%` | `88.2%` |
| `female` | `578` | `6.37` | `8.65` | `0.9482` | `-0.33m` | `59.3%` | `85.6%` |
| `younger_band` | `855` | `6.60` | `8.79` | `0.9389` | `+0.75m` | `56.6%` | `84.2%` |
| `older_band` | `407` | `4.86` | `7.31` | `0.8161` | `-2.21m` | `71.5%` | `92.9%` |
| `younger_female` | `390` | `6.67` | `8.87` | `0.9098` | `+0.85m` | `56.7%` | `83.6%` |
| `older_female` | `188` | `5.73` | `8.16` | `0.6944` | `-2.77m` | `64.9%` | `89.9%` |
| `younger_male` | `465` | `6.55` | `8.73` | `0.9480` | `+0.67m` | `56.6%` | `84.7%` |
| `older_male` | `219` | `4.12` | `6.49` | `0.8094` | `-1.73m` | `77.2%` | `95.4%` |

---

## 3. Clinical & Consistency Findings

1. **Consistent pubertal-tail regression-to-the-mean bias:** `older_female` exhibits **`−2.98m`** test bias (`−2.77m` val; lowest `R² = 0.7546` test / `0.6944` val); `younger_male` exhibits `+1.31m` test bias; `younger_female` remains the highest-error subgroup (`6.77m` MAE, `8.99m` RMSE, only `52.9%` within `±6m`).
2. **Maximum outliers:** `47.19m` max error in `younger_male` (`test`); `36.41m` in `younger_female`.
3. **Overview vs. Tab 11 mismatch:** `ResearchWorkstation.tsx` Overview plots all **8** subgroups, whereas `AnalyticsPanels.tsx:332` (`mode === "subgroups"`) hardcodes only **6** rows and omits `younger_band` & `older_band`.
4. **All numbers verified live in browser Tab 11** (`final_step_157` session) and match `api_audit_facts.json` + `ensemble_summary.json` identically.
