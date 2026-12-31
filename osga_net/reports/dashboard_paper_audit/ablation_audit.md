# Table V Ablation Study Audit — `OSGA-Net`

> **Source Verified:** `GET /api/evaluation/ablation?split={test,val}`, `runs/ablation_*/args.json`, SHA-256 checksums, and live browser Tab 10.

---

## 1. Exact Table V Results Displayed in Dashboard (Held-Out Dev Test, `n = 1,135`)

| UI Row Label | Actual Run Dir | `img_size` | Epochs / Init | `params` | `ms/img` | Val MAE / RMSE | Test MAE / RMSE | `R²` (Test) | `±6m / ±12m` | vs Full | `SHA-256` prefix |
|---|---|---:|---|---:|---:|---|---|---:|---|---:|---|
| `Full OSGA-Net` | `ablation_osga_full` | **`384`** | `10+30`, `ep 23` | `28.09M` | `21.3` | `6.53 /` **`10.08`** | `6.40 / 8.78` | `0.9547` | `58.8% / 86.1%` | `0.00%` | `512e8c73` |
| `− GAT` | `ablation_no_gat` | `384` | `10+30`, `ep 22` | `24.54M` | `27.7` | **`6.45`** `/ 8.76` | **`6.28`** `/ 8.49` | **`0.9577`** | `59.3% / 87.8%` | **`−1.78%`** | `6f7c260b` |
| `− FiLM` | `ablation_no_film` | `384` | `10+30`, `ep 34` | **`29.56M`** | `17.4` | **`6.43`** `/ 8.83` | `6.44 / 8.73` | `0.9553` | `58.1% / 85.0%` | `+0.61%` | `4079e524` |
| `− Ordinal head` | `ablation_no_ordinal` | `384` | `10+30`, `ep 35` | `27.97M` | `19.1` | **`6.43`** `/ 8.84` | **`6.36`** `/ 9.00` | `0.9524` | `60.6% / 85.6%` | **`−0.67%`** | `03fd889e` |
| `− Landmark head` | `ablation_no_landmark` | `384` | `0+40`, `ep 21` | `24.84M` | `18.8` | `6.77 / 9.30` | `6.64 / 8.99` | `0.9525` | `57.4% / 84.0%` | `+3.78%` | `2abc9e21` |
| `Full OSGA-Net (original 512px)` | `osga_original` | **`512`** | **`0+18`, `ep 4` (`from osga_aug`)** | `28.09M` | `37.0` | `6.45 / 8.68` | **`6.23 / 8.48`** | `0.9577` | `59.6% / 87.0%` | **`−2.58%`** | **`317578d0` (DUP!)** |

---

## 2. Controlled Baselines (Backend `/api/evaluation/ablation`, NOT Shown in Tab 10 Table)

| Baseline | Val MAE / RMSE | Test MAE / RMSE | Note |
|---|---|---|
| `base_resnet18` | `9.24 / 11.95` | `9.08 / 11.54` | Image-only ResNet-18 |
| `base_resnet50` | `9.12 / 11.54` | `8.43 / 11.25` | Image-only ResNet-50 |
| `base_effnet_concat` | `6.62 / 8.96` | `6.57 / 8.87` | EffNetV2-S + concat |
| `base_effnet_xattn` | `6.71 / 9.01` | `6.52 / 8.80` | EffNetV2-S + cross-attention |
| `base_attn_cnn` | `6.78 / 9.09` | `6.49 / 8.77` | Attention-Guided CNN |
| `base_transformer` | `6.36 / 8.66` | `6.32 / 8.65` | Two-Stage Transformer (`27%` of ensemble!) |
| `base_ensemble` | `6.27 / 8.66` | `6.06 / 8.40` | Multi-baseline ensemble |

*(Note: `global-local fusion` is NOT implemented as a Table V ablation; only `local_384_rus13_v2_emd` enables `use_global_branch=True`, and it is absent from Tab 10.)*

---

## 3. Critical Scientific Validity Issues in Table V

1. **Ablations do NOT support the paper's claims for GAT, FiLM, or Ordinal head at `384px`:**
   - Removing **GAT** (`−GAT`) **improves** test MAE by **`−0.12m` (`−1.78%`)** and test RMSE (`8.49` vs `8.78`) and val MAE (`6.45` vs `6.53`). Because `ablation_osga_full` ran pre-STEP-4 (`mean` heatmap loss + KL leak), its 13 landmarks collapsed — so GAT propagated noisy/collapsed palm features!
   - Removing **Ordinal head** (`−Ordinal`) **improves** MAE on both val (`6.43`) and test (`6.36`), though it degrades test RMSE (`9.00` vs `8.78`) and forfeits uncertainty (`calibration.json = null`).
   - Removing **FiLM** (`−FiLM`) substitutes concatenation via `concat_proj`, **adding `+1.47M` parameters** (`29.56M` vs `28.09M`), confounding the ablation — and still beats `Full` on val MAE (`6.43` vs `6.53`).
   - Only **Landmark head** removal (`−Landmark`) clearly hurts (`+0.24m` test MAE, `+3.78%`).
2. **Duplicate checkpoint aliasing:** `osga_original/best.pt`, `osga_full/best.pt`, `osga/best.pt`, and `osga_aug_512/best.pt` all share **identical SHA-256 `317578d05468ff75...`**. Appending `osga_original` (`512px`, `epochs1=0`, stopped at `ep 4` warm-started from `osga_aug`) into a `384px` `10+30` ablation table violates controlled single-factor comparison.
3. **Outlier spike in `ablation_osga_full` val RMSE:** `10.08m` vs `8.78m` test RMSE warrants outlier inspection before publication.
4. **Missing statistical significance column:** Tab 10 shows 95% MAE CIs (all heavily overlapping: `[6.08, 6.76]` vs `[5.98, 6.64]` vs `[6.10, 6.82]`), and the backend exposes `/api/statistics/bootstrap` paired bootstrap testing, **but Tab 10 does not display paired p-values / significance**.
5. **Latency inversion:** `−GAT` (`24.54M`) reports `27.7 ms/img` vs `Full` (`28.09M`) `21.3 ms/img` (measurement noise across runs, not compute cost).
6. **Training duration anomaly:** `ablation_osga_full` logs `616m` (`36,941s`) vs `175–288m` for sibling ablations and `91m` for `osga_original` (because `osga_original` ran only 4 Stage-2 epochs).
