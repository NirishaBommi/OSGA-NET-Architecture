# Single-Image Prediction Output Audit — `OSGA-Net`

> **Test Case:** RSNA Held-Out Dev Test Sample **`#14686`** (`1440 × 1561 px`, female, ground-truth reference **`69.0 months`**).  
> **Verification Method:** Live `POST /api/predict` (`sample_id=14686, sex=female`, default checkpoint) + live browser Tab 8 inspection + direct Python `BoneAgePredictor` inference on the same image.

---

## 1. Real Backend Inference Verification (No Hardcoded Demo Data)

| Field | Direct `BoneAgePredictor` (`osga_full/best.pt`) | Live `POST /api/predict` | Live Browser Tab 8 | Parity |
|---|---:|---:|---:|---|
| `result_source` | `model_predicted` | `real_inference` | Real | PASS |
| `checkpoint_id` | `osga_full/best.pt` | `osga_full/best.pt` | `osga_full/best.pt` | PASS |
| `img_size` | `512` | `512` | `512` | PASS |
| `bone_age_months` | `81.6924` | `81.69` | `81.7 mo` | PASS |
| `bone_age_formatted` | `6 y 10 m` | `6 y 10 m` | `6 y 10 m` | PASS |
| `most_probable_age_months` | `83.0` *(argmax)* | `83.0` | `83m` | PASS |
| Reference age | `69.0 m` | `69.0 m` | `Ref 69m` | PASS |
| Error vs Ref | `+12.6924 m` (`\|Err\| = 12.69m`) | `+12.69 m` | `12.7m vs Ref` *(signed!)* | PARTIAL |
| `uncertainty_std_months` | `8.7330` | `8.73` | `±8.7m` | PASS |
| `uncertainty_variance` | `76.2651` *(from PMF)* | `76.27` | `76.3 mo²` | PASS |
| `interval90` | `[67.0, 96.0]` | `[67.0, 96.0]` | `67–96m` | PASS |
| `interval95` | `[64.0, 99.0]` | `[64.0, 99.0]` | `64–99m` | PASS |
| `sum(distribution)` (`228` bins) | `0.99999998` | `228` bins | Rendered AreaChart | PASS |
| `E[y] = Σ k·p(k)` | `81.692367` | `81.69` | `81.7 mo` | PASS |
| `latency` | — | `357.7 ms` | `365 ms` | PASS |
| `calibrated` flag | `threshold=10.91` | **`true` (BUG!)** | Not flagged | **FAIL** |

*Note on `demo-infer`:* `backend/app/api/assessments.py:76` still defines `build_demo_result(...)` (synthetic Gaussian around `138.4m`), used only by the legacy `/assessments/{id}/demo-infer` route. Tab 8 calls `POST /api/predict` exclusively and never uses demo data. One test assessment row for `#14686` was written by `POST /api/predict` during verification (no code, checkpoint, or dataset file modified).

---

## 2. Direct Comparison: `osga_full/best.pt` (Tab 8 Default) vs. `osga_rus13/best.pt` (Tabs 6–7)

| Field (`#14686`, female, ref `69m`) | `osga_full/best.pt` (Tab 8) | `osga_rus13/best.pt` (Tabs 6–7) |
|---|---|---|
| Predicted Bone Age | `81.69 m` (`6 y 10 m`) | `78.09 m` (`6 y 6 m`) |
| Error vs Ref (`69m`) | `+12.69 m` | `+9.09 m` |
| Std `σ` / Var `σ²` | `8.73 m` / `76.27 mo²` | `9.10 m` / `82.75 mo²` |
| Landmark Scheme | `legacy13` (template) | `rus13` (TW-RUS 13, template) |
| Heuristic Landmark QC | **`FAIL`** (`3` OOB, `5` collapsed pairs, `4` high-σ) | `PASS` (though `mc1` error on val = `239.6 px`!) |
| Top 2 Readout Weights | `Hamate 44.8%` + `Triquetrum 38.4%` (`83.1%`) | `Radius 45.8%` + `Ulna 37.7%` (`83.5%`) |

---

## 3. Defects Found on Tab 8 (`Bone Age Prediction`)

1. **Collapsed default checkpoint:** Default `osga_full/best.pt` drops **9 of 13 landmarks into the top-left corner** (`x_norm: 0.016–0.116`, `y_norm: 0.016–0.104`) and 3 out of image bounds (`(-35, 25)`, `(-30.5, 29.6)`, `(-24, 35.2) px`).
2. **Coordinate-space overlay mismatch (Upload & RSNA modes):** `ResearchWorkstation.tsx` overlays `lm.x_norm * 100, lm.y_norm * 100` (which are **padded square** coordinates!) directly over an unpadded `<img>` rendered with `object-contain`. On non-square radiographs (`1440×1561 px` and wider/taller uploads), overlay markers shift relative to the bone anatomy.
3. **Checkpoint dropdown restricted:** Only shows `Active Default (osga_full/best.pt)`, `osga_full/best.pt (val 6.45m)`, and `osga_full/last.pt` — hides `osga_rus13` and `local_384_rus13_v2_emd`.
4. **Ignored `Chron. Age (yrs, optional)` input:** Tab 8 presents an editable chronological-age field, yet all checkpoints have `use_chron=False` and `OSGANet.forward` zeros out `chron_n` and `cm` (`torch.zeros_like(male)`).
5. **Missing side-by-side Original + Preprocessed view:** In upload mode only the raw upload is shown; in RSNA mode only the `384px` CLAHE image is shown (even though `osga_full` runs at `512px`!).
6. **Signed vs. Absolute error label:** Displays `12.7m vs Ref` (signed `pred − ref`) rather than clearly displaying both `Actual Age`, `Signed Error`, and `Absolute Error (|Err|)`.
7. **False `calibrated: true` metadata:** `inference_service.py:187` sets `calibrated = predictor.threshold is not None`, even though `osga_full` has `is_calibrated: False` (`MCE = 7.77%` on test) and no temperature scaling.
8. **Out-of-bounds ROI box returned by API:** `POST /api/predict` returns `regions[0].box_orig_px = [-300.4, -240.4, 230.3, 290.4]`, which the UI does not render or warn about.
9. **Hardcoded `ARCH_NODE_NAMES` fallback:** Falls back to `legacy13` node names if `display_name` is absent.
10. **Processing status:** Shows spinner (`Running OSGA-Net...`) during request and latency (`365ms`) afterward, which works correctly.
