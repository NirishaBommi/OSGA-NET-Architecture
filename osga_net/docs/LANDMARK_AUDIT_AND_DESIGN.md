# OSGA-Net 13-Landmark Audit & Anatomical Localization Design

**Scope:** Audit of the existing 13-ossification-region localization pipeline (`osga/landmarks.py`, `osga/dataset.py`, `osga/model.py`, `osga/losses.py`, `osga/predictor.py`, `train.py`, `backend/app/services/inference_service.py`, `frontend/src/components/workstation/InterpretabilityPanels.tsx`) and engineering design for anatomically grounded localization, preprocessing, validation, quality control, and explainable visualization.

---

## 1. Audit of Current Pipeline (8 Required Questions)

### 1.1 How the Current 13 Points Are Generated
- **Training Supervision (`osga/dataset.py` + `osga/landmarks.py`):** Because RSNA Pediatric Bone Age ships age and sex labels without joint coordinates, the active `--landmark_source template` mode calls `hand_bbox(sq)` on the preprocessed square radiograph and linearly maps the static `13 × 2` constant `TEMPLATE` inside that box, then renders `13 × 48 × 48` Gaussian maps (`sigma = 1.5`) via `render_heatmaps()`.
- **Model Inference (`osga/model.py`):** `OSGANet.heat_head` passes the single-scale `1280 × 12 × 12` (stride 32) EfficientNetV2-S feature map through two `Conv2d → BatchNorm2d → ReLU → Upsample(×2)` blocks to produce `[B, 13, 48, 48]` heatmaps (`input / 8`), followed by spatial softmax (`SOFTARGMAX_BETA = 30.0`) to compute expected normalized coordinates `coords` of shape `[B, 13, 2]`.

### 1.2 Does `template_landmarks()` Use Fixed Normalized Coordinates?
- **Yes.** `TEMPLATE` (`osga/landmarks.py:44-49`) is a hardcoded `13 × 2` array covering normalized positions within `[x0, x1] × [y0, y1]`. It only shifts and scales uniformly inside the axis-aligned foreground box and cannot adapt to finger spread, flexion, wrist tilt, lateral rotation, or asymmetric pathology.

### 1.3 Does Otsu Thresholding Produce Accurate Hand Bounding Boxes?
- **Only partially.** `hand_bbox()` blurs with a `5 × 5` kernel, checks `border.mean() > 127` for inverted film, applies binary Otsu thresholding + `5 × 5` morphological opening, and keeps the single largest connected component. It fails or degrades when:
  1. Bright scanner borders, collimator edges, or radiographic markers (`L`/`R`) touch or connect to the hand/forearm silhouette.
  2. Wide collimator margins distort `border.mean()`, causing misclassified inversion or overly large `[0.05, 0.95]` fallback boxes.

### 1.4 Is Image Orientation Handled Correctly?
- **No.** Neither `prepare_image()` nor `template_landmarks()` detects upright (`0°`) vs. inverted (`180°`, wrist at top) vs. sideways (`±90°`) radiographs.

### 1.5 Is the Thumb Side Identified Correctly?
- **No.** `TEMPLATE` hardcodes thumb coordinates on image **right** (`mc1_epiphysis = [0.82, 0.62]`, `phalanx_thumb_prox = [0.90, 0.48]`, `radius_distal = [0.65, 0.93]`, `ulna_distal = [0.35, 0.93]`). Whenever a PA hand radiograph has the thumb on image **left**, `template_landmarks()` maps thumb nodes onto the pinky side and reverses radius/ulna and metacarpals I–V.

### 1.6 Do Heatmap Channels Match the Intended Anatomical Regions?
- **Internal ordering (`NODE_NAMES`, `0..12`) matches strictly:**
  - `0`: `radius_distal` (Distal Radius)
  - `1`: `ulna_distal` (Distal Ulna)
  - `2`: `carpal_scaphoid_lunate` (Scaphoid-Lunate Region — explicitly defined as a single combined localization target representing the radial carpal scaphoid-lunate zone, not two separate bone detectors)
  - `3`: `carpal_capitate` (Capitate)
  - `4`: `carpal_hamate` (Hamate)
  - `5`: `carpal_triquetrum` (Triquetrum)
  - `6`–`10`: `mc1_epiphysis` … `mc5_epiphysis` (First–Fifth Metacarpal Epiphyses)
  - `11`: `phalanx_thumb_prox` (Thumb Proximal Phalanx)
  - `12`: `phalanx_mid_prox` (Middle Finger Proximal Phalanx — verified `TEMPLATE[12] = [0.52, 0.28]` directly proximal to `mc3_epiphysis = [0.52, 0.42]`, confirming proximal phalanx of the middle finger rather than middle phalanx).
- **Spatial fidelity gap:** Because `heat_head` only taps single-scale stride-32 `12 × 12` features and existing checkpoints were trained purely against static `template` maps (`backbone_lr_mult=1.0`), spatial accuracy against true radiologist joint anatomy has **not** yet been established on independent ground truth.

### 1.7 Are Predicted Coordinates Transformed Correctly Into Original X-Ray Coordinates?
- **Partially:** `BoneAgePredictor.predict()` uses exact unpadding `x_orig_px = u * S - px`, `y_orig_px = v * S - py` for `prepare_image()`. However:
  1. `inference_service.extract_xai()` (which powers `/api/landmarks/{image_id}` and the `7. Landmarks (13)` dashboard tab) did **not** compute or return `x_orig_px`, `y_orig_px`, or `orig_b64`, showing only the padded `384 × 384` square image.
  2. No invertible transform metadata existed to map across optional background crops or orientation normalization, and out-of-bounds predictions landing in padded borders were not flagged.

### 1.8 Is Graph Node Order Consistent Throughout Training and Inference?
- **Yes.** Indices `0..12` follow `NODE_NAMES` consistently across `osga/landmarks.py`, `osga/dataset.py`, `osga/model.py`, `osga/predictor.py`, `backend/app/services/inference_service.py`, `backend/app/api/model.py`, and `InterpretabilityPanels.tsx`.

---

## 2. Summary of Current Limitations
1. Static template pseudo-landmarks conflate foreground bounding boxes with anatomical joints and invert thumb/radius vs. ulna on thumb-left views.
2. Standard `heat_head` upsamples solely from `12 × 12` stride-32 features, discarding crisp epiphyseal/carpal edge features present at stride-8 (`48 × 48`) and stride-16 (`24 × 24`).
3. Raw maximum heatmap activation (`heat[k].max()`) was surfaced under `"confidence"`, which can mislead readers into treating an uncalibrated logit magnitude as a calibrated probability.
4. No landmark validation metrics (MRE, Euclidean error, PCK, per-channel error, failure rate), quality-control rules, or annotation CSV template existed.
5. Existing trained checkpoints (`runs/ablation_osga_full/best.pt`, `runs/osga/best.pt`, etc.) must remain 100% loadable (`strict=True`) without altering or overwriting saved experimental results.

---

## 3. Proposed Improvements & Backward-Compatible Design

### 3.1 Canonical Anatomical Registry & Quality Control (`osga/landmarks.py`)
- Preserve exact `NUM_NODES = 13`, `NODE_NAMES`, and `EDGES` (20 edges).
- Add `LANDMARK_SPECS` metadata (`index`, `internal_name`, `display_name`, `anatomical_definition`, `region_group`, deterministic 13-color palette `LANDMARK_COLORS`).
- Add `detect_hand_roi()` + `estimate_hand_orientation()` (border artifact suppression, foreground mask via largest valid connected component away from collimator frames, orientation angle `0/90/180/270`, and radial-ulnar/thumb asymmetry heuristic returning `thumb_side` and confidence).
- Upgrade `template_landmarks()` (backed by `template_landmarks_with_meta()`) to mirror horizontally when `thumb_side == "left"` and rotate when wrist is inverted, always tagging outputs as `"pseudo_landmark"`.
- Add `assess_landmark_quality()` checking out-of-bounds pixels, collapsed/duplicate nodes (`min_dist < 0.015`), spatial inversions (distal forearm vs. carpals/metacarpals, thumb vs. fifth metacarpal relative to detected `thumb_side`), diffuse/noisy heatmaps, and high spatial spread (`spatial_std_norm`), flagging `needs_review`.
- Add `evaluate_landmarks()` (MRE, Mean Euclidean Error in px & normalized units, per-landmark 0–12 breakdown, PCK at thresholds `[0.02, 0.05, 0.10]`, heatmap peak mass, failure rate) — requiring independent `gt_valid` annotations and refusing to compute "anatomical accuracy" from template pseudo-labels.

### 3.2 Invertible Preprocessing & Coordinate Metadata (`osga/dataset.py`)
- Introduce `TransformMeta` dataclass & `preprocess_hand_radiograph(gray, img_size=384, normalize_orientation=False, trim_border=False)` tracking `orig_w`, `orig_h`, `crop_box`, `rotation_k90`, `flipped_lr`, `inverted_film`, `pad_x`, `pad_y`, `side`, `thumb_side`, and `orientation_status`, with exact `to_original_px()` and `to_model_norm()` invertible transforms.
- Keep `prepare_image(gray, img_size)` 100% backward-compatible in return signature `(sq, (px, py, S, w, h))`.

### 3.3 Multi-Scale Anatomical Detector Without Breaking Existing Checkpoints (`osga/model.py`, `osga/losses.py`)
- Preserve `OSGANet(..., heat_mode="standard")` as the default so all existing checkpoints load unchanged (`strict=True`).
- Add `MultiScaleLandmarkHead` (`heat_mode="multiscale"`), extracting intermediate stages of `EfficientNetV2-S.features`:
  - `features[0..3]` (stride 8, `48 × 48`),
  - `features[4..5]` (stride 16, `24 × 24`),
  - `features[6..8]` (stride 32, `12 × 12`),
  fusing them via top-down FPN lateral projections and residual refinement blocks into `[B, 13, 48, 48]` spatial heatmaps.
- Add `soft_argmax_with_stats()` extracting normalized `(x, y)` coordinates, spatial spread (`coords_std`), normalized spatial entropy (`coords_entropy`), and spatial probability peak mass (`peak_mass`) for uncertainty reporting on both `standard` and `multiscale` models.
- Expand `osga/losses.py` with configurable Stage 1 / Stage 2 loss weights (`lam`, `coord_loss_weight`) and masked `landmark_coord_loss()` for expert CSV supervision.

### 3.4 Supervision, Validation Script, Configs & Annotation Template
- Explicit CLI/API modes `--landmark_source {csv,template,none}` and `--heat_mode {standard,multiscale}`.
- Add `data/landmark_annotations_template.csv` (`image_id,x0,y0,...,x12,y12`).
- Add `scripts/validate_landmarks.py` (reports localization metrics strictly against annotated CSVs and blocks pseudo-label self-scoring).
- Add clean experiment configs under `configs/` (`osga_template_baseline.json`, `osga_multiscale_csv.json`, `osga_multiscale_template.json`, `osga_no_landmark.json`).

### 3.5 Predictor, Backend API & Dashboard (`7. Landmarks (13)`)
- Distinguish **`expert_annotated`**, **`pseudo_landmark`**, and **`model_predicted`** everywhere in API responses and UI.
- Label raw heatmap peaks honestly as `Raw Peak Activation (Uncalibrated)` alongside spatial spread `σ_xy` (`spatial_std_norm`) and entropy.
- Upgrade `7. Landmarks (13)` (`InterpretabilityPanels.tsx`) with 13-color consistency, Original X-ray vs. Preprocessed CLAHE view toggle, all 6 requested visualization modes, individual clickable landmark detail + isolated heatmap, Quality Control panel, and clean `GT vs Prediction` / `Pseudo-landmark vs Prediction` modes.
