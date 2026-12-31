# Model Architecture & Checkpoint Audit — `OSGA-Net`

> **Scope:** Read-only verification of every checkpoint referenced by the dashboard against the IEEE paper specification (`OSGA-Net_IEEE_Format_RealData.docx`).

---

## 1. Active Dashboard Model Split (3 Models Under 1 Selection)

When the user opens `http://127.0.0.1:8000/` on default selection **`osga_ensemble_best`**:

| Dashboard Surface | Actual Model / Artifact Loaded | Resolution | Landmark Scheme | Single `.pt` Checkpoint? |
|---|---|---|---|---|
| Tabs `1. Overview` (MAE/subgroups), `9. Evaluation`, `11. Subgroups`, `12. Uncertainty` | `runs/osga_ensemble_best` (`7-PMF Bayes L1 median` + `base_transformer_tta`, `a=0.27`) | Mixed (`384px` + `512px`) | Mixed (`legacy13` + `rus13` + `no_landmark`) | **NO** (prediction blend) |
| Tab `1. Overview` (`Active Run` Ep 10/18, `Train Loss` `0.388`) | `training_manager` last status → **`osga`** | `512px` | `legacy13` (template) | Stale status from `osga` |
| Tabs `3–5. Training/Monitor`, `6. Landmarks (13)`, `7. Graph Attention` | **`runs/osga_rus13/best.pt`** (via `singleCkptRunId` fallback) | `384px` | **`rus13` (TW-RUS 13)** | Yes |
| Tab `8. Bone Age Prediction` (`Active Default`) | **`runs/osga_full/best.pt`** (via `config.py::CKPT_PATH`) | `512px` | **`legacy13` (template, collapsed)** | Yes |

*Backend proof:* `GET /api/landmarks/14686?run=osga_ensemble_best` and `GET /api/graph-attention/14686?run=osga_ensemble_best` both return **HTTP `503`** (`"Requested checkpoint not found or loaded."`).

---

## 2. Exact Checkpoint Inventory, Hashes & Configurations

| Checkpoint | SHA-256 | Size (bytes) | `img_size` | Scheme | `model.parameters()` | `state_dict` elements* | Epoch | `use_chron` | `heat_mode` / `pool_mode` |
|---|---|---:|---:|---|---:|---:|---:|---|---|
| `runs/osga_full/best.pt` | `317578d05468ff753f7c03452c5857727cdc6ce355453f07e22cf268eee5eaaf` | 113,229,966 | `512` | `legacy13` | `28,089,666` | `28,244,815` | `4` | `false` | `standard` / `roi_align` |
| `runs/osga/best.pt` | **`317578d05468ff75...` (BYTE-IDENTICAL)** | 113,229,966 | `512` | `legacy13` | `28,089,666` | `28,244,815` | `4` | `false` | `standard` / `roi_align` |
| `runs/osga_original/best.pt` | **`317578d05468ff75...` (BYTE-IDENTICAL)** | 113,229,966 | `512` | `legacy13` | `28,089,666` | `28,244,815` | `4` | `false` | `standard` / `roi_align` |
| `runs/osga_aug_512/best.pt` | **`317578d05468ff75...` (BYTE-IDENTICAL)** | 113,229,966 | `512` | `legacy13` | `28,089,666` | `28,244,815` | `4` | `false` | `standard` / `roi_align` |
| `runs/osga_rus13/best.pt` | `d90185f30cf13dd72753caa6c91e9b82901c9b4e8a0a8ccad30ee5853fb6a979` | 106,888,480 | `384` | `rus13` | `26,502,661`† | `26,657,810` | `11` | `false` | `multiscale` / `roi_align` |
| `runs/ablation_osga_full/best.pt` | `512e8c73fc99b06d12973afaa687558d8a0e64e786716233185d0e639fa37211` | 113,229,966 | `384` | `legacy13` | `28,089,666` | `28,244,815` | `23` | `false` | `standard` / `roi_align` |
| `runs/ablation_no_gat/best.pt` | `6f7c260bc686a2512b1136058cb058b1ef365bf6032caa1feb7d99269227cebe` | 99,032,852 | `384` | `legacy13` | `24,541,505` | `24,696,485` | `22` | `false` | `standard` / `roi_align` |
| `runs/ablation_no_film/best.pt` | `4079e524bca5fe111bf588b270af7592ae9b874ed674d53f63e28933b8d28b11` | 119,127,049 | `384` | `legacy13` | `29,563,842` | `29,718,991` | `34` | `false` | `standard` / `roi_align` |
| `runs/ablation_no_ordinal/best.pt` | `03fd889ee5caae0e161d1a3d48f0ba33dc294156e747f7a308fbb1423963edb7` | 112,764,174 | `384` | `legacy13` | `27,973,215` | `28,128,364` | `35` | `false` | `standard` / `roi_align` |
| `runs/ablation_no_landmark/best.pt` | `2abc9e21d00880106daf8fcb235caae7c5e18c7c13558eceaa368754e47618af` | 100,235,417 | `384` | `legacy13` | `24,842,805` | `24,997,210` | `21` | `false` | `none` / `roi_align` |
| `runs/osga_advanced_mae38/local_384_rus13_v2_emd/best_joint.pt` | `c9682001cb9a6edd12afe068042974b568517e8681fd43d8ccbe74d40c9d0265` | 335,289,354 | `384` | `rus13` | `27,828,616`† | `27,983,765` | `25` | `false` | `multiscale` / `soft_heatmap (c4)` |

*\*`state_dict` element counts exceed `model.parameters()` by `~155K` non-trainable buffers (BatchNorm `running_mean`/`running_var`/`num_batches_tracked`, `adj`, `bins`).*
*†Computed directly as `state_dict_elems − 155,149` buffer offset (approx. exact within ±100 for `local_v2` which adds `c4_proj` BN buffers); `ablation_*` and `osga_full` `model.parameters()` come directly from `metrics_test.json::total_params`.*

---

## 3. Layer-by-Layer Parameter Breakdown (`osga_full/best.pt`, `GET /api/model/architecture`)

| Layer ID | Module | Input Shape | Output Shape | Live Params |
|---|---|---|---|---:|
| `backbone` | EfficientNetV2-S | `[B, 3, 512, 512]` | `[B, 1280, 16, 16]` | `20,177,488` |
| `landmark_head` | `heat_head` + `coord_embed` | `[B, 1280, 16, 16]` | `[B, 13, 64, 64] + [B, 13, 2]` | `3,250,701` |
| `roi_align` | `torchvision.ops.roi_align` | `[B, 1280, 16, 16] + [B, 13, 2]` | `[B, 13, 1280]` | `0` |
| `film` | `meta_mlp` + `node_emb` + `film` | `[B, 13, 1280] + [Sex, Chron, Mask]` | `[B, 13, 1280]` | `340,480` |
| `gat` | `gat1` + `gat2` (4×256) | `[B, 13, 1280]`, 20 edges | `[B, 13, 1024]` | `3,678,208` |
| `ordinal_head` | `readout` + `head` (228 bins) | `[B, 13, 1024]` | `[B, 228] + μ, σ` | `642,789` |
| **Sum** | | | | **`28,089,666`** |

*API Bug:* `GET /api/model/architecture?run=osga_rus13` returns `img_size: 512` (inherits default `osga_full` `512px` from `inference_service.get_status()`!) and `total_params: None`, even though `osga_rus13/best.pt` is `384px`!

---

## 4. `osga_ensemble_best` Exact Composition (Weights Fit Strictly on `val`)

From [config.json](file:///c:/Users/Hemanth/Downloads/OSGA-NET-Architecture-main/OSGA-NET-Architecture-main/osga_net/runs/osga_ensemble_best/config.json):
- `ablation_no_film_tta`: `0.1156` (`384px`, `legacy13`, **NO FiLM!**)
- `ablation_no_gat_tta`: `0.1156` (`384px`, `legacy13`, **NO GAT!**)
- `osga_full_tta`: `0.1156` (`512px`, `legacy13`, collapsed landmarks)
- `osga_rus13_tta`: `0.1156` (`384px`, `rus13`, weak Otsu template)
- `ablation_osga_full`: `0.1156` (`384px`, `legacy13`, pre-STEP-4)
- `ablation_no_landmark`: `0.1156` (`384px`, **NO landmark head!**)
- `local_384_rus13_v2_emd_tta_flip`: `0.0365` (`384px`, `rus13`, Escobar-17 QA, GeM global + `c4 soft_heatmap` + `sex_residual_head` + EMD)
- `base_transformer_tta`: `0.2700` (Two-Stage Transformer baseline!)

**Scientific implication:** `osga_ensemble_best` is a heterogeneous 8-member ensemble mixing ablations, `legacy13`, `rus13`, and a transformer — it **cannot** be presented as a single OSGA-Net architecture evaluation matching the paper.

---

## 5. Key Deviations From IEEE Paper Spec

1. **Duplicate checkpoint aliasing:** `osga`, `osga_original`, `osga_full`, and `osga_aug_512` are byte-identical (`ep 4`, `epochs1=0`, `512px`).
2. **Input channels & size:** `[B, 3, 512, 512]` (or `384`) RGB-replicated CLAHE vs. paper `1×384×384`.
3. **Heatmap resolution:** `48×48` (`384px`) / `64×64` (`512px`) vs. paper `12×12`.
4. **Metadata:** Sex-only (`use_chron=False`) vs. paper `(sex, chronological age)`.
5. **GAT library:** Dense pure-PyTorch `GATLayer` vs. paper PyTorch Geometric mention.
6. **Calibration:** No temperature scaling; `calibration.json` contains only `uncertainty_threshold_p90` review threshold.
