# Manuscript Consistency Audit & Change List (Phase 8)

**Source audited:** `media_1796471025197_f08c0826.docx` (copied read-only to preserve original)
**Verified output:** `docs\OSGA-Net_paper_verified.docx`

## 1. Contradiction & Number Verification Audit (Tables IV & V)

| Table / Location | Claim / Draft Figure | Source Status in Repository | Real Measured Result (`development split: 10,214 / 1,262 / 1,135`) |
|---|---|---|---|
| Table IV / Abstract / Sec VII-A / Sec VIII | Source docx said `'pending training'`; external user screenshot showed `OSGA-Net = 6.23 mo` | **UNSUPPORTED as official Table II** (internal dev split only) | **`6.23 mo`** matches `osga_original` (512px dev test: `6.233 mo`, val `6.454 mo`); fair 384px `ablation_osga_full` is **`6.40 mo`** test / **`6.53 mo`** val |
| Table V (Without GAT) | External draft `6.28 mo`; source docx `TBD` | **MEASURED** (`runs/ablation_no_gat`) | **`6.28 mo`** test / **`6.45 mo`** val |
| Table V (Without FiLM) | External draft `6.44 mo`; source docx `TBD` | **MEASURED** (`runs/ablation_no_film`) | **`6.44 mo`** test / **`6.43 mo`** val |
| Table V (Without Ordinal head) | External draft `6.36 mo`; source docx `TBD` | **MEASURED** (`runs/ablation_no_ordinal`) | **`6.36 mo`** test / **`6.43 mo`** val |
| Table V (Without Landmark head) | External draft `6.50 mo`; source docx `TBD` | **UNSUPPORTED `6.50`** vs **MEASURED** (`runs/ablation_no_landmark`) | **`6.64 mo`** test / **`6.77 mo`** val |
| Controlled Baselines (Sec VI-A, Test n=1,135) | `EffNetV2-S + concat`, `ResNet-18/50`, `XAttn`, `AttnCNN`, `Transformer`, `Ensemble` | **ALL EVALUATED** (`runs/base_*`) | `Concat` **`6.57m`**, `XAttn` **`6.52m`**, `AttnCNN` **`6.49m`**, `Transformer` **`6.32m`**, `ResNet-50` **`8.43m`**, `ResNet-18` **`9.08m`**, `Ensemble` **`6.06m`** (`val 6.27m`) |

## 2. Architecture & Protocol Mismatches Reconciled
- Input channels: `3 × 384 × 384` (grayscale repeated 3× with ImageNet norm) instead of `1 × 384 × 384`.
- Heatmap resolution: `13 × 48 × 48` (`input / 8` via two 2× upsample blocks) instead of `13 × 12 × 12`.
- Landmarks: Otsu bounding-box weak template prior (`landmark_source='template'`), 13th node `phalanx_mid_prox`.
- GAT: Pure-PyTorch dense 2-layer 4-head GAT over `20` undirected edges (no PyTorch Geometric dependency).
- Optimizer & Config: `AdamW`, `bs=8 × accum 4` (eff. 32, AMP), rotation `±15°`, sex-only FiLM (`use_chron=False`).

## 3. Applied Document Edits
- **Abstract (Paragraph 8)**: Replaced `'instead of reporting real-oriented data numbers'` with actual measured dev-split metrics (`6.53m` val / `6.40m` test at `384×384`, Ensemble `6.06m`) and all 6 controlled baseline figures.
- **Section IV-A (Paragraph 71)**: Documented actual `[B, 3, 384, 384]` input replication and CLAHE padding.
- **Section IV-B (Paragraph 73)**: Corrected landmark count/names (`phalanx_thumb_prox`, `phalanx_mid_prox`), `13×48×48` resolution, and Otsu template weak supervision.
- **Section V-C (Paragraph 105)**: Updated augmentation spec to match `osga/dataset.py` (`±15°`, flip, scale, shift, jitter).
- **Section VI-D (Paragraph 121)**: Corrected PyTorch Geometric claim to pure-PyTorch dense `GATLayer`.
- **Section VII-A Note (Paragraph 134)**: Removed contradictory `'not yet completed training'` disclaimer and anchored numbers to measured OSGA-Net, Ensemble, and baseline runs.
- **Section VII-E Planned Ablation Text (Paragraph 142)**: Replaced `'cannot be filled'` with verified evidence-bound Table V interpretation highlighting overlapping CIs.
- **Section VIII Limitations (Paragraph 150)**: Updated limitation #1–#6 to reflect measured dev-split scope, Otsu template prior, sex-only FiLM, CI overlaps, and `13×48×48` shape reconciliation.
- **Table II (Table 3)**: Corrected Training sex percentage rounding from `54.3% / 45.7%` to exact `54.2% / 45.8%` (`6,833 / 12,611 = 54.183%`).
- **Table III (Table 4)**: Added actual measured optimizer/batch/epoch configuration beside paper specs.
- **Table IV (Table 7)**: Populated `Proposed OSGA-Net` row with real measured `ablation_osga_full` dev metrics (`6.40m` test / `6.53m` val), explicitly tagged non-comparable to official Table II.
- **Table V (Table 8)**: Replaced `TBD` with measured `384×384` dev validation & dev test MAEs + 95% CIs from `runs/ablation_*`.
- **Table X Appendix B (Table 10)**: Fixed `Input radiograph` (`3×384×384`) and `Landmark heatmaps H` (`13×48×48`).
