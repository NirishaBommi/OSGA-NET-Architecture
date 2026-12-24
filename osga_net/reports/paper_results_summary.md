# OSGA-Net Experimental Results Summary

- **Primary Run:** `ablation_osga_full`
- **Evaluation Split:** `test` (`development split - not comparable to Table II`)
- **Sample Count (n):** 1135
- **MAE / RMSE / R²:** 6.399m / 8.776m / 0.9547
- **Accuracy (±6m / ±12m):** 58.77% / 86.08%
- **Min / Median / Max AE:** 0.007m / 4.856m / 56.637m

## Table 1 — Dataset Distribution
| Split | Active Manifest Total | Active Male | Active Female | Official Table II Total | Official Male | Official Female | Protocol |
|---|---|---|---|---|---|---|---|
| Train | 10214 | 5534 (54.2%) | 4680 (45.8%) | 12611 | 6833 | 5778 | development split - not comparable to Table II |
| Val | 1262 | 684 (54.2%) | 578 (45.8%) | 1425 | 773 | 652 | development split - not comparable to Table II |
| Test | 1135 | 615 (54.2%) | 520 (45.8%) | 200 | 100 | 100 | development split - not comparable to Table II |
| Total | 12611 | 6833 | 5778 | 14236 | 7706 | 6530 | development split - not comparable to Table II |

## Table 2 — Training Configuration
| Parameter | Actual Run Value | Paper Specification |
|---|---|---|
| Backbone | EfficientNetV2-S | EfficientNetV2-S (ImageNet) |
| Input / Feature / Heatmap Shapes | 3×384×384 / 1280×12×12 / 13×48×48 | 1×384×384 / 1280×12×12 / 13×12×12 |
| Batch Size | 8 × 4 accum (eff. 32) | 32 |
| Optimizer & LR Schedule | AdamW (lr=0.00015, wd=0.0001), Cosine | Adam, Cosine |
| Stage 1 Epochs (pretrain) | 10 (ran 10) | Up to 20 |
| Stage 2 Epochs (joint) | 30 (ran 23) | Up to 50 |
| GAT Architecture | 2 layers × 4 heads, 20 undirected edges (Pure PyTorch) | 2 layers × 4 heads, 18-24 edges (PyG) |
| Ordinal Bins / Heatmap Weight λ | 228 bins (1–228 mo), λ=0.3 | 228 bins, λ=0.3 |
| Landmark Prior & FiLM Metadata | template (Otsu bbox), Sex only (use_chron=False) | Escobar prior, Sex + Chron Age |
| Evaluation Split Tag | development split - not comparable to Table II | Official RSNA 12,611 / 1,425 / 200 |

## Table 3 — Controlled Baselines & Main OSGA-Net Evaluation
| Model | Status | MAE | RMSE | R2 | Acc ≤6m (%) | Acc ≤12m (%) | Params (M) | Inference (ms/img) | Protocol |
|---|---|---|---|---|---|---|---|---|---|
| ResNet-18 (image only) | Evaluated | 9.075 | 11.544 | 0.9217 | 40.53 | 71.63 | 11.18 | 6.49 | development split - not comparable to Table II |
| ResNet-50 (image only) | Evaluated | 8.43 | 11.247 | 0.9257 | 46.43 | 75.42 | 23.51 | 25.12 | development split - not comparable to Table II |
| EffNetV2-S + concatenation | Evaluated | 6.567 | 8.866 | 0.9538 | 56.92 | 86.43 | 20.85 | 21.23 | development split - not comparable to Table II |
| EffNetV2-S + cross-attention | Evaluated | 6.519 | 8.799 | 0.9545 | 58.85 | 85.81 | 22.28 | 22.62 | development split - not comparable to Table II |
| Attention-Guided CNN | Evaluated | 6.491 | 8.766 | 0.9548 | 58.41 | 86.08 | 25.9 | 22.5 | development split - not comparable to Table II |
| Two-Stage Transformer | Evaluated | 6.316 | 8.652 | 0.956 | 59.3 | 86.43 | 23.7 | 18.93 | development split - not comparable to Table II |
| Ensemble | Evaluated | 6.059 | 8.397 | 0.9586 | 61.23 | 88.19 | 84.27 | 74.12 | development split - not comparable to Table II |
| OSGA-Net (ablation_osga_full) | Evaluated | 6.399 | 8.776 | 0.9547 | 58.77 | 86.08 | 28.09 | 21.26 | development split - not comparable to Table II |

## Table 4 — Ablation Study (Table V)
| Configuration | Status | MAE | RMSE | R2 | Acc6 | Acc12 | Params (M) | Inference (ms/img) | CI95 | Delta vs Full (%) | Protocol |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Full OSGA-Net | Evaluated | 6.399 | 8.776 | 0.9547 | 58.77 | 86.08 | 28.09 | 21.26 | [6.08, 6.76] | 0.0 | development split - not comparable to Table II |
| − GAT | Evaluated | 6.284 | 8.486 | 0.9577 | 59.3 | 87.75 | 24.54 | 27.74 | [5.98, 6.64] | -1.78 | development split - not comparable to Table II |
| − FiLM | Evaluated | 6.437 | 8.726 | 0.9553 | 58.15 | 85.02 | 29.56 | 17.38 | [6.10, 6.82] | 0.61 | development split - not comparable to Table II |
| − Ordinal head | Evaluated | 6.356 | 9.003 | 0.9524 | 60.62 | 85.64 | 27.97 | 19.08 | [6.00, 6.75] | -0.67 | development split - not comparable to Table II |
| − Landmark head | Evaluated | 6.64 | 8.99 | 0.9525 | 57.36 | 83.96 | 24.84 | 18.84 | [6.31, 7.00] | 3.78 | development split - not comparable to Table II |
| Full OSGA-Net (original 512px) | Evaluated | 6.233 | 8.482 | 0.9577 | 59.65 | 86.96 | 28.09 | 36.98 | [5.92, 6.58] | -2.58 | development split - not comparable to Table II |

## Table 5 — Subgroup Analysis
| Subgroup | n | MAE (mo.) | RMSE (mo.) | R2 | Acc ≤6m (%) | Acc ≤12m (%) | Mean Error (mo.) | Median AE (mo.) | Protocol |
|---|---|---|---|---|---|---|---|---|---|
| Male | 615 | 5.925 | 8.422 | 0.96 | 64.23 | 88.29 | 0.046 | 4.349 | development split - not comparable to Table II |
| Female | 520 | 6.958 | 9.178 | 0.9419 | 52.31 | 83.46 | -1.25 | 5.581 | development split - not comparable to Table II |
| Younger female (≤11y) | 350 | 7.211 | 9.447 | 0.8921 | 49.43 | 83.14 | 0.03 | 6.061 | development split - not comparable to Table II |
| Older female (>11y) | 170 | 6.438 | 8.599 | 0.7034 | 58.24 | 84.12 | -3.883 | 4.978 | development split - not comparable to Table II |
| Younger male (≤13y) | 418 | 6.832 | 9.433 | 0.9352 | 56.22 | 84.69 | 0.771 | 5.176 | development split - not comparable to Table II |
| Older male (>13y) | 197 | 4.001 | 5.713 | 0.8685 | 81.22 | 95.94 | -1.493 | 2.766 | development split - not comparable to Table II |

## Table 6 — Uncertainty Interval Calibration
| expected_coverage | expected_pct | observed_coverage | observed_pct | calibration_error | signed_coverage_gap | mean_interval_width_months |
|---|---|---|---|---|---|---|
| 0.5 | 50.0 | 0.6661 | 66.61 | 0.1661 | 0.1661 | 12.84 |
| 0.8 | 80.0 | 0.8987 | 89.87 | 0.0987 | 0.0987 | 24.67 |
| 0.9 | 90.0 | 0.948 | 94.8 | 0.048 | 0.048 | 32.1 |
| 0.95 | 95.0 | 0.9736 | 97.36 | 0.0236 | 0.0236 | 38.87 |

## Table 8 — Paired Bootstrap Significance (1,000 Resamples)
| Comparison | Baseline Dir | Status | N | OSGA MAE | Baseline MAE | MAE Diff (OSGA - Base) | 95% CI Low | 95% CI High | CI95 Text | Significant (Excludes 0) |
|---|---|---|---|---|---|---|---|---|---|---|
| ablation_osga_full vs ResNet-18 (image only) | base_resnet18 | Evaluated | 1135 | 6.399 | 9.075 | -2.677 | -3.068 | -2.28 | [-3.068, -2.280] | True |
| ablation_osga_full vs ResNet-50 (image only) | base_resnet50 | Evaluated | 1135 | 6.399 | 8.43 | -2.031 | -2.432 | -1.611 | [-2.432, -1.611] | True |
| ablation_osga_full vs EffNetV2-S + concatenation | base_effnet_concat | Evaluated | 1135 | 6.399 | 6.567 | -0.169 | -0.405 | 0.075 | [-0.405, 0.075] | False |
| ablation_osga_full vs EffNetV2-S + cross-attention | base_effnet_xattn | Evaluated | 1135 | 6.399 | 6.519 | -0.121 | -0.34 | 0.112 | [-0.340, 0.112] | False |
| ablation_osga_full vs Attention-Guided CNN | base_attn_cnn | Evaluated | 1135 | 6.399 | 6.491 | -0.092 | -0.316 | 0.126 | [-0.316, 0.126] | False |
| ablation_osga_full vs Two-Stage Transformer | base_transformer | Evaluated | 1135 | 6.399 | 6.316 | 0.082 | -0.126 | 0.294 | [-0.126, 0.294] | False |
| ablation_osga_full vs Ensemble | base_ensemble | Evaluated | 1135 | 6.399 | 6.059 | 0.34 | 0.206 | 0.472 | [0.206, 0.472] | True |
