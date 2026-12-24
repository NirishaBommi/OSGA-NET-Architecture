# IEEE Manuscript Update Guide (Measured Results Mapping)

Verified against `runs/ablation_osga_full/metrics_test.json` (`development split - not comparable to Table II`).

| Paper Section / Target | Draft / Paper Note | Verified Result to Insert | Supporting Output File |
|---|---|---|---|
| Abstract / Main Evaluation | Pending / 512px vs 384px | MAE=6.40m, RMSE=8.78m, R²=0.9547, ±6m=58.8%, ±12m=86.1% | `results/evaluation/prediction_metrics.json` |
| Table II (Dataset) | 12,611 / 1,425 / 200 (14,236) | Active dev manifest: 10,214 / 1,262 / 1,135 + 200 unlabeled Kaggle PNGs (Table II val 1,425 absent on disk) | `results/paper/tables/table1_dataset_distribution.csv` |
| Section IV-B / Table X | 1×384×384, 13×12×12 heatmaps, Escobar | 3×384×384 RGB-repeated CLAHE, 13×48×48 heatmaps, Otsu template weak prior (`phalanx_mid_prox` #12) | `results/stage1/landmark_metrics.json` |
| Section VI-D (GAT) | PyTorch Geometric | Pure-PyTorch dense 2-layer × 4-head GAT over 20 anatomical edges | `results/visualizations/graph_attention/attention_weights.csv` |
| Table IV (Baselines, Sec VI-A) | Controlled benchmarks | All 6 controlled baselines + Ensemble evaluated cleanly (`base_*`) | `results/paper/tables/table3_main_model_evaluation.csv` |
| Table V (Ablation Study) | Pending / TBD entries | Full 5-variant matrix evaluated identically at 384×384 | `results/paper/tables/table4_ablation_study.csv` |
| Table VI / Fig 8 (Uncertainty) | Raw probabilities claimed calibrated | Empirical 50%–95% central PMF coverage & calibration error reported honestly | `results/evaluation/uncertainty_metrics.json` |
| Table VII / Fig 10 (Subgroups) | Subgroup splits | Male/Female & ≤11y/>11y / ≤13y/>13y metrics computed on n=1,135 dev test | `results/evaluation/subgroup_metrics.csv` |

> Note: Ready-to-submit verified manuscript already exported at `docs/OSGA-Net_paper_verified.docx` with line-by-line delta log in `docs/MANUSCRIPT_CHANGE_LIST.md`.
