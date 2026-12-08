### Table V - ablation (MAE in months, test split | development split - not comparable to Table II)

| Configuration | MAE (mo.) | 95% CI | RMSE | Acc≤12 mo (%) |
|---|---|---|---|---|
| Full OSGA-Net | 6.40 | [6.08, 6.76] | 8.78 | 86.1 |
| − GAT | 6.28 | [5.98, 6.64] | 8.49 | 87.8 |
| − FiLM | 6.44 | [6.10, 6.82] | 8.73 | 85.0 |
| − Ordinal head | 6.36 | [6.00, 6.75] | 9.00 | 85.6 |
| − Landmark head | 6.64 | [6.31, 7.00] | 8.99 | 84.0 |
| Full OSGA-Net (original 512px) | 6.23 | [5.92, 6.58] | 8.48 | 87.0 |

### Controlled baselines re-implemented in this repo

| Model | MAE (mo.) | RMSE | Acc≤12 mo (%) |
|---|---|---|---|
| ResNet-18 (image only) | 9.08 | 11.54 | 71.6 |
| ResNet-50 (image only) | 8.43 | 11.25 | 75.4 |
| EffNetV2-S + concatenation | 6.57 | 8.87 | 86.4 |
| EffNetV2-S + cross-attention | 6.52 | 8.80 | 85.8 |
| Attention-Guided CNN | 6.49 | 8.77 | 86.1 |
| Two-Stage Transformer | 6.32 | 8.65 | 86.4 |
| Ensemble | 6.06 | 8.40 | 88.2 |
