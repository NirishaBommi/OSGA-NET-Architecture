### Table V - ablation (MAE in months, val split)

| Configuration | MAE (mo.) | 95% CI | RMSE | Acc≤12 mo (%) |
|---|---|---|---|---|
| Full OSGA-Net | 6.53 | [6.16, 7.00] | 10.08 | 85.7 |
| − GAT | 6.45 | [6.15, 6.79] | 8.76 | 85.7 |
| − FiLM | 6.43 | [6.11, 6.77] | 8.83 | 86.5 |
| − Ordinal head | 6.43 | [6.10, 6.77] | 8.84 | 84.1 |
| − Landmark head | 6.77 | [6.44, 7.14] | 9.30 | 82.3 |
| Full OSGA-Net (original 512px) | 6.45 | [6.16, 6.77] | 8.68 | 85.0 |

### Controlled baselines re-implemented in this repo

| Model | MAE (mo.) | RMSE | Acc≤12 mo (%) |
|---|---|---|---|
| ResNet-18 (image only) | TBD | TBD | TBD |
| EffNetV2-S + concatenation | 6.62 | 8.96 | 83.8 |
| EffNetV2-S + cross-attention | TBD | TBD | TBD |
