### Table V - ablation (MAE in months, val split)

| Configuration | MAE (mo.) | 95% CI | RMSE | Acc≤12 mo (%) |
|---|---|---|---|---|
| Full OSGA-Net | 6.45 | [6.16, 6.77] | 8.68 | 85.0 |
| − GAT | TBD | TBD | TBD | TBD |
| − FiLM | TBD | TBD | TBD | TBD |
| − Ordinal head | TBD | TBD | TBD | TBD |
| − Landmark head | TBD | TBD | TBD | TBD |

### Controlled baselines re-implemented in this repo

| Model | MAE (mo.) | RMSE | Acc≤12 mo (%) |
|---|---|---|---|
| ResNet-18 (image only) | TBD | TBD | TBD |
| EffNetV2-S + concatenation | 6.62 | 8.96 | 83.8 |
| EffNetV2-S + cross-attention | TBD | TBD | TBD |
