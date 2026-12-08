#!/usr/bin/env bash
# Colab/Kaggle runner for full OSGA-Net + Table V ablations + Section VI-A baselines + IEEE export.
set -e
pip -q install -r requirements.txt
python tests/smoke_test.py
RAW=${RAW:-data/raw}
python scripts/prepare_data.py --img_dir "$RAW/boneage-training-dataset/boneage-training-dataset" \
   --csv "$RAW/boneage-training-dataset.csv" --out data/splits.csv --test_frac 0.1

# 1. Proposed OSGA-Net (Stage 1 + Stage 2)
python train.py --splits data/splits.csv --out runs/ablation_osga_full --variant osga_full --epochs1 10 --epochs2 30 --img_size 384 --batch_size 8 --accum_steps 4 --amp --resume
python evaluate.py --ckpt runs/ablation_osga_full/best.pt --splits data/splits.csv --split val
python evaluate.py --ckpt runs/ablation_osga_full/best.pt --splits data/splits.csv --split test

# 2. Controlled Section VI-A Baselines
for MODEL_NAME in resnet18 effnet_concat effnet_xattn attn_cnn transformer; do
  python train.py --splits data/splits.csv --out "runs/base_${MODEL_NAME}" --model "$MODEL_NAME" --img_size 384 --batch_size 8 --accum_steps 4 --epochs1 0 --epochs2 30 --amp --resume
  python evaluate.py --ckpt "runs/base_${MODEL_NAME}/best.pt" --splits data/splits.csv --split val
  python evaluate.py --ckpt "runs/base_${MODEL_NAME}/best.pt" --splits data/splits.csv --split test
done

# 3. Export Paper Tables, 300-DPI Figures & PDF Report
python scripts/export_paper_results.py --run ablation_osga_full --split test
