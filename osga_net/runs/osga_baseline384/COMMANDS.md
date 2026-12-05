# OSGA-Net Full Training & Evaluation Commands

Environment:
- Python venv: `.\.venv\Scripts\python.exe` (`torch 2.6.0+cu124`, `torchvision 0.21.0+cu124`)
- GPU: NVIDIA GeForce RTX 2050 (4096 MiB VRAM)

## Phase 1: GPU Setup
```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

## Phase 2: Dataset & Splits
```powershell
# Dataset copied from C:\Users\Hemanth\Downloads\archive -> osga_net\data\raw\ (12,611 labeled training PNGs + 200 unlabeled test PNGs)
.\.venv\Scripts\python.exe scripts/prepare_data.py --img_dir data/raw/boneage-training-dataset/boneage-training-dataset --csv data/raw/boneage-training-dataset.csv --val_frac 0.1 --test_frac 0.1 --out data/splits.csv
```

## Phase 3: Full Training (4 GB VRAM-safe, Effective Batch Size 32 = 8 x 4)
```powershell
.\.venv\Scripts\python.exe -u train.py --splits data/splits.csv --out runs/osga_full --batch_size 8 --accum_steps 4 --epochs1 20 --epochs2 50 --amp --workers 4 --seed 42 --log_every 200 *> runs/osga_full/train.log
# Resume if interrupted:
.\.venv\Scripts\python.exe -u train.py --splits data/splits.csv --out runs/osga_full --batch_size 8 --accum_steps 4 --epochs1 20 --epochs2 50 --amp --workers 4 --seed 42 --log_every 200 --resume *>> runs/osga_full/train.log
```
