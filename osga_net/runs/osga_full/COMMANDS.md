# OSGA-Net Full Training, Evaluation & Workstation Commands

Environment:
- Workspace: `c:\Users\Hemanth\Downloads\OSGA-NET-Architecture-main\OSGA-NET-Architecture-main\osga_net`
- Python venv: `.\.venv\Scripts\python.exe` (`torch 2.6.0+cu124`, `torchvision 0.21.0+cu124`)
- GPU: NVIDIA GeForce RTX 2050 (4096 MiB VRAM)

## Phase 1: GPU Setup
```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

## Phase 2: Dataset & Splits
```powershell
# Dataset copied from C:\Users\Hemanth\Downloads\archive -> osga_net\data\raw\
# Actual labeled image count in Kaggle mirror: 12,611 training PNGs (+ 200 unlabeled test PNGs)
.\.venv\Scripts\python.exe scripts/prepare_data.py `
  --img_dir data/raw/boneage-training-dataset/boneage-training-dataset `
  --csv data/raw/boneage-training-dataset.csv `
  --val_frac 0.1 --test_frac 0.1 --out data/splits.csv
```

## Phase 3: Training Runs (4 GB VRAM-safe)
```powershell
# 1. Baseline 384x384 run (saved in runs/osga_baseline384; val MAE = 6.68 mo, RMSE = 8.98 mo)
.\.venv\Scripts\python.exe -u train.py --splits data/splits.csv --out runs/osga_full --batch_size 8 --accum_steps 4 --epochs1 20 --epochs2 50 --amp --workers 4 --seed 42 --log_every 200 2>&1 | Out-File -FilePath runs/osga_full/train.log -Encoding utf8
# Resumed from Epoch 38 -> early stopped at Epoch 42 (best at Ep 32):
.\.venv\Scripts\python.exe -u train.py --splits data/splits.csv --out runs/osga_full --batch_size 8 --accum_steps 4 --epochs1 20 --epochs2 50 --amp --workers 4 --seed 42 --log_every 200 --resume 2>&1 | Out-File -FilePath runs/osga_full/train.log -Append -Encoding utf8

# 2. Controlled baseline: EffNetConcat (val MAE = 6.62 mo, test MAE = 6.57 mo)
.\.venv\Scripts\python.exe -u train.py --splits data/splits.csv --out runs/base_effnet_concat --model effnet_concat --batch_size 8 --accum_steps 4 --epochs2 30 --amp --workers 4 --seed 42 --log_every 200 2>&1 | Out-File -FilePath runs/base_effnet_concat/train.log -Encoding utf8

# 3. Diagnostic #1: Balanced LR schedule (val MAE = 6.68 mo)
.\.venv\Scripts\python.exe -u train.py --splits data/splits.csv --out runs/osga_lr --batch_size 8 --accum_steps 4 --epochs1 10 --epochs2 45 --lr 1.5e-4 --backbone_lr_mult 1.0 --patience 15 --amp --workers 4 --seed 42 --log_every 200 2>&1 | Out-File -FilePath runs/osga_lr/train.log -Encoding utf8

# 4. Diagnostic #2: 512x512 progressive resize from osga_lr (val MAE = 6.62 mo)
.\.venv\Scripts\python.exe -u train.py --splits data/splits.csv --out runs/osga_512 --img_size 512 --batch_size 6 --accum_steps 5 --epochs1 0 --epochs2 25 --lr 1e-4 --backbone_lr_mult 1.0 --patience 10 --no_pretrained --init_ckpt runs/osga_lr/best.pt --amp --workers 4 --seed 42 --log_every 200 2>&1 | Out-File -FilePath runs/osga_512/train.log -Encoding utf8

# 5. Diagnostic #3: Horizontal flip augmentation at 384x384 (val MAE = 6.52 mo, RMSE = 8.79 mo)
.\.venv\Scripts\python.exe -u train.py --splits data/splits.csv --out runs/osga_aug --batch_size 8 --accum_steps 4 --epochs1 10 --epochs2 35 --lr 1.5e-4 --backbone_lr_mult 1.0 --patience 12 --amp --workers 4 --seed 42 --log_every 200 2>&1 | Out-File -FilePath runs/osga_aug/train.log -Encoding utf8

# 6. Final winning model (promoted to runs/osga_full and runs/osga): 512x512 + Horizontal Flip (val MAE = 6.45 mo, test MAE = 6.23 mo)
.\.venv\Scripts\python.exe -u train.py --splits data/splits.csv --out runs/osga_aug_512 --img_size 512 --batch_size 6 --accum_steps 5 --epochs1 0 --epochs2 18 --lr 7.5e-5 --backbone_lr_mult 1.0 --patience 6 --no_pretrained --init_ckpt runs/osga_aug/best.pt --amp --workers 4 --seed 42 --log_every 200 2>&1 | Out-File -FilePath runs/osga_aug_512/train.log -Encoding utf8
```

## Phase 4: Evaluation, Bootstrap Comparison & Results Collection
```powershell
.\.venv\Scripts\python.exe evaluate.py --ckpt runs/osga_full/best.pt --splits data/splits.csv --split val --batch_size 16
.\.venv\Scripts\python.exe evaluate.py --ckpt runs/osga_full/best.pt --splits data/splits.csv --split test --batch_size 16
.\.venv\Scripts\python.exe evaluate.py --ckpt runs/base_effnet_concat/best.pt --splits data/splits.csv --split val --batch_size 16
.\.venv\Scripts\python.exe evaluate.py --ckpt runs/base_effnet_concat/best.pt --splits data/splits.csv --split test --batch_size 16
.\.venv\Scripts\python.exe compare.py runs/osga_full/preds_val.csv runs/base_effnet_concat/preds_val.csv
.\.venv\Scripts\python.exe compare.py runs/osga_full/preds_test.csv runs/base_effnet_concat/preds_test.csv
.\.venv\Scripts\python.exe scripts/collect_results.py --root runs --split val
```

## Phase 5: Connect & Launch Workstation
```powershell
Copy-Item runs\osga_full\* runs\osga\ -Force
cd frontend; npm run build; cd ..
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
# Or double-click run_workstation.bat
```
