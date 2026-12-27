#!/usr/bin/env bash
# Controlled E0-E10 research experiment suite for Kaggle/Colab (T4 / L4 / A100).
# Uses ONLY RSNA Pediatric Bone Age radiographs + Escobar-17 [20] keypoint archive.
# Prohibits RHPE, synthetic X-rays, fabricated landmarks, and test-set tuning.
#
# Usage:
#   export SPLITS=data/splits.csv
#   export LM_CSV=data/escobar_rus13_train.csv
#   export ROI_CSV=data/escobar_roi_train.csv
#   bash scripts/run_v2_kaggle_colab.sh
set -euo pipefail

SPLITS=${SPLITS:-data/splits.csv}
LM_CSV=${LM_CSV:-data/escobar_rus13_train.csv}
ROI_CSV=${ROI_CSV:-data/escobar_roi_train.csv}
BS=${BS:-16}
ACCUM=${ACCUM:-2}
WORKERS=${WORKERS:-4}
SEED=${SEED:-42}

run_exp() {
  local NAME=$1
  shift
  echo "=========================================="
  echo "Running $NAME"
  echo "=========================================="
  python -u train.py --splits "$SPLITS" --out "runs/${NAME}" --model osga \
    --landmark_scheme rus13 --landmark_source csv --landmark_csv "$LM_CSV" \
    --heat_mode multiscale --amp --resume --seed "$SEED" \
    --batch_size "$BS" --accum_steps "$ACCUM" --workers "$WORKERS" "$@"
  python evaluate.py --ckpt "runs/${NAME}/best.pt" --splits "$SPLITS" --split val --amp --batch_size "$BS"
}

# E0: Existing baseline already evaluated locally (osga_rus13 / ablation_osga_full) — keep untouched.

# E1: Anatomical Escobar-17 hand cropping (384x384, baseline KL sigma=6.0, Stage-2 frozen landmark warmup)
run_exp v2_e1_crop --img_size 384 --roi_csv "$ROI_CSV" --use_escobar_crop \
  --freeze_s1_epochs 2 --warmup_epochs 2 --heat_lr_mult 0.1 \
  --epochs1 10 --epochs2 40 --lr 3e-4 --backbone_lr_mult 0.25 --weight_decay 0.01 --lam 50.0 --coord_loss_weight 2.0 --sigma 6.0 --patience 10

# E2: E1 + continuous upright orientation alignment (anchor_1 -> f3_0 vertical, full [-180, 180] deg)
run_exp v2_e2_upright --img_size 384 --roi_csv "$ROI_CSV" --use_escobar_crop --use_upright_align \
  --freeze_s1_epochs 2 --warmup_epochs 2 --heat_lr_mult 0.1 \
  --epochs1 10 --epochs2 40 --lr 3e-4 --backbone_lr_mult 0.25 --weight_decay 0.01 --lam 50.0 --coord_loss_weight 2.0 --sigma 6.0 --patience 10

# E3: E2 + 512x512 resolution
run_exp v2_e3_512 --img_size 512 --roi_csv "$ROI_CSV" --use_escobar_crop --use_upright_align \
  --freeze_s1_epochs 2 --warmup_epochs 2 --heat_lr_mult 0.1 \
  --epochs1 10 --epochs2 40 --lr 2e-4 --backbone_lr_mult 0.25 --weight_decay 0.01 --lam 50.0 --coord_loss_weight 2.0 --sigma 6.0 --patience 10

# E4: E3 + Hybrid KL + SmoothL1 expected-age loss
run_exp v2_e4_hybrid_loss --img_size 512 --roi_csv "$ROI_CSV" --use_escobar_crop --use_upright_align \
  --freeze_s1_epochs 2 --warmup_epochs 2 --heat_lr_mult 0.1 \
  --age_loss_weight 0.5 --age_loss_type smooth_l1 --smooth_l1_beta 2.0 \
  --epochs1 10 --epochs2 40 --lr 2e-4 --backbone_lr_mult 0.25 --weight_decay 0.01 --lam 50.0 --coord_loss_weight 2.0 --sigma 6.0 --patience 10

# E5: Gaussian target width ablation (sigma = 2.5 vs 4.0 vs 6.0)
for SIG in 2.5 4.0; do
  run_exp "v2_e5_sigma${SIG/./p}" --img_size 512 --roi_csv "$ROI_CSV" --use_escobar_crop --use_upright_align \
    --freeze_s1_epochs 2 --warmup_epochs 2 --heat_lr_mult 0.1 \
    --age_loss_weight 0.5 --sigma "$SIG" \
    --epochs1 10 --epochs2 40 --lr 2e-4 --backbone_lr_mult 0.25 --weight_decay 0.01 --lam 50.0 --coord_loss_weight 2.0 --patience 10
done

# E6: E4 + Global GeM branch fused with local GAT readout
run_exp v2_e6_global_local --img_size 512 --roi_csv "$ROI_CSV" --use_escobar_crop --use_upright_align \
  --freeze_s1_epochs 2 --warmup_epochs 2 --heat_lr_mult 0.1 \
  --age_loss_weight 0.5 --sigma 4.0 --use_global_branch --global_pool gem \
  --epochs1 10 --epochs2 40 --lr 2e-4 --backbone_lr_mult 0.25 --weight_decay 0.01 --lam 50.0 --coord_loss_weight 2.0 --patience 10

# E7: E6 + Stride-16 (c4) soft heatmap-guided regional pooling (Paper Sec. III-E)
run_exp v2_e7_c4_softpool --img_size 512 --roi_csv "$ROI_CSV" --use_escobar_crop --use_upright_align \
  --freeze_s1_epochs 2 --warmup_epochs 2 --heat_lr_mult 0.1 \
  --age_loss_weight 0.5 --sigma 4.0 --use_global_branch --global_pool gem \
  --pool_source c4 --pool_mode soft_heatmap --roi_frac 0.09 \
  --epochs1 10 --epochs2 40 --lr 2e-4 --backbone_lr_mult 0.25 --weight_decay 0.01 --lam 50.0 --coord_loss_weight 2.0 --patience 10

# E8: E7 + Regularization (strong aug, DropPath 0.15, EMA 0.999, 3-ep warmup, percentile_clahe, late sex embed)
run_exp v2_e8_reg_full --img_size 512 --roi_csv "$ROI_CSV" --use_escobar_crop --use_upright_align \
  --contrast_mode percentile_clahe --aug_mode strong --age_loss_weight 0.5 --sigma 4.0 \
  --use_global_branch --global_pool gem --pool_source c4 --pool_mode soft_heatmap --roi_frac 0.09 \
  --late_sex_embed --drop_path_rate 0.15 --ema_decay 0.999 --freeze_s1_epochs 2 --warmup_epochs 3 --heat_lr_mult 0.1 --dropout 0.25 \
  --epochs1 10 --epochs2 50 --lr 2e-4 --backbone_lr_mult 0.25 --weight_decay 0.01 --lam 50.0 --coord_loss_weight 2.0 --patience 12

# E9: Deterministic TTA on validation (test ONLY after final model selection!)
python evaluate.py --ckpt runs/v2_e8_reg_full/best.pt --splits "$SPLITS" --split val --tta flip --out_suffix _tta_flip --amp --batch_size "$BS"
python evaluate.py --ckpt runs/v2_e8_reg_full/best.pt --splits "$SPLITS" --split val --tta full --out_suffix _tta_full --amp --batch_size "$BS"

# E10: 5-fold CV (train split folds 0..4) + OOF-weighted ensemble + post-hoc val calibration
for F in 0 1 2 3 4; do
  python -u train.py --splits "$SPLITS" --fold "$F" --out "runs/v2_e10_fold${F}" --model osga \
    --landmark_scheme rus13 --landmark_source csv --landmark_csv "$LM_CSV" --heat_mode multiscale \
    --img_size 512 --roi_csv "$ROI_CSV" --use_escobar_crop --use_upright_align \
    --contrast_mode percentile_clahe --aug_mode strong --age_loss_weight 0.5 --sigma 4.0 \
    --use_global_branch --global_pool gem --pool_source c4 --pool_mode soft_heatmap --roi_frac 0.09 \
    --late_sex_embed --drop_path_rate 0.15 --ema_decay 0.999 --freeze_s1_epochs 2 --warmup_epochs 3 --heat_lr_mult 0.1 --dropout 0.25 \
    --epochs1 10 --epochs2 50 --lr 2e-4 --backbone_lr_mult 0.25 --weight_decay 0.01 --lam 50.0 --coord_loss_weight 2.0 --patience 12 \
    --batch_size "$BS" --accum_steps "$ACCUM" --workers "$WORKERS" --seed "$((SEED + F))" --amp --resume
  python evaluate.py --ckpt "runs/v2_e10_fold${F}/best.pt" --splits "$SPLITS" --split val --tta full --amp --batch_size "$BS"
done

python scripts/posthoc_calibrate_and_ensemble.py ensemble \
  --runs runs/v2_e10_fold0 runs/v2_e10_fold1 runs/v2_e10_fold2 runs/v2_e10_fold3 runs/v2_e10_fold4 \
  --out_dir runs/v2_e10_ensemble
python scripts/posthoc_calibrate_and_ensemble.py calibrate --run_dir runs/v2_e10_ensemble --apply_sex_bias
