"""Unit tests for V2 controlled research upgrades (preserving all legacy OSGA-Net behavior)."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

from osga.dataset import preprocess_hand_radiograph, apply_contrast_normalization, BoneAgeDataset
from osga.model import OSGANet
from osga.losses import total_loss
from osga.engine import ModelEMA, predict_loader

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from posthoc_calibrate_and_ensemble import fit_temperature_nll, apply_temp_scaling, optimize_ensemble_weights


@pytest.mark.parametrize("rot_deg", [0.0, 5.2, -13.6, 21.4, 179.3, -178.5])
def test_escobar_crop_and_upright_roundtrip(rot_deg: float):
    gray = np.random.default_rng(0).integers(0, 255, size=(1200, 960), dtype=np.uint8)
    roi_box = (110, 90, 860, 1110)
    sq, meta = preprocess_hand_radiograph(
        gray, img_size=384, roi_box_px=roi_box, upright_rot_deg=rot_deg,
        contrast_mode="percentile_clahe", compute_roi_meta=False,
    )
    assert sq.shape == (384, 384) and sq.dtype == np.uint8
    assert meta.roi_source == "escobar_json"
    rng = np.random.default_rng(3)
    pts = np.column_stack([rng.uniform(140, 830, 13), rng.uniform(120, 1080, 13)])
    norm = meta.to_model_norm(pts)
    assert (norm >= 0.0).all() and (norm <= 1.0).all()
    rec = meta.to_original_px(norm)
    assert np.allclose(rec, pts, atol=1e-3)


@pytest.mark.parametrize("mode", ["grayscale", "clahe", "percentile_clahe", "gamma_clahe"])
def test_contrast_modes(mode: str):
    gray = np.linspace(0, 255, 256 * 256, dtype=np.uint8).reshape(256, 256)
    out = apply_contrast_normalization(gray, mode)
    assert out.shape == gray.shape and out.dtype == np.uint8


def test_masked_heatmap_zero_gradient_and_hybrid_age_loss():
    torch.manual_seed(1)
    heat = torch.randn(2, 13, 48, 48, requires_grad=True)
    logits = torch.randn(2, 228, requires_grad=True)
    bins = torch.arange(1, 229, dtype=torch.float32)
    probs = torch.softmax(logits, -1)
    pred = (probs * bins).sum(-1)
    target_hm = torch.rand(2, 13, 48, 48)
    valid = torch.ones(2, 13)
    valid[:, [0, 1, 3, 4]] = 0.0

    class Dummy:
        pass

    dm = Dummy()
    dm.bins = bins
    loss, parts = total_loss(
        {"heat": heat, "logits": logits, "pred": pred},
        {"heat": target_hm, "heat_valid": valid, "age": torch.tensor([100.0, 140.0])},
        dm, lam=0.3, sigma=4.0, stage=2, age_loss_weight=0.5, age_loss_type="smooth_l1", smooth_l1_beta=2.0,
    )
    loss.backward()
    assert parts["age"] > 0.0 and parts["main"] > 0.0 and parts["heat"] > 0.0
    assert torch.allclose(heat.grad[:, [0, 1, 3, 4]], torch.zeros_like(heat.grad[:, [0, 1, 3, 4]]))
    assert heat.grad[:, 2].abs().sum() > 0.0


def test_enhanced_osga_variant_and_ema_and_tta():
    m = OSGANet(
        pretrained=False, heat_mode="multiscale", landmark_scheme="rus13",
        use_global_branch=True, global_pool="gem",
        pool_source="c4", pool_mode="soft_heatmap", roi_frac=0.09,
        late_sex_embed=True, learnable_adj_alpha=0.1, drop_path_rate=0.15,
    )
    x = torch.randn(2, 3, 384, 384)
    male = torch.tensor([0.0, 1.0])
    out = m(x, male)
    assert out["logits"].shape == (2, 228)
    assert out["heat"].shape == (2, 13, 48, 48)
    assert torch.isfinite(out["pred"]).all() and torch.isfinite(out["std"]).all()
    ema = ModelEMA(m, decay=0.99)
    ema.update(m)

    # TTA smoke check on tiny in-memory loader
    batch = {
        "img": x, "male": male, "age": torch.tensor([100.0, 120.0]),
        "chron": torch.zeros(2), "chron_mask": torch.zeros(2), "id": ["a", "b"],
    }
    df_none, p_none = predict_loader(ema.ema, [batch], torch.device("cpu"), return_probs=True, tta="none")
    df_flip, p_flip = predict_loader(ema.ema, [batch], torch.device("cpu"), return_probs=True, tta="flip")
    df_full, p_full = predict_loader(ema.ema, [batch], torch.device("cpu"), return_probs=True, tta="full")
    assert len(df_none) == len(df_flip) == len(df_full) == 2
    assert p_none.shape == p_flip.shape == p_full.shape == (2, 228)
    assert np.allclose(p_full.sum(axis=1), 1.0, atol=1e-4)


def test_legacy_checkpoint_strict_backward_compat():
    ckpt_path = ROOT / "runs" / "osga_rus13" / "best.pt"
    if not ckpt_path.is_file():
        pytest.skip("osga_rus13 checkpoint not present")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mkw = dict(ck["model_kwargs"])
    mkw["pretrained"] = False
    m = OSGANet(**mkw)
    m.load_state_dict(ck["model"], strict=True)


def test_posthoc_calibration_and_ensemble_math():
    rng = np.random.default_rng(42)
    bins = np.arange(1, 229, dtype=np.float64)
    y = rng.uniform(40, 190, size=120)
    mu = y + rng.normal(0, 6.0, size=120)
    logits = -((bins[None, :] - mu[:, None]) ** 2) / (2.0 * (4.0 ** 2))
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    # Over-sharpened miscalibrated PMF should push fitted T > 1.0
    sharp = apply_temp_scaling(probs, 0.3)
    T = fit_temperature_nll(sharp, y)
    assert 1.0 < T < 4.0
    p1 = y + rng.normal(0, 5.0, len(y))
    p2 = y + rng.normal(0, 12.0, len(y))
    w = optimize_ensemble_weights([p1, p2], y)
    assert np.isclose(w.sum(), 1.0) and w[0] > w[1]
