from __future__ import annotations
import json
import logging
import tempfile
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from backend.app.api.training import TrainingStartConfig
from backend.app.services.evaluation_service import EvaluationService
from backend.app.services.training_service import TrainingManager, extract_loss_parts
from osga import metrics
from osga.dataset import BoneAgeDataset
from osga.losses import total_loss
from osga.model import build_model


def test_loss_key_mapping_and_missing_key_error():
    """total_loss returns {'heat'} (stage 1) and {'main', 'heat'} (stage 2); missing keys must raise."""
    torch.manual_seed(0)
    B, S = 2, 192
    model = build_model("osga", pretrained=False)
    img = torch.randn(B, 3, S, S)
    male = torch.tensor([0.0, 1.0])
    out = model(img, male, torch.zeros(B), torch.zeros(B))
    batch = {
        "age": torch.tensor([60.0, 150.0]),
        "heat": torch.rand(B, 13, S // 8, S // 8),
        "heat_valid": torch.ones(B, 13),
    }

    _, parts1 = total_loss(out, batch, model, stage=1)
    h1, k1 = extract_loss_parts(parts1, stage=1)
    assert h1 > 0.0
    assert k1 == 0.0

    _, parts2 = total_loss(out, batch, model, stage=2)
    h2, k2 = extract_loss_parts(parts2, stage=2)
    assert h2 > 0.0
    assert k2 > 0.0

    with pytest.raises(KeyError):
        extract_loss_parts({}, stage=1)
    with pytest.raises(KeyError):
        extract_loss_parts({"heat": 0.1}, stage=2)
    with pytest.raises(KeyError):
        extract_loss_parts({"main": 1.0}, stage=2)


def test_accuracy_scaling_owned_by_metrics_and_placeholder_detection(tmp_path):
    """metrics.basic returns acc_6mo/acc_12mo in [0, 100]; EvaluationService flags placeholder runs."""
    y_true = [100.0, 100.0, 100.0, 100.0]
    y_pred = [102.0, 106.0, 112.0, 130.0]  # errors: 2, 6, 12, 30 -> <=6m: 50%, <=12m: 75%
    m = metrics.basic(y_true, y_pred)
    assert m["acc_6mo"] == pytest.approx(50.0)
    assert m["acc_12mo"] == pytest.approx(75.0)
    assert 0.0 <= m["acc_6mo"] <= 100.0
    assert 0.0 <= m["acc_12mo"] <= 100.0

    run_dir = tmp_path / "osga"
    run_dir.mkdir(parents=True)
    # 1) Missing best.pt and n < 100 -> placeholder
    (run_dir / "metrics_val.json").write_text(json.dumps({
        "overall": {"n": 2, "mae": 52.0, "rmse": 56.9, "acc_6mo": 0.0, "acc_12mo": 0.0},
        "stratified": {},
        "calibration": {},
    }))
    svc = EvaluationService(runs_dir=str(tmp_path), results_json=str(tmp_path / "results.json"))
    ev = svc.get_evaluation("val")
    assert ev["available"] is True
    assert ev["checkpoint_present"] is False
    assert ev["is_placeholder"] is True

    # 2) best.pt present and n >= 100 -> non-placeholder
    (run_dir / "best.pt").write_bytes(b"stub")
    (run_dir / "metrics_val.json").write_text(json.dumps({
        "overall": {"n": 200, "mae": 4.2, "rmse": 5.5, "acc_6mo": 80.0, "acc_12mo": 95.0},
        "stratified": {},
        "calibration": {},
    }))
    ev_real = svc.get_evaluation("val")
    assert ev_real["checkpoint_present"] is True
    assert ev_real["is_placeholder"] is False


def test_training_defaults_and_offline_pretrained_fallback(tmp_path, caplog):
    """Training defaults match Table III; offline pretrained failure logs warning and falls back."""
    cfg = TrainingStartConfig()
    assert cfg.batch_size == 32
    assert cfg.epochs1 == 20
    assert cfg.epochs2 == 50
    assert cfg.pretrained is True
    assert cfg.detach_roi_coords is True

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rows = []
    for i in range(4):
        im = np.full((160, 160), 120, dtype=np.uint8)
        cv2.circle(im, (80, 80), 40, 210, -1)
        p = img_dir / f"{i}.png"
        cv2.imwrite(str(p), im)
        rows.append({
            "id": str(i),
            "boneage": 60.0 + i * 20.0,
            "male": i % 2,
            "path": str(p),
            "split": "train" if i < 2 else "val",
            "fold": 0,
        })
    splits_path = tmp_path / "splits.csv"
    pd.DataFrame(rows).to_csv(splits_path, index=False)

    out_dir = tmp_path / "run"
    mgr = TrainingManager(out_dir=out_dir)

    real_build = build_model

    def flaky_build(name, **kw):
        if kw.get("pretrained"):
            raise OSError("Simulated offline ImageNet download failure")
        return real_build(name, **kw)

    run_cfg = {
        "splits": str(splits_path),
        "out": str(out_dir),
        "img_size": 192,
        "batch_size": 2,
        "epochs1": 1,
        "epochs2": 1,
        "lr": 3e-4,
        "backbone_lr_mult": 0.1,
        "weight_decay": 1e-4,
        "lam": 0.3,
        "sigma": 6.0,
        "patience": 10,
        "pretrained": True,
        "detach_roi_coords": True,
        "resume": False,
    }

    with caplog.at_level(logging.WARNING, logger="training_service"):
        with patch("backend.app.services.training_service.build_model", side_effect=flaky_build), \
             patch("backend.app.services.inference_service.inference_service.reload"):
            mgr._run_training_loop(run_cfg)

    assert mgr.status == "completed", mgr.error_message
    assert any("falling back to from-scratch" in rec.message.lower() for rec in caplog.records)
    hist = json.loads((out_dir / "history.json").read_text())
    assert len(hist) == 2
    assert hist[0]["stage"] == 1 and hist[0]["heatmap_mse"] > 0.0 and hist[0]["kl_loss"] == 0.0
    assert hist[1]["stage"] == 2 and hist[1]["heatmap_mse"] > 0.0 and hist[1]["kl_loss"] > 0.0


def test_detach_roi_coords_and_template_augment_order(tmp_path):
    """detach_roi_coords flag works cleanly and template landmarks are computed before augmentation."""
    for flag in (True, False):
        m = build_model("osga", pretrained=False, detach_roi_coords=flag)
        assert m.cfg["detach_roi_coords"] is flag
        x = torch.randn(1, 3, 192, 192)
        out = m(x, torch.tensor([1.0]))
        out["pred"].sum().backward()

    im = np.zeros((200, 200), dtype=np.uint8)
    cv2.ellipse(im, (100, 100), (45, 70), 0, 0, 360, 200, -1)
    p = tmp_path / "hand.png"
    cv2.imwrite(str(p), im)
    df = pd.DataFrame([{"id": "0", "boneage": 120.0, "male": 1, "path": str(p), "split": "train"}])
    ds = BoneAgeDataset(df, img_size=192, train=True, landmark_source="template")

    seen_lm_in_augment = []
    orig_augment = ds._augment

    def spy_augment(sq, lm):
        seen_lm_in_augment.append(lm is not None and lm.shape == (13, 2))
        return orig_augment(sq, lm)

    ds._augment = spy_augment
    _ = ds[0]
    assert seen_lm_in_augment == [True]


def test_training_manager_restores_completed_state_from_disk(tmp_path):
    """TrainingManager restores stage, epoch, total_epochs, and completed status from history/args/best.pt."""
    out_dir = tmp_path / "osga"
    out_dir.mkdir(parents=True)
    (out_dir / "history.json").write_text(json.dumps([
        {"epoch": 1, "stage": 2, "train_loss": 0.49, "val_mae": 6.64},
        {"epoch": 4, "stage": 2, "train_loss": 0.46, "val_mae": 6.45},
    ]))
    (out_dir / "args.json").write_text(json.dumps({"epochs1": 0, "epochs2": 18}))
    (out_dir / "best.pt").write_bytes(b"stub")

    mgr = TrainingManager(out_dir=out_dir)
    st = mgr.get_status()
    assert st["status"] == "completed"
    assert st["stage"] == 2
    assert st["epoch"] == 4
    assert st["total_epochs"] == 18
    assert st["best_mae"] == pytest.approx(6.45)
