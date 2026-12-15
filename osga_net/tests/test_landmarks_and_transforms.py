"""Unit and integration tests for 13-landmark anatomical localization, transforms, QC, and backward compatibility."""
from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from osga.landmarks import (
    NUM_NODES, NODE_NAMES, LANDMARK_SPECS, LANDMARK_COLORS,
    is_inverted_film, detect_hand_roi, estimate_hand_orientation,
    template_landmarks_with_meta, LandmarkTable, assess_landmark_quality, evaluate_landmarks,
)
from osga.dataset import TransformMeta, preprocess_hand_radiograph, prepare_image
from osga.model import OSGANet
from osga.losses import total_loss
from osga.predictor import BoneAgePredictor


ROOT = Path(__file__).resolve().parent.parent


def _make_synthetic_hand(w: int = 600, h: int = 800, thumb_left: bool = False, upside_down: bool = False, inverted: bool = False) -> np.ndarray:
    """Create a realistic 5-finger silhouette with wrist shaft at bottom and thumb protruding asymmetrically."""
    im = np.zeros((h, w), dtype=np.uint8)
    # Forearm / wrist shaft touching lower third
    cv2.rectangle(im, (int(0.42 * w), int(0.75 * h)), (int(0.58 * w), int(0.95 * h)), 180, -1)
    # Palm / carpal + metacarpal block
    cv2.rectangle(im, (int(0.34 * w), int(0.45 * h)), (int(0.66 * w), int(0.78 * h)), 200, -1)
    # Four upper fingers separated cleanly by gaps
    for fx in (0.37, 0.45, 0.53, 0.61):
        cv2.line(im, (int(fx * w), int(0.47 * h)), (int(fx * w), int(0.14 * h)), 210, max(10, int(0.03 * w)))
    # Thumb jutting lower & laterally on right (or left)
    tx0 = int((0.20 if thumb_left else 0.78) * w)
    bx0 = int((0.35 if thumb_left else 0.65) * w)
    cv2.line(im, (bx0, int(0.66 * h)), (tx0, int(0.48 * h)), 210, max(12, int(0.035 * w)))
    if upside_down:
        im = np.rot90(im, k=2).copy()
    if inverted:
        im = 255 - im
    return im


def test_landmark_specs_and_order():
    assert len(NODE_NAMES) == NUM_NODES == 13
    assert len(LANDMARK_SPECS) == 13
    assert len(set(LANDMARK_COLORS)) == 13
    for idx, spec in enumerate(LANDMARK_SPECS):
        assert spec["index"] == idx
        assert spec["internal_name"] == NODE_NAMES[idx]
    assert "combined" in LANDMARK_SPECS[2]["anatomical_definition"].lower()
    assert "proximal phalanx" in LANDMARK_SPECS[12]["anatomical_definition"].lower()


@pytest.mark.parametrize("w,h,rot_k,trim", [
    (920, 1240, 0, False),
    (1240, 820, 0, True),
    (800, 1000, 1, True),
    (800, 1000, 2, False),
    (800, 1000, 3, True),
])
def test_coordinate_transform_round_trip(w: int, h: int, rot_k: int, trim: bool):
    cx0, cy0, cx1, cy1 = (60, 80, w - 40, h - 60) if trim else (0, 0, w, h)
    cw, ch = cx1 - cx0, cy1 - cy0
    rot_w, rot_h = (ch, cw) if rot_k % 2 == 1 else (cw, ch)
    S = max(rot_w, rot_h)
    meta = TransformMeta(
        orig_w=w, orig_h=h, img_size=384, inverted_film=False,
        crop_box_px=(cx0, cy0, cx1, cy1), rot_w=rot_w, rot_h=rot_h,
        rotation_k90=rot_k, flipped_lr=False,
        pad_x=(S - rot_w) // 2, pad_y=(S - rot_h) // 2, side=S,
        roi_norm_orig=(0.1, 0.1, 0.9, 0.9), thumb_side="right",
        orientation_label="upright", orientation_confidence=0.9,
    )
    rng = np.random.default_rng(7)
    pts = np.column_stack([
        rng.uniform(cx0 + 5, cx1 - 5, size=13),
        rng.uniform(cy0 + 5, cy1 - 5, size=13),
    ])
    norm = meta.to_model_norm(pts)
    assert (norm >= 0.0).all() and (norm <= 1.0).all()
    recovered = meta.to_original_px(norm)
    assert np.allclose(recovered, pts, atol=1e-4)


def test_preprocessing_inversion_orientation_and_overlay_alignment():
    raw = _make_synthetic_hand(640, 900, thumb_left=False, upside_down=False, inverted=True)
    assert is_inverted_film(raw) is True
    roi = detect_hand_roi(raw)
    assert roi["inverted_film"] is True and not roi["fallback_used"]

    sq, meta = preprocess_hand_radiograph(raw, img_size=384, normalize_orientation=False, trim_border=False)
    sq_compat, compat_info = prepare_image(raw, 384)
    assert np.array_equal(sq, sq_compat)
    assert compat_info == (meta.pad_x, meta.pad_y, meta.side, meta.orig_w, meta.orig_h)

    # Check known anatomical pixel (center of MC3 head in raw space) maps cleanly into canvas & back
    pt = np.array([[0.50 * 640, 0.45 * 900]])
    pt_norm = meta.to_model_norm(pt)
    assert np.allclose(meta.to_original_px(pt_norm), pt, atol=1e-4)

    # Thumb left detection adapts weak template pseudo-landmarks horizontally
    left_im = _make_synthetic_hand(640, 900, thumb_left=True, upside_down=False, inverted=False)
    lm_left, meta_left = template_landmarks_with_meta(left_im)
    assert meta_left["thumb_side"] == "left"
    assert lm_left[6, 0] < lm_left[10, 0], "When thumb is on left, MC1 should lie left of MC5"

    # Upside-down detection catches inverted 180-deg hand
    up_down = _make_synthetic_hand(640, 900, thumb_left=False, upside_down=True, inverted=False)
    orient_ud = estimate_hand_orientation(up_down)
    assert orient_ud["orientation_label"] == "upside_down" and orient_ud["rotation_k90"] == 2


def test_multiscale_head_and_masked_csv_loss(tmp_path: Path):
    B, S = 2, 384
    model = OSGANet(pretrained=False, heat_mode="multiscale", detach_roi_coords=True)
    model.train()
    img = torch.randn(B, 3, S, S)
    male = torch.tensor([1.0, 0.0])
    out = model(img, male, return_aux=True)

    assert out["heat"].shape == (B, 13, 48, 48)
    assert out["coords"].shape == (B, 13, 2)
    assert out["coords_std"].shape == (B, 13)
    assert out["coords_entropy"].shape == (B, 13)
    assert out["peak_mass"].shape == (B, 13)
    assert out["heat_mode"] == "multiscale"
    assert out["probs"].shape == (B, 228)

    # Masked loss ignores missing landmarks (valid == 0) cleanly without NaN
    valid = torch.ones(B, 13)
    valid[0, 3:6] = 0.0
    valid[1, :] = 0.0
    batch = {
        "age": torch.tensor([100.0, 140.0]),
        "heat": torch.rand(B, 13, 48, 48),
        "heat_valid": valid,
        "lm_coords": torch.rand(B, 13, 2),
    }
    loss, parts = total_loss(out, batch, model, lam=0.3, sigma=6.0, stage=2, kl_weight=1.0, coord_weight=1.0)
    assert torch.isfinite(loss) and parts["coord"] >= 0.0
    loss.backward()
    heat_grads = [p.grad for p in model.heat_head.parameters() if p.requires_grad]
    assert any(g is not None and torch.isfinite(g).all() for g in heat_grads)

    # Verify annotation template CSV loader handles image_id + NaN masks
    csv_p = tmp_path / "ann.csv"
    cols = ["image_id"] + [f"{a}{i}" for i in range(13) for a in ("x", "y")]
    vals = ["case_1"] + [0.5 if k != 4 else np.nan for k in range(26)]
    pd.DataFrame([vals], columns=cols).to_csv(csv_p, index=False)
    tbl = LandmarkTable(str(csv_p))
    arr = tbl.get("case_1")
    assert arr.shape == (13, 2) and np.isnan(arr[2, 0])


def test_landmark_qc_and_honest_validation():
    # Good upright normalized template points pass QC cleanly
    good = np.array([
        [0.65, 0.90], [0.35, 0.90],
        [0.60, 0.78], [0.50, 0.74], [0.40, 0.75], [0.33, 0.78],
        [0.80, 0.60], [0.66, 0.44], [0.52, 0.41], [0.38, 0.44], [0.24, 0.50],
        [0.88, 0.46], [0.52, 0.27],
    ], dtype=np.float32)
    qc_ok = assess_landmark_quality(
        good,
        orig_coords_px=good * np.array([500.0, 700.0]),
        orig_size=(500, 700),
        spatial_std_norm=np.full(13, 0.03),
        entropy_norm=np.full(13, 0.4),
        peak_activation=np.full(13, 0.8),
        orientation_meta={"needs_orientation_correction": False, "orientation_label": "upright"},
    )
    assert qc_ok["status"] == "pass" and not qc_ok["needs_review"]

    # Collapsed + out-of-bounds + ordering reversed fails QC WITHOUT mutating input array
    bad = good.copy()
    bad[1] = bad[0]              # collapsed radius/ulna
    bad[12] = [0.5, 0.96]        # phalanx lower than radius
    bad_orig = bad * np.array([500.0, 700.0])
    bad_orig[6] = [-15.0, 300.0] # out of bounds
    qc_bad = assess_landmark_quality(
        bad,
        orig_coords_px=bad_orig,
        orig_size=(500, 700),
        spatial_std_norm=np.full(13, 0.12),
        entropy_norm=np.full(13, 0.95),
        peak_activation=np.full(13, 0.05),
    )
    assert qc_bad["status"] == "fail" and qc_bad["needs_review"]
    codes = {iss["code"] for iss in qc_bad["issues"]}
    assert "collapsed_or_duplicate_landmarks" in codes
    assert "out_of_image_bounds" in codes
    assert "unexpected_spatial_ordering" in codes

    # Pseudo-label refusal guard
    no_gt = evaluate_landmarks(good[None], good[None], np.ones((1, 13), dtype=bool), supervision_source="template")
    assert no_gt["anatomical_accuracy_established"] is False

    # Independent CSV GT computation
    pred = good[None].copy()
    gt = good[None].copy()
    gt[0, 0, 0] += 0.05
    res = evaluate_landmarks(pred, gt, np.ones((1, 13), dtype=bool), supervision_source="csv", image_size=400)
    assert res["anatomical_accuracy_established"] is True
    assert len(res["per_landmark"]) == 13
    assert res["per_landmark"][0]["mean_radial_error_px"] == pytest.approx(20.0, abs=0.1)


def test_existing_checkpoint_backward_compatibility_and_real_xray():
    ckpt = ROOT / "runs" / "ablation_osga_full" / "best.pt"
    splits = ROOT / "data" / "splits.csv"
    if not ckpt.is_file() or not splits.is_file():
        pytest.skip("Real checkpoint or splits.csv not present in environment")
    df = pd.read_csv(splits)
    row = df[df["split"] == "test"].iloc[0]
    img_p = Path(str(row["path"]))
    if not img_p.is_file():
        img_p = ROOT / str(row["path"])
    if not img_p.is_file():
        pytest.skip("Real RSNA PNG not found")

    predictor = BoneAgePredictor(str(ckpt), device="cpu")
    im = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
    out = predictor.predict(im, male=bool(row["male"]), return_aux=True)
    assert out["heat_mode"] == "standard"
    assert len(out["landmarks_details"]) == 13
    assert "quality_control" in out and "transform_meta" in out
    assert all("x_orig_px" in d and "y_orig_px" in d and "spatial_std_norm" in d for d in out["landmarks_details"])
