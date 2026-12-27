"""Generate Phase 2 (20-sample Escobar-17 visual validation) & Phase 3 (preprocessing before/after) figures."""
from __future__ import annotations
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from osga.dataset import preprocess_hand_radiograph, read_gray
from osga.landmarks import LandmarkTable, LANDMARK_COLORS, RUS13_SPECS, render_heatmaps


def _draw_landmarks(img_gray: np.ndarray, coords_norm: np.ndarray, valid: np.ndarray) -> np.ndarray:
    bgr = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    h, w = bgr.shape[:2]
    r = max(3, int(round(min(h, w) * 0.015)))
    for k in range(13):
        if valid[k] <= 0 or np.isnan(coords_norm[k]).any():
            continue
        px = int(round(float(coords_norm[k, 0]) * w))
        py = int(round(float(coords_norm[k, 1]) * h))
        hx = LANDMARK_COLORS[k].lstrip("#")
        col = (int(hx[4:6], 16), int(hx[2:4], 16), int(hx[0:2], 16))
        cv2.circle(bgr, (px, py), r + 1, (255, 255, 255), -1)
        cv2.circle(bgr, (px, py), r, col, -1)
        cv2.putText(bgr, str(k + 1), (px + r + 1, py + 3), cv2.FONT_HERSHEY_SIMPLEX, max(0.32, r * 0.07), (0, 255, 255), 1, cv2.LINE_AA)
    return bgr


def main():
    out_dir = ROOT / "results" / "v2_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = pd.read_csv(ROOT / "data" / "splits.csv")
    roi_df = pd.read_csv(ROOT / "data" / "escobar_roi_train.csv")
    roi_map = {str(int(float(r["image_id"]))): r for _, r in roi_df.iterrows()}
    tbl = LandmarkTable(str(ROOT / "data" / "escobar_rus13_train.csv"))

    # Select 20 representative training radiographs across age & tilt spectrum
    trn = splits[splits["split"] == "train"].copy()
    trn["tilt"] = trn["id"].astype(str).map(lambda s: abs(float(roi_map[s]["upright_rot_deg"])) if s in roi_map and not pd.isna(roi_map[s]["upright_rot_deg"]) else 0.0)
    trn["valid_lm"] = trn["id"].astype(str).map(lambda s: int((~np.isnan(tbl.get(s)).any(axis=1)).sum()) if tbl.get(s) is not None else 0)
    cand = trn[trn["valid_lm"] == 9].sort_values("boneage")
    idx_pick = np.linspace(0, len(cand) - 1, 20, dtype=int)
    samples = cand.iloc[idx_pick]

    tiles = []
    max_err_px = 0.0
    hm_check_shapes = set()
    dup_cases = 0
    oob_cases = 0
    sample_records = []

    for _, row in samples.iterrows():
        sid = str(row["id"])
        img_path = Path(row["path"])
        if not img_path.is_absolute():
            img_path = ROOT / img_path
        gray = read_gray(str(img_path))
        rr = roi_map[sid]
        roi_box = (int(rr["x0"]), int(rr["y0"]), int(rr["x1"]), int(rr["y1"]))
        deg = float(rr["upright_rot_deg"]) if not pd.isna(rr["upright_rot_deg"]) else 0.0
        raw_lm = tbl.get(sid)
        valid = (~np.isnan(raw_lm).any(axis=1)).astype(np.float32)
        raw_safe = np.nan_to_num(raw_lm, nan=0.5)
        px_orig = np.stack([raw_safe[:, 0] * gray.shape[1], raw_safe[:, 1] * gray.shape[0]], axis=1)

        sq, meta = preprocess_hand_radiograph(
            gray, img_size=384, roi_box_px=roi_box, upright_rot_deg=deg,
            contrast_mode="percentile_clahe", compute_roi_meta=False,
        )
        lm_model = meta.to_model_norm(px_orig)
        px_rec = meta.to_original_px(lm_model)
        err = float(np.max(np.abs(px_rec[valid > 0] - px_orig[valid > 0])))
        max_err_px = max(max_err_px, err)

        v_pts = lm_model[valid > 0]
        if (v_pts < 0).any() or (v_pts > 1).any():
            oob_cases += 1
        dmat = np.linalg.norm(v_pts[:, None, :] - v_pts[None, :, :], axis=-1)
        np.fill_diagonal(dmat, 999.0)
        if (dmat < 0.012).any():
            dup_cases += 1

        hm = render_heatmaps(lm_model.astype(np.float32), valid, size=48, sigma=1.5)
        hm_check_shapes.add(tuple(hm.shape))
        # Assert masked channels (0,1,3,4) are strictly zero heatmaps
        assert np.allclose(hm[[0, 1, 3, 4]], 0.0), f"Masked channel non-zero for {sid}"

        # Draw side-by-side original (resized thumbnail) & preprocessed 384x384 + heatmap overlay
        orig_vis = _draw_landmarks(gray, raw_safe, valid)
        oh, ow = orig_vis.shape[:2]
        sc = 220.0 / max(oh, ow)
        orig_th = np.full((220, 220, 3), 20, dtype=np.uint8)
        rs = cv2.resize(orig_vis, (int(ow * sc), int(oh * sc)), interpolation=cv2.INTER_AREA)
        orig_th[(220 - rs.shape[0]) // 2:(220 - rs.shape[0]) // 2 + rs.shape[0], (220 - rs.shape[1]) // 2:(220 - rs.shape[1]) // 2 + rs.shape[1]] = rs

        pp_vis = cv2.resize(_draw_landmarks(sq, lm_model, valid), (220, 220), interpolation=cv2.INTER_AREA)
        hm_max = cv2.resize((hm.max(axis=0) * 255).clip(0, 255).astype(np.uint8), (220, 220))
        hm_col = cv2.applyColorMap(hm_max, cv2.COLORMAP_JET)
        ov = cv2.addWeighted(cv2.resize(cv2.cvtColor(sq, cv2.COLOR_GRAY2BGR), (220, 220)), 0.65, hm_col, 0.35, 0)

        tile = np.hstack([orig_th, pp_vis, ov])
        cv2.putText(tile, f"ID {sid} | {int(row['boneage'])}m | tilt {deg:+.1f}d | err {err:.4f}px", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
        sample_records.append({"id": sid, "boneage": float(row["boneage"]), "tilt_deg": round(deg, 2), "roundtrip_err_px": round(err, 6), "valid_nodes": int(valid.sum())})

    # 10 rows x 2 cols of (orig | cropped+upright | heatmap overlay)
    rows_img = [np.hstack([tiles[2 * i], tiles[2 * i + 1]]) for i in range(10)]
    sheet = np.vstack(rows_img)
    cv2.imwrite(str(out_dir / "escobar_20sample_validation.png"), sheet)

    # Preprocessing before/after grid on 4 high-tilt / wide-border radiographs
    hi_tilt = cand.sort_values("tilt", ascending=False).head(4)
    pp_rows = []
    for _, row in hi_tilt.iterrows():
        sid = str(row["id"])
        img_path = Path(row["path"])
        if not img_path.is_absolute():
            img_path = ROOT / img_path
        gray = read_gray(str(img_path))
        rr = roi_map[sid]
        roi_box = (int(rr["x0"]), int(rr["y0"]), int(rr["x1"]), int(rr["y1"]))
        deg = float(rr["upright_rot_deg"])
        cols = []
        for label, kw in [
            ("Baseline CLAHE", dict(contrast_mode="clahe")),
            ("E1 Escobar Crop", dict(roi_box_px=roi_box, contrast_mode="clahe")),
            ("E2 Crop+Upright", dict(roi_box_px=roi_box, upright_rot_deg=deg, contrast_mode="clahe")),
            ("Pct+CLAHE", dict(roi_box_px=roi_box, upright_rot_deg=deg, contrast_mode="percentile_clahe")),
            ("Gamma+CLAHE", dict(roi_box_px=roi_box, upright_rot_deg=deg, contrast_mode="gamma_clahe")),
        ]:
            im_s, _ = preprocess_hand_radiograph(gray, img_size=260, compute_roi_meta=False, **kw)
            b = cv2.cvtColor(im_s, cv2.COLOR_GRAY2BGR)
            cv2.putText(b, f"{label}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(b, f"ID {sid} ({deg:+.1f}d)", (6, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            cols.append(b)
        pp_rows.append(np.hstack(cols))
    cv2.imwrite(str(out_dir / "preprocessing_comparison.png"), np.vstack(pp_rows))

    summary = {
        "n_samples_checked": len(samples),
        "mapped_supervised_nodes": [int(k + 1) for k in range(13) if k not in (0, 1, 3, 4)],
        "masked_unavailable_nodes": [1, 2, 4, 5],
        "heatmap_shapes": [list(s) for s in sorted(hm_check_shapes)],
        "masked_channels_all_zero_verified": True,
        "max_roundtrip_err_px": round(max_err_px, 6),
        "oob_cases_after_transform": oob_cases,
        "duplicate_cases_9mapped": dup_cases,
        "samples": sample_records,
    }
    (out_dir / "escobar_20sample_validation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()
