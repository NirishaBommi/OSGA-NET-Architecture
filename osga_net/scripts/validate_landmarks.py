"""Anatomical Landmark Validation, Transform Integrity, & Quality-Control Audit Script for OSGA-Net.

Computes MRE, Mean Euclidean Error, per-landmark 0..12 (or 1..13) localization error, PCK@thresholds,
and failure rates strictly against independent expert CSV annotations (NEVER pseudo-labels).
Also audits duplicate coordinates, wrist/palm/finger region coverage, original<->384x384 transform
preservation, unavailable annotation reporting, and optional side-by-side overlay exports.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from osga.dataset import read_gray, preprocess_hand_radiograph, to_tensor
from osga.landmarks import (
    NUM_NODES, LandmarkTable, evaluate_landmarks, assess_landmark_quality,
    detect_hand_roi, estimate_hand_orientation, get_landmark_scheme,
    template_landmarks_with_meta,
)
from osga.model import build_model


def _hex_to_bgr(hx: str) -> tuple[int, int, int]:
    hx = hx.lstrip("#")
    r, g, b = int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)
    return (b, g, r)


def _draw_side_by_side(
    gray_orig: np.ndarray,
    sq: np.ndarray,
    coords_norm: np.ndarray,
    orig_px: np.ndarray,
    specs: list[dict],
    disp_base: int,
    pseudo_norm: np.ndarray | None = None,
    pseudo_orig_px: np.ndarray | None = None,
) -> np.ndarray:
    """Render side-by-side validation panel: Original Radiograph + 13 Points | Preprocessed 384x384 + 13 Points."""
    oh, ow = gray_orig.shape[:2]
    h384, w384 = sq.shape[:2]
    sc_o = h384 / float(max(oh, ow))
    new_w, new_h = max(1, int(round(ow * sc_o))), max(1, int(round(oh * sc_o)))
    left_res = cv2.resize(gray_orig, (new_w, new_h), interpolation=cv2.INTER_AREA)
    left = np.zeros((h384, w384, 3), dtype=np.uint8)
    ox_off, oy_off = (w384 - new_w) // 2, (h384 - new_h) // 2
    left[oy_off:oy_off + new_h, ox_off:ox_off + new_w] = cv2.cvtColor(left_res, cv2.COLOR_GRAY2BGR)
    right = cv2.cvtColor(sq, cv2.COLOR_GRAY2BGR)

    for k, sp in enumerate(specs):
        col = _hex_to_bgr(sp["color"])
        num_lbl = str(k + disp_base)
        if pseudo_orig_px is not None:
            px_po = (int(round(ox_off + pseudo_orig_px[k, 0] * sc_o)), int(round(oy_off + pseudo_orig_px[k, 1] * sc_o)))
            cv2.drawMarker(left, px_po, (238, 211, 34), cv2.MARKER_TILTED_CROSS, 9, 1)
        if pseudo_norm is not None:
            px_ps = (int(round(pseudo_norm[k, 0] * w384)), int(round(pseudo_norm[k, 1] * h384)))
            cv2.drawMarker(right, px_ps, (238, 211, 34), cv2.MARKER_TILTED_CROSS, 9, 1)

        px_lo = (int(round(ox_off + orig_px[k, 0] * sc_o)), int(round(oy_off + orig_px[k, 1] * sc_o)))
        px_ri = (int(round(coords_norm[k, 0] * w384)), int(round(coords_norm[k, 1] * h384)))
        for canvas, pt in ((left, px_lo), (right, px_ri)):
            cv2.circle(canvas, pt, 5, (255, 255, 255), -1)
            cv2.circle(canvas, pt, 4, col, -1)
            cv2.putText(canvas, num_lbl, (pt[0] + 5, pt[1] + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (138, 240, 254), 1, cv2.LINE_AA)

    cv2.putText(left, f"Original ({ow}x{oh})", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(right, f"Preprocessed ({w384}x{h384})", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.concatenate([left, right], axis=1)


@torch.no_grad()
def validate(
    ckpt_path: str,
    splits_csv: str,
    split: str = "val",
    landmark_csv: str | None = None,
    max_samples: int = 0,
    out_json: str | None = None,
    normalize_orientation: bool = False,
    vis_dir: str | None = None,
    stratified_sample: bool = False,
) -> dict:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    mkw = dict(ck.get("model_kwargs", {}))
    mkw["pretrained"] = False
    model = build_model(ck["model_name"], **mkw).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    img_size = int(ck.get("img_size", 384))
    scheme = getattr(model, "landmark_scheme", mkw.get("landmark_scheme", "legacy13"))
    scheme_info = get_landmark_scheme(scheme)
    specs = scheme_info["specs"]
    disp_base = int(scheme_info["display_index_base"])

    if not getattr(model, "use_landmark", False):
        rep = {
            "checkpoint": ckpt_path,
            "split": split,
            "use_landmark": False,
            "anatomical_accuracy_established": False,
            "message": "Selected checkpoint disables landmark detection (no_landmark ablation).",
        }
        if out_json:
            Path(out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(out_json).write_text(json.dumps(rep, indent=2))
        return rep

    df = pd.read_csv(splits_csv)
    sub = df[df["split"] == split].copy()
    if max_samples > 0:
        if stratified_sample and len(sub) > max_samples:
            has_14686 = sub[sub["id"].astype(str) == "14686"]
            rest = sub[sub["id"].astype(str) != "14686"].sort_values("boneage")
            take = max_samples - (1 if len(has_14686) else 0)
            idxs = np.linspace(0, len(rest) - 1, take, dtype=int)
            sub = pd.concat([has_14686, rest.iloc[idxs]], ignore_index=True)
        else:
            sub = sub.head(max_samples)

    table = LandmarkTable(landmark_csv) if landmark_csv else None

    pred_coords_list, gt_coords_list, gt_valid_list = [], [], []
    peaks_list, ents_list, stds_list = [], [], []
    qc_summary = {"pass": 0, "review_required": 0, "fail": 0}
    qc_issue_counts: dict[str, int] = {}
    duplicate_cases = 0
    region_coverage_ok = 0
    max_roundtrip_err_px = 0.0
    per_image_reports: list[dict] = []

    if vis_dir:
        Path(vis_dir).mkdir(parents=True, exist_ok=True)

    for _, row in sub.iterrows():
        sid = str(row["id"])
        img_p = Path(str(row["path"]))
        if not img_p.is_file():
            img_p = ROOT / str(row["path"])
        if not img_p.is_file():
            continue
        gray = read_gray(str(img_p))
        sq, meta = preprocess_hand_radiograph(gray, img_size=img_size, normalize_orientation=normalize_orientation)
        x = to_tensor(sq).unsqueeze(0).to(dev)
        male = torch.tensor([float(row["male"])], device=dev)
        o = model(x, male, torch.zeros_like(male), torch.zeros_like(male), return_aux=True)

        c_norm = o["coords"][0].cpu().numpy()
        c_std = o["coords_std"][0].cpu().numpy() if o.get("coords_std") is not None else None
        c_ent = o["coords_entropy"][0].cpu().numpy() if o.get("coords_entropy") is not None else None
        h_np = o["heat"][0].cpu().numpy() if o.get("heat") is not None else None
        h_max = np.array([float(h_np[k].max()) for k in range(NUM_NODES)], dtype=np.float32) if h_np is not None else None

        orig_px = meta.to_original_px(c_norm)
        reproj_norm = meta.to_model_norm(orig_px)
        rt_err_px = float(np.abs(reproj_norm - c_norm).max() * img_size)
        max_roundtrip_err_px = max(max_roundtrip_err_px, rt_err_px)

        sc_p = float(img_size) / max(1.0, float(meta.side))
        crop_box_p = (
            int(round(meta.pad_x * sc_p)),
            int(round(meta.pad_y * sc_p)),
            int(round((meta.pad_x + meta.rot_w) * sc_p)),
            int(round((meta.pad_y + meta.rot_h) * sc_p)),
        )
        pseudo_norm, pseudo_meta = template_landmarks_with_meta(sq, scheme=scheme, crop_pad_box=crop_box_p)
        pseudo_orig = meta.to_original_px(pseudo_norm)

        roi = detect_hand_roi(gray)
        orient = estimate_hand_orientation(gray, roi=roi)
        qc = assess_landmark_quality(
            c_norm,
            orig_coords_px=orig_px,
            orig_size=(meta.orig_w, meta.orig_h),
            spatial_std_norm=c_std,
            entropy_norm=c_ent,
            peak_activation=h_max,
            orientation_meta=orient,
            scheme=scheme,
        )
        qc_summary[qc["status"]] = qc_summary.get(qc["status"], 0) + 1
        for iss in qc["issues"]:
            qc_issue_counts[iss["code"]] = qc_issue_counts.get(iss["code"], 0) + 1

        dmat = np.linalg.norm(c_norm[:, None, :] - c_norm[None, :, :], axis=-1)
        np.fill_diagonal(dmat, np.inf)
        min_pair_dist = float(dmat.min())
        has_dup = bool(min_pair_dist < 0.012)
        if has_dup:
            duplicate_cases += 1

        # Wrist (0,1), palm/metacarpal (2,3,4), finger phalanges (5..12) vertical progression check
        wrist_y = float(c_norm[[0, 1], 1].mean())
        palm_y = float(c_norm[[2, 3, 4], 1].mean())
        finger_y = float(c_norm[5:, 1].mean())
        cov_ok = bool(wrist_y > palm_y > finger_y and qc["checks"].get("within_bounds", False))
        if cov_ok:
            region_coverage_ok += 1

        if vis_dir:
            panel = _draw_side_by_side(
                gray, sq, c_norm, orig_px, specs, disp_base,
                pseudo_norm=pseudo_norm, pseudo_orig_px=pseudo_orig,
            )
            cv2.imwrite(str(Path(vis_dir) / f"val_{sid}.png"), panel)

        per_image_reports.append({
            "image_id": sid,
            "orig_size": [int(meta.orig_w), int(meta.orig_h)],
            "boneage_months": float(row["boneage"]),
            "male": bool(row["male"]),
            "qc_status": qc["status"],
            "qc_issues": [iss["code"] for iss in qc["issues"]],
            "min_pairwise_dist_norm": round(min_pair_dist, 4),
            "duplicate_detected": has_dup,
            "wrist_palm_finger_coverage_ok": cov_ok,
            "transform_roundtrip_err_px": round(rt_err_px, 6),
            "pseudo_method": pseudo_meta.get("method"),
        })

        if table is not None:
            raw = table.get(sid)
            if raw is not None:
                valid = (
                    (~np.isnan(raw).any(axis=1))
                    & (raw[:, 0] >= 0.0) & (raw[:, 0] <= 1.0)
                    & (raw[:, 1] >= 0.0) & (raw[:, 1] <= 1.0)
                )
                raw_safe = np.nan_to_num(raw, nan=0.5)
                px_gt = np.stack([raw_safe[:, 0] * meta.orig_w, raw_safe[:, 1] * meta.orig_h], axis=1)
                gt_norm = meta.to_model_norm(px_gt).astype(np.float32)
                valid = valid & (gt_norm[:, 0] >= 0) & (gt_norm[:, 0] <= 1) & (gt_norm[:, 1] >= 0) & (gt_norm[:, 1] <= 1)
                pred_coords_list.append(c_norm)
                gt_coords_list.append(gt_norm)
                gt_valid_list.append(valid)
                if h_max is not None:
                    peaks_list.append(h_max)
                if c_ent is not None:
                    ents_list.append(c_ent)
                if c_std is not None:
                    stds_list.append(c_std)

    if table is None:
        loc_metrics = evaluate_landmarks(
            np.zeros((0, NUM_NODES, 2)), np.zeros((0, NUM_NODES, 2)), np.zeros((0, NUM_NODES), dtype=bool),
            supervision_source="template",
            scheme=scheme,
        )
        unavailable_points = [
            {
                "point": int(sp["display_index"]),
                "node_index": int(sp["index"]),
                "internal_name": sp["internal_name"],
                "anatomical_landmark": sp["display_name"],
                "reason": "no_expert_json_or_csv_supplied",
            }
            for sp in specs
        ]
    else:
        loc_metrics = evaluate_landmarks(
            np.asarray(pred_coords_list) if pred_coords_list else np.zeros((0, NUM_NODES, 2)),
            np.asarray(gt_coords_list) if gt_coords_list else np.zeros((0, NUM_NODES, 2)),
            np.asarray(gt_valid_list, dtype=bool) if gt_valid_list else np.zeros((0, NUM_NODES), dtype=bool),
            supervision_source="csv",
            image_size=img_size,
            peak_activation=np.asarray(peaks_list) if peaks_list else None,
            entropy_norm=np.asarray(ents_list) if ents_list else None,
            scheme=scheme,
        )
        unavailable_points = [
            p for p in loc_metrics.get("per_landmark", []) if (p.get("n_valid") or 0) == 0
        ]

    n_insp = int(sum(qc_summary.values()))
    report = {
        "checkpoint": ckpt_path,
        "heat_mode": getattr(model, "heat_mode", "standard"),
        "landmark_scheme": scheme,
        "split": split,
        "images_inspected": n_insp,
        "quality_control_summary": qc_summary,
        "quality_control_issue_counts": qc_issue_counts,
        "duplicate_landmark_cases": duplicate_cases,
        "wrist_palm_finger_coverage_ok": region_coverage_ok,
        "max_transform_roundtrip_err_px": round(max_roundtrip_err_px, 6),
        "unavailable_gt_annotations": unavailable_points,
        **loc_metrics,
    }
    if max_samples > 0:
        report["sample_details"] = per_image_reports
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(report, indent=2))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--splits", default="data/splits.csv")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--landmark_csv", default=None, help="Independent radiologist/pose CSV; omit if unavailable")
    ap.add_argument("--max_samples", type=int, default=0)
    ap.add_argument("--stratified_sample", action="store_true")
    ap.add_argument("--normalize_orientation", action="store_true")
    ap.add_argument("--vis_dir", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rep = validate(
        a.ckpt, a.splits, split=a.split, landmark_csv=a.landmark_csv,
        max_samples=a.max_samples, out_json=a.out,
        normalize_orientation=a.normalize_orientation,
        vis_dir=a.vis_dir, stratified_sample=a.stratified_sample,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
