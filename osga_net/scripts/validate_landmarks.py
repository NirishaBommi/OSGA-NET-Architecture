"""Anatomical Landmark Validation & Quality-Control Audit Script for OSGA-Net.

Computes MRE, Mean Euclidean Error, per-landmark 0..12 localization error, PCK@thresholds,
and failure rates strictly against independent expert CSV annotations (NEVER pseudo-labels).

Example:
  python scripts/validate_landmarks.py --ckpt runs/ablation_osga_full/best.pt --splits data/splits.csv --split val --landmark_csv data/landmark_annotations.csv
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from osga.dataset import read_gray, preprocess_hand_radiograph, to_tensor
from osga.landmarks import (
    NUM_NODES, NODE_NAMES, LandmarkTable, evaluate_landmarks, assess_landmark_quality,
    detect_hand_roi, estimate_hand_orientation,
)
from osga.model import build_model


@torch.no_grad()
def validate(ckpt_path: str, splits_csv: str, split: str = "val", landmark_csv: str | None = None,
             max_samples: int = 0, out_json: str | None = None, normalize_orientation: bool = False) -> dict:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    mkw = dict(ck.get("model_kwargs", {}))
    mkw["pretrained"] = False
    model = build_model(ck["model_name"], **mkw).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    img_size = int(ck.get("img_size", 384))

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
        sub = sub.head(max_samples)

    table = LandmarkTable(landmark_csv) if landmark_csv else None

    pred_coords_list, gt_coords_list, gt_valid_list = [], [], []
    peaks_list, ents_list, stds_list = [], [], []
    qc_summary = {"pass": 0, "review_required": 0, "fail": 0}
    qc_issue_counts: dict[str, int] = {}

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
        orient = estimate_hand_orientation(gray, roi=detect_hand_roi(gray))
        qc = assess_landmark_quality(
            c_norm,
            orig_coords_px=orig_px,
            orig_size=(meta.orig_w, meta.orig_h),
            spatial_std_norm=c_std,
            entropy_norm=c_ent,
            peak_activation=h_max,
            orientation_meta=orient,
        )
        qc_summary[qc["status"]] = qc_summary.get(qc["status"], 0) + 1
        for iss in qc["issues"]:
            qc_issue_counts[iss["code"]] = qc_issue_counts.get(iss["code"], 0) + 1

        if table is not None:
            raw = table.get(sid)
            if raw is not None:
                valid = ~np.isnan(raw).any(axis=1)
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
        )
    else:
        loc_metrics = evaluate_landmarks(
            np.asarray(pred_coords_list) if pred_coords_list else np.zeros((0, NUM_NODES, 2)),
            np.asarray(gt_coords_list) if gt_coords_list else np.zeros((0, NUM_NODES, 2)),
            np.asarray(gt_valid_list, dtype=bool) if gt_valid_list else np.zeros((0, NUM_NODES), dtype=bool),
            supervision_source="csv",
            image_size=img_size,
            peak_activation=np.asarray(peaks_list) if peaks_list else None,
            entropy_norm=np.asarray(ents_list) if ents_list else None,
        )

    report = {
        "checkpoint": ckpt_path,
        "heat_mode": getattr(model, "heat_mode", "standard"),
        "split": split,
        "images_inspected": int(sum(qc_summary.values())),
        "quality_control_summary": qc_summary,
        "quality_control_issue_counts": qc_issue_counts,
        **loc_metrics,
    }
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
    ap.add_argument("--normalize_orientation", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rep = validate(
        a.ckpt, a.splits, split=a.split, landmark_csv=a.landmark_csv,
        max_samples=a.max_samples, out_json=a.out, normalize_orientation=a.normalize_orientation,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
