"""Extract Escobar-17 anatomical hand bounding boxes + orientation anchors (read-only from JSON)."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def extract_escobar_metadata(json_path: str | Path, out_csv: str | Path, pad_top: float = 0.16, pad_bottom: float = 0.22, pad_side: float = 0.16) -> dict:
    d = json.loads(Path(json_path).read_text(encoding="utf-8"))
    cats = d.get("categories") or []
    kp_names = list(cats[0]["keypoints"])
    idx_map = {n: i for i, n in enumerate(kp_names)}
    imgs = {int(im["id"]): im for im in d["images"]}
    rows = []
    valid_cnt = 0
    has_bbox_field = False
    for ann in d["annotations"]:
        im = imgs[int(ann["image_id"])]
        stem = Path(im["file_name"]).stem
        w = float(im["width"])
        h = float(im["height"])
        kps = ann.get("keypoints") or []
        if ann.get("bbox"):
            has_bbox_field = True
        pts = []
        named = {}
        for name, i in idx_map.items():
            x, y, v = float(kps[3 * i]), float(kps[3 * i + 1]), int(kps[3 * i + 2])
            if v > 0 and np.isfinite(x) and np.isfinite(y) and 0 <= x <= w and 0 <= y <= h:
                pts.append((x, y))
                named[name] = (x, y)
        if len(pts) >= 5:
            arr = np.asarray(pts, dtype=np.float64)
            kx0, ky0 = arr.min(axis=0)
            kx1, ky1 = arr.max(axis=0)
            kw, kh = max(1.0, kx1 - kx0), max(1.0, ky1 - ky0)
            # Generous padding ensures distal phalanx tufts and distal radius/ulna are preserved
            x0 = max(0, int(np.floor(kx0 - pad_side * kw)))
            x1 = min(int(w), int(np.ceil(kx1 + pad_side * kw)))
            y0 = max(0, int(np.floor(ky0 - pad_top * kh)))
            y1 = min(int(h), int(np.ceil(ky1 + pad_bottom * kh)))
            valid = 1
            valid_cnt += 1
        elif ann.get("bbox") and len(ann["bbox"]) == 4:
            bx, by, bw, bh = [float(z) for z in ann["bbox"]]
            x0 = max(0, int(np.floor(bx - 0.08 * bw)))
            y0 = max(0, int(np.floor(by - 0.08 * bh)))
            x1 = min(int(w), int(np.ceil(bx + bw * 1.08)))
            y1 = min(int(h), int(np.ceil(by + bh * 1.08)))
            valid = 1
            valid_cnt += 1
        else:
            x0, y0, x1, y1, valid = 0, 0, int(w), int(h), 0

        a0 = named.get("anchor_0", (np.nan, np.nan))
        a1 = named.get("anchor_1", (np.nan, np.nan))
        f30 = named.get("f3_0", (np.nan, np.nan))
        f32 = named.get("f3_2", (np.nan, np.nan))
        # Compute upright angle (deg CCW needed to align vector anchor_1 -> f3_0 straight up (0, -1))
        orient_deg = np.nan
        if np.isfinite(a1[0]) and np.isfinite(f30[0]):
            dx = f30[0] - a1[0]
            dy = f30[1] - a1[1]
            if (dx * dx + dy * dy) > 100.0:
                # Current angle relative to straight up (0, -1) in image coords (y down)
                # atan2(dx, -dy): 0 when pointing straight up, + when tilted right (CW), - when tilted left (CCW)
                orient_deg = round(float(np.degrees(np.arctan2(dx, -dy))), 3)
        rows.append({
            "image_id": stem,
            "w": int(w),
            "h": int(h),
            "x0": x0, "y0": y0, "x1": x1, "y1": y1,
            "valid_roi": valid,
            "anchor0_x": a0[0], "anchor0_y": a0[1],
            "anchor1_x": a1[0], "anchor1_y": a1[1],
            "f3_0_x": f30[0], "f3_0_y": f30[1],
            "f3_2_x": f32[0], "f3_2_y": f32[1],
            "upright_rot_deg": orient_deg,
        })
    df = pd.DataFrame(rows)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return {
        "source_json": str(json_path),
        "output_csv": str(out_csv),
        "rows": int(len(df)),
        "valid_roi_count": int(valid_cnt),
        "json_has_native_bbox": has_bbox_field,
        "valid_orient_count": int(df["upright_rot_deg"].notna().sum()),
        "median_abs_tilt_deg": round(float(df["upright_rot_deg"].abs().median()), 2) if df["upright_rot_deg"].notna().any() else None,
        "p95_abs_tilt_deg": round(float(df["upright_rot_deg"].abs().quantile(0.95)), 2) if df["upright_rot_deg"].notna().any() else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pad_top", type=float, default=0.16)
    ap.add_argument("--pad_bottom", type=float, default=0.22)
    ap.add_argument("--pad_side", type=float, default=0.16)
    a = ap.parse_args()
    print(json.dumps(extract_escobar_metadata(a.json, a.out, a.pad_top, a.pad_bottom, a.pad_side), indent=2))


if __name__ == "__main__":
    main()
