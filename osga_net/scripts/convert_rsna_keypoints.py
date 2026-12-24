"""Verify and convert external RSNA / COCO-style keypoint JSON annotations into OSGA-Net TW-RUS 13 CSV.

Rules enforced for scientific integrity:
  1. Never assume keypoint ordering from bare list indices unless category keypoint names or an explicit
     verified mapping dictionary confirms anatomical identity.
  2. Never estimate, interpolate, or copy coordinates between target channels when a point is absent.
  3. Respect COCO visibility flags (v == 0 -> missing -> NaN / v=0) and reject out-of-image sentinels.
  4. Preserve original source JSON files strictly read-only.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MAPPING = ROOT / "data" / "rsna_17_to_rus13_mapping.json"


def _normalize_key(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in str(name).strip().lower()).strip("_")


def verify_keypoint_mapping(
    source_keypoint_names: list[str] | None,
    mapping_spec: dict[str, Any],
    explicit_name_map: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Match source keypoint names against OSGA-Net TW-RUS 13 target points without blind guessing."""
    targets = mapping_spec["target_landmarks"]
    if not source_keypoint_names:
        return {
            "source_keypoints_count": 0,
            "verified": False,
            "reason": "Source annotation file does not declare named keypoints (`categories[].keypoints`); blind positional indexing is refused.",
            "node_to_source_idx": {},
            "unavailable_points": [
                {"point": t["point"], "node_index": t["node_index"], "landmark": t["anatomical_landmark"], "reason": "no_named_source_keypoints"}
                for t in targets
            ],
        }

    norm_src = {_normalize_key(nm): idx for idx, nm in enumerate(source_keypoint_names)}
    node_to_src: dict[int, int] = {}
    unavailable: list[dict[str, Any]] = []

    for t in targets:
        nidx = int(t["node_index"])
        matched_idx = None
        if explicit_name_map and nidx in explicit_name_map:
            cand = _normalize_key(explicit_name_map[nidx])
            matched_idx = norm_src.get(cand)
        if matched_idx is None:
            for alias in t.get("accepted_keypoint_names", []):
                cand = _normalize_key(alias)
                if cand in norm_src:
                    matched_idx = norm_src[cand]
                    break
        if matched_idx is not None:
            node_to_src[nidx] = int(matched_idx)
        else:
            unavailable.append({
                "point": int(t["point"]),
                "node_index": nidx,
                "internal_name": t["internal_name"],
                "landmark": t["anatomical_landmark"],
                "reason": "no_verified_match_in_source_keypoints",
            })

    return {
        "source_keypoints_count": len(source_keypoint_names),
        "source_keypoint_names": list(source_keypoint_names),
        "verified_mapped_count": len(node_to_src),
        "unavailable_count": len(unavailable),
        "verified": len(node_to_src) > 0,
        "node_to_source_idx": node_to_src,
        "unavailable_points": unavailable,
    }


def convert_coco_keypoint_json(
    json_path: str | Path,
    out_csv: str | Path,
    mapping_path: str | Path = DEFAULT_MAPPING,
    explicit_name_map: dict[int, str] | None = None,
    report_json: str | Path | None = None,
) -> dict[str, Any]:
    src_p = Path(json_path)
    if not src_p.is_file():
        raise FileNotFoundError(
            f"Source RSNA keypoint annotation JSON not found: {src_p}. "
            "No coordinates will be fabricated or assumed."
        )
    data = json.loads(src_p.read_text(encoding="utf-8"))
    mapping_spec = json.loads(Path(mapping_path).read_text(encoding="utf-8"))

    cats = data.get("categories") or []
    kp_names = None
    for c in cats:
        if isinstance(c, dict) and c.get("keypoints"):
            kp_names = list(c["keypoints"])
            break

    verification = verify_keypoint_mapping(kp_names, mapping_spec, explicit_name_map=explicit_name_map)
    node_to_src: dict[int, int] = verification["node_to_source_idx"]

    images_by_id = {int(im["id"]): im for im in (data.get("images") or []) if "id" in im}
    rows = []
    used_counts = [0] * 13

    for ann in (data.get("annotations") or []):
        im_meta = images_by_id.get(int(ann.get("image_id", -1)), {})
        file_name = str(im_meta.get("file_name") or ann.get("image_id") or "")
        image_id = Path(file_name).stem if file_name else str(ann.get("image_id", ""))
        w = float(im_meta.get("width") or 0.0)
        h = float(im_meta.get("height") or 0.0)
        kps = ann.get("keypoints") or []
        row: dict[str, Any] = {"image_id": image_id}

        for nidx in range(13):
            x_val, y_val, v_val = np.nan, np.nan, 0
            if nidx in node_to_src and w > 0 and h > 0:
                s_idx = node_to_src[nidx]
                base = s_idx * 3
                if base + 2 < len(kps):
                    px, py, vis = float(kps[base]), float(kps[base + 1]), int(kps[base + 2])
                    if vis > 0 and np.isfinite(px) and np.isfinite(py) and 0.0 <= px <= w and 0.0 <= py <= h:
                        x_val = round(px / w, 6)
                        y_val = round(py / h, 6)
                        v_val = 1
                        used_counts[nidx] += 1
            row[f"x{nidx}"] = x_val
            row[f"y{nidx}"] = y_val
            row[f"v{nidx}"] = v_val
        rows.append(row)

    cols = ["image_id"] + [f"{a}{i}" for i in range(13) for a in ("x", "y")] + [f"v{i}" for i in range(13)]
    out_df = pd.DataFrame(rows, columns=cols)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)

    summary = {
        "source_json": str(src_p),
        "output_csv": str(out_csv),
        "rows_written": int(len(out_df)),
        "per_node_valid_counts": used_counts,
        **verification,
    }
    if report_json:
        Path(report_json).parent.mkdir(parents=True, exist_ok=True)
        Path(report_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser(description="Convert verified external RSNA keypoint JSON to OSGA-Net 13-point CSV.")
    ap.add_argument("--json", required=False, default=None, help="Path to external COCO/RHPE keypoint JSON")
    ap.add_argument("--mapping", default=str(DEFAULT_MAPPING), help="Documented 17-to-13 mapping spec JSON")
    ap.add_argument("--out", default=str(ROOT / "data" / "landmark_annotations.csv"))
    ap.add_argument("--report", default=str(ROOT / "data" / "keypoint_mapping_report.json"))
    args = ap.parse_args()

    if not args.json:
        mapping_spec = json.loads(Path(args.mapping).read_text(encoding="utf-8"))
        rep = {
            "status": "no_source_json_supplied",
            "source_json_inspection": mapping_spec["source_json_inspection"],
            "unavailable_points": [
                {
                    "point": t["point"],
                    "node_index": t["node_index"],
                    "internal_name": t["internal_name"],
                    "anatomical_landmark": t["anatomical_landmark"],
                    "status": "unavailable",
                }
                for t in mapping_spec["target_landmarks"]
            ],
        }
        Path(args.report).write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return

    res = convert_coco_keypoint_json(args.json, args.out, mapping_path=args.mapping, report_json=args.report)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
