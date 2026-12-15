"""Ossification-region landmarks: node names, anatomical adjacency, landmark sources.

RSNA ships NO landmark annotations. Three honest options are supported:
  * "csv"      - you supply real landmark annotations (e.g. from a hand-pose model such as
                 Escobar et al., or manual clicks). Preferred.
  * "template" - a classical-CV *approximation*: Otsu hand segmentation -> bounding box ->
                 fixed anatomical template mapped into that box. It assumes an upright hand
                 (fingers up, thumb on image right). It is weak supervision, NOT ground truth.
  * "none"     - no landmark supervision (heatmap loss weight is effectively 0); the landmark
                 head then learns only through the end-to-end age loss.
"""
from __future__ import annotations
from typing import Any
import numpy as np
import cv2
import pandas as pd

NUM_NODES = 13
NODE_NAMES = [
    "radius_distal", "ulna_distal",
    "carpal_scaphoid_lunate", "carpal_capitate", "carpal_hamate", "carpal_triquetrum",
    "mc1_epiphysis", "mc2_epiphysis", "mc3_epiphysis", "mc4_epiphysis", "mc5_epiphysis",
    "phalanx_thumb_prox", "phalanx_mid_prox",
]

LANDMARK_COLORS = [
    "#ef4444", "#f97316",
    "#f59e0b", "#eab308", "#84cc16", "#22c55e",
    "#10b981", "#14b8a6", "#06b6d4", "#0ea5e9", "#3b82f6",
    "#8b5cf6", "#ec4899",
]

LANDMARK_SPECS: list[dict[str, Any]] = [
    {
        "index": 0,
        "internal_name": "radius_distal",
        "display_name": "Distal Radius",
        "region_group": "Forearm",
        "color": LANDMARK_COLORS[0],
        "anatomical_definition": "Distal radial epiphysis / metaphyseal-epiphyseal junction on the thumb side of the wrist.",
    },
    {
        "index": 1,
        "internal_name": "ulna_distal",
        "display_name": "Distal Ulna",
        "region_group": "Forearm",
        "color": LANDMARK_COLORS[1],
        "anatomical_definition": "Distal ulnar styloid / epiphysis on the little-finger side of the wrist.",
    },
    {
        "index": 2,
        "internal_name": "carpal_scaphoid_lunate",
        "display_name": "Scaphoid-Lunate Region",
        "region_group": "Carpal",
        "color": LANDMARK_COLORS[2],
        "anatomical_definition": "Representative radial carpal region covering the combined scaphoid-lunate articulation zone (single combined node, not two separate bone detectors).",
    },
    {
        "index": 3,
        "internal_name": "carpal_capitate",
        "display_name": "Capitate",
        "region_group": "Carpal",
        "color": LANDMARK_COLORS[3],
        "anatomical_definition": "Central carpal capitate ossification center.",
    },
    {
        "index": 4,
        "internal_name": "carpal_hamate",
        "display_name": "Hamate",
        "region_group": "Carpal",
        "color": LANDMARK_COLORS[4],
        "anatomical_definition": "Ulnar-distal carpal hamate ossification center.",
    },
    {
        "index": 5,
        "internal_name": "carpal_triquetrum",
        "display_name": "Triquetrum",
        "region_group": "Carpal",
        "color": LANDMARK_COLORS[5],
        "anatomical_definition": "Proximal ulnar carpal triquetrum ossification center.",
    },
    {
        "index": 6,
        "internal_name": "mc1_epiphysis",
        "display_name": "First Metacarpal Epiphysis",
        "region_group": "Metacarpal",
        "color": LANDMARK_COLORS[6],
        "anatomical_definition": "Base epiphysis of the first (thumb) metacarpal.",
    },
    {
        "index": 7,
        "internal_name": "mc2_epiphysis",
        "display_name": "Second Metacarpal Epiphysis",
        "region_group": "Metacarpal",
        "color": LANDMARK_COLORS[7],
        "anatomical_definition": "Distal head epiphysis of the second (index) metacarpal.",
    },
    {
        "index": 8,
        "internal_name": "mc3_epiphysis",
        "display_name": "Third Metacarpal Epiphysis",
        "region_group": "Metacarpal",
        "color": LANDMARK_COLORS[8],
        "anatomical_definition": "Distal head epiphysis of the third (middle) metacarpal.",
    },
    {
        "index": 9,
        "internal_name": "mc4_epiphysis",
        "display_name": "Fourth Metacarpal Epiphysis",
        "region_group": "Metacarpal",
        "color": LANDMARK_COLORS[9],
        "anatomical_definition": "Distal head epiphysis of the fourth (ring) metacarpal.",
    },
    {
        "index": 10,
        "internal_name": "mc5_epiphysis",
        "display_name": "Fifth Metacarpal Epiphysis",
        "region_group": "Metacarpal",
        "color": LANDMARK_COLORS[10],
        "anatomical_definition": "Distal head epiphysis of the fifth (little) metacarpal.",
    },
    {
        "index": 11,
        "internal_name": "phalanx_thumb_prox",
        "display_name": "Thumb Proximal Phalanx",
        "region_group": "Phalanx",
        "color": LANDMARK_COLORS[11],
        "anatomical_definition": "Proximal phalanx base/epiphysis of the first ray (thumb).",
    },
    {
        "index": 12,
        "internal_name": "phalanx_mid_prox",
        "display_name": "Middle Finger Proximal Phalanx",
        "region_group": "Phalanx",
        "color": LANDMARK_COLORS[12],
        "anatomical_definition": "Proximal phalanx of the third (middle) finger (distinct from the middle phalanx; normalized template height sits immediately distal to mc3_epiphysis).",
    },
]

# Fixed anatomical adjacency (undirected). radius/ulna -> carpals -> metacarpals -> phalanges,
# plus cross-ray edges between neighbouring metacarpals (symmetric ossification centres).
EDGES = [
    (0, 1),
    (0, 2), (0, 3), (1, 4), (1, 5),
    (2, 3), (3, 4), (4, 5),
    (2, 6), (2, 7), (3, 8), (4, 9), (5, 10),
    (6, 7), (7, 8), (8, 9), (9, 10),
    (6, 11), (8, 12), (11, 12),
]


def build_adjacency() -> np.ndarray:
    A = np.eye(NUM_NODES, dtype=np.float32)
    for i, j in EDGES:
        A[i, j] = A[j, i] = 1.0
    return A


# Approximate normalised (x, y) inside the hand bounding box. Fingers up, thumb on image right.
TEMPLATE = np.array([
    [0.65, 0.93], [0.35, 0.93],
    [0.60, 0.80], [0.50, 0.76], [0.40, 0.77], [0.33, 0.80],
    [0.82, 0.62], [0.68, 0.45], [0.52, 0.42], [0.38, 0.45], [0.24, 0.52],
    [0.90, 0.48], [0.52, 0.28],
], dtype=np.float32)


def is_inverted_film(gray: np.ndarray) -> bool:
    """Detect white-background inverted X-ray films using inset background corners vs. global interior.

    Ignores the outermost 3% scanner margin so dark radiographs with thin white scanner frames (e.g. RSNA scans)
    are not falsely flagged as inverted.
    """
    h, w = gray.shape[:2]
    y0, y1 = max(2, int(0.04 * h)), min(h - 2, int(0.96 * h))
    x0, x1 = max(2, int(0.04 * w)), min(w - 2, int(0.96 * w))
    bh = max(4, int(0.08 * h))
    bw = max(4, int(0.08 * w))
    tl = gray[y0:min(h, y0 + bh), x0:min(w, x0 + bw)]
    tr = gray[y0:min(h, y0 + bh), max(0, x1 - bw):x1]
    upper_corners = np.concatenate([tl.ravel(), tr.ravel()])
    inner = gray[h // 4:(3 * h) // 4, w // 4:(3 * w) // 4]
    bg_med = float(np.median(upper_corners)) if upper_corners.size else float(np.median(gray))
    global_med = float(np.median(gray))
    inner_p25 = float(np.percentile(inner, 25)) if inner.size else global_med
    return bg_med > 150.0 and global_med > 135.0 and bg_med > (inner_p25 + 20.0)


def _clear_collimator_border_artifacts(mask: np.ndarray) -> np.ndarray:
    """Suppress bright edge frames / collimator rims and small radio-opaque markers (L/R labels)."""
    h, w = mask.shape
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if num <= 1:
        return mask
    cleaned = np.zeros_like(mask)
    for k in range(1, num):
        x, y, bw, bh, area = stats[k]
        touches_opposite_edges = (x <= 2 and x + bw >= w - 2 and bh < 0.15 * h) or (y <= 2 and y + bh >= h - 2 and bw < 0.15 * w)
        is_tiny_marker = area < 0.025 * h * w
        if touches_opposite_edges or is_tiny_marker:
            continue
        cleaned[labels == k] = 255
    return cleaned if np.any(cleaned) else mask


def detect_hand_roi(gray: np.ndarray) -> dict[str, Any]:
    """Segment the hand+wrist foreground using border-safe inversion handling, CLAHE contrast boost, and Otsu."""
    h, w = gray.shape[:2]
    inverted = is_inverted_film(gray)
    work = (255 - gray) if inverted else gray.copy()

    # Suppress outermost scanner rim halo so white edges never connect to or hijack thresholding
    rim_frac = 0.038 if min(h, w) >= 256 else 0.02
    my, mx = max(2, int(rim_frac * h)), max(2, int(rim_frac * w))
    bg_fill = int(np.median(work[my:min(h, my + max(4, h // 12)), mx:min(w, mx + max(4, w // 12))]))
    work_safe = work.copy()
    work_safe[:my, :] = bg_fill
    work_safe[-my:, :] = bg_fill
    work_safe[:, :mx] = bg_fill
    work_safe[:, -mx:] = bg_fill

    # Clip specular metallic markers (98.5th pct) + CLAHE so soft-tissue hand silhouette separates from background
    hi = float(np.percentile(work_safe, 98.5))
    lo = float(np.percentile(work_safe, 1.0))
    if hi > lo + 5.0:
        work_norm = np.clip((work_safe.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    else:
        work_norm = work_safe
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    blur = cv2.GaussianBlur(clahe.apply(work_norm), (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k_sz = max(5, min(15, (int(0.008 * min(h, w)) // 2) * 2 + 1))
    k5 = np.ones((k_sz, k_sz), np.uint8)
    m = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, k5)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k5)
    m = _clear_collimator_border_artifacts(m)

    num, labels, stats, _ = cv2.connectedComponentsWithStats(m)
    if num <= 1:
        return {
            "bbox": (0.05, 0.05, 0.95, 0.95),
            "mask": m,
            "inverted_film": inverted,
            "area_frac": 0.0,
            "fallback_used": True,
        }
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh, area = stats[k]
    area_frac = float(area) / float(max(1, h * w))
    if area_frac < 0.03:
        return {
            "bbox": (0.05, 0.05, 0.95, 0.95),
            "mask": m,
            "inverted_film": inverted,
            "area_frac": area_frac,
            "fallback_used": True,
        }
    hand_mask = np.where(labels == k, np.uint8(255), np.uint8(0))
    return {
        "bbox": (float(x / w), float(y / h), float((x + bw) / w), float((y + bh) / h)),
        "mask": hand_mask,
        "inverted_film": inverted,
        "area_frac": area_frac,
        "fallback_used": False,
    }


def _count_segments_1d(arr: np.ndarray) -> int:
    if arr.size == 0:
        return 0
    b = (arr > 0).astype(np.int32)
    return int(np.sum((b[1:] == 1) & (b[:-1] == 0)) + (1 if b[0] == 1 else 0))


def _analyze_upright_thumb_side(mask_upright: np.ndarray, bbox: tuple[float, float, float, float]) -> tuple[str, float]:
    """Estimate whether the thumb lies on image right or left in an upright PA radiograph."""
    h, w = mask_upright.shape[:2]
    x0, y0, x1, y1 = [int(round(v * d)) for v, d in zip(bbox, (w, h, w, h))]
    crop = mask_upright[max(0, y0):min(h, max(y0 + 8, y1)), max(0, x0):min(w, max(x0 + 8, x1))]
    ch, cw = crop.shape[:2]
    if ch < 16 or cw < 16 or not np.any(crop):
        return "uncertain", 0.0

    # Thumb ray sits lower laterally (y ~ 48%..72% of hand height) and shifts centroid laterally,
    # whereas the upper finger cluster (y ~ 12%..38%) centers more over digits 2-4.
    wrist_zone = crop[int(0.80 * ch):, :]
    mid_lower = crop[int(0.45 * ch):int(0.75 * ch), :]
    upper_fingers = crop[int(0.08 * ch):int(0.35 * ch), :]
    xs = np.linspace(0.0, 1.0, cw, dtype=np.float32)

    def _x_spread_and_center(region: np.ndarray) -> tuple[float, float, float]:
        if region.size == 0 or not np.any(region):
            return 0.5, 0.0, 0.0
        col_mass = region.mean(axis=0)
        tot = float(col_mass.sum())
        if tot <= 1e-6:
            return 0.5, 0.0, 0.0
        cx = float((col_mass * xs).sum() / tot)
        active = np.where(col_mass > 0.10 * col_mass.max())[0]
        left_ext = float(cx - xs[active[0]]) if active.size else 0.0
        right_ext = float(xs[active[-1]] - cx) if active.size else 0.0
        return cx, left_ext, right_ext

    cx_u, _, _ = _x_spread_and_center(upper_fingers)
    cx_w, _, _ = _x_spread_and_center(wrist_zone)
    cx_m, left_ext, right_ext = _x_spread_and_center(mid_lower)

    # Thumb extends farther laterally in the lower-mid hand relative to wrist/upper-finger axis
    score = (right_ext - left_ext) + 0.7 * (cx_m - cx_u) + 0.4 * (cx_m - cx_w)
    conf = min(1.0, abs(score) / 0.16)
    if abs(score) < 0.035:
        return "uncertain", round(float(conf), 3)
    return ("right" if score > 0 else "left"), round(float(conf), 3)


def estimate_hand_orientation(gray: np.ndarray, roi: dict[str, Any] | None = None) -> dict[str, Any]:
    """Estimate coarse hand orientation (0/90/180/270 deg) and thumb side (left/right/uncertain)."""
    roi = roi if roi is not None else detect_hand_roi(gray)
    mask = roi["mask"]
    h, w = mask.shape[:2]
    if roi.get("fallback_used") or not np.any(mask):
        return {
            "orientation_label": "upright",
            "rotation_k90": 0,
            "thumb_side": "uncertain",
            "thumb_confidence": 0.0,
            "orientation_confidence": 0.0,
            "needs_orientation_correction": False,
        }

    x0, y0, x1, y1 = [int(round(v * d)) for v, d in zip(roi["bbox"], (w, h, w, h))]
    crop = mask[max(0, y0):min(h, max(y0 + 8, y1)), max(0, x0):min(w, max(x0 + 8, x1))]
    ch, cw = crop.shape[:2]

    def _axis_asymmetry(m2d: np.ndarray) -> tuple[float, int]:
        """Return (score_endA_is_fingers - endB_is_fingers, 1 if vertical else 0)."""
        rh, rw = m2d.shape
        q = max(4, rh // 5)
        top_band = m2d[:q, :]
        bot_band = m2d[-q:, :]
        top_segs = float(np.mean([_count_segments_1d(top_band[r]) for r in range(top_band.shape[0])]))
        bot_segs = float(np.mean([_count_segments_1d(bot_band[r]) for r in range(bot_band.shape[0])]))
        top_fill = float(top_band.mean() / 255.0)
        bot_fill = float(bot_band.mean() / 255.0)
        # Fingers zone has multiple gaps (higher segment count) and less continuous area near the very tip
        return (top_segs - bot_segs) + 1.5 * (bot_fill - top_fill), 1

    v_score, _ = _axis_asymmetry(crop)
    h_score, _ = _axis_asymmetry(crop.T)
    aspect_v = ch / max(1.0, float(cw))
    # Compare vertical hand hypothesis vs sideways hypothesis
    vertical_strength = abs(v_score) + (0.6 if aspect_v >= 0.85 else -0.4)
    horizontal_strength = abs(h_score) + (0.6 if (1.0 / max(1e-3, aspect_v)) >= 1.15 else -0.5)

    if horizontal_strength > vertical_strength + 0.55 and cw > ch * 1.15:
        # h_score > 0 means left side has fingers, right side has wrist -> rotate 90 deg CW (k=3 CCW) so fingers go up
        rot_k90 = 3 if h_score > 0 else 1
        label = "rotated_90_ccw_in_img" if h_score > 0 else "rotated_90_cw_in_img"
        o_conf = min(1.0, (horizontal_strength - vertical_strength) / 2.0)
    elif v_score < -0.55:
        rot_k90 = 2
        label = "upside_down"
        o_conf = min(1.0, abs(v_score) / 2.0)
    else:
        rot_k90 = 0
        label = "upright"
        o_conf = min(1.0, max(0.0, v_score) / 2.0)

    mask_up = np.rot90(mask, k=rot_k90) if rot_k90 else mask
    roi_up = {
        "bbox": (0.0, 0.0, 1.0, 1.0),
    } if rot_k90 else roi
    if rot_k90:
        ys_u, xs_u = np.where(mask_up > 0)
        if xs_u.size:
            uh, uw = mask_up.shape[:2]
            roi_up["bbox"] = (float(xs_u.min() / uw), float(ys_u.min() / uh), float(xs_u.max() / uw), float(ys_u.max() / uh))
    thumb_side, thumb_conf = _analyze_upright_thumb_side(mask_up, roi_up["bbox"])

    return {
        "orientation_label": label,
        "rotation_k90": int(rot_k90),
        "thumb_side": thumb_side,
        "thumb_confidence": thumb_conf,
        "orientation_confidence": round(float(o_conf), 3),
        "needs_orientation_correction": rot_k90 != 0,
    }


def hand_bbox(gray: np.ndarray):
    """Return (x0, y0, x1, y1) normalised bbox of the hand in a uint8 gray image."""
    return detect_hand_roi(gray)["bbox"]


def template_landmarks_with_meta(gray: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Weak-supervision Otsu+template landmarks adapted to detected hand orientation and thumb side.

    Always labeled as pseudo-landmarks (`source='template_pseudo_landmark'`), NEVER expert GT.
    """
    roi = detect_hand_roi(gray)
    orient = estimate_hand_orientation(gray, roi=roi)
    x0, y0, x1, y1 = roi["bbox"]
    lm = TEMPLATE.copy()
    if orient["thumb_side"] == "left":
        lm[:, 0] = 1.0 - lm[:, 0]
    if orient["rotation_k90"] == 2:
        lm[:, 1] = 1.0 - lm[:, 1]
    elif orient["rotation_k90"] == 1:
        # Fingers pointing right -> swap axes appropriately
        lm = np.stack([1.0 - lm[:, 1], lm[:, 0]], axis=1)
    elif orient["rotation_k90"] == 3:
        # Fingers pointing left
        lm = np.stack([lm[:, 1], 1.0 - lm[:, 0]], axis=1)
    lm[:, 0] = x0 + lm[:, 0] * (x1 - x0)
    lm[:, 1] = y0 + lm[:, 1] * (y1 - y0)
    lm = np.clip(lm, 0.0, 1.0).astype(np.float32)
    meta = {
        "source": "template_pseudo_landmark",
        "is_ground_truth": False,
        "bbox_norm": roi["bbox"],
        "inverted_film": roi["inverted_film"],
        "fallback_bbox": roi["fallback_used"],
        **orient,
    }
    return lm, meta


def template_landmarks(gray: np.ndarray) -> np.ndarray:
    lm, _ = template_landmarks_with_meta(gray)
    return lm


class LandmarkTable:
    """Reads a CSV: id (or image_id), x0,y0,...,x12,y12 with coordinates normalised to the ORIGINAL image
    (0..1 of width/height). NaN = missing landmark."""

    def __init__(self, path: str):
        df = pd.read_csv(path, comment="#")
        id_col = "image_id" if "image_id" in df.columns else "id"
        if id_col not in df.columns:
            raise ValueError("landmark csv must contain 'image_id' or 'id' column")
        df["id"] = df[id_col].astype(str)
        cols = [f"{a}{i}" for i in range(NUM_NODES) for a in ("x", "y")]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"landmark csv missing columns, e.g. {missing[:4]}")
        self.table = {r["id"]: r[cols].to_numpy(np.float32).reshape(NUM_NODES, 2) for _, r in df.iterrows()}

    def get(self, image_id: str):
        return self.table.get(str(image_id))


def render_heatmaps(lm: np.ndarray, valid: np.ndarray, size: int, sigma: float = 1.5) -> np.ndarray:
    """lm (13,2) normalised coords in the padded square frame -> (13,size,size), peak = 1."""
    xs = (np.arange(size, dtype=np.float32) + 0.5) / size
    out = np.zeros((NUM_NODES, size, size), np.float32)
    s = sigma / size
    for k in range(NUM_NODES):
        if not valid[k]:
            continue
        gx = np.exp(-((xs - lm[k, 0]) ** 2) / (2 * s * s))
        gy = np.exp(-((xs - lm[k, 1]) ** 2) / (2 * s * s))
        out[k] = np.outer(gy, gx)
    return out


def assess_landmark_quality(
    coords_norm: np.ndarray,
    orig_coords_px: np.ndarray | None = None,
    orig_size: tuple[int, int] | None = None,
    spatial_std_norm: np.ndarray | None = None,
    entropy_norm: np.ndarray | None = None,
    peak_activation: np.ndarray | None = None,
    orientation_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run anatomical quality checks on 13 predicted coordinates WITHOUT altering or forcing coordinates."""
    coords = np.asarray(coords_norm, dtype=np.float32).reshape(NUM_NODES, 2)
    issues: list[dict[str, Any]] = []

    non_finite = np.where(~np.isfinite(coords).all(axis=1))[0].tolist()
    if non_finite:
        issues.append({
            "code": "invalid_non_finite",
            "severity": "fail",
            "message": f"Non-finite coordinates on landmarks {non_finite}.",
            "node_indices": non_finite,
        })

    oob_norm = np.where((coords[:, 0] < 0.0) | (coords[:, 0] > 1.0) | (coords[:, 1] < 0.0) | (coords[:, 1] > 1.0))[0].tolist()
    oob_orig: list[int] = []
    if orig_coords_px is not None and orig_size is not None:
        ow, oh = orig_size
        opx = np.asarray(orig_coords_px, dtype=np.float32).reshape(NUM_NODES, 2)
        oob_orig = np.where((opx[:, 0] < 0.0) | (opx[:, 0] >= ow) | (opx[:, 1] < 0.0) | (opx[:, 1] >= oh))[0].tolist()
    if oob_norm or oob_orig:
        bad = sorted(set(oob_norm + oob_orig))
        issues.append({
            "code": "out_of_image_bounds",
            "severity": "review",
            "message": f"{len(bad)} landmark(s) fell outside valid radiograph boundaries (in padding or edge margin).",
            "node_indices": bad,
        })

    collapsed_pairs: list[tuple[int, int]] = []
    if not non_finite:
        dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
        for i in range(NUM_NODES):
            for j in range(i + 1, NUM_NODES):
                if dmat[i, j] < 0.012:
                    collapsed_pairs.append((i, j))
    if collapsed_pairs:
        nodes_col = sorted({k for pair in collapsed_pairs for k in pair})
        issues.append({
            "code": "collapsed_or_duplicate_landmarks",
            "severity": "fail",
            "message": f"{len(collapsed_pairs)} landmark pair(s) collapsed within 1.2% distance: {collapsed_pairs[:5]}.",
            "node_indices": nodes_col,
        })

    # Orientation & spatial ordering checks
    orient_needs_corr = bool(orientation_meta and orientation_meta.get("needs_orientation_correction"))
    if orient_needs_corr:
        issues.append({
            "code": "atypical_orientation",
            "severity": "review",
            "message": f"Detected {orientation_meta.get('orientation_label')} hand orientation (confidence {orientation_meta.get('orientation_confidence')}); review recommended.",
            "node_indices": [],
        })

    ordering_violations: list[int] = []
    if not non_finite and not orient_needs_corr:
        # On an upright hand, distal forearm (0, 1) must sit lower (higher y) than MC3 (8) and mid phalanx (12),
        # and mid phalanx (12) must sit distal (smaller y) to MC3 (8).
        if coords[0, 1] <= coords[8, 1] or coords[1, 1] <= coords[8, 1] or coords[8, 1] <= coords[12, 1]:
            ordering_violations.extend([0, 1, 8, 12])
        # Lateral consistency: radius(0)-ulna(1) side sign should match mc1(6)-mc5(10) side sign when confident
        ru_dx = coords[0, 0] - coords[1, 0]
        mc_dx = coords[6, 0] - coords[10, 0]
        if abs(ru_dx) > 0.04 and abs(mc_dx) > 0.04 and (ru_dx * mc_dx) < 0:
            ordering_violations.extend([0, 1, 6, 10])
    if ordering_violations:
        bad_ord = sorted(set(ordering_violations))
        issues.append({
            "code": "unexpected_spatial_ordering",
            "severity": "review",
            "message": "Proximal-distal or radial-ulnar anatomical ordering appears inverted or inconsistent.",
            "node_indices": bad_ord,
        })

    low_hm_nodes: list[int] = []
    if entropy_norm is not None:
        ent = np.asarray(entropy_norm, dtype=np.float32)
        low_hm_nodes = sorted(set(low_hm_nodes + np.where(ent > 0.88)[0].tolist()))
    if peak_activation is not None:
        pk = np.asarray(peak_activation, dtype=np.float32)
        low_hm_nodes = sorted(set(low_hm_nodes + np.where(pk < 0.15)[0].tolist()))
    if low_hm_nodes:
        issues.append({
            "code": "diffuse_or_low_activation_heatmap",
            "severity": "review",
            "message": f"Low spatial concentration / weak heatmap activation on landmark(s) {low_hm_nodes}.",
            "node_indices": low_hm_nodes,
        })

    high_unc_nodes: list[int] = []
    if spatial_std_norm is not None:
        sd = np.asarray(spatial_std_norm, dtype=np.float32)
        high_unc_nodes = np.where(sd > 0.09)[0].tolist()
    if high_unc_nodes:
        issues.append({
            "code": "high_localization_uncertainty",
            "severity": "review",
            "message": f"Large spatial dispersion (σ_xy > 0.09) on landmark(s) {high_unc_nodes}.",
            "node_indices": high_unc_nodes,
        })

    has_fail = any(i["severity"] == "fail" for i in issues)
    needs_review = len(issues) > 0
    return {
        "status": "fail" if has_fail else ("review_required" if needs_review else "pass"),
        "needs_review": needs_review,
        "issues": issues,
        "checks": {
            "all_finite": not bool(non_finite),
            "within_bounds": not bool(oob_norm or oob_orig),
            "no_collapsed_nodes": not bool(collapsed_pairs),
            "orientation_upright": not orient_needs_corr,
            "anatomical_ordering_consistent": not bool(ordering_violations),
            "heatmap_sharpness_ok": not bool(low_hm_nodes),
            "uncertainty_within_bound": not bool(high_unc_nodes),
        },
        "orientation": orientation_meta or {},
    }


def evaluate_landmarks(
    pred_coords_norm: np.ndarray,
    gt_coords_norm: np.ndarray,
    gt_valid: np.ndarray,
    supervision_source: str = "csv",
    image_size: int | np.ndarray = 384,
    pck_thresholds: tuple[float, ...] = (0.02, 0.05, 0.10),
    fail_threshold_norm: float = 0.10,
    peak_activation: np.ndarray | None = None,
    entropy_norm: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute anatomical localization metrics strictly against independent expert annotations (CSV).

    Never evaluates anatomical accuracy against weak template pseudo-labels.
    """
    if supervision_source != "csv":
        return {
            "anatomical_accuracy_established": False,
            "supervision_source": supervision_source,
            "message": (
                "Anatomical localization accuracy cannot be established: no independent expert-annotated "
                "ground-truth landmark CSV was supplied (template pseudo-landmarks are weak priors only)."
            ),
        }

    pred = np.asarray(pred_coords_norm, dtype=np.float64)
    gt = np.asarray(gt_coords_norm, dtype=np.float64)
    valid = np.asarray(gt_valid, dtype=bool)
    if valid.sum() == 0:
        return {
            "anatomical_accuracy_established": False,
            "supervision_source": supervision_source,
            "message": "No valid ground-truth landmark coordinates found in annotation mask.",
        }

    diffs = pred - gt  # (N, 13, 2)
    dist_norm = np.linalg.norm(diffs, axis=-1)  # (N, 13)
    if np.ndim(image_size) == 0:
        scale = float(image_size)
        dist_px = dist_norm * scale
    else:
        sz = np.asarray(image_size, dtype=np.float64)
        if sz.ndim == 1:
            sz = np.stack([sz, sz], axis=-1)
        dist_px = np.linalg.norm(diffs * sz[:, None, :], axis=-1)

    v_norm = dist_norm[valid]
    v_px = dist_px[valid]
    oob_mask = (pred[..., 0] < 0) | (pred[..., 0] > 1) | (pred[..., 1] < 0) | (pred[..., 1] > 1)
    fail_mask = (dist_norm > fail_threshold_norm) | oob_mask

    per_landmark = []
    for k in range(NUM_NODES):
        mk = valid[:, k]
        spec = LANDMARK_SPECS[k]
        if mk.sum() == 0:
            per_landmark.append({
                "index": k,
                "name": spec["internal_name"],
                "display_name": spec["display_name"],
                "n_valid": 0,
                "mean_radial_error_norm": None,
                "mean_radial_error_px": None,
                "pck": {},
                "failure_rate_pct": None,
            })
            continue
        dk_n = dist_norm[mk, k]
        dk_p = dist_px[mk, k]
        fk = fail_mask[mk, k]
        per_landmark.append({
            "index": k,
            "name": spec["internal_name"],
            "display_name": spec["display_name"],
            "n_valid": int(mk.sum()),
            "mean_radial_error_norm": round(float(dk_n.mean()), 5),
            "mean_radial_error_px": round(float(dk_p.mean()), 2),
            "std_radial_error_px": round(float(dk_p.std()), 2),
            "pck": {f"pck_{t:.2f}": round(float((dk_n <= t).mean() * 100.0), 2) for t in pck_thresholds},
            "failure_rate_pct": round(float(fk.mean() * 100.0), 2),
        })

    out = {
        "anatomical_accuracy_established": True,
        "supervision_source": supervision_source,
        "n_images": int(pred.shape[0]),
        "n_valid_landmarks": int(valid.sum()),
        "mean_euclidean_error_norm": round(float(v_norm.mean()), 5),
        "mean_radial_error_px": round(float(v_px.mean()), 2),
        "std_radial_error_px": round(float(v_px.std()), 2),
        "median_radial_error_px": round(float(np.median(v_px)), 2),
        "pck": {f"pck_{t:.2f}": round(float((v_norm <= t).mean() * 100.0), 2) for t in pck_thresholds},
        "failure_threshold_norm": fail_threshold_norm,
        "failure_rate_pct": round(float(fail_mask[valid].mean() * 100.0), 2),
        "per_landmark": per_landmark,
    }
    if peak_activation is not None or entropy_norm is not None:
        hq: dict[str, Any] = {}
        if peak_activation is not None:
            hq["mean_raw_peak_activation"] = round(float(np.asarray(peak_activation)[valid].mean()), 4)
        if entropy_norm is not None:
            hq["mean_spatial_entropy_norm"] = round(float(np.asarray(entropy_norm)[valid].mean()), 4)
        out["heatmap_quality"] = hq
    return out
