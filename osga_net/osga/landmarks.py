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

RUS13_NODE_NAMES = [
    "radius_distal",
    "ulna_distal",
    "mc1",
    "mc3",
    "mc5",
    "prox_phalanx_1",
    "prox_phalanx_3",
    "prox_phalanx_5",
    "mid_phalanx_3",
    "mid_phalanx_5",
    "dist_phalanx_1",
    "dist_phalanx_3",
    "dist_phalanx_5",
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
        "display_index": 12,
        "internal_name": "phalanx_mid_prox",
        "display_name": "Middle Finger Proximal Phalanx",
        "region_group": "Phalanx",
        "color": LANDMARK_COLORS[12],
        "anatomical_definition": "Proximal phalanx of the third (middle) finger (distinct from the middle phalanx; normalized template height sits immediately distal to mc3_epiphysis).",
    },
]

for _s in LANDMARK_SPECS:
    _s.setdefault("display_index", _s["index"])

RUS13_SPECS: list[dict[str, Any]] = [
    {
        "index": 0,
        "display_index": 1,
        "internal_name": "radius_distal",
        "display_name": "Distal radius",
        "region_group": "Forearm",
        "color": LANDMARK_COLORS[0],
        "anatomical_definition": "Distal radial epiphysis / metaphyseal-epiphyseal junction on the thumb side of the wrist (Point 1).",
    },
    {
        "index": 1,
        "display_index": 2,
        "internal_name": "ulna_distal",
        "display_name": "Distal ulna",
        "region_group": "Forearm",
        "color": LANDMARK_COLORS[1],
        "anatomical_definition": "Distal ulnar epiphysis / styloid zone on the little-finger side of the wrist (Point 2).",
    },
    {
        "index": 2,
        "display_index": 3,
        "internal_name": "mc1",
        "display_name": "First metacarpal distal epiphysis",
        "region_group": "Metacarpal",
        "color": LANDMARK_COLORS[2],
        "anatomical_definition": "Anatomically defined distal epiphyseal / head reference location of the first (thumb) metacarpal immediately proximal to MCP1, distinct from proximal CMC1/wrist and thumb proximal phalanx (Point 3).",
    },
    {
        "index": 3,
        "display_index": 4,
        "internal_name": "mc3",
        "display_name": "Third metacarpal distal epiphysis",
        "region_group": "Metacarpal",
        "color": LANDMARK_COLORS[3],
        "anatomical_definition": "Distal head epiphyseal reference location of the third (middle finger) metacarpal immediately proximal to MCP3 (Point 4).",
    },
    {
        "index": 4,
        "display_index": 5,
        "internal_name": "mc5",
        "display_name": "Fifth metacarpal distal epiphysis",
        "region_group": "Metacarpal",
        "color": LANDMARK_COLORS[4],
        "anatomical_definition": "Distal head epiphyseal reference location of the fifth (little finger) metacarpal immediately proximal to MCP5, distinct from MC5 proximal base and proximal phalanx (Point 5).",
    },
    {
        "index": 5,
        "display_index": 6,
        "internal_name": "prox_phalanx_1",
        "display_name": "First proximal phalanx epiphysis",
        "region_group": "Proximal Phalanx",
        "color": LANDMARK_COLORS[5],
        "anatomical_definition": "Proximal epiphyseal reference location on the first ray (thumb) proximal phalanx distal to MCP1, distinct from first metacarpal and joint space (Point 6).",
    },
    {
        "index": 6,
        "display_index": 7,
        "internal_name": "prox_phalanx_3",
        "display_name": "Third proximal phalanx reference point",
        "region_group": "Proximal Phalanx",
        "color": LANDMARK_COLORS[6],
        "anatomical_definition": "Proximal epiphyseal reference location on the third ray (middle finger) proximal phalanx distal to MCP3 (Point 7).",
    },
    {
        "index": 7,
        "display_index": 8,
        "internal_name": "prox_phalanx_5",
        "display_name": "Fifth proximal phalanx reference point",
        "region_group": "Proximal Phalanx",
        "color": LANDMARK_COLORS[7],
        "anatomical_definition": "Proximal epiphyseal reference location on the fifth ray (little finger) proximal phalanx distal to MCP5 (Point 8).",
    },
    {
        "index": 8,
        "display_index": 9,
        "internal_name": "mid_phalanx_3",
        "display_name": "Third middle phalanx reference point",
        "region_group": "Middle Phalanx",
        "color": LANDMARK_COLORS[8],
        "anatomical_definition": "Proximal epiphyseal reference location on the third ray (middle finger) middle phalanx distal to PIP3 (Point 9).",
    },
    {
        "index": 9,
        "display_index": 10,
        "internal_name": "mid_phalanx_5",
        "display_name": "Fifth middle phalanx reference point",
        "region_group": "Middle Phalanx",
        "color": LANDMARK_COLORS[9],
        "anatomical_definition": "Proximal epiphyseal reference location on the fifth ray (little finger) middle phalanx distal to PIP5 (Point 10).",
    },
    {
        "index": 10,
        "display_index": 11,
        "internal_name": "dist_phalanx_1",
        "display_name": "First distal phalanx reference point",
        "region_group": "Distal Phalanx",
        "color": LANDMARK_COLORS[10],
        "anatomical_definition": "Distal phalanx epiphyseal reference location of the first ray (thumb) distal to IP1, placed on the distal phalanx rather than proximal phalanx or outside bone (Point 11).",
    },
    {
        "index": 11,
        "display_index": 12,
        "internal_name": "dist_phalanx_3",
        "display_name": "Third distal phalanx reference point",
        "region_group": "Distal Phalanx",
        "color": LANDMARK_COLORS[11],
        "anatomical_definition": "Distal phalanx reference location of the third ray (middle finger) distal to DIP3 (Point 12).",
    },
    {
        "index": 12,
        "display_index": 13,
        "internal_name": "dist_phalanx_5",
        "display_name": "Fifth distal phalanx reference point",
        "region_group": "Distal Phalanx",
        "color": LANDMARK_COLORS[12],
        "anatomical_definition": "Distal phalanx reference location of the fifth ray (little finger) distal to DIP5 (Point 13).",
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


# Fixed anatomical adjacency for TW-RUS 13 regions (20 undirected biological edges):
# Radius/Ulna -> 1st/3rd/5th Metacarpals -> Proximal (1/3/5) -> Middle (3/5) -> Distal (1/3/5),
# plus symmetric cross-ray edges across matching phalangeal/metacarpal levels.
RUS13_EDGES = [
    (0, 1),
    (0, 2), (0, 3), (1, 3), (1, 4),
    (2, 3), (3, 4),
    (2, 5), (5, 10),
    (3, 6), (6, 8), (8, 11),
    (4, 7), (7, 9), (9, 12),
    (5, 6), (6, 7),
    (8, 9),
    (10, 11), (11, 12),
]


def build_adjacency(scheme: str = "legacy13") -> np.ndarray:
    edges = get_landmark_scheme(scheme)["edges"]
    A = np.eye(NUM_NODES, dtype=np.float32)
    for i, j in edges:
        A[i, j] = A[j, i] = 1.0
    return A


# Approximate normalised (x, y) inside the hand bounding box. Fingers up, thumb on image right.
TEMPLATE = np.array([
    [0.65, 0.93], [0.35, 0.93],
    [0.60, 0.80], [0.50, 0.76], [0.40, 0.77], [0.33, 0.80],
    [0.82, 0.62], [0.68, 0.45], [0.52, 0.42], [0.38, 0.45], [0.24, 0.52],
    [0.90, 0.48], [0.52, 0.28],
], dtype=np.float32)

# TW-RUS 13 fallback normalised (x, y) inside upright hand bbox (fingers up, thumb on image right).
# Matches distal epiphyses for MC1 (pt 3) and MC5 (pt 5), 1st prox phalanx (pt 6), 1st dist phalanx (pt 11).
RUS13_TEMPLATE = np.array([
    [0.57, 0.84], [0.41, 0.84],
    [0.77, 0.56], [0.51, 0.48], [0.29, 0.49],
    [0.83, 0.49], [0.51, 0.38], [0.23, 0.42],
    [0.51, 0.25], [0.18, 0.33],
    [0.91, 0.41], [0.51, 0.13], [0.15, 0.26],
], dtype=np.float32)

LANDMARK_SCHEMES: dict[str, dict[str, Any]] = {
    "legacy13": {
        "scheme": "legacy13",
        "node_names": NODE_NAMES,
        "specs": LANDMARK_SPECS,
        "edges": EDGES,
        "template": TEMPLATE,
        "display_index_base": 0,
    },
    "rus13": {
        "scheme": "rus13",
        "node_names": RUS13_NODE_NAMES,
        "specs": RUS13_SPECS,
        "edges": RUS13_EDGES,
        "template": RUS13_TEMPLATE,
        "display_index_base": 1,
    },
}


def get_landmark_scheme(scheme: str = "legacy13") -> dict[str, Any]:
    if scheme not in LANDMARK_SCHEMES:
        raise ValueError(f"Unsupported landmark_scheme '{scheme}'; expected 'legacy13' or 'rus13'")
    return LANDMARK_SCHEMES[scheme]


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


def detect_hand_roi(gray: np.ndarray, crop_pad_box: tuple[int, int, int, int] | None = None) -> dict[str, Any]:
    """Segment hand+wrist foreground using padding-aware rim masking, non-CLAHE stretch, and palm distance scoring."""
    h, w = gray.shape[:2]
    inverted = is_inverted_film(gray)
    work = (255 - gray) if inverted else gray.copy()

    if crop_pad_box is not None:
        rx0, ry0, rx1, ry1 = crop_pad_box
    else:
        col_std = work.std(axis=0)
        row_std = work.std(axis=1)
        active_cols = np.where(col_std > 1.5)[0]
        active_rows = np.where(row_std > 1.5)[0]
        if active_cols.size > 32 and active_rows.size > 32:
            rx0, rx1 = int(active_cols[0]), int(active_cols[-1]) + 1
            ry0, ry1 = int(active_rows[0]), int(active_rows[-1]) + 1
        else:
            rx0, ry0, rx1, ry1 = 0, 0, w, h

    rw, rh = max(16, rx1 - rx0), max(16, ry1 - ry0)
    my = max(2, int(0.048 * rh))
    mx = max(2, int(0.048 * rw))
    iy0, iy1 = min(h, ry0 + my), max(0, ry1 - my)
    ix0, ix1 = min(w, rx0 + mx), max(0, rx1 - mx)
    inner = work[iy0:max(iy0 + 4, iy1), ix0:max(ix0 + 4, ix1)]
    bg_fill = int(np.percentile(inner, 10)) if inner.size else int(np.percentile(work, 10))

    work_safe = np.full_like(work, bg_fill)
    if iy1 > iy0 + 16 and ix1 > ix0 + 16:
        work_safe[iy0:iy1, ix0:ix1] = work[iy0:iy1, ix0:ix1]
        active_vals = work_safe[iy0:iy1, ix0:ix1]
    else:
        work_safe = work.copy()
        active_vals = work_safe

    hi = float(np.percentile(active_vals, 99.0))
    lo = float(np.percentile(active_vals, 5.0))
    if hi > lo + 5.0:
        work_norm = np.clip((work_safe.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    else:
        work_norm = work_safe

    blur = cv2.GaussianBlur(work_norm, (7, 7), 0)
    t_otsu, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg_frac = float((thresh[iy0:iy1, ix0:ix1] > 0).mean()) if (iy1 > iy0 + 16 and ix1 > ix0 + 16) else float((thresh > 0).mean())
    if fg_frac > 0.65:
        vals_act = blur[iy0:iy1, ix0:ix1] if (iy1 > iy0 + 16 and ix1 > ix0 + 16) else blur
        med_bg = float(np.percentile(vals_act, 45))
        thresh = np.where(blur > max(float(t_otsu) + 15.0, med_bg + 18.0), np.uint8(255), np.uint8(0))
    elif fg_frac < 0.08:
        vals_act = blur[iy0:iy1, ix0:ix1] if (iy1 > iy0 + 16 and ix1 > ix0 + 16) else blur
        bg_med = float(np.percentile(vals_act, 25))
        thresh = np.where(blur > bg_med + 10.0, np.uint8(255), np.uint8(0))

    k_sz = max(5, min(13, (int(0.008 * min(h, w)) // 2) * 2 + 1))
    k5 = np.ones((k_sz, k_sz), np.uint8)
    m = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, k5)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = _clear_collimator_border_artifacts(m)

    num, labels, stats, _ = cv2.connectedComponentsWithStats(m)
    if num <= 1:
        return {
            "bbox": (0.05, 0.05, 0.95, 0.95),
            "mask": m,
            "work_norm": work_norm,
            "inverted_film": inverted,
            "area_frac": 0.0,
            "fallback_used": True,
        }

    dt_all = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    best_k, best_score = 0, -1.0
    min_r_req = max(6.0, 0.025 * min(h, w))
    for c in range(1, num):
        x, y, bw, bh, area = stats[c]
        if area < 0.03 * h * w:
            continue
        max_r = float(dt_all[labels == c].max())
        solidity_box = float(area) / max(1.0, float(bw * bh))
        if max_r < min_r_req or (bw > 0.85 * rw and bh > 0.88 * rh and solidity_box < 0.25):
            continue
        sc_c = float(area) * min(max_r, 40.0)
        if sc_c > best_score:
            best_score = sc_c
            best_k = c

    if best_k == 0:
        return {
            "bbox": (0.05, 0.05, 0.95, 0.95),
            "mask": m,
            "work_norm": work_norm,
            "inverted_film": inverted,
            "area_frac": 0.0,
            "fallback_used": True,
        }

    hand_mask = np.where(labels == best_k, np.uint8(255), np.uint8(0))
    contours, _ = cv2.findContours(hand_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest_c = max(contours, key=cv2.contourArea)
        cv2.drawContours(hand_mask, [largest_c], -1, 255, -1)
        x, y, bw, bh = cv2.boundingRect(largest_c)
        area = int(stats[best_k, cv2.CC_STAT_AREA])
    else:
        x, y, bw, bh, area = stats[best_k]
    area_frac = float(area) / float(max(1, h * w))
    return {
        "bbox": (float(x / w), float(y / h), float((x + bw) / w), float((y + bh) / h)),
        "mask": hand_mask,
        "work_norm": work_norm,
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
        top_band = (m2d[:q, :] > 0).astype(np.int8)
        bot_band = (m2d[-q:, :] > 0).astype(np.int8)
        if top_band.shape[1] > 1:
            top_segs = float((((top_band[:, 1:] == 1) & (top_band[:, :-1] == 0)).sum(axis=1) + top_band[:, 0]).mean())
            bot_segs = float((((bot_band[:, 1:] == 1) & (bot_band[:, :-1] == 0)).sum(axis=1) + bot_band[:, 0]).mean())
        else:
            top_segs = float(top_band[:, 0].mean())
            bot_segs = float(bot_band[:, 0].mean())
        top_fill = float(top_band.mean())
        bot_fill = float(bot_band.mean())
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


def _snap_ray_joint_vec(
    p0: np.ndarray,
    p1: np.ndarray,
    s_center: float,
    s_half_win: float,
    dist: np.ndarray,
    wn: np.ndarray,
    search_r_px: float = 12.0,
    dist_weight: float = 1.5,
) -> np.ndarray:
    """Vectorized 1D bone-ray joint/epiphysis snap along ray p0 -> p1 within the hand mask ridge."""
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    v = p1 - p0
    L = float(np.linalg.norm(v))
    if L < 1e-4:
        return p0
    u = v / L
    perp = np.array([-u[1], u[0]])
    h, w = dist.shape

    ss = np.linspace(max(0.05, s_center - s_half_win), min(0.95, s_center + s_half_win), 15)
    n_t = max(3, int(2 * search_r_px) + 1)
    ts = np.linspace(-search_r_px, search_r_px, n_t)

    # bases: (15, 2), grid: (15, n_t, 2)
    bases = p0[None, :] + ss[:, None] * v[None, :]
    pts = bases[:, None, :] + ts[None, :, None] * perp[None, None, :]
    ix = np.rint(pts[..., 0]).astype(np.int32)
    iy = np.rint(pts[..., 1]).astype(np.int32)
    in_bounds = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    ixc = np.clip(ix, 0, w - 1)
    iyc = np.clip(iy, 0, h - 1)
    dvals = dist[iyc, ixc].astype(np.float64)
    wvals = wn[iyc, ixc].astype(np.float64)
    in_mask = in_bounds & (dvals > 0.0)

    # Pick ridge point along perpendicular scan at each fraction s
    ridge_score = dvals * dist_weight + 0.06 * wvals - 0.14 * np.abs(ts)[None, :]
    ridge_score = np.where(in_mask, ridge_score, -1e9)
    best_t_idx = np.argmax(ridge_score, axis=1)
    row_has = in_mask.any(axis=1)

    row_arange = np.arange(len(ss))
    cand_pts = pts[row_arange, best_t_idx]  # (15, 2)
    cand_ix = np.clip(np.rint(cand_pts[:, 0]).astype(np.int32), 0, w - 1)
    cand_iy = np.clip(np.rint(cand_pts[:, 1]).astype(np.int32), 0, h - 1)
    cand_w = wn[cand_iy, cand_ix].astype(np.float64)
    bias = -4.0 * ((ss - s_center) / max(1e-3, s_half_win)) ** 2
    if np.any(row_has):
        best_s_idx = int(np.argmax(np.where(row_has, cand_w + bias, -1e9)))
        return cand_pts[best_s_idx]

    # Fallback local 2D mask snap around s_center if curved digit exceeds search_r_px
    base_c = p0 + s_center * v
    ix0, iy0 = int(round(np.clip(base_c[0], 0, w - 1))), int(round(np.clip(base_c[1], 0, h - 1)))
    r2 = int(max(24, search_r_px * 1.8))
    y0, y1 = max(0, iy0 - r2), min(h, iy0 + r2 + 1)
    x0, x1 = max(0, ix0 - r2), min(w, ix0 + r2 + 1)
    sub_d = dist[y0:y1, x0:x1]
    if np.any(sub_d > 0):
        yy, xx = np.where(sub_d > 0)
        d2 = (xx + x0 - base_c[0]) ** 2 + (yy + y0 - base_c[1]) ** 2
        best_j = int(np.argmax(sub_d[yy, xx] * 2.5 - 0.6 * np.sqrt(d2)))
        return np.array([float(xx[best_j] + x0), float(yy[best_j] + y0)], dtype=np.float64)
    return base_c


def _clamp_anchor_in_row(hand: np.ndarray, row_y: int, target_x: float, x_frac_fallback: float) -> np.ndarray:
    h, w = hand.shape
    ry = int(np.clip(round(row_y), 0, h - 1))
    xs = np.where(hand[ry] > 0)[0]
    if xs.size == 0:
        for dy in range(1, 30):
            for cand in (ry - dy, ry + dy):
                if 0 <= cand < h:
                    xs = np.where(hand[cand] > 0)[0]
                    if xs.size:
                        ry = cand
                        break
            if xs.size:
                break
    if xs.size == 0:
        return np.array([float(np.clip(target_x, 0, w - 1)), float(ry)], dtype=np.float64)
    xL, xR = float(xs[0]), float(xs[-1])
    span = max(1.0, xR - xL)
    lo = xL + 0.14 * span
    hi = xR - 0.14 * span
    cx = float(np.clip(target_x, lo, hi))
    if target_x < lo or target_x > hi:
        cx = xL + x_frac_fallback * span
    return np.array([cx, float(ry)], dtype=np.float64)


def localize_rus13_geometric(
    gray: np.ndarray,
    roi: dict[str, Any] | None = None,
    orient: dict[str, Any] | None = None,
    crop_pad_box: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Image-driven anatomical bone-ray localizer for all 13 TW-RUS regions in an upright hand frame."""
    roi = roi if roi is not None else detect_hand_roi(gray, crop_pad_box=crop_pad_box)
    if roi.get("fallback_used") or not np.any(roi["mask"]):
        return None, {"ok": False, "reason": "segmentation_fallback"}

    hand = roi["mask"]
    h, w = hand.shape[:2]
    wn = roi.get("work_norm")
    if wn is None:
        wn = gray
    orient = orient if orient is not None else estimate_hand_orientation(gray, roi=roi)

    dist = cv2.distanceTransform(hand, cv2.DIST_L2, 5)
    bx0, by0, bx1, by1 = [int(round(v * d)) for v, d in zip(roi["bbox"], (w, h, w, h))]
    bh = max(16, by1 - by0)
    palm_mask = np.zeros_like(dist)
    py_lo = by0 + int(0.42 * bh)
    py_hi = by0 + int(0.76 * bh)
    palm_mask[py_lo:py_hi, bx0:bx1] = dist[py_lo:py_hi, bx0:bx1]
    palm_cy, palm_cx = np.unravel_index(int(np.argmax(palm_mask)), dist.shape)
    R_palm = float(dist[palm_cy, palm_cx])
    if R_palm < 6.0:
        return None, {"ok": False, "reason": "small_palm_radius"}

    # Locate FIRST wrist constriction row below palm (top of wrist/radiocarpal plateau)
    w_y_lo = min(h - 6, int(round(palm_cy + 0.55 * R_palm)))
    w_y_hi = min(h - 3, int(round(palm_cy + 1.45 * R_palm)), by1 - 2)
    wrist_widths = []
    for yy in range(w_y_lo, max(w_y_lo + 1, w_y_hi)):
        xs_row = np.where(hand[yy] > 0)[0]
        if xs_row.size > 6:
            wrist_widths.append((int(xs_row[-1] - xs_row[0]), yy, int(xs_row[0]), int(xs_row[-1])))
    if wrist_widths:
        min_w = min(t[0] for t in wrist_widths)
        near_min = [t for t in wrist_widths if t[0] <= min_w * 1.06]
        _, y_wrist, wx0, wx1 = near_min[0]
        w_cx = 0.5 * (wx0 + wx1)
    else:
        y_wrist = min(h - 10, int(round(palm_cy + 0.95 * R_palm)))
        w_cx = float(palm_cx)

    anchor = np.array([palm_cx, palm_cy + 0.12 * R_palm], dtype=np.float64)
    contours, _ = cv2.findContours(hand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None, {"ok": False, "reason": "no_contour"}
    cnt = max(contours, key=cv2.contourArea)
    pts = cnt[:, 0, :].astype(np.float64)
    upper = pts[pts[:, 1] < (y_wrist + 0.10 * R_palm)]
    if len(upper) < 20:
        return None, {"ok": False, "reason": "sparse_upper_contour"}

    dx = upper[:, 0] - anchor[0]
    dy = anchor[1] - upper[:, 1]
    theta = np.degrees(np.arctan2(dx, dy))
    rad = np.hypot(dx, dy)

    bins = np.arange(-115, 117, 2)
    centers = 0.5 * (bins[:-1] + bins[1:])
    r_prof = np.zeros(len(centers), dtype=np.float64)
    pt_prof = np.zeros((len(centers), 2), dtype=np.float64)
    for b in range(len(centers)):
        sel = (theta >= bins[b]) & (theta < bins[b + 1])
        if np.any(sel):
            j = int(np.argmax(rad[sel]))
            r_prof[b] = rad[sel][j]
            pt_prof[b] = upper[sel][j]
    valid_b = r_prof > 0
    if valid_b.sum() < 15:
        return None, {"ok": False, "reason": "sparse_contour"}

    r_sm = np.convolve(np.pad(r_prof, 2, mode="edge"), np.ones(5) / 5.0, mode="valid")
    peaks: list[int] = []
    for b in range(2, len(centers) - 2):
        if r_prof[b] > 1.32 * R_palm and r_sm[b] >= r_sm[b - 1] and r_sm[b] >= r_sm[b + 1] and r_sm[b] > r_sm[b - 2] and r_sm[b] > r_sm[b + 2]:
            if peaks and (centers[b] - centers[peaks[-1]]) < 10.0:
                if r_prof[b] > r_prof[peaks[-1]]:
                    peaks[-1] = b
            else:
                peaks.append(b)

    thumb_right = True
    if orient.get("thumb_side") in ("left", "right") and orient.get("thumb_confidence", 0.0) >= 0.45:
        thumb_right = (orient["thumb_side"] == "right")
    elif len(peaks) >= 4:
        left_p, right_p = pt_prof[peaks[0]], pt_prof[peaks[-1]]
        l_score = (left_p[1] - anchor[1]) * 0.4 + abs(centers[peaks[0]])
        r_score = (right_p[1] - anchor[1]) * 0.4 + abs(centers[peaks[-1]])
        thumb_right = r_score >= l_score

    c_signed = centers if thumb_right else -centers
    peaks_u2t = sorted(peaks, key=lambda b: c_signed[b])
    top_b = min(peaks_u2t, key=lambda b: pt_prof[b, 1]) if peaks_u2t else int(np.argmin(np.where(valid_b, pt_prof[:, 1], 1e9)))
    tilt_deg = float(c_signed[top_b])

    if len(peaks_u2t) == 5:
        b5, _, b3, _, b1 = peaks_u2t
    else:
        mid_cands = [b for b in peaks_u2t if abs(c_signed[b] - tilt_deg) < 22.0]
        b3 = min(mid_cands, key=lambda b: pt_prof[b, 1]) if mid_cands else top_b
        th_cands = [b for b in peaks_u2t if c_signed[b] >= c_signed[b3] + 22.0]
        if th_cands:
            b1 = max(th_cands, key=lambda b: c_signed[b])
        else:
            mask_th = (c_signed >= c_signed[b3] + 25.0) & valid_b
            b1 = int(np.argmax(np.where(mask_th, r_prof, -1.0))) if np.any(mask_th) else b3
        ul_cands = [b for b in peaks_u2t if c_signed[b] <= c_signed[b3] - 18.0]
        if ul_cands:
            b5 = min(ul_cands, key=lambda b: c_signed[b])
        else:
            mask_ul = (c_signed <= c_signed[b3] - 20.0) & valid_b
            b5 = int(np.argmax(np.where(mask_ul, r_prof, -1.0))) if np.any(mask_ul) else b3

    T1, T3, T5 = pt_prof[b1], pt_prof[b3], pt_prof[b5]

    ax3 = T3 - np.array([w_cx, y_wrist])
    ax3_u = ax3 / max(1e-6, float(np.linalg.norm(ax3)))
    radial_u = np.array([-ax3_u[1], ax3_u[0]])
    if not thumb_right:
        radial_u = -radial_u

    # Distal Radius (1) & Distal Ulna (2) strictly below carpal cleft at distal metaphysis
    raw_forearm_y = min(float(by1) - max(6.0, 0.14 * R_palm), float(y_wrist) + 0.35 * R_palm)
    row_f = int(np.clip(round(raw_forearm_y), 0, h - 1))
    xs_f = np.where(hand[row_f] > 0)[0]
    if xs_f.size >= 8:
        fx0, fx1 = float(xs_f[0]), float(xs_f[-1])
        f_span = max(8.0, fx1 - fx0)
        if thumb_right:
            r_fracs, u_fracs = (0.58, 0.80), (0.20, 0.40)
        else:
            r_fracs, u_fracs = (0.20, 0.42), (0.60, 0.80)
        r0 = int(fx0 + r_fracs[0] * f_span)
        r1 = max(r0 + 1, int(fx0 + r_fracs[1] * f_span))
        u0 = int(fx0 + u_fracs[0] * f_span)
        u1 = max(u0 + 1, int(fx0 + u_fracs[1] * f_span))
        r_slice = wn[max(0, row_f - 4):min(h, row_f + 5), r0:r1]
        u_slice = wn[max(0, row_f - 4):min(h, row_f + 5), u0:u1]
        rx_off = int(np.argmax(r_slice.mean(axis=0))) if r_slice.size else (r1 - r0) // 2
        ux_off = int(np.argmax(u_slice.mean(axis=0))) if u_slice.size else (u1 - u0) // 2
        p_radius = np.array([float(r0 + rx_off), float(row_f)], dtype=np.float64)
        p_ulna = np.array([float(u0 + ux_off), float(row_f)], dtype=np.float64)
    else:
        p_radius = np.array([w_cx, raw_forearm_y]) + 0.30 * R_palm * radial_u
        p_ulna = np.array([w_cx, raw_forearm_y]) - 0.30 * R_palm * radial_u

    # Palm-carpal anchors clamped inside segmented hand silhouette
    palm_c = np.array([palm_cx, palm_cy], dtype=np.float64)
    raw_cmc3 = palm_c - ax3_u * (0.28 * R_palm)
    raw_cmc5 = raw_cmc3 - radial_u * (0.58 * R_palm)
    raw_cmc1 = raw_cmc3 + radial_u * (0.48 * R_palm)
    cmc3 = _clamp_anchor_in_row(hand, int(round(raw_cmc3[1])), raw_cmc3[0], 0.50)
    cmc5 = _clamp_anchor_in_row(hand, int(round(raw_cmc5[1])), raw_cmc5[0], 0.16 if thumb_right else 0.84)
    cmc1 = _clamp_anchor_in_row(hand, int(round(raw_cmc1[1])), raw_cmc1[0], 0.84 if thumb_right else 0.16)

    scale = min(h, w) / 384.0
    # Ray 3 (Middle): 4=MC3 distal epiphysis, 7=Prox, 9=Mid, 12=Dist
    pt4 = _snap_ray_joint_vec(cmc3, T3, 0.36, 0.04, dist, wn, search_r_px=8 * scale, dist_weight=0.5)
    pt7 = _snap_ray_joint_vec(cmc3, T3, 0.48, 0.04, dist, wn, search_r_px=10 * scale, dist_weight=1.2)
    pt9 = _snap_ray_joint_vec(cmc3, T3, 0.66, 0.04, dist, wn, search_r_px=9 * scale, dist_weight=1.4)
    pt12 = _snap_ray_joint_vec(cmc3, T3, 0.82, 0.04, dist, wn, search_r_px=8 * scale, dist_weight=1.4)

    # Ray 5 (Little): trace phalanges first, then locate 5th MC distal head proximal to Pt 8 with dist_weight=0 (no MC4 drift!)
    pt8 = _snap_ray_joint_vec(cmc5, T5, 0.51, 0.04, dist, wn, search_r_px=16 * scale, dist_weight=1.8)
    pt10 = _snap_ray_joint_vec(cmc5, T5, 0.67, 0.04, dist, wn, search_r_px=14 * scale, dist_weight=1.8)
    pt13 = _snap_ray_joint_vec(cmc5, T5, 0.82, 0.04, dist, wn, search_r_px=12 * scale, dist_weight=1.8)
    pt5 = _snap_ray_joint_vec(cmc5, pt8, 0.81, 0.05, dist, wn, search_r_px=5 * scale, dist_weight=0.0)

    # Ray 1 (Thumb): 3=MC1 distal epiphysis (prox to MCP1), 6=1st proximal phalanx epiphysis, 11=1st distal phalanx
    pt3 = _snap_ray_joint_vec(cmc1, T1, 0.45, 0.04, dist, wn, search_r_px=12 * scale, dist_weight=0.4)
    pt6 = _snap_ray_joint_vec(cmc1, T1, 0.61, 0.04, dist, wn, search_r_px=15 * scale, dist_weight=1.5)
    pt11 = _snap_ray_joint_vec(cmc1, T1, 0.83, 0.04, dist, wn, search_r_px=13 * scale, dist_weight=1.6)

    pts_px = np.array([
        p_radius, p_ulna,
        pt3, pt4, pt5,
        pt6, pt7, pt8,
        pt9, pt10,
        pt11, pt12, pt13,
    ], dtype=np.float64)
    ix = np.clip(np.rint(pts_px[:, 0]).astype(np.int32), 0, w - 1)
    iy = np.clip(np.rint(pts_px[:, 1]).astype(np.int32), 0, h - 1)
    in_mask_valid = (hand[iy, ix] > 0)
    pts_norm = np.clip(pts_px / np.array([w, h], dtype=np.float64), 0.0, 1.0).astype(np.float32)
    return pts_norm, {
        "ok": True,
        "valid_mask": in_mask_valid.astype(bool),
        "n_peaks": len(peaks),
        "thumb_right": thumb_right,
    }


def _rot_norm_to_orig(lm: np.ndarray, k90: int) -> np.ndarray:
    """Invert np.rot90(img, k=k90) on normalized [0, 1]^2 (x, y) coordinates."""
    k = int(k90) % 4
    if k == 0:
        return lm
    out = lm.copy()
    x_r, y_r = lm[:, 0], lm[:, 1]
    if k == 1:
        out[:, 0], out[:, 1] = 1.0 - y_r, x_r
    elif k == 2:
        out[:, 0], out[:, 1] = 1.0 - x_r, 1.0 - y_r
    elif k == 3:
        out[:, 0], out[:, 1] = y_r, 1.0 - x_r
    return out


def template_landmarks_with_meta(
    gray: np.ndarray,
    scheme: str = "legacy13",
    crop_pad_box: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Weak-supervision anatomical landmarks adapted to detected hand silhouette, orientation, and thumb side.

    For `rus13`, traces the actual hand mask, wrist constriction, and 1st/3rd/5th bone rays so every landmark
    remains inside the corresponding bone region rather than using a blind bounding-box rectangle.
    Always labeled as pseudo-landmarks (`source='template_pseudo_landmark'`), NEVER expert GT.
    """
    scheme_info = get_landmark_scheme(scheme)
    roi = detect_hand_roi(gray, crop_pad_box=crop_pad_box)
    orient = estimate_hand_orientation(gray, roi=roi)

    if scheme_info["scheme"] == "rus13" and not roi.get("fallback_used"):
        rot_k90 = int(orient.get("rotation_k90", 0)) % 4
        if rot_k90 != 0 and orient.get("needs_orientation_correction"):
            h, w = gray.shape[:2]
            gray_up = np.ascontiguousarray(np.rot90(gray, k=rot_k90))
            roi_up = detect_hand_roi(gray_up)
            ori_up = estimate_hand_orientation(gray_up, roi=roi_up)
            lm_up, gmeta = localize_rus13_geometric(gray_up, roi=roi_up, orient=ori_up)
            lm_geo = _rot_norm_to_orig(lm_up, rot_k90) if lm_up is not None else None
        else:
            lm_geo, gmeta = localize_rus13_geometric(gray, roi=roi, orient=orient, crop_pad_box=crop_pad_box)

        if lm_geo is not None:
            lm_geo = np.clip(lm_geo, 0.0, 1.0).astype(np.float32)
            valid_mask = gmeta.get("valid_mask", np.ones(NUM_NODES, dtype=bool))
            meta = {
                "source": "template_pseudo_landmark",
                "method": "anatomical_bone_ray_tracer",
                "landmark_scheme": "rus13",
                "is_ground_truth": False,
                "valid_mask": [bool(v) for v in valid_mask],
                "bbox_norm": roi["bbox"],
                "inverted_film": roi["inverted_film"],
                "fallback_bbox": False,
                "n_finger_peaks": gmeta.get("n_peaks"),
                **orient,
            }
            return lm_geo, meta

    x0, y0, x1, y1 = roi["bbox"]
    lm = scheme_info["template"].copy()
    if orient["thumb_side"] == "left":
        lm[:, 0] = 1.0 - lm[:, 0]
    if orient["rotation_k90"] == 2:
        lm[:, 1] = 1.0 - lm[:, 1]
    elif orient["rotation_k90"] == 1:
        lm = np.stack([1.0 - lm[:, 1], lm[:, 0]], axis=1)
    elif orient["rotation_k90"] == 3:
        lm = np.stack([lm[:, 1], 1.0 - lm[:, 0]], axis=1)
    lm[:, 0] = x0 + lm[:, 0] * (x1 - x0)
    lm[:, 1] = y0 + lm[:, 1] * (y1 - y0)
    lm = np.clip(lm, 0.0, 1.0).astype(np.float32)
    valid_fallback = [False] * NUM_NODES if roi["fallback_used"] else [True] * NUM_NODES
    meta = {
        "source": "template_pseudo_landmark",
        "method": "bbox_template_fallback" if roi["fallback_used"] else "bbox_template",
        "landmark_scheme": scheme_info["scheme"],
        "is_ground_truth": False,
        "valid_mask": valid_fallback,
        "bbox_norm": roi["bbox"],
        "inverted_film": roi["inverted_film"],
        "fallback_bbox": roi["fallback_used"],
        **orient,
    }
    return lm, meta


def template_landmarks(gray: np.ndarray, scheme: str = "legacy13", crop_pad_box: tuple[int, int, int, int] | None = None) -> np.ndarray:
    lm, _ = template_landmarks_with_meta(gray, scheme=scheme, crop_pad_box=crop_pad_box)
    return lm


class LandmarkTable:
    """Reads a CSV: id (or image_id), x0,y0,...,x12,y12 with coordinates normalised to the ORIGINAL image
    (0..1 of width/height). Optional visibility columns v0..v12 (v<=0 -> NaN/missing). NaN = missing landmark."""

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
        vcols = [f"v{i}" for i in range(NUM_NODES)]
        has_vis = all(c in df.columns for c in vcols)
        self.table: dict[str, np.ndarray] = {}
        for _, r in df.iterrows():
            pts = r[cols].to_numpy(np.float32).reshape(NUM_NODES, 2).copy()
            if has_vis:
                vis = r[vcols].to_numpy(np.float32)
                bad_v = ~np.isfinite(vis) | (vis <= 0.0)
                pts[bad_v] = np.nan
            bad_c = ~np.isfinite(pts).all(axis=1) | (pts[:, 0] < 0.0) | (pts[:, 0] > 1.0) | (pts[:, 1] < 0.0) | (pts[:, 1] > 1.0)
            pts[bad_c] = np.nan
            self.table[r["id"]] = pts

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
    scheme: str = "legacy13",
) -> dict[str, Any]:
    """Run anatomical quality checks on 13 predicted coordinates WITHOUT altering or forcing coordinates."""
    get_landmark_scheme(scheme)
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
        if scheme == "rus13":
            # Upright TW-RUS 13: forearm (0,1) lower than 3rd MC (3) > 3rd prox (6) > 3rd mid (8) > 3rd dist (11)
            if (
                coords[0, 1] <= coords[3, 1]
                or coords[1, 1] <= coords[3, 1]
                or coords[3, 1] <= coords[6, 1]
                or coords[6, 1] <= coords[8, 1]
                or coords[8, 1] <= coords[11, 1]
            ):
                ordering_violations.extend([0, 1, 3, 6, 8, 11])
            ru_dx = coords[0, 0] - coords[1, 0]
            mc_dx = coords[2, 0] - coords[4, 0]
            if abs(ru_dx) > 0.04 and abs(mc_dx) > 0.04 and (ru_dx * mc_dx) < 0:
                ordering_violations.extend([0, 1, 2, 4])
        else:
            # On an upright legacy13 hand, distal forearm (0, 1) must sit lower (higher y) than MC3 (8) and mid phalanx (12),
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
    scheme: str = "legacy13",
) -> dict[str, Any]:
    """Compute anatomical localization metrics strictly against independent expert annotations (CSV).

    Never evaluates anatomical accuracy against weak template pseudo-labels.
    """
    specs = get_landmark_scheme(scheme)["specs"]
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
        spec = specs[k]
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
