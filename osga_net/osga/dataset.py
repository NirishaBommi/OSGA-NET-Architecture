"""RSNA Bone Age dataset + shared preprocessing (used identically at train and inference)."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Any
import numpy as np
import cv2
import pandas as pd
import torch
from torch.utils.data import Dataset

from .landmarks import (
    NUM_NODES, LandmarkTable, template_landmarks, template_landmarks_with_meta, render_heatmaps,
    detect_hand_roi, estimate_hand_orientation, is_inverted_film, get_landmark_scheme,
)

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


@dataclass
class TransformMeta:
    """Exact invertible mapping between original radiograph pixel space and model square [0,1]^2 space."""
    orig_w: int
    orig_h: int
    img_size: int
    inverted_film: bool
    crop_box_px: tuple[int, int, int, int]   # x0, y0, x1, y1 in original image pixels
    rot_w: int                               # width after crop + discrete rot90 + optional upright affine
    rot_h: int                               # height after crop + discrete rot90 + optional upright affine
    rotation_k90: int                        # counter-clockwise 90-deg turns applied
    flipped_lr: bool
    pad_x: int
    pad_y: int
    side: int
    roi_norm_orig: tuple[float, float, float, float]
    thumb_side: str
    orientation_label: str
    orientation_confidence: float
    upright_rot_deg: float = 0.0             # continuous upright CCW angle applied inside cropped frame
    contrast_mode: str = "clahe"
    roi_source: str = "full"                 # "full" | "otsu" | "escobar_json"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def _affine_matrix_crop_to_rot(self) -> tuple[np.ndarray, float, float]:
        """Return 2x3 forward matrix (crop_after_rot90 -> upright canvas) matching cv2.warpAffine."""
        x0, y0, x1, y1 = self.crop_box_px
        cw = float(x1 - x0)
        ch = float(y1 - y0)
        k = self.rotation_k90 % 4
        rw0, rh0 = (ch, cw) if (k % 2 == 1) else (cw, ch)
        M = cv2.getRotationMatrix2D((rw0 / 2.0, rh0 / 2.0), float(self.upright_rot_deg), 1.0)
        M[0, 2] += (self.rot_w - rw0) / 2.0
        M[1, 2] += (self.rot_h - rh0) / 2.0
        return M, rw0, rh0

    def to_original_px(self, coords_norm: np.ndarray) -> np.ndarray:
        """Map normalized model canvas coords (..., 2) in [0,1] -> exact pixel coords (x, y) on original image."""
        pts = np.asarray(coords_norm, dtype=np.float64).copy()
        orig_shape = pts.shape
        pts = pts.reshape(-1, 2)
        # 1. Unpad from square canvas back to rotated/flipped cropped frame pixels
        x = pts[:, 0] * self.side - self.pad_x
        y = pts[:, 1] * self.side - self.pad_y
        # 2. Invert optional horizontal flip
        if self.flipped_lr:
            x = self.rot_w - x
        # 2b. Invert continuous upright affine rotation (if applied)
        if abs(self.upright_rot_deg) > 1e-6:
            M, _, _ = self._affine_matrix_crop_to_rot()
            Minv = cv2.invertAffineTransform(M)
            xy = np.stack([x, y, np.ones_like(x)], axis=1) @ Minv.T
            x, y = xy[:, 0], xy[:, 1]
        # 3. Invert discrete k*90 deg CCW rotation back to crop frame
        k = self.rotation_k90 % 4
        x0, y0, x1, y1 = self.crop_box_px
        cw = float(x1 - x0)
        ch = float(y1 - y0)
        if k == 1:
            # fwd: x_r = y_c, y_r = cw - x_c  => inv: x_c = cw - y_r, y_c = x_r
            x, y = cw - y, x
        elif k == 2:
            # fwd: x_r = cw - x_c, y_r = ch - y_c
            x, y = cw - x, ch - y
        elif k == 3:
            # fwd: x_r = ch - y_c, y_r = x_c => inv: x_c = y_r, y_c = ch - x_r
            x, y = y, ch - x
        # 4. Shift back from crop frame to full original image pixels
        x = x + x0
        y = y + y0
        return np.stack([x, y], axis=-1).reshape(orig_shape)

    def to_model_norm(self, coords_orig_px: np.ndarray) -> np.ndarray:
        """Forward transform: map original image pixel coords (..., 2) -> model [0,1]^2 normalized coords."""
        pts = np.asarray(coords_orig_px, dtype=np.float64).copy()
        orig_shape = pts.shape
        pts = pts.reshape(-1, 2)
        x0, y0, x1, y1 = self.crop_box_px
        cw = float(x1 - x0)
        ch = float(y1 - y0)
        x = pts[:, 0] - x0
        y = pts[:, 1] - y0
        k = self.rotation_k90 % 4
        if k == 1:
            x, y = y, cw - x
        elif k == 2:
            x, y = cw - x, ch - y
        elif k == 3:
            x, y = ch - y, x
        if abs(self.upright_rot_deg) > 1e-6:
            M, _, _ = self._affine_matrix_crop_to_rot()
            xy = np.stack([x, y, np.ones_like(x)], axis=1) @ M.T
            x, y = xy[:, 0], xy[:, 1]
        if self.flipped_lr:
            x = self.rot_w - x
        u = (x + self.pad_x) / max(1.0, float(self.side))
        v = (y + self.pad_y) / max(1.0, float(self.side))
        return np.stack([u, v], axis=-1).reshape(orig_shape)


def apply_contrast_normalization(gray: np.ndarray, contrast_mode: str = "clahe") -> np.ndarray:
    """Apply consistent contrast normalization identical across train/val/inference."""
    mode = str(contrast_mode or "clahe").lower()
    if mode == "grayscale":
        return gray.copy()
    if mode == "clahe":
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    if mode in ("percentile_clahe", "gamma_clahe"):
        lo, hi = np.percentile(gray, (1.0, 99.0))
        if hi > lo + 1e-3:
            g = np.clip((gray.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)
        else:
            g = gray.astype(np.float32) / 255.0
        if mode == "gamma_clahe":
            # Gentle gamma lift (0.9) improves visibility of low-density pediatric epiphyses/carpals
            g = np.power(np.clip(g, 0.0, 1.0), 0.9)
        g8 = np.clip(g * 255.0, 0, 255).astype(np.uint8)
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g8)
    if mode == "multi_window3":
        # 3-channel informative radiograph input [H, W, 3]:
        #   Ch0 (R): percentile-clipped linear bone/soft-tissue window (1-99%)
        #   Ch1 (G): CLAHE local contrast enhancement (clipLimit=2.0, 8x8)
        #   Ch2 (B): gamma-lifted (0.85) + mild unsharp edge view for pediatric epiphyses/physis
        lo, hi = np.percentile(gray, (1.0, 99.0))
        if hi > lo + 1e-3:
            lin = np.clip((gray.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0)
        else:
            lin = gray.astype(np.float32) / 255.0
        ch_raw = np.clip(lin * 255.0, 0, 255).astype(np.uint8)
        ch_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        gam = np.power(np.clip(lin, 0.0, 1.0), 0.85) * 255.0
        blur = cv2.GaussianBlur(gam, (0, 0), sigmaX=1.5)
        ch_edge = np.clip(1.4 * gam - 0.4 * blur, 0, 255).astype(np.uint8)
        return np.stack([ch_raw, ch_clahe, ch_edge], axis=-1)
    raise ValueError(f"Unsupported contrast_mode '{contrast_mode}'")


def preprocess_hand_radiograph(
    gray: np.ndarray,
    img_size: int = 384,
    normalize_orientation: bool = False,
    trim_border: bool = False,
    crop_margin: float = 0.05,
    compute_roi_meta: bool = True,
    roi_box_px: tuple[int, int, int, int] | None = None,
    upright_rot_deg: float = 0.0,
    contrast_mode: str = "clahe",
) -> tuple[np.ndarray, TransformMeta]:
    """Full hand radiograph preprocessing preserving anatomical proportions and exact coordinate transforms.

    Backward compatible with all baseline calls (defaults match legacy CLAHE full-frame square pad).
    Optional extensions:
      - roi_box_px: explicit anatomical hand crop (e.g. Escobar-17 box with generous margin)
      - upright_rot_deg: continuous CCW rotation aligning wrist->middle-finger vertical (canvas-expanded, no clipping)
      - contrast_mode: "clahe" | "grayscale" | "percentile_clahe" | "gamma_clahe"
    """
    orig_h, orig_w = gray.shape[:2]
    inverted = is_inverted_film(gray)
    work = (255 - gray) if inverted else gray.copy()

    if compute_roi_meta or (trim_border and roi_box_px is None) or normalize_orientation:
        roi = detect_hand_roi(work)
        orient = estimate_hand_orientation(work, roi=roi)
    else:
        roi = {"bbox": (0.0, 0.0, 1.0, 1.0), "fallback_used": False}
        orient = {"rotation_k90": 0, "orientation_confidence": 0.0, "thumb_side": "right", "orientation_label": "upright"}

    x0, y0, x1, y1 = 0, 0, orig_w, orig_h
    roi_source = "full"
    if roi_box_px is not None:
        rx0, ry0, rx1, ry1 = [int(round(v)) for v in roi_box_px]
        rx0, ry0 = max(0, rx0), max(0, ry0)
        rx1, ry1 = min(orig_w, rx1), min(orig_h, ry1)
        if (rx1 - rx0) >= 64 and (ry1 - ry0) >= 64:
            x0, y0, x1, y1 = rx0, ry0, rx1, ry1
            roi_source = "escobar_json"
    elif trim_border and not roi["fallback_used"]:
        rx0, ry0, rx1, ry1 = roi["bbox"]
        mx = int(round(crop_margin * orig_w))
        my = int(round(crop_margin * orig_h))
        cx0 = max(0, int(np.floor(rx0 * orig_w)) - mx)
        cy0 = max(0, int(np.floor(ry0 * orig_h)) - my)
        cx1 = min(orig_w, int(np.ceil(rx1 * orig_w)) + mx)
        cy1 = min(orig_h, int(np.ceil(ry1 * orig_h)) + my)
        if (cx1 - cx0) >= 64 and (cy1 - cy0) >= 64:
            x0, y0, x1, y1 = cx0, cy0, cx1, cy1
            roi_source = "otsu"

    cropped = work[y0:y1, x0:x1]
    g = apply_contrast_normalization(cropped, contrast_mode=contrast_mode)

    rot_k90 = int(orient["rotation_k90"]) if (normalize_orientation and orient["orientation_confidence"] >= 0.45) else 0
    if rot_k90:
        g = np.ascontiguousarray(np.rot90(g, k=rot_k90))

    border = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]], axis=0)
    if g.ndim == 3:
        fill_arr = np.median(border, axis=0).astype(np.uint8)
        fill_val = tuple(int(v) for v in fill_arr)
    else:
        fill_arr = None
        fill_val = int(np.median(border))

    deg = float(upright_rot_deg) if np.isfinite(upright_rot_deg) else 0.0
    # Allow full [-180, 180] rotation when supplied by verified Escobar-17 wrist->middle-finger anchors
    deg = ((deg + 180.0) % 360.0) - 180.0
    if abs(deg) > 1e-6:
        rh0, rw0 = g.shape[:2]
        rad = np.radians(abs(deg))
        cos_a, sin_a = abs(np.cos(rad)), abs(np.sin(rad))
        new_w = int(np.ceil(rw0 * cos_a + rh0 * sin_a))
        new_h = int(np.ceil(rw0 * sin_a + rh0 * cos_a))
        M = cv2.getRotationMatrix2D((rw0 / 2.0, rh0 / 2.0), deg, 1.0)
        M[0, 2] += (new_w - rw0) / 2.0
        M[1, 2] += (new_h - rh0) / 2.0
        g = cv2.warpAffine(g, M, (new_w, new_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=fill_val)

    rot_h, rot_w = g.shape[:2]
    S = max(rot_h, rot_w)
    px, py = (S - rot_w) // 2, (S - rot_h) // 2
    if g.ndim == 3:
        sq = np.empty((S, S, g.shape[2]), np.uint8)
        sq[:, :] = fill_arr
    else:
        sq = np.full((S, S), fill_val, np.uint8)
    sq[py:py + rot_h, px:px + rot_w] = g
    sq = cv2.resize(sq, (img_size, img_size), interpolation=cv2.INTER_AREA if S > img_size else cv2.INTER_LINEAR)

    meta = TransformMeta(
        orig_w=int(orig_w),
        orig_h=int(orig_h),
        img_size=int(img_size),
        inverted_film=bool(inverted),
        crop_box_px=(int(x0), int(y0), int(x1), int(y1)),
        rot_w=int(rot_w),
        rot_h=int(rot_h),
        rotation_k90=int(rot_k90),
        flipped_lr=False,
        pad_x=int(px),
        pad_y=int(py),
        side=int(S),
        roi_norm_orig=tuple(round(float(v), 4) for v in roi["bbox"]),
        thumb_side=str(orient["thumb_side"]),
        orientation_label=str(orient["orientation_label"]),
        orientation_confidence=float(orient["orientation_confidence"]),
        upright_rot_deg=round(deg, 4),
        contrast_mode=str(contrast_mode),
        roi_source=roi_source,
    )
    return sq, meta


def prepare_image(gray: np.ndarray, img_size: int):
    """Backward-compatible helper: uint8 gray (H,W) -> CLAHE -> pad to square -> resize.
    Returns (square_uint8[img_size,img_size], (pad_x, pad_y, S, orig_w, orig_h))."""
    sq, meta = preprocess_hand_radiograph(gray, img_size=img_size, normalize_orientation=False, trim_border=False)
    return sq, (meta.pad_x, meta.pad_y, meta.side, meta.orig_w, meta.orig_h)


def to_tensor(sq: np.ndarray) -> torch.Tensor:
    if sq.ndim == 2:
        x = np.repeat(sq[..., None], 3, axis=2).astype(np.float32) / 255.0
    else:
        x = sq.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def read_gray(path: str) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(path)
    return im


class BoneAgeDataset(Dataset):
    """Expects the split CSV written by scripts/prepare_data.py:
    columns id, path, boneage (months), male (0/1), split, fold [, chron_months]."""

    def __init__(self, df: pd.DataFrame, img_size=384, train=False, landmark_source="template",
                 landmark_csv=None, heat_div=8, sigma=1.5,
                 normalize_orientation: bool = False, trim_border: bool = False,
                 landmark_scheme: str = "legacy13",
                 roi_csv: str | None = None,
                 use_escobar_crop: bool = False,
                 use_upright_align: bool = False,
                 contrast_mode: str = "clahe",
                 aug_mode: str = "standard"):
        get_landmark_scheme(landmark_scheme)
        self.df = df.reset_index(drop=True)
        self.img_size, self.train = img_size, train
        self.landmark_source = landmark_source
        self.landmark_scheme = landmark_scheme
        self.table = LandmarkTable(landmark_csv) if landmark_source == "csv" else None
        self.heat_size = img_size // heat_div
        self.sigma = sigma
        self.normalize_orientation = normalize_orientation
        self.trim_border = trim_border
        self.use_escobar_crop = bool(use_escobar_crop)
        self.use_upright_align = bool(use_upright_align)
        self.contrast_mode = str(contrast_mode or "clahe")
        self.aug_mode = str(aug_mode or "standard")
        self._roi_map: dict[str, dict[str, Any]] = {}
        if roi_csv:
            rdf = pd.read_csv(roi_csv)
            for _, row in rdf.iterrows():
                rid_raw = str(row["image_id"]).strip()
                try:
                    rid_key = str(int(float(rid_raw)))
                except ValueError:
                    rid_key = rid_raw
                self._roi_map[rid_key] = {
                    "box": (int(row["x0"]), int(row["y0"]), int(row["x1"]), int(row["y1"])) if int(row.get("valid_roi", 0)) == 1 else None,
                    "upright_rot_deg": float(row["upright_rot_deg"]) if ("upright_rot_deg" in row and not pd.isna(row["upright_rot_deg"])) else 0.0,
                }
        self._lm_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def __len__(self):
        return len(self.df)

    def _augment(self, sq, lm):
        S = self.img_size
        strong = (self.aug_mode == "strong")
        # Horizontal flip mirrors left/right PA anatomy consistently (x -> 1 - x keeps radius/thumb node attached to thumb side)
        if np.random.rand() < 0.5:
            sq = cv2.flip(sq, 1)
            if lm is not None:
                lm = lm.copy()
                lm[:, 0] = 1.0 - lm[:, 0]
        ang = np.random.uniform(-20.0, 20.0) if strong else np.random.uniform(-15.0, 15.0)
        sc = np.random.uniform(0.85, 1.15) if strong else np.random.uniform(0.9, 1.1)
        tx, ty = np.random.uniform(-0.06 if strong else -0.05, 0.06 if strong else 0.05, 2) * S
        M = cv2.getRotationMatrix2D((S / 2.0, S / 2.0), ang, sc)
        if strong:
            sh = np.random.uniform(-0.08, 0.08)
            S_mat = np.array([[1.0, sh, -sh * (S / 2.0)], [0.0, 1.0, 0.0]], dtype=np.float64)
            M3 = np.vstack([M, [0.0, 0.0, 1.0]])
            S3 = np.vstack([S_mat, [0.0, 0.0, 1.0]])
            M = (S3 @ M3)[:2, :]
        M[:, 2] += (tx, ty)
        border_aug = np.concatenate([sq[0], sq[-1], sq[:, 0], sq[:, -1]], axis=0)
        if sq.ndim == 3:
            fill_arr = np.median(border_aug, axis=0).astype(np.uint8)
            fill_val = tuple(int(v) for v in fill_arr)
        else:
            fill_arr = None
            fill_val = int(np.median(border_aug))
        sq = cv2.warpAffine(sq, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=fill_val)
        if lm is not None:
            pts = lm * S
            pts = pts @ M[:, :2].T + M[:, 2]
            lm = pts / S
        a, b = (np.random.uniform(0.80, 1.20), np.random.uniform(-20.0, 20.0)) if strong else (np.random.uniform(0.85, 1.15), np.random.uniform(-15.0, 15.0))
        out = np.clip(sq.astype(np.float32) * a + b, 0, 255)
        if strong:
            if np.random.rand() < 0.5:
                gamma = np.random.uniform(0.80, 1.25)
                out = np.power(np.clip(out / 255.0, 0.0, 1.0), gamma) * 255.0
            if np.random.rand() < 0.35:
                out = np.clip(out + np.random.normal(0.0, np.random.uniform(1.5, 5.0), out.shape), 0, 255)
            if np.random.rand() < 0.30:
                n_holes = np.random.randint(1, 3)
                for _ in range(n_holes):
                    hw = np.random.randint(int(0.05 * S), int(0.14 * S))
                    hh = np.random.randint(int(0.05 * S), int(0.14 * S))
                    hx = np.random.randint(0, max(1, S - hw))
                    hy = np.random.randint(0, max(1, S - hh))
                    out[hy:hy + hh, hx:hx + hw] = fill_arr if fill_arr is not None else fill_val
        return out.astype(np.uint8), lm

    def __getitem__(self, i):
        r = self.df.iloc[i]
        sid = str(r["id"])
        roi_info = self._roi_map.get(sid)
        roi_box = roi_info["box"] if (self.use_escobar_crop and roi_info) else None
        upright_deg = float(roi_info["upright_rot_deg"]) if (self.use_upright_align and roi_info) else 0.0
        gray = read_gray(r["path"])
        sq, meta = preprocess_hand_radiograph(
            gray,
            img_size=self.img_size,
            normalize_orientation=self.normalize_orientation,
            trim_border=self.trim_border,
            compute_roi_meta=(self.normalize_orientation or (self.trim_border and roi_box is None)),
            roi_box_px=roi_box,
            upright_rot_deg=upright_deg,
            contrast_mode=self.contrast_mode,
        )
        lm, valid = None, np.zeros(NUM_NODES, np.float32)
        if self.landmark_source == "csv":
            raw = self.table.get(r["id"])
            if raw is not None:
                valid = (
                    (~np.isnan(raw).any(axis=1))
                    & (raw[:, 0] >= 0.0) & (raw[:, 0] <= 1.0)
                    & (raw[:, 1] >= 0.0) & (raw[:, 1] <= 1.0)
                ).astype(np.float32)
                raw_safe = np.nan_to_num(raw, nan=0.5)
                px_orig = np.stack([raw_safe[:, 0] * meta.orig_w, raw_safe[:, 1] * meta.orig_h], axis=1)
                lm = meta.to_model_norm(px_orig).astype(np.float32)
        elif self.landmark_source == "template":
            cached = self._lm_cache.get(i)
            if cached is None:
                sc = float(self.img_size) / max(1.0, float(meta.side))
                crop_box = (
                    int(round(meta.pad_x * sc)),
                    int(round(meta.pad_y * sc)),
                    int(round((meta.pad_x + meta.rot_w) * sc)),
                    int(round((meta.pad_y + meta.rot_h) * sc)),
                )
                sq_gray = sq[..., 1] if sq.ndim == 3 else sq
                lm_c, lm_meta = template_landmarks_with_meta(
                    sq_gray, scheme=self.landmark_scheme, crop_pad_box=crop_box,
                )
                v_c = np.asarray(lm_meta.get("valid_mask", [True] * NUM_NODES), dtype=np.float32)
                cached = (lm_c.copy(), v_c.copy())
                self._lm_cache[i] = cached
            lm, valid = cached[0].copy(), cached[1].copy()
        if self.train:
            sq, lm = self._augment(sq, lm)
        if lm is None:
            lm = np.full((NUM_NODES, 2), 0.5, np.float32)
        valid = valid * ((lm >= 0) & (lm <= 1)).all(1).astype(np.float32)
        heat = render_heatmaps(lm, valid, self.heat_size, self.sigma)
        chron = float(r["chron_months"]) if "chron_months" in r and not pd.isna(r["chron_months"]) else np.nan
        return {
            "img": to_tensor(sq),
            "male": torch.tensor(float(r["male"])),
            "age": torch.tensor(float(r["boneage"])),
            "chron": torch.tensor(0.0 if np.isnan(chron) else chron),
            "chron_mask": torch.tensor(0.0 if np.isnan(chron) else 1.0),
            "heat": torch.from_numpy(heat),
            "heat_valid": torch.from_numpy(valid),
            "lm_coords": torch.from_numpy(lm.astype(np.float32)),
            "id": str(r["id"]),
        }
