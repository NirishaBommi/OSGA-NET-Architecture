"""Inference wrapper used by the Gradio app and the REST API."""
from __future__ import annotations
import json, os
import cv2
import numpy as np
import torch

from .dataset import preprocess_hand_radiograph, to_tensor
from .metrics import summarize_film_tensors
from .model import build_model
from .landmarks import (
    get_landmark_scheme, detect_hand_roi, estimate_hand_orientation,
    assess_landmark_quality,
)

DISCLAIMER = ("Research prototype - NOT a medical device and not validated for clinical use. "
              "Any estimate must be reviewed by a qualified radiologist.")


def fmt_age(months: float) -> str:
    y, m = divmod(int(round(months)), 12)
    return f"{y} y {m} m"


class BoneAgePredictor:
    def __init__(self, ckpt: str, device: str | None = None):
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ck = torch.load(ckpt, map_location=self.dev, weights_only=False)
        m_kwargs = dict(ck.get("model_kwargs", {}))
        m_kwargs["pretrained"] = False
        self.heat_mode = m_kwargs.get("heat_mode", "standard")
        self.landmark_scheme = m_kwargs.get("landmark_scheme", "legacy13")
        self.model = build_model(ck["model_name"], **m_kwargs).to(self.dev)
        self.model.load_state_dict(ck["model"]); self.model.eval()
        self.size = ck["img_size"]
        cal = os.path.join(os.path.dirname(os.path.abspath(ckpt)), "calibration.json")
        self.threshold = json.load(open(cal))["uncertainty_threshold_p90"] if os.path.exists(cal) else None

    @torch.no_grad()
    def predict(
        self,
        image: np.ndarray,
        male: bool,
        chron_months: float | None = None,
        return_aux: bool = False,
        normalize_orientation: bool = False,
        trim_border: bool = False,
    ) -> dict:
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        gray = gray.astype(np.uint8) if gray.dtype != np.uint8 else gray
        sq, meta = preprocess_hand_radiograph(
            gray,
            img_size=self.size,
            normalize_orientation=normalize_orientation,
            trim_border=trim_border,
        )
        px, py, S, w, h = meta.pad_x, meta.pad_y, meta.side, meta.orig_w, meta.orig_h
        x = to_tensor(sq).unsqueeze(0).to(self.dev)
        m = torch.tensor([1.0 if male else 0.0], device=self.dev)
        c = torch.tensor([chron_months or 0.0], device=self.dev)
        cm = torch.tensor([0.0 if chron_months is None else 1.0], device=self.dev)
        o = self.model(x, m, c, cm, return_aux=return_aux)
        months, std = float(o["pred"][0]), float(o["std"][0])
        scheme = getattr(self.model, "landmark_scheme", self.landmark_scheme)
        scheme_info = get_landmark_scheme(scheme)
        node_names = scheme_info["node_names"]
        specs = scheme_info["specs"]
        disp_base = int(scheme_info["display_index_base"])
        res = {
            "bone_age_months": months,
            "bone_age": fmt_age(months),
            "uncertainty_std_months": std,
            "disclaimer": DISCLAIMER,
            "needs_review": None,
            "heat_mode": getattr(self.model, "heat_mode", self.heat_mode),
            "landmark_scheme": scheme,
            "display_index_base": disp_base,
            "pad_info": {"pad_x": int(px), "pad_y": int(py), "side": int(S), "orig_w": int(w), "orig_h": int(h)},
            "transform_meta": meta.to_dict(),
        }
        if "probs" in o:
            p = o["probs"][0].cpu().numpy(); cdf = np.cumsum(p)
            res["interval90_months"] = [float(np.searchsorted(cdf, 0.05) + 1), float(np.searchsorted(cdf, 0.95) + 1)]
            res["interval95_months"] = [float(np.searchsorted(cdf, 0.025) + 1), float(np.searchsorted(cdf, 0.975) + 1)]
            res["distribution"] = p.tolist()
            if self.threshold is not None:
                res["needs_review"] = bool(std > self.threshold)
        if o.get("coords") is not None:
            coords_np = o["coords"][0].cpu().numpy()
            orig_px = meta.to_original_px(coords_np)
            c_std = o["coords_std"][0].cpu().numpy() if o.get("coords_std") is not None else None
            c_ent = o["coords_entropy"][0].cpu().numpy() if o.get("coords_entropy") is not None else None
            p_mass = o["peak_mass"][0].cpu().numpy() if o.get("peak_mass") is not None else None
            heat_np = o["heat"][0].cpu().numpy() if o.get("heat") is not None else None
            heat_max = np.array([float(heat_np[i].max()) for i in range(len(node_names))], dtype=np.float32) if heat_np is not None else None

            res["landmarks"] = {n: [float(u), float(v)] for n, (u, v) in zip(node_names, coords_np)}
            res["landmarks_source"] = "model_predicted"
            details = []
            for i, (n, (u, v)) in enumerate(zip(node_names, coords_np)):
                spec = specs[i]
                ox, oy = float(orig_px[i, 0]), float(orig_px[i, 1])
                item = {
                    "node_id": i,
                    "display_index": i + disp_base,
                    "name": n,
                    "display_name": spec["display_name"],
                    "region_group": spec["region_group"],
                    "color": spec["color"],
                    "anatomical_definition": spec["anatomical_definition"],
                    "landmark_source": "model_predicted",
                    "x_norm": float(u),
                    "y_norm": float(v),
                    "x_orig_px": round(ox, 1),
                    "y_orig_px": round(oy, 1),
                    "in_bounds": bool(0.0 <= ox < w and 0.0 <= oy < h),
                }
                if c_std is not None:
                    item["spatial_std_norm"] = round(float(c_std[i]), 5)
                if c_ent is not None:
                    item["entropy_norm"] = round(float(c_ent[i]), 4)
                if p_mass is not None:
                    item["peak_mass"] = round(float(p_mass[i]), 4)
                if heat_max is not None:
                    item["raw_peak_activation"] = round(float(heat_max[i]), 4)
                details.append(item)
            res["landmarks_details"] = details
            res["node_weights"] = dict(zip(node_names, o["node_weights"][0].cpu().numpy().round(4).tolist()))
            roi = detect_hand_roi(gray)
            orient = estimate_hand_orientation(gray, roi=roi)
            qc = assess_landmark_quality(
                coords_np,
                orig_coords_px=orig_px,
                orig_size=(w, h),
                spatial_std_norm=c_std,
                entropy_norm=c_ent,
                peak_activation=heat_max,
                orientation_meta=orient,
                scheme=scheme,
            )
            res["quality_control"] = qc

        if return_aux:
            if o.get("roi_boxes") is not None:
                boxes_np = o["roi_boxes"][0].cpu().numpy()
                regions_list = []
                for i in range(len(node_names)):
                    p0 = meta.to_original_px(boxes_np[i, :2])
                    p1 = meta.to_original_px(boxes_np[i, 2:])
                    regions_list.append({
                        "node_id": i,
                        "name": node_names[i],
                        "box_norm": [round(float(val), 4) for val in boxes_np[i]],
                        "box_orig_px": [
                            round(float(min(p0[0], p1[0])), 1),
                            round(float(min(p0[1], p1[1])), 1),
                            round(float(max(p0[0], p1[0])), 1),
                            round(float(max(p0[1], p1[1])), 1),
                        ],
                    })
                res["regions"] = regions_list
            if o.get("gat_attention"):
                res["gat_attention"] = [
                    layer_a[0].cpu().numpy().round(4).tolist()
                    for layer_a in o["gat_attention"]
                ]
            if o.get("film_gamma") is not None and o.get("film_beta") is not None:
                g = o["film_gamma"][0].cpu().numpy()
                b = o["film_beta"][0].cpu().numpy()
                pre_n = o["pre_film_norm"][0].cpu().numpy() if o.get("pre_film_norm") is not None else None
                post_n = o["post_film_norm"][0].cpu().numpy() if o.get("post_film_norm") is not None else None
                res["film"] = summarize_film_tensors(g, b, pre_n=pre_n, post_n=post_n)
            if o.get("heat") is not None:
                heat_np = o["heat"][0].cpu().numpy()  # (13, H, W)
                res["heatmaps_shape"] = list(heat_np.shape)
                res["heatmaps_peak"] = [round(float(heat_np[i].max()), 4) for i in range(len(node_names))]

        res["overlay"] = self._overlay(sq, res.get("landmarks"), res.get("node_weights"))
        return res

    @staticmethod
    def _overlay(sq, landmarks, weights):
        im = cv2.cvtColor(sq, cv2.COLOR_GRAY2RGB)
        if landmarks:
            S = im.shape[0]; wmax = max(weights.values()) if weights else 1
            for n, (u, v) in landmarks.items():
                r = int(4 + 8 * (weights[n] / wmax)) if weights else 5
                cv2.circle(im, (int(u * S), int(v * S)), r, (255, 80, 0), 2)
        return im
