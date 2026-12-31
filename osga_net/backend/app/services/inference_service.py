from __future__ import annotations
import base64
import logging
import time
from pathlib import Path
from typing import Any
import cv2
import numpy as np
import torch

from ..core.config import settings
from ..db.models import Assessment, AssessmentResult
from osga.dataset import preprocess_hand_radiograph, to_tensor
from osga.landmarks import (
    get_landmark_scheme, LandmarkTable,
    template_landmarks_with_meta, detect_hand_roi, estimate_hand_orientation,
    assess_landmark_quality,
)
from osga.metrics import summarize_film_tensors
from osga.predictor import BoneAgePredictor

logger = logging.getLogger("inference_service")


def _encode_png_b64(img_rgb_or_gray: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_rgb_or_gray)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


class InferenceService:
    _instance: InferenceService | None = None
    predictor: BoneAgePredictor | None = None
    loaded_ckpt_path: str | None = None
    load_error: str | None = None
    _predictor_cache: dict[str, BoneAgePredictor] = {}

    @classmethod
    def get_instance(cls) -> InferenceService:
        if cls._instance is None:
            cls._instance = InferenceService()
            cls._instance.initialize()
        return cls._instance

    def initialize(self):
        ckpt_path = Path(settings.CKPT_PATH)
        if ckpt_path.is_file():
            try:
                device = "cuda" if torch.cuda.is_available() else "cpu"
                pred = BoneAgePredictor(str(ckpt_path), device=device)
                self.predictor = pred
                self.loaded_ckpt_path = str(ckpt_path)
                self._predictor_cache[str(ckpt_path.resolve())] = pred
                self.load_error = None
                logger.info("Successfully loaded checkpoint from %s on %s", ckpt_path, device)
            except Exception as e:
                self.predictor = None
                self.loaded_ckpt_path = None
                self.load_error = f"Error loading checkpoint: {str(e)}"
                logger.error("Failed to load checkpoint: %s", str(e))
        else:
            self.predictor = None
            self.loaded_ckpt_path = None
            self.load_error = f"Checkpoint not found at {ckpt_path}"
            logger.info("No checkpoint found at %s. Running in Integration Pending mode.", ckpt_path)

    def reload(self, custom_path: str | None = None):
        if custom_path:
            settings.CKPT_PATH = custom_path
        self.initialize()

    def resolve_checkpoint(self, run_id: str | None = None, ckpt_path: str | None = None) -> Path | None:
        if ckpt_path:
            p = Path(ckpt_path)
            if not p.is_file():
                p = Path(settings.RUNS_DIR).parent / ckpt_path
            return p if p.is_file() else None
        if run_id:
            runs_dir = Path(settings.RUNS_DIR)
            for fname in ("best.pt", "stage2_best.pt", "stage1_best.pt", "last.pt"):
                cand = runs_dir / run_id / fname
                if cand.is_file():
                    return cand
            return None
        if self.loaded_ckpt_path and Path(self.loaded_ckpt_path).is_file():
            return Path(self.loaded_ckpt_path)
        p = Path(settings.CKPT_PATH)
        return p if p.is_file() else None

    def get_predictor(self, run_id: str | None = None, ckpt_path: str | None = None) -> BoneAgePredictor | None:
        if run_id is None and ckpt_path is None:
            return self.predictor
        resolved = self.resolve_checkpoint(run_id=run_id, ckpt_path=ckpt_path)
        if resolved is None:
            return None
        key = str(resolved.resolve())
        if key not in self._predictor_cache:
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            self._predictor_cache[key] = BoneAgePredictor(str(resolved), device=dev)
        return self._predictor_cache[key]

    def get_status(self) -> dict[str, Any]:
        has_ckpt = self.predictor is not None
        device = "cuda" if torch.cuda.is_available() else "cpu"
        mode = "real_inference" if has_ckpt else "integration_pending"
        img_size = getattr(self.predictor, "size", 384) if has_ckpt else 384
        use_chron = False
        use_landmark = True
        use_film = True
        use_gat = True
        ordinal = True
        heat_mode = "standard"
        landmark_scheme = "legacy13"
        landmark_source = "template"
        if has_ckpt and hasattr(self.predictor, "model"):
            m = self.predictor.model
            use_chron = getattr(m, "use_chron", False)
            use_landmark = getattr(m, "use_landmark", True)
            use_film = getattr(m, "use_film", True)
            use_gat = getattr(m, "use_gat", True)
            ordinal = getattr(m, "ordinal", True)
            heat_mode = getattr(m, "heat_mode", "standard")
            landmark_scheme = getattr(m, "landmark_scheme", "legacy13")
        threshold = getattr(self.predictor, "threshold", None) if has_ckpt else None
        return {
            "checkpoint_present": Path(settings.CKPT_PATH).is_file(),
            "checkpoint_loaded": has_ckpt,
            "checkpoint_path": self.loaded_ckpt_path,
            "model_name": "OSGA-Net",
            "img_size": img_size,
            "heat_mode": heat_mode,
            "landmark_scheme": landmark_scheme,
            "use_chron": use_chron,
            "use_landmark": use_landmark,
            "use_film": use_film,
            "use_gat": use_gat,
            "ordinal": ordinal,
            "landmark_source": landmark_source,
            "device": device,
            "calibration_threshold_p90": threshold,
            "mode": mode,
            "disclaimer": "Research prototype for bone-age assessment. Results are intended for research and educational demonstration and must not be used as the sole basis for clinical decisions.",
        }

    def infer_with_predictor(
        self,
        predictor: BoneAgePredictor,
        ckpt_label: str,
        assessment: Assessment,
        image_path: Path,
        male: bool,
        chron_months: float | None = None,
    ) -> AssessmentResult:
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found at {image_path}")
        im = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise ValueError("Could not decode image with OpenCV.")

        t0 = time.perf_counter()
        pred_dict = predictor.predict(im, male=male, chron_months=chron_months, return_aux=True)
        timing_ms = (time.perf_counter() - t0) * 1000.0

        months = float(pred_dict["bone_age_months"])
        std = float(pred_dict["uncertainty_std_months"])
        variance = float(std ** 2)
        diff_chron = round(months - chron_months, 2) if chron_months is not None else None
        diff_ref = round(months - assessment.reference_bone_age_months, 2) if assessment.reference_bone_age_months is not None else None
        p95 = pred_dict.get("interval95_months", [max(1.0, months - 1.96 * std), min(228.0, months + 1.96 * std)])
        distribution = pred_dict.get("distribution", [])
        most_prob = float(np.argmax(distribution) + 1) if distribution else months

        scheme = getattr(predictor.model, "landmark_scheme", getattr(predictor, "landmark_scheme", "legacy13"))
        scheme_info = get_landmark_scheme(scheme)
        node_names = scheme_info["node_names"]
        edges = scheme_info["edges"]
        disp_base = int(scheme_info["display_index_base"])
        result_obj = AssessmentResult(
            assessment_id=assessment.id,
            result_source="real_inference",
            model_name="OSGA-Net",
            model_version="2.0",
            checkpoint_id=ckpt_label,
            img_size=predictor.size,
            bone_age_months=round(months, 2),
            bone_age_formatted=pred_dict.get("bone_age", f"{int(months // 12)} y {int(round(months % 12))} m"),
            most_probable_age_months=round(most_prob, 2),
            difference_from_chronological_months=diff_chron,
            difference_from_reference_months=diff_ref,
            uncertainty_method="ordinal_distribution_std",
            uncertainty_std_months=round(std, 2),
            uncertainty_variance=round(variance, 2),
            interval_95_min=round(float(p95[0]), 2),
            interval_95_max=round(float(p95[1]), 2),
            needs_review=pred_dict.get("needs_review", None),
            calibrated=predictor.threshold is not None,
            calibration_threshold=predictor.threshold,
            distribution_json=distribution,
            landmarks_json=pred_dict.get("landmarks_details", []),
            node_weights_json=pred_dict.get("node_weights", {}),
            regions_json=pred_dict.get("regions", []),
            graph_json={
                "landmark_scheme": scheme,
                "display_index_base": disp_base,
                "nodes": [{"id": i, "display_index": i + disp_base, "name": n} for i, n in enumerate(node_names)],
                "edges": edges,
                "attention": pred_dict.get("gat_attention", None),
            },
            film_json=pred_dict.get("film", None),
            timing_ms=round(timing_ms, 1),
            limitations_json=[
                "Trained on RSNA Pediatric Bone Age dataset (U.S. population, 0-19 years).",
                "Landmarks localized via auxiliary soft-argmax head; may be degraded on severe hand deformity or atypical orientation.",
                "Uncertainty interval reflects model distribution spread, not prospective clinical calibration.",
            ],
        )
        # Transient runtime metadata (not altering SQLite schema)
        result_obj._quality_control = pred_dict.get("quality_control")
        result_obj._transform_meta = pred_dict.get("transform_meta")
        result_obj._landmark_scheme = scheme
        result_obj._display_index_base = disp_base
        return result_obj

    def infer(self, assessment: Assessment, image_path: Path, male: bool, chron_months: float | None = None) -> AssessmentResult:
        if self.predictor is None:
            raise RuntimeError(f"No trained checkpoint loaded. Checkpoint path: {settings.CKPT_PATH}")
        ckpt_label = Path(self.loaded_ckpt_path).name if self.loaded_ckpt_path else "default"
        return self.infer_with_predictor(self.predictor, ckpt_label, assessment, image_path, male, chron_months)

    @torch.no_grad()
    def extract_xai(
        self,
        image_path: Path,
        male: bool = True,
        chron_months: float | None = None,
        run_id: str | None = None,
        ckpt_path: str | None = None,
        reference_boneage: float | None = None,
        image_id: str | None = None,
        normalize_orientation: bool = False,
        landmark_csv: str | None = None,
    ) -> dict[str, Any]:
        predictor = self.get_predictor(run_id=run_id, ckpt_path=ckpt_path)
        if predictor is None:
            raise FileNotFoundError("Requested checkpoint not found or loaded.")
        im = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise ValueError(f"Could not decode image: {image_path}")

        scheme = getattr(predictor.model, "landmark_scheme", getattr(predictor, "landmark_scheme", "legacy13"))
        scheme_info = get_landmark_scheme(scheme)
        node_names = scheme_info["node_names"]
        specs = scheme_info["specs"]
        edges = scheme_info["edges"]
        disp_base = int(scheme_info["display_index_base"])

        sq, meta = preprocess_hand_radiograph(im, img_size=predictor.size, normalize_orientation=normalize_orientation)
        w, h = meta.orig_w, meta.orig_h
        sc_p = float(predictor.size) / max(1.0, float(meta.side))
        crop_box_p = (
            int(round(meta.pad_x * sc_p)),
            int(round(meta.pad_y * sc_p)),
            int(round((meta.pad_x + meta.rot_w) * sc_p)),
            int(round((meta.pad_y + meta.rot_h) * sc_p)),
        )
        pseudo_lm, pseudo_meta = template_landmarks_with_meta(sq, scheme=scheme, crop_pad_box=crop_box_p)
        pseudo_orig_px = meta.to_original_px(pseudo_lm)

        # Scaled display copy of original grayscale radiograph preserving exact aspect ratio
        max_disp = 768
        if max(w, h) > max_disp:
            sc = max_disp / float(max(w, h))
            im_disp = cv2.resize(im, (max(1, int(round(w * sc))), max(1, int(round(h * sc)))), interpolation=cv2.INTER_AREA)
        else:
            im_disp = im
        orig_b64 = _encode_png_b64(im_disp)

        # Optional independent expert ground-truth CSV lookup (never synthesized)
        gt_norm = None
        gt_orig_px = None
        gt_csv_path = Path(landmark_csv) if landmark_csv else (Path(__file__).resolve().parent.parent.parent.parent / "data" / "landmark_annotations.csv")
        if image_id and gt_csv_path.is_file():
            try:
                raw_gt = LandmarkTable(str(gt_csv_path)).get(str(image_id))
                if raw_gt is not None:
                    valid_gt = ~np.isnan(raw_gt).any(axis=1)
                    raw_safe = np.nan_to_num(raw_gt, nan=0.5)
                    gt_orig_px = np.stack([raw_safe[:, 0] * w, raw_safe[:, 1] * h], axis=1)
                    gt_norm = meta.to_model_norm(gt_orig_px).astype(np.float32)
                    gt_orig_px[~valid_gt] = np.nan
                    gt_norm[~valid_gt] = np.nan
            except Exception as exc:
                logger.warning("Failed reading landmark_csv %s: %s", gt_csv_path, exc)

        x = to_tensor(sq).unsqueeze(0).to(predictor.dev)
        m_t = torch.tensor([1.0 if male else 0.0], device=predictor.dev)
        c_t = torch.tensor([chron_months or 0.0], device=predictor.dev)
        cm_t = torch.tensor([0.0 if chron_months is None else 1.0], device=predictor.dev)
        with torch.no_grad():
            o = predictor.model(x, m_t, c_t, cm_t, return_aux=True)
            o_cf = predictor.model(x, 1.0 - m_t, c_t, cm_t, return_aux=True) if o.get("film_gamma") is not None else None

        months = float(o["pred"][0])
        std = float(o["std"][0])
        coords_arr = o["coords"][0].detach().cpu().numpy() if o.get("coords") is not None else np.zeros((0, 2), dtype=np.float32)
        coords = coords_arr.tolist()
        orig_px = meta.to_original_px(coords_arr) if len(coords_arr) == len(node_names) else None
        c_std_np = o["coords_std"][0].detach().cpu().numpy() if o.get("coords_std") is not None else None
        c_ent_np = o["coords_entropy"][0].detach().cpu().numpy() if o.get("coords_entropy") is not None else None
        p_mass_np = o["peak_mass"][0].detach().cpu().numpy() if o.get("peak_mass") is not None else None
        weights = o["node_weights"][0].detach().cpu().numpy().tolist() if o.get("node_weights") is not None else []
        gat_attn = [a[0].detach().cpu().numpy().round(4).tolist() for a in o.get("gat_attention", [])]
        heat_np = o["heat"][0].detach().cpu().numpy() if o.get("heat") is not None else None
        probs = o["probs"][0].detach().cpu().numpy().tolist() if o.get("probs") is not None else None

        heatmap_channels = []
        composite_b64 = None
        heat_max_list = []
        if heat_np is not None:
            agg = np.maximum(heat_np.max(axis=0), 0.0)
            up = cv2.resize(agg, (predictor.size, predictor.size), interpolation=cv2.INTER_CUBIC)
            up_u8 = np.uint8(255.0 * (up - up.min()) / max(1e-6, up.max() - up.min()))
            color = cv2.applyColorMap(up_u8, cv2.COLORMAP_JET)
            bg = cv2.cvtColor(sq, cv2.COLOR_GRAY2BGR)
            blended = cv2.addWeighted(bg, 0.55, color, 0.45, 0)
            composite_b64 = _encode_png_b64(blended)
            for k, name in enumerate(node_names):
                hm_k = heat_np[k]
                hmin, hmax = float(hm_k.min()), float(hm_k.max())
                heat_max_list.append(hmax)
                norm_k = (hm_k - hmin) / max(1e-6, hmax - hmin)
                up_k = cv2.resize(norm_k, (160, 160), interpolation=cv2.INTER_CUBIC)
                col_k = cv2.applyColorMap(np.uint8(255 * np.clip(up_k, 0, 1)), cv2.COLORMAP_INFERNO)
                bg_k = cv2.cvtColor(cv2.resize(sq, (160, 160)), cv2.COLOR_GRAY2BGR)
                blend_k = cv2.addWeighted(bg_k, 0.5, col_k, 0.5, 0)
                spec_k = specs[k]
                heatmap_channels.append({
                    "node_id": k,
                    "display_index": k + disp_base,
                    "name": name,
                    "display_name": spec_k["display_name"],
                    "color": spec_k["color"],
                    "peak_intensity": round(hmax, 4),
                    "raw_peak_activation": round(hmax, 4),
                    "spatial_std_norm": round(float(c_std_np[k]), 5) if c_std_np is not None else None,
                    "entropy_norm": round(float(c_ent_np[k]), 4) if c_ent_np is not None else None,
                    "grid": np.round(norm_k, 3).tolist(),
                    "overlay_b64": _encode_png_b64(blend_k),
                })

        film_out = None
        if o.get("film_gamma") is not None:
            g = o["film_gamma"][0].detach().cpu().numpy()
            b = o["film_beta"][0].detach().cpu().numpy()
            pre_n = o["pre_film_norm"][0].detach().cpu().numpy() if o.get("pre_film_norm") is not None else None
            post_n = o["post_film_norm"][0].detach().cpu().numpy() if o.get("post_film_norm") is not None else None
            film_out = summarize_film_tensors(g, b, pre_n=pre_n, post_n=post_n)
            if o_cf is not None and o_cf.get("film_gamma") is not None:
                o_male, o_fem = (o, o_cf) if male else (o_cf, o)
                gm = o_male["film_gamma"][0].detach().cpu().numpy()
                bm = o_male["film_beta"][0].detach().cpu().numpy()
                gf = o_fem["film_gamma"][0].detach().cpu().numpy()
                bf = o_fem["film_beta"][0].detach().cpu().numpy()
                film_out["sex_comparison"] = {
                    "male_gamma_node_mean": [round(float(v), 5) for v in gm.mean(axis=-1)],
                    "female_gamma_node_mean": [round(float(v), 5) for v in gf.mean(axis=-1)],
                    "male_beta_node_mean": [round(float(v), 5) for v in bm.mean(axis=-1)],
                    "female_beta_node_mean": [round(float(v), 5) for v in bf.mean(axis=-1)],
                    "male_post_film_norm": o_male["post_film_norm"][0].detach().cpu().numpy().round(3).tolist() if o_male.get("post_film_norm") is not None else None,
                    "female_post_film_norm": o_fem["post_film_norm"][0].detach().cpu().numpy().round(3).tolist() if o_fem.get("post_film_norm") is not None else None,
                    "male_pred_months": round(float(o_male["pred"][0]), 2),
                    "female_pred_months": round(float(o_fem["pred"][0]), 2),
                }

        roi = detect_hand_roi(im)
        orient = estimate_hand_orientation(im, roi=roi)
        qc = (
            assess_landmark_quality(
                coords_arr,
                orig_coords_px=orig_px,
                orig_size=(w, h),
                spatial_std_norm=c_std_np,
                entropy_norm=c_ent_np,
                peak_activation=np.asarray(heat_max_list, dtype=np.float32) if heat_max_list else None,
                orientation_meta=orient,
                scheme=scheme,
            )
            if len(coords_arr) == len(node_names)
            else {"status": "disabled", "needs_review": False, "issues": [], "checks": {}, "orientation": orient}
        )
        gt_avail = bool(gt_norm is not None and np.isfinite(gt_norm).any())

        nodes_out = []
        for i in range(len(node_names)):
            spec = specs[i]
            xn = round(float(coords[i][0]), 4) if i < len(coords) else None
            yn = round(float(coords[i][1]), 4) if i < len(coords) else None
            ox = round(float(orig_px[i, 0]), 1) if orig_px is not None else None
            oy = round(float(orig_px[i, 1]), 1) if orig_px is not None else None
            in_b = bool(ox is not None and oy is not None and 0.0 <= ox < w and 0.0 <= oy < h)
            raw_pk = heatmap_channels[i]["raw_peak_activation"] if i < len(heatmap_channels) else None

            gx = round(float(gt_norm[i, 0]), 4) if (gt_norm is not None and np.isfinite(gt_norm[i]).all()) else None
            gy = round(float(gt_norm[i, 1]), 4) if (gt_norm is not None and np.isfinite(gt_norm[i]).all()) else None
            gox = round(float(gt_orig_px[i, 0]), 1) if (gt_orig_px is not None and np.isfinite(gt_orig_px[i]).all()) else None
            goy = round(float(gt_orig_px[i, 1]), 1) if (gt_orig_px is not None and np.isfinite(gt_orig_px[i]).all()) else None
            loc_err_px = (
                round(float(np.hypot(ox - gox, oy - goy)), 2)
                if (ox is not None and gox is not None and oy is not None and goy is not None)
                else None
            )

            nodes_out.append({
                "node_id": i,
                "display_index": i + disp_base,
                "name": node_names[i],
                "display_name": spec["display_name"],
                "region_group": spec["region_group"],
                "color": spec["color"],
                "anatomical_definition": spec["anatomical_definition"],
                "landmark_source": "model_predicted" if i < len(coords) else "disabled",
                "x_norm": xn,
                "y_norm": yn,
                "x_orig_px": ox,
                "y_orig_px": oy,
                "in_bounds": in_b,
                "pseudo_x_norm": round(float(pseudo_lm[i, 0]), 4),
                "pseudo_y_norm": round(float(pseudo_lm[i, 1]), 4),
                "pseudo_x_orig_px": round(float(pseudo_orig_px[i, 0]), 1),
                "pseudo_y_orig_px": round(float(pseudo_orig_px[i, 1]), 1),
                "gt_x_norm": gx,
                "gt_y_norm": gy,
                "gt_x_orig_px": gox,
                "gt_y_orig_px": goy,
                "localization_error_px": loc_err_px,
                "readout_weight": round(float(weights[i]), 4) if i < len(weights) else 0.0,
                "spatial_std_norm": round(float(c_std_np[i]), 5) if c_std_np is not None else None,
                "entropy_norm": round(float(c_ent_np[i]), 4) if c_ent_np is not None else None,
                "peak_mass": round(float(p_mass_np[i]), 4) if p_mass_np is not None else None,
                "raw_peak_activation": raw_pk,
                "confidence": raw_pk,
            })

        return {
            "img_size": predictor.size,
            "orig_size": [int(w), int(h)],
            "heat_mode": getattr(predictor.model, "heat_mode", "standard"),
            "landmark_scheme": scheme,
            "display_index_base": disp_base,
            "sex": "male" if male else "female",
            "reference_bone_age_months": reference_boneage,
            "predicted_bone_age_months": round(months, 2),
            "uncertainty_std_months": round(std, 2),
            "uncertainty_variance": round(std ** 2, 2),
            "distribution": probs,
            "orig_b64": orig_b64,
            "clahe_b64": _encode_png_b64(sq),
            "composite_heatmap_b64": composite_b64,
            "prediction_source": "model_predicted",
            "pseudo_landmark_source": "Otsu foreground bbox + orientation-aware template (weak pseudo-supervision only; NOT ground truth)",
            "pseudo_landmark_meta": pseudo_meta,
            "ground_truth_available": gt_avail,
            "transform_meta": meta.to_dict(),
            "quality_control": qc,
            "heatmap_shape": list(heat_np.shape) if heat_np is not None else None,
            "nodes": nodes_out,
            "edges": edges,
            "heatmap_channels": heatmap_channels,
            "gat_attention": gat_attn,
            "film": film_out,
        }


inference_service = InferenceService.get_instance()
