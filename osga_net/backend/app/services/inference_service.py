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
from osga.dataset import prepare_image, to_tensor
from osga.landmarks import EDGES, NODE_NAMES, template_landmarks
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
        landmark_source = "template"
        if has_ckpt and hasattr(self.predictor, "model"):
            m = self.predictor.model
            use_chron = getattr(m, "use_chron", False)
            use_landmark = getattr(m, "use_landmark", True)
            use_film = getattr(m, "use_film", True)
            use_gat = getattr(m, "use_gat", True)
            ordinal = getattr(m, "ordinal", True)
        threshold = getattr(self.predictor, "threshold", None) if has_ckpt else None
        return {
            "checkpoint_present": Path(settings.CKPT_PATH).is_file(),
            "checkpoint_loaded": has_ckpt,
            "checkpoint_path": self.loaded_ckpt_path,
            "model_name": "OSGA-Net",
            "img_size": img_size,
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

        return AssessmentResult(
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
                "nodes": [{"id": i, "name": n} for i, n in enumerate(NODE_NAMES)],
                "edges": EDGES,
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
    ) -> dict[str, Any]:
        predictor = self.get_predictor(run_id=run_id, ckpt_path=ckpt_path)
        if predictor is None:
            raise FileNotFoundError("Requested checkpoint not found or loaded.")
        im = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise ValueError(f"Could not decode image: {image_path}")

        sq, (px, py, S, w, h) = prepare_image(im, predictor.size)
        raw_sq, _ = prepare_image(im, predictor.size) if False else (cv2.resize(im, (predictor.size, predictor.size)), None)
        pseudo_lm = template_landmarks(sq)

        x = to_tensor(sq).unsqueeze(0).to(predictor.dev)
        m_t = torch.tensor([1.0 if male else 0.0], device=predictor.dev)
        c_t = torch.tensor([chron_months or 0.0], device=predictor.dev)
        cm_t = torch.tensor([0.0 if chron_months is None else 1.0], device=predictor.dev)
        o = predictor.model(x, m_t, c_t, cm_t, return_aux=True)

        months = float(o["pred"][0])
        std = float(o["std"][0])
        coords = o["coords"][0].detach().cpu().numpy().tolist() if o.get("coords") is not None else []
        weights = o["node_weights"][0].detach().cpu().numpy().tolist() if o.get("node_weights") is not None else []
        gat_attn = [a[0].detach().cpu().numpy().round(4).tolist() for a in o.get("gat_attention", [])]
        heat_np = o["heat"][0].detach().cpu().numpy() if o.get("heat") is not None else None
        probs = o["probs"][0].detach().cpu().numpy().tolist() if o.get("probs") is not None else None

        heatmap_channels = []
        composite_b64 = None
        if heat_np is not None:
            agg = np.maximum(heat_np.max(axis=0), 0.0)
            up = cv2.resize(agg, (predictor.size, predictor.size), interpolation=cv2.INTER_CUBIC)
            up_u8 = np.uint8(255.0 * (up - up.min()) / max(1e-6, up.max() - up.min()))
            color = cv2.applyColorMap(up_u8, cv2.COLORMAP_JET)
            bg = cv2.cvtColor(sq, cv2.COLOR_GRAY2BGR)
            blended = cv2.addWeighted(bg, 0.55, color, 0.45, 0)
            composite_b64 = _encode_png_b64(blended)
            for k, name in enumerate(NODE_NAMES):
                hm_k = heat_np[k]
                hmin, hmax = float(hm_k.min()), float(hm_k.max())
                norm_k = (hm_k - hmin) / max(1e-6, hmax - hmin)
                up_k = cv2.resize(norm_k, (160, 160), interpolation=cv2.INTER_CUBIC)
                col_k = cv2.applyColorMap(np.uint8(255 * np.clip(up_k, 0, 1)), cv2.COLORMAP_INFERNO)
                bg_k = cv2.cvtColor(cv2.resize(sq, (160, 160)), cv2.COLOR_GRAY2BGR)
                blend_k = cv2.addWeighted(bg_k, 0.5, col_k, 0.5, 0)
                heatmap_channels.append({
                    "node_id": k,
                    "name": name,
                    "peak_intensity": round(hmax, 4),
                    "grid": np.round(norm_k, 3).tolist(),
                    "overlay_b64": _encode_png_b64(blend_k),
                })

        film_out = None
        if o.get("film_gamma") is not None:
            g = o["film_gamma"][0].detach().cpu().numpy()
            b = o["film_beta"][0].detach().cpu().numpy()
            film_out = {
                "gamma_summary": {"min": round(float(g.min()), 4), "max": round(float(g.max()), 4), "mean": round(float(g.mean()), 4)},
                "beta_summary": {"min": round(float(b.min()), 4), "max": round(float(b.max()), 4), "mean": round(float(b.mean()), 4)},
                "pre_film_norm": o["pre_film_norm"][0].detach().cpu().numpy().round(3).tolist() if o.get("pre_film_norm") is not None else None,
                "post_film_norm": o["post_film_norm"][0].detach().cpu().numpy().round(3).tolist() if o.get("post_film_norm") is not None else None,
            }

        return {
            "img_size": predictor.size,
            "orig_size": [int(w), int(h)],
            "sex": "male" if male else "female",
            "reference_bone_age_months": reference_boneage,
            "predicted_bone_age_months": round(months, 2),
            "uncertainty_std_months": round(std, 2),
            "uncertainty_variance": round(std ** 2, 2),
            "distribution": probs,
            "clahe_b64": _encode_png_b64(sq),
            "composite_heatmap_b64": composite_b64,
            "pseudo_landmark_source": "Otsu foreground bbox + fixed anatomical template (weak supervision)",
            "heatmap_shape": list(heat_np.shape) if heat_np is not None else None,
            "nodes": [
                {
                    "node_id": i,
                    "name": NODE_NAMES[i],
                    "x_norm": round(float(coords[i][0]), 4) if i < len(coords) else None,
                    "y_norm": round(float(coords[i][1]), 4) if i < len(coords) else None,
                    "pseudo_x_norm": round(float(pseudo_lm[i, 0]), 4),
                    "pseudo_y_norm": round(float(pseudo_lm[i, 1]), 4),
                    "readout_weight": round(float(weights[i]), 4) if i < len(weights) else 0.0,
                    "confidence": heatmap_channels[i]["peak_intensity"] if i < len(heatmap_channels) else None,
                }
                for i in range(len(NODE_NAMES))
            ],
            "edges": EDGES,
            "heatmap_channels": heatmap_channels,
            "gat_attention": gat_attn,
            "film": film_out,
        }


inference_service = InferenceService.get_instance()
