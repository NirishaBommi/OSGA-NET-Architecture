from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

from ..core.config import settings
from osga import metrics as osga_metrics

TABLE_V = [
    ("Full OSGA-Net", "osga_full"),
    ("− GAT", "no_gat"),
    ("− FiLM", "no_film"),
    ("− Ordinal head", "no_ordinal"),
    ("− Landmark head", "no_landmark"),
]

BASELINES = [
    ("ResNet-18 (image only)", "base_resnet18"),
    ("ResNet-50 (image only)", "base_resnet50"),
    ("EffNetV2-S + concatenation", "base_effnet_concat"),
    ("EffNetV2-S + cross-attention", "base_effnet_xattn"),
    ("Attention-Guided CNN", "base_attn_cnn"),
    ("Two-Stage Transformer", "base_transformer"),
    ("Ensemble", "base_ensemble"),
]

LITERATURE_SEEDS = [
    {
        "method": "BoNet (deformation-layer CNN)",
        "year": 2017,
        "mae": 9.60,
        "mad": None,
        "metric_name": "MAE (mo.)",
        "reference": "Spampinato et al., Med. Image Anal. 2017 [18]",
        "is_proposed_model": False,
        "status": "published",
        "note": "Early deep learning baseline on RSNA challenge images."
    },
    {
        "method": "ResNet-50",
        "year": 2018,
        "mae": 6.24,
        "mad": None,
        "metric_name": "MAE (mo.)",
        "reference": "Larson et al., Radiology 2018 [17]",
        "is_proposed_model": False,
        "status": "published",
        "note": "Standard clinical benchmark establishing CNN feasibility on pediatric hand radiographs."
    },
    {
        "method": "Two-stage deep network",
        "year": 2018,
        "mae": 5.98,
        "mad": None,
        "metric_name": "MAE (mo.)",
        "reference": "Chu et al., DICTA 2018 [10]",
        "is_proposed_model": False,
        "status": "published",
        "note": "Two-stage framework focusing on isolated ossification patches."
    },
    {
        "method": "16Bit Inception-V3 (RSNA winner)",
        "year": 2018,
        "mae": 4.27,
        "mad": 4.27,
        "metric_name": "MAD (mo.)",
        "reference": "Halabi et al., Radiology 2018 [16]",
        "is_proposed_model": False,
        "status": "published",
        "note": "Official winning single model of 2017 RSNA challenge (internal 200-image test set)."
    },
    {
        "method": "RSNA 4-model ensemble",
        "year": 2019,
        "mae": 3.79,
        "mad": 3.79,
        "metric_name": "MAD (mo.)",
        "reference": "Pan et al., Radiol. Artif. Intell. 2019 [15]",
        "is_proposed_model": False,
        "status": "published",
        "note": "Four-model ensemble generalization MAD estimate across RSNA submissions."
    },
    {
        "method": "Cascaded critical-region CNN",
        "year": 2023,
        "mae": 5.45,
        "mad": None,
        "metric_name": "MAE (mo.)",
        "reference": "Liu et al., Front. Artif. Intell. 2023 [6]",
        "is_proposed_model": False,
        "status": "published",
        "note": "Annotation-free cascaded critical bone region extraction."
    },
    {
        "method": "Two-stage YOLOv5 + Swin Transformer",
        "year": 2023,
        "mae": 4.59,
        "mad": None,
        "metric_name": "MAE (mo.)",
        "reference": "Mao et al., Diagnostics 2023 [3]",
        "is_proposed_model": False,
        "status": "published",
        "note": "Object detection for region extraction combined with Swin Transformer."
    },
    {
        "method": "Concatenation-fusion EfficientNetV2-S",
        "year": 2024,
        "mae": 4.92,
        "mad": None,
        "metric_name": "MAE (mo.)",
        "reference": "Kim et al., Life 2024 [1]",
        "is_proposed_model": False,
        "status": "published",
        "note": "Direct concatenation of image embeddings with sex metadata (0.410 years)."
    },
    {
        "method": "Two-stream global-local fusion",
        "year": 2025,
        "mae": 3.81,
        "mad": None,
        "metric_name": "MAE (mo.)",
        "reference": "Lou et al., Sci. Rep. 2025 [22]",
        "is_proposed_model": False,
        "status": "published",
        "note": "Dual-branch global hand and local patch fusion."
    },
    {
        "method": "OSGA-Net (Proposed)",
        "year": 2026,
        "mae": None,
        "mad": None,
        "metric_name": "MAE (mo.)",
        "reference": "This Work (Structure-Aware Graph Attention)",
        "is_proposed_model": True,
        "status": "pending_evaluation",
        "note": "Evaluation pending — will populate once evaluate.py finishes."
    },
]


class EvaluationService:
    def __init__(self, runs_dir: str = settings.RUNS_DIR, results_json: str = settings.RESULTS_JSON):
        self.runs_dir = Path(runs_dir)
        self.results_json_path = Path(results_json)

    def resolve_run_dir(self, run_id: str | None = None) -> Path:
        if run_id and (self.runs_dir / run_id).is_dir():
            return self.runs_dir / run_id
        for cand in ("osga", "ablation_osga_full", "osga_full"):
            if (self.runs_dir / cand).is_dir():
                return self.runs_dir / cand
        return self.runs_dir / (run_id or "osga")

    def get_evaluation(self, split: str = "val", run_id: str | None = None) -> dict[str, Any]:
        target_dir = self.resolve_run_dir(run_id)
        metrics_file = target_dir / f"metrics_{split}.json"
        if not metrics_file.exists() and run_id is None:
            for cand in ("osga", "ablation_osga_full", "osga_full"):
                p = self.runs_dir / cand / f"metrics_{split}.json"
                if p.exists():
                    metrics_file = p
                    target_dir = p.parent
                    break

        if not metrics_file.exists():
            return {
                "available": False,
                "run_id": target_dir.name,
                "split": split,
                "split_protocol": "development split - not comparable to Table II",
                "overall": None,
                "stratified": None,
                "calibration": None,
                "interval_calibration": None,
                "predictions_count": 0,
                "checkpoint_present": False,
                "is_placeholder": False,
                "note": f"Evaluation not run for {target_dir.name} ({split}). Run evaluate.py to produce real metrics.",
            }

        try:
            with open(metrics_file, "r") as f:
                data = json.load(f)
            overall = data.get("overall")
            n_samples = (overall or {}).get("n", 0) or 0
            checkpoint_present = (metrics_file.parent / "best.pt").is_file()
            is_placeholder = (not checkpoint_present) or (n_samples < 100)
            return {
                "available": True,
                "run_id": metrics_file.parent.name,
                "split": split,
                "split_protocol": data.get("split_protocol", "development split - not comparable to Table II"),
                "overall": overall,
                "stratified": data.get("stratified"),
                "calibration": data.get("calibration"),
                "interval_calibration": data.get("interval_calibration"),
                "predictions_count": n_samples,
                "checkpoint_present": checkpoint_present,
                "is_placeholder": is_placeholder,
                "total_params": data.get("total_params"),
                "trainable_params": data.get("trainable_params"),
                "eval_duration_sec": data.get("eval_duration_sec"),
                "inference_ms_per_image": data.get("inference_ms_per_image"),
                "note": f"Real evaluation metrics loaded from {metrics_file.parent.name}/{metrics_file.name}.",
            }
        except Exception as e:
            return {
                "available": False,
                "run_id": target_dir.name,
                "split": split,
                "overall": None,
                "stratified": None,
                "calibration": None,
                "interval_calibration": None,
                "predictions_count": 0,
                "note": f"Error reading evaluation metrics: {str(e)}",
            }

    def _resolve_run_metrics(self, dir_name: str, split: str) -> Path | None:
        cands = [f"ablation_{dir_name}", dir_name]
        if dir_name.startswith("base_"):
            cands = [dir_name]
        for cand in cands:
            p = self.runs_dir / cand / f"metrics_{split}.json"
            if p.exists():
                return p
        return None

    def _run_duration_sec(self, run_dir: Path) -> float | None:
        hp = run_dir / "history.json"
        if not hp.is_file():
            return None
        try:
            hist = json.loads(hp.read_text())
            tot = sum(float(h.get("sec", 0) or h.get("duration_sec", 0) or 0) for h in hist)
            return round(tot, 1) if tot > 0 else None
        except Exception:
            return None

    def get_ablations(self, split: str = "val") -> dict[str, Any]:
        full_mae = None
        full_path = self._resolve_run_metrics("osga_full", split) or (self.runs_dir / "osga" / f"metrics_{split}.json")
        if full_path.exists():
            try:
                with open(full_path) as f:
                    full_mae = json.load(f).get("overall", {}).get("mae")
            except Exception:
                pass

        def parse_row(label: str, dir_name: str) -> dict[str, Any]:
            p = self._resolve_run_metrics(dir_name, split)
            if p is None:
                run_cand = self.runs_dir / (f"ablation_{dir_name}" if dir_name in ("osga_full", "no_gat", "no_film", "no_ordinal", "no_landmark") else dir_name)
                return {
                    "label": label,
                    "key": dir_name,
                    "run_id": run_cand.name,
                    "status": "not_run",
                    "checkpoint_present": (run_cand / "best.pt").is_file(),
                    "duration_sec": self._run_duration_sec(run_cand),
                    "mae": None,
                    "rmse": None,
                    "r2": None,
                    "acc6": None,
                    "acc12": None,
                    "pearson_r": None,
                    "n": None,
                    "ci95": None,
                    "pct_change_vs_full": None,
                }
            try:
                with open(p) as f:
                    d = json.load(f)
                ov = d.get("overall", {})
                mae = ov.get("mae")
                pct = round(((mae - full_mae) / full_mae) * 100.0, 2) if (mae is not None and full_mae) else None
                return {
                    "label": label,
                    "key": dir_name,
                    "run_id": p.parent.name,
                    "status": "completed",
                    "checkpoint_present": (p.parent / "best.pt").is_file(),
                    "duration_sec": self._run_duration_sec(p.parent),
                    "total_params": d.get("total_params"),
                    "inference_ms_per_image": d.get("inference_ms_per_image"),
                    "mae": mae,
                    "rmse": ov.get("rmse"),
                    "r2": ov.get("r2"),
                    "acc6": ov.get("acc_6mo"),
                    "acc12": ov.get("acc_12mo"),
                    "pearson_r": ov.get("pearson_r"),
                    "n": ov.get("n"),
                    "ci95": ov.get("mae_ci95"),
                    "pct_change_vs_full": pct,
                    "split_protocol": d.get("split_protocol", "development split - not comparable to Table II"),
                }
            except Exception:
                return {
                    "label": label,
                    "key": dir_name,
                    "run_id": dir_name,
                    "status": "not_run",
                    "mae": None,
                    "rmse": None,
                    "r2": None,
                    "acc6": None,
                    "acc12": None,
                    "n": None,
                    "ci95": None,
                    "pct_change_vs_full": None,
                }

        ablations = [parse_row(label, dirname) for label, dirname in TABLE_V]
        if self._resolve_run_metrics("osga_original", split) is not None:
            ablations.append(parse_row("Full OSGA-Net (original 512px)", "osga_original"))
        baselines = [parse_row(label, dirname) for label, dirname in BASELINES]
        any_done = any(r["status"] == "completed" for r in ablations + baselines)

        return {
            "available": any_done,
            "split": split,
            "split_protocol": "development split - not comparable to Table II",
            "ablations": ablations,
            "baselines": baselines,
            "note": "Ablation study (Table V) & Controlled Baselines (Section VI-A). Un-run variants display as Pending / Not Run.",
        }

    def get_literature(self) -> dict[str, Any]:
        eval_data = self.get_evaluation("val")
        entries = [dict(e) for e in LITERATURE_SEEDS]
        if eval_data["available"] and eval_data.get("overall", {}).get("mae") is not None:
            val_mae = eval_data["overall"]["mae"]
            for e in entries:
                if e["is_proposed_model"]:
                    e["mae"] = round(float(val_mae), 2)
                    e["status"] = "evaluated"
                    e["note"] = f"Real evaluation result ({eval_data.get('run_id')}): MAE {val_mae:.2f} months ({eval_data.get('split_protocol')})."

        return {
            "entries": entries,
            "disclaimer": "Published literature figures were measured under differing institutional protocols and official test sets; direct head-to-head comparison against development-split runs is not implied.",
        }

    def run_paired_bootstrap(self, run_a: str, run_b: str, split: str = "test", n_resamples: int = 1000, seed: int = 0) -> dict[str, Any]:
        pa = self.resolve_run_dir(run_a) / f"preds_{split}.csv"
        pb = self.resolve_run_dir(run_b) / f"preds_{split}.csv"
        if not pa.is_file() or not pb.is_file():
            return {
                "available": False,
                "incomplete": True,
                "run_a": run_a,
                "run_b": run_b,
                "split": split,
                "message": f"Incomplete predictions for {run_a if not pa.is_file() else run_b} on split={split}. Run evaluation first.",
            }
        dfa = pd.read_csv(pa).set_index("id")
        dfb = pd.read_csv(pb).set_index("id")
        ids = dfa.index.intersection(dfb.index)
        if len(ids) == 0:
            return {"available": False, "incomplete": True, "message": "No overlapping sample IDs between runs."}
        ea = (dfa.loc[ids, "true"] - dfa.loc[ids, "pred"]).abs().to_numpy(float)
        eb = (dfb.loc[ids, "true"] - dfb.loc[ids, "pred"]).abs().to_numpy(float)
        n_resamples = max(100, min(10000, int(n_resamples)))
        res = osga_metrics.paired_bootstrap(ea, eb, n=n_resamples, seed=seed, return_distribution=True)
        diffs = np.asarray(res.pop("bootstrap_means"), dtype=float)
        counts, edges = np.histogram(diffs, bins=20)
        hist = [
            {"bin_center": round(float(0.5 * (edges[i] + edges[i + 1])), 3), "count": int(counts[i])}
            for i in range(len(counts))
        ]
        return {
            "available": True,
            "incomplete": False,
            "run_a": run_a,
            "run_b": run_b,
            "split": split,
            "mae_a": round(float(ea.mean()), 4),
            "mae_b": round(float(eb.mean()), 4),
            "histogram": hist,
            **res,
        }


evaluation_service = EvaluationService()
