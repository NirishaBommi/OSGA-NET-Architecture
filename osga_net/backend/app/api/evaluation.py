from __future__ import annotations
import json
import subprocess
import sys
from pathlib import Path
from pydantic import BaseModel
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from ..core.config import settings
from ..services.evaluation_service import evaluation_service

router = APIRouter(tags=["Evaluation, Calibration, Baselines & Export"])

BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent


class BootstrapRequest(BaseModel):
    run_a: str = "ablation_osga_full"
    run_b: str = "base_effnet_concat"
    split: str = "test"
    n_resamples: int = 1000
    seed: int = 0


class EvaluationRunRequest(BaseModel):
    run_id: str = "ablation_osga_full"
    split: str = "val"


@router.get("/evaluation/metrics")
def get_evaluation_metrics(split: str = Query("val"), run: str | None = Query(None)):
    return evaluation_service.get_evaluation(split=split, run_id=run)


@router.post("/evaluation/run")
def run_evaluation_now(req: EvaluationRunRequest):
    run_dir = evaluation_service.resolve_run_dir(req.run_id)
    ckpt = run_dir / "best.pt"
    if not ckpt.is_file():
        raise HTTPException(status_code=404, detail=f"Checkpoint not found at {ckpt}")
    splits = settings.SPLITS_CSV if settings.SPLITS_CSV.is_file() else Path("data/splits.csv")
    subprocess.run(
        [sys.executable, "evaluate.py", "--ckpt", str(ckpt), "--splits", str(splits), "--split", req.split, "--workers", "4"],
        cwd=str(BASE_DIR), check=True,
    )
    return evaluation_service.get_evaluation(split=req.split, run_id=req.run_id)


@router.get("/evaluation/predictions")
def get_evaluation_predictions(
    split: str = Query("val"),
    run: str | None = Query(None),
    limit: int = Query(5000, ge=1, le=20000),
):
    target_dir = evaluation_service.resolve_run_dir(run)
    preds_file = target_dir / f"preds_{split}.csv"
    if not preds_file.is_file():
        return {
            "available": False,
            "run_id": target_dir.name,
            "split": split,
            "predictions": [],
            "total": 0,
            "message": f"No predictions file found for {target_dir.name} ({split}). Run evaluation first.",
        }

    df = pd.read_csv(preds_file)
    if "residual" not in df.columns:
        df["residual"] = df["pred"] - df["true"]
    if "abs_error" not in df.columns:
        df["abs_error"] = (df["pred"] - df["true"]).abs()

    data = []
    for _, r in df.head(limit).iterrows():
        item = {
            "id": str(r["id"]),
            "true_age": round(float(r["true"]), 1),
            "pred_age": round(float(r["pred"]), 1),
            "residual": round(float(r["residual"]), 2),
            "abs_error": round(float(r["abs_error"]), 2),
            "male": bool(r.get("male", 1)),
            "std": round(float(r.get("std", 0.0)), 2),
            "variance": round(float(r.get("variance", float(r.get("std", 0.0)) ** 2)), 2),
            "chron_months": None if ("chron_months" not in r or pd.isna(r["chron_months"])) else float(r["chron_months"]),
        }
        if "pi90_lo" in r and not pd.isna(r["pi90_lo"]):
            item["pi90"] = [float(r["pi90_lo"]), float(r["pi90_hi"])]
        data.append(item)
    return {"available": True, "run_id": target_dir.name, "split": split, "total": int(len(df)), "predictions": data}


@router.get("/evaluation/subgroups")
@router.get("/subgroup/analysis")
def get_evaluation_subgroups(split: str = Query("val"), run: str | None = Query(None)):
    eval_data = evaluation_service.get_evaluation(split=split, run_id=run)
    if not eval_data.get("available", False):
        return {
            "available": False,
            "run_id": eval_data.get("run_id"),
            "split": split,
            "subgroups": {},
            "message": "Subgroup evaluation data not yet generated.",
        }
    return {
        "available": True,
        "run_id": eval_data.get("run_id"),
        "split": split,
        "split_protocol": eval_data.get("split_protocol"),
        "subgroups": eval_data.get("stratified", {}),
    }


@router.get("/uncertainty/calibration")
def get_uncertainty_calibration(split: str = Query("val"), run: str | None = Query(None)):
    eval_data = evaluation_service.get_evaluation(split=split, run_id=run)
    if not eval_data.get("available", False):
        return {"available": False, "run_id": eval_data.get("run_id"), "split": split, "message": "Evaluation not yet run."}
    return {
        "available": True,
        "run_id": eval_data.get("run_id"),
        "split": split,
        "split_protocol": eval_data.get("split_protocol"),
        "calibration": eval_data.get("calibration"),
        "interval_calibration": eval_data.get("interval_calibration"),
    }


@router.get("/evaluation/ablation")
@router.get("/ablation/results")
def get_ablation_summary(split: str = Query("val")):
    res = evaluation_service.get_ablations(split=split)
    return {**res, "ablations_wrapped": res}


@router.post("/ablation/run")
def run_ablation_cli_notice(variant: str = Query("no_gat"), epochs1: int = Query(10), epochs2: int = Query(30)):
    """Start a single ablation variant cleanly via background training_manager."""
    from ..services.training_service import training_manager
    out_name = f"ablation_{variant}" if not variant.startswith("ablation_") else variant
    var_clean = variant.replace("ablation_", "")
    return training_manager.start_training(
        run_id=out_name,
        model_name="osga",
        variant=var_clean,
        img_size=384,
        batch_size=8,
        accum_steps=4,
        epochs1=0 if var_clean == "no_landmark" else epochs1,
        epochs2=(epochs1 + epochs2) if var_clean == "no_landmark" else epochs2,
        lr=1.5e-4,
        backbone_lr_mult=1.0,
    )


@router.get("/baselines/comparison")
def get_baselines_comparison(split: str = Query("test")):
    ab = evaluation_service.get_ablations(split=split)
    lit = evaluation_service.get_literature()
    return {
        "split": split,
        "split_protocol": ab.get("split_protocol"),
        "controlled_baselines": ab.get("baselines", []),
        "proposed_osga": next((r for r in ab.get("ablations", []) if r.get("key") == "osga_full"), None),
        "literature_benchmarks": lit.get("entries", []),
        "disclaimer": lit.get("disclaimer"),
    }


@router.get("/evaluation/literature")
def get_literature_baseline_table():
    return evaluation_service.get_literature()


@router.post("/statistics/bootstrap")
def compute_paired_bootstrap(req: BootstrapRequest):
    return evaluation_service.run_paired_bootstrap(
        run_a=req.run_a, run_b=req.run_b, split=req.split, n_resamples=req.n_resamples, seed=req.seed
    )


@router.get("/export/paper-results")
@router.post("/export/paper-results")
def export_paper_results_endpoint(run: str = Query("ablation_osga_full"), split: str = Query("test"), regenerate: bool = Query(False)):
    import scripts.export_paper_results as exp_mod
    manifest_p = BASE_DIR / "results" / "paper" / "export_manifest.json"
    if regenerate or not manifest_p.is_file():
        manifest = exp_mod.export_all(run_id=run, split=split, runs_root=Path(settings.RUNS_DIR), results_root=BASE_DIR / "results", ckpts_root=BASE_DIR / "checkpoints", splits_csv=settings.SPLITS_CSV)
    else:
        manifest = json.loads(manifest_p.read_text())
        if manifest.get("run_id") != run or manifest.get("split") != split:
            manifest = exp_mod.export_all(run_id=run, split=split, runs_root=Path(settings.RUNS_DIR), results_root=BASE_DIR / "results", ckpts_root=BASE_DIR / "checkpoints", splits_csv=settings.SPLITS_CSV)

    tables_dir = BASE_DIR / "results" / "paper" / "tables"
    figs_dir = BASE_DIR / "results" / "paper" / "figures"
    tables = {}
    if tables_dir.is_dir():
        for jp in sorted(tables_dir.glob("*.json")):
            tables[jp.stem] = json.loads(jp.read_text())
    figures = []
    if figs_dir.is_dir():
        for fp in sorted(figs_dir.glob("*.png")):
            rel = str(fp.relative_to(BASE_DIR / "results")).replace("\\", "/")
            figures.append({
                "id": fp.stem,
                "title": fp.stem.replace("_", " ").title(),
                "png_url": f"/api/export/file?path={rel}",
                "pdf_url": f"/api/export/file?path={rel[:-4]}.pdf" if fp.with_suffix(".pdf").is_file() else None,
            })

    return {
        "manifest": manifest,
        "tables": tables,
        "figures": figures,
        "xlsx_url": "/api/export/file?path=paper/tables/osga_net_ieee_tables.xlsx",
        "pdf_report_url": "/api/export/file?path=paper/reports/osga_net_report.pdf",
    }


@router.get("/export/file")
def download_exported_file(path: str = Query(..., description="Relative path inside results/")):
    results_root = (BASE_DIR / "results").resolve()
    target = (results_root / path).resolve()
    if results_root not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="Requested export file not found.")
    return FileResponse(str(target), filename=target.name)
