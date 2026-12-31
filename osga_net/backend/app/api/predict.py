from __future__ import annotations
import shutil
import uuid
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, Query, status
from sqlalchemy.orm import Session

from ..core.config import settings
from ..core.deps import get_db, get_current_user_or_guest
from ..db.models import User, Assessment
from ..services.inference_service import inference_service
from ..api.assessments import validate_image_upload, serialize_prediction_result
from osga.validation import DatasetValidator

router = APIRouter(tags=["Prediction"])


@router.post("/predict")
async def direct_predict(
    file: UploadFile | None = File(None),
    sample_id: str | None = Form(None, description="Optional dataset sample ID from splits.csv"),
    sex: str | None = Form(None, description="'male' or 'female' (case-insensitive)"),
    chronological_age: float | None = Form(None, description="Optional chronological age in years"),
    run_id: str | None = Form(None, description="Optional run folder under runs/"),
    ckpt_path: str | None = Form(None, description="Optional checkpoint path"),
    current_user: User = Depends(get_current_user_or_guest),
    db: Session = Depends(get_db),
):
    """Run real inference on uploaded X-ray or dataset sample ID with chosen checkpoint (no fake predictions)."""
    ref_age = None
    if file is not None:
        content = await file.read()
        ext, w, h, _ = validate_image_upload(content)
        assessment_id = f"OSGA-{uuid.uuid4().hex[:8].upper()}"
        filename = f"{assessment_id}_{uuid.uuid4().hex[:6]}.{ext}"
        filepath = settings.UPLOAD_DIR / filename
        with open(filepath, "wb") as f:
            f.write(content)
    elif sample_id:
        splits_path = settings.SPLITS_CSV if settings.SPLITS_CSV.is_file() else Path("data/splits.csv")
        rec = DatasetValidator(splits_csv_path=splits_path).resolve_image_record(sample_id)
        if not rec or not Path(rec["path"]).is_file():
            raise HTTPException(status_code=404, detail=f"Dataset sample '{sample_id}' not found on disk.")
        src_bytes = Path(rec["path"]).read_bytes()
        ext, w, h, _ = validate_image_upload(src_bytes)
        assessment_id = f"OSGA-{uuid.uuid4().hex[:8].upper()}"
        filename = f"{assessment_id}_{sample_id}.{ext}"
        filepath = settings.UPLOAD_DIR / filename
        shutil.copy2(rec["path"], filepath)
        ref_age = rec.get("boneage")
        if sex is None:
            sex = "male" if rec["male"] else "female"
        if chronological_age is None and rec.get("chron_months") is not None:
            chronological_age = float(rec["chron_months"]) / 12.0
    else:
        raise HTTPException(status_code=422, detail="Provide either an X-ray image file or a dataset sample_id.")

    if not sex:
        raise HTTPException(status_code=422, detail="Patient sex ('male' or 'female') is required.")
    sex_clean = sex.strip().lower()
    if sex_clean in ("male", "m", "1", "true"):
        is_male = True
    elif sex_clean in ("female", "f", "0", "false"):
        is_male = False
    else:
        raise HTTPException(status_code=422, detail=f"Invalid sex value: {sex}. Expected 'male' or 'female'.")

    chron_months = float(chronological_age * 12.0) if chronological_age is not None else None
    try:
        predictor = inference_service.get_predictor(run_id=run_id, ckpt_path=ckpt_path)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to load selected checkpoint '{ckpt_path or run_id}': {exc}",
        )
    if predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Requested checkpoint '{ckpt_path or run_id or 'default'}' missing or not loaded. No fallback was performed.",
        )

    assessment = Assessment(
        id=assessment_id,
        user_id=current_user.id,
        title=f"Sample {sample_id}" if sample_id else None,
        image_filename=filename,
        image_original_width=w,
        image_original_height=h,
        patient_sex="male" if is_male else "female",
        chronological_age_months=chron_months,
        reference_bone_age_months=ref_age,
        status="processing",
    )
    db.add(assessment)
    db.commit()

    try:
        resolved = inference_service.resolve_checkpoint(run_id=run_id, ckpt_path=ckpt_path)
        ckpt_label = f"{resolved.parent.name}/{resolved.name}" if resolved else "default"
        repo_root = Path(settings.RUNS_DIR).resolve().parent
        ckpt_rel = (
            str(resolved.resolve().relative_to(repo_root)).replace("\\", "/")
            if (resolved and repo_root in resolved.resolve().parents)
            else (str(resolved).replace("\\", "/") if resolved else None)
        )
        result = inference_service.infer_with_predictor(
            predictor=predictor,
            ckpt_label=ckpt_label,
            assessment=assessment,
            image_path=filepath,
            male=is_male,
            chron_months=chron_months,
        )
        qc_meta = getattr(result, "_quality_control", None)
        tf_meta = getattr(result, "_transform_meta", None)
        lm_scheme = getattr(result, "_landmark_scheme", None)
        disp_base = getattr(result, "_display_index_base", None)
        assessment.status = "completed"
        db.add(result)
        db.commit()
        db.refresh(result)
        result._quality_control = qc_meta
        result._transform_meta = tf_meta
        result._landmark_scheme = lm_scheme
        result._display_index_base = disp_base
        result._checkpoint_path = ckpt_rel
        return serialize_prediction_result(result, assessment)
    except Exception as e:
        assessment.status = "failed"
        db.commit()
        raise HTTPException(status_code=500, detail=f"Inference execution failed: {str(e)}")


def _fetch_history(limit: int, current_user: User, db: Session):
    assessments = (
        db.query(Assessment)
        .filter(Assessment.user_id == current_user.id)
        .order_by(Assessment.created_at.desc())
        .limit(limit)
        .all()
    )
    history = []
    for a in assessments:
        res = a.result
        history.append({
            "id": a.id,
            "created_at": a.created_at.isoformat() if a.created_at else None,
            "sex": a.patient_sex,
            "chronological_age_years": round(a.chronological_age_months / 12.0, 1) if a.chronological_age_months else None,
            "reference_bone_age_months": a.reference_bone_age_months,
            "status": a.status,
            "has_result": res is not None,
            "result_source": res.result_source if res else None,
            "checkpoint_id": res.checkpoint_id if res else None,
            "predicted_bone_age_months": res.bone_age_months if res else None,
            "predicted_bone_age_years": round(res.bone_age_months / 12.0, 1) if res else None,
            "predicted_bone_age_formatted": res.bone_age_formatted if res else None,
            "uncertainty_variance": res.uncertainty_variance if res else None,
            "uncertainty_std_months": res.uncertainty_std_months if res else None,
            "image_filename": a.image_filename,
        })
    return {"history": history, "total": len(history)}


@router.get("/predictions/history")
def get_prediction_history(
    limit: int = Query(20, ge=1, le=200),
    current_user: User = Depends(get_current_user_or_guest),
    db: Session = Depends(get_db),
):
    return _fetch_history(limit, current_user, db)


@router.get("/predict/history")
def get_predict_history_alias(
    limit: int = Query(20, ge=1, le=200),
    current_user: User = Depends(get_current_user_or_guest),
    db: Session = Depends(get_db),
):
    return _fetch_history(limit, current_user, db)
