from __future__ import annotations
import io
from pathlib import Path
import cv2
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from osga.dataset import prepare_image, read_gray
from osga.validation import DatasetValidator
from ..core.config import settings

router = APIRouter(prefix="/dataset", tags=["Dataset"])


def _get_validator() -> DatasetValidator:
    splits_path = settings.SPLITS_CSV if settings.SPLITS_CSV.is_file() else Path("data/splits.csv")
    return DatasetValidator(splits_csv_path=splits_path, raw_data_dir=settings.RAW_DATA_DIR)


@router.get("/summary")
def get_dataset_summary():
    return _get_validator().get_dataset_summary(deep_decode=False)


@router.get("/validate")
def validate_dataset_integrity(deep: bool = Query(False)):
    return _get_validator().validate_splits(deep_decode=deep)


@router.get("/samples")
def get_dataset_samples(
    split: str = Query("all"),
    sex: str = Query("all"),
    search: str = Query(""),
    age_min: float | None = Query(None),
    age_max: float | None = Query(None),
    page: int = Query(1, ge=1),
    limit: int = Query(24, ge=1, le=100),
):
    return _get_validator().get_samples(
        split=split, sex=sex, search=search, age_min=age_min, age_max=age_max, page=page, limit=limit
    )


@router.get("/image/{image_id}")
def get_dataset_image(image_id: str, mode: str = Query("raw", description="raw or clahe"), size: int = Query(384)):
    rec = _get_validator().resolve_image_record(image_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Sample {image_id} not found in dataset splits.")
    p = Path(rec["path"])
    if not p.is_file():
        raise HTTPException(status_code=404, detail=f"Image file missing on disk: {p}")
    gray = read_gray(str(p))
    if mode == "clahe":
        img_out, _ = prepare_image(gray, max(128, min(768, int(size))))
    else:
        img_out = gray
    ok, buf = cv2.imencode(".png", img_out)
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode image.")
    return StreamingResponse(io.BytesIO(buf.tobytes()), media_type="image/png")
