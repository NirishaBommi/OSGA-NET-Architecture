from __future__ import annotations
from typing import Any
from pydantic import BaseModel


class EvaluationResponse(BaseModel):
    available: bool
    run_id: str | None = None
    split: str | None
    split_protocol: str | None = None
    overall: dict | None
    stratified: dict | None
    calibration: dict | None
    interval_calibration: dict | None = None
    predictions_count: int
    checkpoint_present: bool = False
    is_placeholder: bool = False
    total_params: int | None = None
    trainable_params: int | None = None
    eval_duration_sec: float | None = None
    inference_ms_per_image: float | None = None
    note: str


class AblationRow(BaseModel):
    label: str
    key: str
    run_id: str | None = None
    status: str  # "completed" | "not_run"
    checkpoint_present: bool = False
    duration_sec: float | None = None
    total_params: int | None = None
    inference_ms_per_image: float | None = None
    mae: float | None
    rmse: float | None
    r2: float | None = None
    acc6: float | None
    acc12: float | None
    pearson_r: float | None = None
    n: int | None
    ci95: list[float] | None
    pct_change_vs_full: float | None


class AblationsResponse(BaseModel):
    available: bool
    split: str | None
    split_protocol: str | None = None
    ablations: list[AblationRow]
    baselines: list[AblationRow]
    note: str


class LiteratureEntry(BaseModel):
    method: str
    year: int
    mae: float | None
    mad: float | None = None
    metric_name: str
    reference: str
    is_proposed_model: bool
    status: str
    note: str


class LiteratureResponse(BaseModel):
    entries: list[LiteratureEntry]
    disclaimer: str
