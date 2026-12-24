from __future__ import annotations
import asyncio
import shutil
from pathlib import Path
from typing import Any
from pydantic import BaseModel
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, HTTPException, Query
from ..core.config import settings
from ..services.training_service import training_manager
from ..services.inference_service import inference_service

router = APIRouter(tags=["Training & Experiments"])


class TrainingStartConfig(BaseModel):
    splits_path: str | None = None
    run_id: str | None = None
    model: str = "osga"
    variant: str | None = None
    img_size: int = 384
    batch_size: int = 32
    accum_steps: int = 1
    epochs1: int = 20
    epochs2: int = 50
    lr: float = 3e-4
    backbone_lr_mult: float = 0.1
    weight_decay: float = 1e-4
    lam: float = 0.3
    sigma: float = 6.0
    patience: int = 10
    pretrained: bool = True
    detach_roi_coords: bool = True
    resume: bool = False
    init_ckpt: str | None = None
    amp: bool = True
    max_samples: int = 0
    heat_mode: str = "standard"
    landmark_scheme: str = "legacy13"
    landmark_source: str = "template"
    landmark_csv: str | None = None
    coord_loss_weight: float = 0.0
    normalize_orientation: bool = False


class Stage1StartConfig(BaseModel):
    run_id: str | None = "stage1_workstation"
    splits_path: str | None = None
    img_size: int = 384
    batch_size: int = 8
    accum_steps: int = 4
    epochs1: int = 20
    lr: float = 1.5e-4
    backbone_lr_mult: float = 1.0
    weight_decay: float = 1e-4
    pretrained: bool = True
    resume: bool = False
    init_ckpt: str | None = None
    amp: bool = True
    max_samples: int = 0
    heat_mode: str = "multiscale"
    landmark_scheme: str = "rus13"
    landmark_source: str = "template"
    landmark_csv: str | None = None
    coord_loss_weight: float = 0.0
    normalize_orientation: bool = False


class Stage2StartConfig(BaseModel):
    run_id: str | None = "stage2_workstation"
    splits_path: str | None = None
    model: str = "osga"
    variant: str | None = None
    img_size: int = 384
    batch_size: int = 8
    accum_steps: int = 4
    epochs2: int = 30
    lr: float = 1.5e-4
    backbone_lr_mult: float = 1.0
    weight_decay: float = 1e-4
    lam: float = 0.3
    sigma: float = 6.0
    patience: int = 10
    pretrained: bool = True
    detach_roi_coords: bool = True
    resume: bool = False
    init_ckpt: str | None = None
    amp: bool = True
    max_samples: int = 0
    heat_mode: str = "multiscale"
    landmark_scheme: str = "rus13"
    landmark_source: str = "template"
    landmark_csv: str | None = None
    coord_loss_weight: float = 0.0
    normalize_orientation: bool = False


@router.post("/training/start")
def start_training(config: TrainingStartConfig | None = None):
    if not config:
        return training_manager.start_training()
    d = config.model_dump()
    m = d.pop("model", "osga")
    return training_manager.start_training(model_name=m, **d)


@router.post("/training/stage1/start")
def start_stage1(config: Stage1StartConfig | None = None):
    c = config or Stage1StartConfig()
    return training_manager.start_training(
        splits_path=c.splits_path,
        run_id=c.run_id,
        model_name="osga",
        img_size=c.img_size,
        batch_size=c.batch_size,
        accum_steps=c.accum_steps,
        epochs1=c.epochs1,
        epochs2=0,
        lr=c.lr,
        backbone_lr_mult=c.backbone_lr_mult,
        weight_decay=c.weight_decay,
        pretrained=c.pretrained,
        resume=c.resume,
        init_ckpt=c.init_ckpt,
        amp=c.amp,
        max_samples=c.max_samples,
        heat_mode=c.heat_mode,
        landmark_scheme=c.landmark_scheme,
        landmark_source=c.landmark_source,
        landmark_csv=c.landmark_csv,
        coord_loss_weight=c.coord_loss_weight,
        normalize_orientation=c.normalize_orientation,
    )


@router.post("/training/stage2/start")
def start_stage2(config: Stage2StartConfig | None = None):
    c = config or Stage2StartConfig()
    return training_manager.start_training(
        splits_path=c.splits_path,
        run_id=c.run_id,
        model_name=c.model,
        variant=c.variant,
        img_size=c.img_size,
        batch_size=c.batch_size,
        accum_steps=c.accum_steps,
        epochs1=0,
        epochs2=c.epochs2,
        lr=c.lr,
        backbone_lr_mult=c.backbone_lr_mult,
        weight_decay=c.weight_decay,
        lam=c.lam,
        sigma=c.sigma,
        patience=c.patience,
        pretrained=c.pretrained,
        detach_roi_coords=c.detach_roi_coords,
        resume=c.resume,
        init_ckpt=c.init_ckpt,
        amp=c.amp,
        max_samples=c.max_samples,
        heat_mode=c.heat_mode,
        landmark_scheme=c.landmark_scheme,
        landmark_source=c.landmark_source,
        landmark_csv=c.landmark_csv,
        coord_loss_weight=c.coord_loss_weight,
        normalize_orientation=c.normalize_orientation,
    )


@router.post("/training/pause")
def pause_training():
    return training_manager.pause_training()


@router.post("/training/resume")
def resume_training(run: str | None = Query(None)):
    return training_manager.resume_training(run_id=run)


@router.post("/training/stop")
def stop_training():
    return training_manager.stop_training()


@router.get("/training/status")
def get_training_status():
    return training_manager.get_status()


@router.get("/training/history")
def get_training_history(run: str | None = Query(None)):
    return {"run_id": run or training_manager.active_run_id, "history": training_manager.get_history(run_id=run)}


@router.get("/training/logs")
def get_training_logs(run: str | None = Query(None), tail: int = Query(200)):
    return {"run_id": run or training_manager.active_run_id, "logs": training_manager.get_logs(run_id=run, tail=tail)}


@router.get("/training/checkpoints")
def get_training_checkpoints(all_runs: bool = Query(False)):
    return {"checkpoints": training_manager.get_checkpoints(include_all_runs=all_runs)}


@router.get("/checkpoints")
def list_all_checkpoints():
    return {"checkpoints": training_manager.get_checkpoints(include_all_runs=True)}


@router.post("/checkpoints/load")
def load_checkpoint(path: str = Query(...)):
    p = Path(path)
    if not p.is_file():
        p = Path(settings.RUNS_DIR).parent / path
    if not p.is_file():
        raise HTTPException(status_code=404, detail=f"Checkpoint not found: {path}")
    inference_service.reload(str(p))
    return {"status": "loaded", "model": inference_service.get_status()}


@router.post("/training/checkpoints/save")
def manual_save_checkpoint(name: str = "manual_checkpoint.pt"):
    out_dir = training_manager.out_dir
    last_pt = out_dir / "last.pt"
    if not last_pt.is_file():
        raise HTTPException(status_code=404, detail="No active model state available to save")
    target = out_dir / name
    shutil.copyfile(last_pt, target)
    return {"status": "saved", "checkpoint": str(target)}


@router.get("/experiments")
def list_experiments():
    return {"experiments": training_manager.list_experiments()}


async def handle_training_websocket(websocket: WebSocket):
    await websocket.accept()
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    loop = asyncio.get_event_loop()

    def listener(event: dict[str, Any]):
        loop.call_soon_threadsafe(queue.put_nowait, event)

    training_manager.subscribe(listener)
    await websocket.send_json({"type": "init", "status": training_manager.get_status(), "logs": training_manager.get_logs(tail=50)})
    try:
        while True:
            event = await queue.get()
            await websocket.send_json(event)
    except WebSocketDisconnect:
        pass
    finally:
        training_manager.unsubscribe(listener)


@router.websocket("/training/ws")
async def training_websocket(websocket: WebSocket):
    await handle_training_websocket(websocket)
