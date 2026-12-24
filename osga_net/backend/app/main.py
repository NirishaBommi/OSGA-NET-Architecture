from __future__ import annotations
from contextlib import asynccontextmanager
from fastapi import FastAPI, Query, Request, WebSocket, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError

from .core.config import settings
from .db.session import init_db
from .services.inference_service import inference_service
from .api import auth, model, assessments, research, dataset, predict, training, evaluation, system
from .api.training import handle_training_websocket


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
    settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    init_db()
    inference_service.initialize()
    yield


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Clinical & Research Decision Support Workstation for Skeletal Bone Age Assessment using OSGA-Net.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": "Request validation error", "errors": exc.errors()},
    )


@app.get("/health", tags=["Health"])
def health_check():
    return {
        "status": "healthy",
        "service": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "checkpoint_loaded": inference_service.predictor is not None,
        "checkpoint_path": inference_service.loaded_ckpt_path,
        "disclaimer": "Research prototype. Not validated for autonomous clinical use.",
    }


app.include_router(auth.router, prefix=settings.API_V1_PREFIX)
app.include_router(model.router, prefix=settings.API_V1_PREFIX)
app.include_router(assessments.router, prefix=settings.API_V1_PREFIX)
app.include_router(research.router, prefix=settings.API_V1_PREFIX)
app.include_router(dataset.router, prefix=settings.API_V1_PREFIX)
app.include_router(predict.router, prefix=settings.API_V1_PREFIX)
app.include_router(training.router, prefix=settings.API_V1_PREFIX)
app.include_router(evaluation.router, prefix=settings.API_V1_PREFIX)
app.include_router(system.router, prefix=settings.API_V1_PREFIX)


@app.get("/api/architecture", tags=["Model"])
def get_architecture_alias(run: str | None = Query(None)):
    from .api.model import get_model_architecture
    return get_model_architecture(run=run)


@app.websocket("/ws/training")
async def ws_training_root(websocket: WebSocket):
    await handle_training_websocket(websocket)


from pathlib import Path
from starlette.staticfiles import StaticFiles
from starlette.responses import FileResponse

frontend_dist = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"
if (frontend_dist / "index.html").is_file():
    assets_dir = frontend_dist / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str):
        candidate = frontend_dist / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(
            frontend_dist / "index.html",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )
