from __future__ import annotations
import os
import platform
import shutil
import subprocess
from pathlib import Path
import psutil
import torch
from fastapi import APIRouter, Query

from osga.validation import DatasetValidator
from ..core.config import settings
from ..services.evaluation_service import evaluation_service
from ..services.inference_service import inference_service
from ..services.training_service import training_manager

router = APIRouter(tags=["System & Overview"])


def _query_nvidia_smi() -> dict | None:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2.0, check=True,
        )
        line = res.stdout.strip().splitlines()[0]
        parts = [float(x.strip()) for x in line.split(",")]
        return {
            "gpu_utilization_pct": round(parts[0], 1),
            "temperature_c": round(parts[1], 1),
            "vram_used_mb": round(parts[2], 1),
            "vram_total_mb": round(parts[3], 1),
        }
    except Exception:
        return None


@router.get("/system/resources")
def get_system_resources():
    """Returns real CPU, RAM, Disk, and GPU device telemetry."""
    has_cuda = torch.cuda.is_available()
    gpu_info = None
    if has_cuda:
        try:
            device_idx = torch.cuda.current_device()
            gpu_name = torch.cuda.get_device_name(device_idx)
            mem_alloc = torch.cuda.memory_allocated(device_idx) / (1024 ** 2)
            mem_total = torch.cuda.get_device_properties(device_idx).total_memory / (1024 ** 2)
            smi = _query_nvidia_smi()
            gpu_info = {
                "name": gpu_name,
                "memory_allocated_mb": round(mem_alloc, 1),
                "memory_used_mb": smi["vram_used_mb"] if smi else round(mem_alloc, 1),
                "memory_total_mb": smi["vram_total_mb"] if smi else round(mem_total, 1),
                "utilization_pct": smi["gpu_utilization_pct"] if smi else round((mem_alloc / max(1.0, mem_total)) * 100.0, 1),
                "temperature_c": smi["temperature_c"] if smi else None,
            }
        except Exception:
            gpu_info = {"name": "CUDA Available", "utilization_pct": 0.0}

    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(str(Path(settings.RUNS_DIR).resolve().anchor or "/"))
    return {
        "device": "cuda" if has_cuda else "cpu",
        "has_cuda": has_cuda,
        "cpu_count": os.cpu_count() or 1,
        "cpu_percent": round(float(psutil.cpu_percent(interval=None)), 1),
        "ram_used_mb": round(vm.used / (1024 ** 2), 1),
        "ram_total_mb": round(vm.total / (1024 ** 2), 1),
        "ram_percent": round(float(vm.percent), 1),
        "disk_free_gb": round(disk.free / (1024 ** 3), 1),
        "disk_total_gb": round(disk.total / (1024 ** 3), 1),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "gpu": gpu_info,
    }


@router.get("/dashboard/overview")
def get_dashboard_overview(run: str | None = Query(None)):
    """Unified verified overview combining manifest dataset counts, training state, evaluation, and hardware telemetry."""
    splits_path = settings.SPLITS_CSV if settings.SPLITS_CSV.is_file() else Path("data/splits.csv")
    ds_summary = DatasetValidator(splits_csv_path=splits_path).get_dataset_summary(deep_decode=False)
    eval_val = evaluation_service.get_evaluation(split="val", run_id=run)
    eval_test = evaluation_service.get_evaluation(split="test", run_id=run)
    train_status = training_manager.get_status()
    model_status = inference_service.get_status()
    experiments = training_manager.list_experiments()
    resources = get_system_resources()

    return {
        "project_name": "OSGA-Net",
        "dataset_name": "RSNA Pediatric Bone Age",
        "dataset": ds_summary,
        "training": train_status,
        "model": model_status,
        "evaluation_val": eval_val,
        "evaluation_test": eval_test,
        "experiments": experiments,
        "resources": resources,
    }
